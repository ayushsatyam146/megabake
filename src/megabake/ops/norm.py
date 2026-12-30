"""RMSNorm: ``x * rsqrt(mean(x ** 2) + eps)``, optionally scaled by a weight
and added to a residual, recognized from canonicalized IR.

Supports both ``mean.dim`` and ``sum / N``, both ``rsqrt`` and ``1 / sqrt``,
canonicalized ``x * x`` (from ``canonicalize.py``), non-graph-input residuals,
and preserves every explicit source ``Cast`` verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..graph import ComputeGraph, Op, RegionCandidate
from ..ir import (
    Accumulator,
    Binary,
    Constant,
    IndexedLoad,
    IterationDomain,
    Load,
    ScalarExpression,
    TensorProgram,
    TensorStore,
    Unary,
)
from .matching import (
    external_inputs_of,
    has_illegal_effects,
    live_outputs_of,
    matches_target,
    ordered_operations,
    producer_of,
    sole_user,
    substitute_loads,
)
from .views import is_cast_op, is_input_or_view, scalar_constant


@dataclass(frozen=True)
class RMSNorm:
    """A norm over the last axis of ``width`` elements."""

    width: int
    epsilon: float
    # The weight and residual value IDs, if fused.
    weight: str | None
    residual: str | None


def candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """An RMSNorm region at each last-axis sum/mean reduction starting a norm chain."""
    found: list[RegionCandidate] = []
    for operation in graph.ops.values():
        program = operation.tensor_program
        if isinstance(program, TensorProgram) and program.family == "reduction":
            candidate = _rms_norm_candidate(operation, graph)
            if candidate is not None:
                found.append(candidate)
    return tuple(found)


def _is_square_op(op: Op, graph: ComputeGraph) -> str | None:
    """Return the squared operand value ID if ``op`` computes canonical ``x * x``."""
    prog = op.tensor_program
    if not isinstance(prog, TensorProgram) or prog.family != "elementwise":
        return None
    comb = prog.combine
    if not isinstance(comb, Binary) or comb.operator != "mul":
        return None
    if not isinstance(comb.lhs, Load) or not isinstance(comb.rhs, Load):
        return None
    loads_by_id = {ld.id: ld for ld in prog.loads}
    l_ld = loads_by_id.get(comb.lhs.load_id)
    r_ld = loads_by_id.get(comb.rhs.load_id)
    if l_ld is not None and r_ld is not None and l_ld.value_id == r_ld.value_id and l_ld.axes == r_ld.axes:
        return l_ld.value_id
    return None


def _is_last_axis_sum_reduction(reduce_op: Op, graph: ComputeGraph) -> tuple[str, int] | None:
    """Verify ``reduce_op`` is a keepdim=True sum/mean reduction strictly over
    the last axis. Returns ``(input_value_id, width)``."""
    prog = reduce_op.tensor_program
    if (
        not isinstance(prog, TensorProgram)
        or prog.family != "reduction"
        or len(prog.reduction_axes) != 1
        or len(prog.loads) != 1
    ):
        return None
    r_axis = prog.reduction_axes[0]
    load = prog.loads[0]
    in_val = graph.values.get(load.value_id)
    out_val = graph.values.get(reduce_op.results[0]) if reduce_op.results else None
    if (
        in_val is None
        or in_val.shape is None
        or out_val is None
        or out_val.shape is None
        or len(in_val.shape) < 2
    ):
        return None
    width = in_val.shape[-1]
    if width <= 0 or out_val.shape != (*in_val.shape[:-1], 1):
        return None
    if not load.axes or load.axes[-1] != r_axis or r_axis in load.axes[:-1]:
        return None
    # Combine must sum into the accumulator.
    comb = prog.combine
    if not (
        isinstance(comb, Binary)
        and comb.operator == "add"
        and (isinstance(comb.lhs, Accumulator) != isinstance(comb.rhs, Accumulator))
    ):
        return None
    return load.value_id, width


def _match_mean_reduction(
    reduce_op: Op, width: int, graph: ComputeGraph
) -> tuple[tuple[Op, ...], Op] | None:
    """Recognize either ``aten.mean.dim`` or ``aten.sum.dim_IntList`` followed by
    ``/ width`` or ``* (1 / width)``."""
    if matches_target(reduce_op, "aten.mean.dim"):
        return (reduce_op,), reduce_op
    if not matches_target(reduce_op, "aten.sum.dim_IntList"):
        return None
    div_op = sole_user(reduce_op, graph)
    if div_op is None or not isinstance(div_op.tensor_program, TensorProgram):
        return None
    comb = div_op.tensor_program.combine
    if not isinstance(comb, Binary) or comb.operator not in {"div", "mul"}:
        return None
    const = (
        comb.rhs.value
        if isinstance(comb.rhs, Constant)
        else (comb.lhs.value if comb.operator == "mul" and isinstance(comb.lhs, Constant) else None)
    )
    if const is None and len(div_op.operands) == 2:
        other_id = next((oid for oid in div_op.operands if oid != reduce_op.results[0]), None)
        const = scalar_constant(other_id, graph) if other_id is not None else None
    if not isinstance(const, (int, float)) or isinstance(const, bool):
        return None
    if comb.operator == "div" and abs(float(const) - width) <= 1e-5 * width:
        return (reduce_op, div_op), div_op
    if comb.operator == "mul" and abs(float(const) * width - 1.0) <= 1e-5:
        return (reduce_op, div_op), div_op
    return None


def _extract_add_epsilon(add_op: Op, prev_result_id: str, graph: ComputeGraph) -> float | None:
    """Extract the scalar epsilon constant from ``mean + eps``."""
    prog = add_op.tensor_program
    if not isinstance(prog, TensorProgram) or not isinstance(prog.combine, Binary):
        return None
    if prog.combine.operator != "add":
        return None
    for side in (prog.combine.rhs, prog.combine.lhs):
        if isinstance(side, Constant) and isinstance(side.value, (int, float)) and not isinstance(side.value, bool):
            return float(side.value)
    if len(add_op.operands) == 2:
        other_id = next((oid for oid in add_op.operands if oid != prev_result_id), None)
        if other_id is not None:
            const = scalar_constant(other_id, graph)
            if isinstance(const, (int, float)) and not isinstance(const, bool):
                return float(const)
    return None


def _match_inv_sqrt(add_op: Op, graph: ComputeGraph) -> tuple[tuple[Op, ...], Op] | None:
    """Recognize either ``rsqrt(x)`` or ``1 / sqrt(x)`` / ``reciprocal(sqrt(x))``."""
    user = sole_user(add_op, graph)
    if user is None or not isinstance(user.tensor_program, TensorProgram):
        return None
    comb = user.tensor_program.combine
    if isinstance(comb, Unary) and comb.operator == "rsqrt":
        return (user,), user
    if isinstance(comb, Unary) and comb.operator == "sqrt":
        recip = sole_user(user, graph)
        if recip is None or not isinstance(recip.tensor_program, TensorProgram):
            return None
        rcomb = recip.tensor_program.combine
        if isinstance(rcomb, Unary) and rcomb.operator == "reciprocal":
            return (user, recip), recip
        if (
            isinstance(rcomb, Binary)
            and rcomb.operator == "div"
            and isinstance(rcomb.lhs, Constant)
            and not isinstance(rcomb.lhs.value, bool)
            and float(rcomb.lhs.value) == 1.0
            and isinstance(rcomb.rhs, Load)
        ):
            return (user, recip), recip
    return None


def _rms_norm_candidate(reduce_op: Op, graph: ComputeGraph) -> RegionCandidate | None:
    chain = _rms_norm_chain(reduce_op, graph)
    if chain is None:
        return None
    operations, x_id, weight_id, residual_id, epsilon = chain
    tail = operations[-1]
    tail_value = graph.values[tail.results[0]]
    if tail_value.shape is None or tail_value.dtype is None or tail_value.strides is None:
        return None
    x_value = graph.values[x_id]
    if x_value.shape is None or x_value.dtype is None or x_value.strides is None:
        return None
    if len(x_value.shape) < 2 or x_value.shape[-1] <= 0:
        return None

    output_domains = tuple(
        IterationDomain(f"o{index}", size) for index, size in enumerate(tail_value.shape)
    )
    reduction_domain = IterationDomain("r0", x_value.shape[-1])
    output_axes = tuple(domain.axis for domain in output_domains)
    leaf_loads: list[IndexedLoad] = []

    def leaf_load(value_id: str, axes: tuple[object, ...]) -> Load:
        value = graph.values[value_id]
        load = IndexedLoad(
            id=f"load:{len(leaf_loads)}",
            value_id=value_id,
            axes=axes,
            strides=value.strides or (),
            dtype=value.dtype or "",
            source_shape=value.shape,
        )
        leaf_loads.append(load)
        return Load(load.id, load.dtype)

    x_reduction_load = leaf_load(x_id, (*output_axes[:-1], reduction_domain.axis))
    x_post_load = leaf_load(x_id, output_axes)
    weight_post_load = leaf_load(weight_id, output_axes[-1:]) if weight_id is not None else None
    residual_load = (
        x_post_load
        if residual_id == x_id
        else (leaf_load(residual_id, output_axes) if residual_id is not None else None)
    )

    expressions: dict[str, ScalarExpression] = {}
    post_expressions: dict[str, ScalarExpression] = {}
    if (
        is_cast_op(operations[0])
        and operations[0].operands[0] == x_id
        and isinstance(operations[0].tensor_program, TensorProgram)
    ):
        # Preserve the explicit source Cast when the post-reduction expression
        # references the cast value (e.g. ``scale * x.float()``).
        cast_prog = operations[0].tensor_program
        post_expressions[operations[0].results[0]] = substitute_loads(
            cast_prog.combine, {cast_prog.loads[0].id: x_post_load}
        )

    after_reduce = False
    combine: ScalarExpression | None = None
    for operation in operations:
        program = operation.tensor_program
        if not isinstance(program, TensorProgram):
            return None
        if operation is reduce_op:
            input_expression = expressions.get(program.loads[0].value_id)
            if input_expression is None:
                return None
            combine = substitute_loads(
                program.combine,
                {program.loads[0].id: input_expression},
            )
            assert program.post is not None
            expressions[operation.results[0]] = program.post
            post_expressions[operation.results[0]] = program.post
            after_reduce = True
            continue
        target_expressions = post_expressions if after_reduce else expressions
        replacements: dict[str, ScalarExpression] = {}
        for load in program.loads:
            expression = target_expressions.get(load.value_id)
            if expression is None:
                if load.value_id == x_id:
                    expression = x_post_load if after_reduce else x_reduction_load
                elif weight_post_load is not None and load.value_id == weight_id and after_reduce:
                    expression = weight_post_load
                elif residual_load is not None and load.value_id == residual_id and after_reduce:
                    expression = residual_load
                else:
                    return None
            replacements[load.id] = expression
        target_expressions[operation.results[0]] = substitute_loads(program.combine, replacements)

    if combine is None or tail.results[0] not in post_expressions:
        return None
    reduce_prog = reduce_op.tensor_program
    assert isinstance(reduce_prog, TensorProgram)

    program = TensorProgram(
        family="reduction",
        source_target="rms_norm",
        decomposition="row sum of squares with generated pre- and post-reduction expressions",
        iteration_domains=(*output_domains, reduction_domain),
        reduction_axes=(reduction_domain.axis,),
        loads=tuple(leaf_loads),
        init=reduce_prog.init,
        combine=combine,
        post=post_expressions[tail.results[0]],
        accumulator_dtype=reduce_prog.accumulator_dtype,
        store=TensorStore(
            tail_value.id,
            tail_value.shape,
            tail_value.dtype,
            tail_value.strides,
            True,
        ),
    )
    operation_ids = {operation.id for operation in operations}
    rejections: list[str] = []
    if any(has_illegal_effects(operation) for operation in operations):
        rejections.append("source effects do not fit a fused norm body")
    if any(
        operation.results[0] in graph.outputs
        or any(user not in operation_ids for user in graph.values[operation.results[0]].users)
        for operation in operations[:-1]
    ):
        rejections.append("a norm intermediate value has an external use")

    return RegionCandidate(
        id=f"region:{tail.id.removeprefix('op:')}:rms_norm",
        source_op_ids=tuple(operation.id for operation in operations),
        external_inputs=external_inputs_of(tuple(operations), graph),
        live_outputs=live_outputs_of(tuple(operations), graph),
        tensor_program=program,
        semantics=RMSNorm(x_value.shape[-1], epsilon, weight_id, residual_id),
        rejections=tuple(rejections),
    )


def _rms_norm_chain(
    reduce_op: Op, graph: ComputeGraph
) -> tuple[tuple[Op, ...], str, str | None, str | None, float] | None:
    reduced = _is_last_axis_sum_reduction(reduce_op, graph)
    if reduced is None:
        return None
    sq_val_id, width = reduced
    mean_match = _match_mean_reduction(reduce_op, width, graph)
    if mean_match is None:
        return None
    mean_ops, mean_tail = mean_match

    sq_op = producer_of(sq_val_id, graph)
    if sq_op is None:
        return None
    sq_input_id = _is_square_op(sq_op, graph)
    if sq_input_id is None:
        return None

    cast_operation = producer_of(sq_input_id, graph)
    if cast_operation is not None and is_cast_op(cast_operation):
        x_id = cast_operation.operands[0]
    else:
        x_id = sq_input_id
        cast_operation = None

    add = sole_user(mean_tail, graph)
    if add is None:
        return None
    epsilon = _extract_add_epsilon(add, mean_tail.results[0], graph)
    if epsilon is None:
        return None

    inv_match = _match_inv_sqrt(add, graph)
    if inv_match is None:
        return None
    inv_ops, inv_tail = inv_match

    scale = sole_user(inv_tail, graph)
    if scale is None or not isinstance(scale.tensor_program, TensorProgram):
        return None
    if not (
        isinstance(scale.tensor_program.combine, Binary)
        and scale.tensor_program.combine.operator == "mul"
    ):
        return None
    allowed_x_ids = {x_id} | ({cast_operation.results[0]} if cast_operation is not None else set())
    if inv_tail.results[0] not in scale.operands or not (allowed_x_ids & set(scale.operands)):
        return None

    def output_cast_of(operation: Op) -> Op | None:
        user = sole_user(operation, graph)
        if (
            user is not None
            and is_cast_op(user)
            and graph.values[user.operands[0]].dtype != graph.values[user.results[0]].dtype
        ):
            return user
        return None

    def affine_of(operation: Op) -> tuple[Op, str] | None:
        user = sole_user(operation, graph)
        if (
            user is None
            or not matches_target(user, "aten.mul.Tensor")
            or operation.results[0] not in user.operands
        ):
            return None
        weight = next(
            (operand_id for operand_id in user.operands if operand_id != operation.results[0]),
            None,
        )
        if weight is None or not is_input_or_view(weight, graph):
            return None
        w_val = graph.values.get(weight)
        if w_val is None or w_val.shape != (width,):
            return None
        return user, weight

    # The weight multiply may come before or after the output cast.
    tail = scale
    affine: Op | None = None
    weight_id: str | None = None
    output_cast = output_cast_of(tail)
    if output_cast is not None:
        tail = output_cast
        matched = affine_of(tail)
        if matched is not None:
            affine, weight_id = matched
            tail = affine
    else:
        matched = affine_of(tail)
        if matched is not None:
            affine, weight_id = matched
            tail = affine
            output_cast = output_cast_of(tail)
            if output_cast is not None:
                tail = output_cast

    core_ops = tuple(
        op
        for op in (
            cast_operation,
            sq_op,
            *mean_ops,
            add,
            *inv_ops,
            scale,
            affine,
            output_cast,
        )
        if op is not None
    )
    core_results = {rid for op in core_ops for rid in op.results}

    # Optional residual add (graph input or any earlier computed tensor of matching shape).
    residual: Op | None = None
    residual_id: str | None = None
    cand_residual = sole_user(tail, graph)
    if (
        cand_residual is not None
        and matches_target(cand_residual, "aten.add.Tensor")
        and len(cand_residual.operands) == 2
        and tail.results[0] in cand_residual.operands
    ):
        other_id = next(oid for oid in cand_residual.operands if oid != tail.results[0])
        other_val = graph.values.get(other_id)
        tail_val = graph.values.get(tail.results[0])
        if (
            other_id not in core_results
            and other_val is not None
            and tail_val is not None
            and other_val.shape == tail_val.shape
            and other_val.strides is not None
        ):
            residual = cand_residual
            residual_id = other_id
            tail = residual

    operations = ordered_operations(
        (*core_ops, *((residual,) if residual is not None else ())),
        graph,
    )
    return tuple(operations), x_id, weight_id, residual_id, epsilon


__all__ = ["RMSNorm", "candidates"]
