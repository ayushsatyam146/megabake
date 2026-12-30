"""Rotary position embeddings (RoPE) over the last axis, recognized from
their decomposed multiplies, adds and concat.

Both ``rotate_half`` and ``split_halves`` compose the captured ``TensorProgram``s
directly so exact source rounding, all floating dtypes (including ``float16``),
and arbitrary broadcast shapes for ``cos``/``sin`` are preserved verbatim.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from ..graph import ComputeGraph, Op, RegionCandidate
from ..ir import (
    AxisAffine,
    AxisExpression,
    AxisIndex,
    AxisTerm,
    Binary,
    Constant,
    IndexedLoad,
    Load,
    ScalarExpression,
    TensorProgram,
    Where,
)
from .matching import (
    binary_operator,
    external_inputs_of,
    has_illegal_effects,
    live_outputs_of,
    matches_target,
    ordered_operations,
    producer_of,
    sole_user,
    substitute_loads,
)
from .views import is_cast_op, producing_view, slice_bounds


@dataclass(frozen=True)
class Rope:
    """Element ``i`` of the first ``rotary_width`` rotates with element
    ``i + rotary_width // 2``; the rest of the ``width`` elements pass through."""

    width: int
    rotary_width: int
    # "rotate_half": x * cos + rotate_half(x) * sin;
    # "split_halves": each half computed on its own, then concatenated.
    form: Literal["rotate_half", "split_halves"]


def candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """A RoPE region at each last-axis concat that joins a rotation's halves."""
    found: list[RegionCandidate] = []
    for operation in graph.ops.values():
        program = operation.tensor_program
        if not isinstance(program, TensorProgram) or program.family != "concat":
            continue
        candidate = _split_halves_candidate(operation, graph) or _rotate_half_candidate(
            operation, graph
        )
        if candidate is not None:
            found.append(candidate)
    return tuple(found)


def _finalize_rope_candidate(
    final_op: Op,
    operations: tuple[Op, ...],
    leaf_loads: list[IndexedLoad],
    combined: ScalarExpression,
    *,
    full_width: int,
    rotary_width: int,
    form: Literal["rotate_half", "split_halves"],
    decomposition: str,
    graph: ComputeGraph,
) -> RegionCandidate | None:
    """Shared candidate construction and validation for both RoPE forms."""
    final_prog = final_op.tensor_program
    if not isinstance(final_prog, TensorProgram):
        return None
    fused_program = replace(
        final_prog,
        family="elementwise",
        source_target="rope",
        decomposition=decomposition,
        loads=tuple(leaf_loads),
        combine=combined,
    )
    operation_ids = {operation.id for operation in operations}
    rejections: list[str] = []
    if any(has_illegal_effects(operation) for operation in operations):
        rejections.append("source effects do not fit a fused RoPE body")
    if any(
        operation.results[0] in graph.outputs
        or any(user not in operation_ids for user in graph.values[operation.results[0]].users)
        for operation in operations[:-1]
    ):
        rejections.append("a RoPE intermediate value has an external use")
    ordered = ordered_operations(tuple(graph.ops[oid] for oid in operation_ids), graph)
    return RegionCandidate(
        id=f"region:{final_op.id.removeprefix('op:')}:rope",
        source_op_ids=tuple(operation.id for operation in ordered),
        external_inputs=external_inputs_of(ordered, graph),
        live_outputs=live_outputs_of(ordered, graph),
        tensor_program=fused_program,
        semantics=Rope(full_width, rotary_width, form),
        rejections=tuple(rejections),
    )


def _absorb_partial_rope_concat(
    tail_op: Op,
    combined: ScalarExpression,
    x_id: str,
    rotary_width: int,
    final_axis: str,
    x_pass: Load,
    graph: ComputeGraph,
) -> tuple[Op, ScalarExpression, int] | None:
    """Absorb an outer partial-RoPE passthrough concat
    ``cat([rope(x[..., :rotary_width]), x[..., rotary_width:]], dim=-1)``."""
    outer_cat = sole_user(tail_op, graph)
    if (
        outer_cat is None
        or not isinstance(outer_cat.tensor_program, TensorProgram)
        or outer_cat.tensor_program.family != "concat"
        or len(outer_cat.operands) != 2
        or outer_cat.operands[0] != tail_op.results[0]
    ):
        return None
    x = graph.values[x_id]
    outer_out = graph.values[outer_cat.results[0]]
    pass_parent = _last_axis_slice(outer_cat.operands[1], graph)
    if (
        outer_out.shape != x.shape
        or outer_out.strides is None
        or outer_out.dtype != graph.values[tail_op.results[0]].dtype
        or pass_parent != (x_id, rotary_width)
    ):
        return None
    wrapped = Where(
        Binary(
            "lt",
            AxisIndex(final_axis, "torch.int64"),
            Constant(rotary_width, "torch.int64"),
            "torch.bool",
        ),
        combined,
        x_pass,
        outer_out.dtype or "",
    )
    return outer_cat, wrapped, outer_out.shape[-1]


def _rotate_half_candidate(concat: Op, graph: ComputeGraph) -> RegionCandidate | None:
    """Match ``x * cos + cat(-x[..., h:], x[..., :h]) * sin``."""
    concat_program = concat.tensor_program
    if not isinstance(concat_program, TensorProgram) or len(concat.operands) != 2:
        return None
    output = graph.values[concat.results[0]]
    if output.shape is None or output.dtype is None or output.shape[-1] % 2:
        return None
    rank = len(output.shape)
    half = output.shape[-1] // 2
    negate = producer_of(concat.operands[0], graph)
    if negate is None or not matches_target(negate, "aten.neg.default"):
        return None
    first = _last_axis_slice(negate.operands[0], graph)
    second = _last_axis_slice(concat.operands[1], graph)
    if first is None or second is None or first[0] != second[0]:
        return None
    x_id = first[0]
    if first[1] != half or second[1] != 0:
        return None
    if any(
        graph.values[value_id].shape is None or graph.values[value_id].shape[-1] != half
        for value_id in (negate.results[0], concat.operands[1])
    ):
        return None
    x = graph.values[x_id]
    if (
        x.shape is None
        or len(x.shape) != rank
        or x.shape[:-1] != output.shape[:-1]
        or x.shape[-1] < output.shape[-1]
        or x.strides is None
        or x.dtype != output.dtype
    ):
        return None
    is_partial = x.shape[-1] > output.shape[-1]

    rotate_multiply = sole_user(concat, graph)
    if rotate_multiply is None or not binary_operator(rotate_multiply, "mul"):
        return None
    add = sole_user(rotate_multiply, graph)
    if add is None or not binary_operator(add, "add"):
        return None
    x_multiply = producer_of(
        next(
            (operand for operand in add.operands if operand != rotate_multiply.results[0]),
            rotate_multiply.results[0],
        ),
        graph,
    )
    if (
        x_multiply is None
        or x_multiply.id == rotate_multiply.id
        or not binary_operator(x_multiply, "mul")
    ):
        return None
    matched_x_operand = next(
        (
            opnd
            for opnd in x_multiply.operands
            if opnd == x_id or _last_axis_slice(opnd, graph) == (x_id, 0)
        ),
        None,
    )
    if matched_x_operand is None:
        return None
    x_rot_id = matched_x_operand
    operations = (negate, concat, x_multiply, rotate_multiply, add)
    if any(not isinstance(op.tensor_program, TensorProgram) for op in operations):
        return None
    assert (
        isinstance(x_multiply.tensor_program, TensorProgram)
        and isinstance(rotate_multiply.tensor_program, TensorProgram)
        and isinstance(add.tensor_program, TensorProgram)
    )
    if any(
        len(prog.iteration_domains) != rank
        for prog in (
            x_multiply.tensor_program,
            rotate_multiply.tensor_program,
            add.tensor_program,
        )
    ):
        return None

    output_axes = tuple(domain.axis for domain in add.tensor_program.iteration_domains)
    final_axis = output_axes[-1]
    x_axes = next(
        (tuple(load.axes) for load in x_multiply.tensor_program.loads if load.value_id == x_rot_id),
        None,
    )
    if x_axes is None or x_axes[-1] != final_axis:
        return None

    leaf_loads: list[IndexedLoad] = []
    leaf_ids: dict[tuple[str, tuple[Any, ...]], str] = {}

    def leaf(
        value_id: str, axes: tuple[Any, ...], strides: tuple[int, ...], dtype: str, shape: Any
    ) -> Load:
        key = (value_id, axes)
        if key not in leaf_ids:
            leaf_ids[key] = f"load:{len(leaf_loads)}"
            leaf_loads.append(IndexedLoad(leaf_ids[key], value_id, axes, strides, dtype, shape))
        return Load(leaf_ids[key], dtype)

    def x_at(offset: int) -> Load:
        axis: AxisExpression = (
            final_axis if offset == 0 else AxisAffine((AxisTerm(final_axis),), offset=offset)
        )
        return leaf(x_id, (*x_axes[:-1], axis), x.strides or (), x.dtype or "", x.shape)

    def compose(operation: Op, known: Mapping[str, ScalarExpression]) -> ScalarExpression | None:
        program = operation.tensor_program
        assert isinstance(program, TensorProgram)
        replacements: dict[str, ScalarExpression] = {}
        for load in program.loads:
            if load.value_id in known:
                replacements[load.id] = known[load.value_id]
            elif load.value_id in {x_id, x_rot_id} and tuple(load.axes) == x_axes:
                replacements[load.id] = x_at(0)
            elif load.value_id != x_id and all(
                axis in output_axes or isinstance(axis, int) for axis in load.axes
            ):
                replacements[load.id] = leaf(
                    load.value_id,
                    tuple(load.axes),
                    tuple(load.strides),
                    load.dtype,
                    load.source_shape,
                )
            else:
                return None
        return substitute_loads(program.combine, replacements)

    negated = compose(negate, {negate.operands[0]: x_at(half)})
    if negated is None:
        return None
    rotated = Where(
        Binary(
            "lt",
            AxisIndex(final_axis, "torch.int64"),
            Constant(half, "torch.int64"),
            "torch.bool",
        ),
        negated,
        x_at(-half),
        output.dtype,
    )
    rotated_product = compose(rotate_multiply, {concat.results[0]: rotated})
    x_product = compose(x_multiply, {})
    if rotated_product is None or x_product is None:
        return None
    combined = compose(
        add,
        {
            rotate_multiply.results[0]: rotated_product,
            x_multiply.results[0]: x_product,
        },
    )
    if combined is None:
        return None

    rotary_width = output.shape[-1]
    full_width = rotary_width
    final_op = add
    final_operations: tuple[Op, ...] = operations
    if is_partial:
        absorbed = _absorb_partial_rope_concat(
            add, combined, x_id, rotary_width, final_axis, x_at(0), graph
        )
        if absorbed is None:
            return None
        final_op, combined, full_width = absorbed
        final_operations = (*operations, final_op)

    return _finalize_rope_candidate(
        final_op,
        final_operations,
        leaf_loads,
        combined,
        full_width=full_width,
        rotary_width=rotary_width,
        form="rotate_half",
        decomposition="rotate_half rotation: offset loads of x selected by the last-axis index",
        graph=graph,
    )


def _offset_axis(axis: AxisExpression, delta: int) -> AxisExpression | None:
    """Shift an axis expression by integer ``delta``."""
    if delta == 0:
        return axis
    if isinstance(axis, str):
        return AxisAffine((AxisTerm(axis),), offset=delta)
    if isinstance(axis, AxisAffine) and len(axis.terms) == 1:
        new_offset = axis.offset + delta
        term = axis.terms[0]
        if new_offset == 0 and term.scale == 1 and term.divisor == 1 and term.modulus == 0:
            return term.axis
        return AxisAffine(axis.terms, offset=new_offset)
    if isinstance(axis, int):
        return axis + delta
    return None


def _trace_load_through_slice_unsqueeze(
    load: IndexedLoad,
    prog_domains: tuple[Any, ...],
    output_axes: tuple[str, ...],
    branch_start: int,
    graph: ComputeGraph,
) -> tuple[str, tuple[AxisExpression, ...]] | None:
    """Rewrite a branch-multiply ``IndexedLoad`` back through ``slice`` and
    ``unsqueeze`` views to its root tensor, preserving exact broadcast axes
    and adjusting the last-axis offset relative to ``branch_start``."""
    if len(prog_domains) != len(output_axes):
        return None
    final_prog_axis = prog_domains[-1].axis
    domain_map: dict[str, AxisExpression] = {}
    for domain, out_ax in zip(prog_domains, output_axes, strict=True):
        if domain.axis == final_prog_axis:
            domain_map[domain.axis] = (
                out_ax
                if branch_start == 0
                else AxisAffine((AxisTerm(out_ax),), offset=-branch_start)
            )
        else:
            domain_map[domain.axis] = out_ax

    axes: list[AxisExpression] = []
    for ax in load.axes:
        if isinstance(ax, str) and ax in domain_map:
            axes.append(domain_map[ax])
        elif isinstance(ax, int):
            axes.append(ax)
        else:
            return None

    cur_id = load.value_id
    seen: set[str] = set()
    while cur_id not in seen:
        seen.add(cur_id)
        producer = producer_of(cur_id, graph)
        if producer is None:
            break
        if matches_target(producer, "aten.unsqueeze.default") and producer.operands:
            src = graph.values[producer.operands[0]]
            arguments = producer.attributes.get("fx_args", ())
            dim = arguments[1] if len(arguments) > 1 else None
            if (
                src.shape is None
                or not isinstance(dim, int)
                or len(axes) != len(src.shape) + 1
            ):
                return None
            norm_dim = dim % len(axes)
            if norm_dim == len(axes) - 1:
                return None
            del axes[norm_dim]
            cur_id = producer.operands[0]
            continue
        if matches_target(producer, "aten.slice.Tensor") and producer.operands:
            src = graph.values[producer.operands[0]]
            if src.shape is None or len(axes) != len(src.shape):
                return None
            sb = slice_bounds(producer, src.shape)
            if sb is None:
                return None
            dim, start, _end, step = sb
            if step != 1:
                return None
            if dim != len(src.shape) - 1 and start != 0:
                return None
            shifted = _offset_axis(axes[dim], start)
            if shifted is None:
                return None
            axes[dim] = shifted
            cur_id = producer.operands[0]
            continue
        break

    root = graph.values.get(cur_id)
    if (
        root is None
        or root.shape is None
        or root.strides is None
        or len(axes) != len(root.shape)
        or any(stride < 0 for stride in root.strides)
    ):
        return None
    return cur_id, tuple(axes)


def _split_halves_candidate(concat: Op, graph: ComputeGraph) -> RegionCandidate | None:
    """Match ``cat(x1 * cos - x2 * sin, x2 * cos + x1 * sin)`` over the halves
    of the rotary width, composing the captured ``TensorProgram``s verbatim."""
    program = concat.tensor_program
    if not isinstance(program, TensorProgram) or program.family != "concat" or len(concat.operands) != 2:
        return None
    output = graph.values[concat.results[0]]
    if output.shape is None or output.strides is None or output.dtype is None:
        return None
    rank = len(output.shape)
    concat_axis = next(
        (index for index, axis in enumerate(program.loads[0].axes) if isinstance(axis, AxisAffine)),
        None,
    )
    if concat_axis != rank - 1:
        return None

    sub = producer_of(concat.operands[0], graph)
    add = producer_of(concat.operands[1], graph)
    if sub is None or add is None:
        return None
    m0 = producer_of(sub.operands[0], graph) if sub.operands else None
    m1 = producer_of(sub.operands[1], graph) if len(sub.operands) > 1 else None
    m2 = producer_of(add.operands[0], graph) if add.operands else None
    m3 = producer_of(add.operands[1], graph) if len(add.operands) > 1 else None
    multiplies = (m0, m1, m2, m3)
    if not (
        binary_operator(sub, "sub")
        and binary_operator(add, "add")
        and all(binary_operator(m, "mul") for m in multiplies)
    ):
        return None
    if any(
        op is None or not isinstance(op.tensor_program, TensorProgram)
        for op in (*multiplies, sub, add)
    ):
        return None
    assert m0 and m1 and m2 and m3

    roots: dict[str, int] = {}
    for multiply in (m0, m1, m2, m3):
        if len(multiply.operands) != 2:
            return None
        for operand_id in multiply.operands:
            root = _view_root(operand_id, graph)
            if root is None:
                return None
            roots[root] = roots.get(root, 0) + 1
    if len(roots) != 3 or sorted(roots.values()) != [2, 2, 4]:
        return None

    x_id = next(value_id for value_id, count in roots.items() if count == 4)
    cos_id, sin_id = (value_id for value_id, count in roots.items() if count == 2)
    operations = _rope_operations(concat, (x_id, cos_id, sin_id), graph)
    if any(is_cast_op(op) for op in operations):
        return None

    x = graph.values[x_id]
    cos = graph.values[cos_id]
    sin = graph.values[sin_id]
    if (
        x.shape is None
        or x.strides is None
        or len(x.shape) != rank
        or x.shape[:-1] != output.shape[:-1]
        or x.shape[-1] < output.shape[-1]
        or cos.shape is None
        or cos.strides is None
        or sin.shape is None
        or sin.strides is None
        or cos.shape != sin.shape
        or cos.shape[-1] % 2
        or output.shape[-1] % 2
        or any(stride < 0 for stride in (*x.strides, *cos.strides, *sin.strides, *output.strides))
    ):
        return None

    first_shape = graph.values[concat.operands[0]].shape
    rotary_width = output.shape[-1]
    half_width = rotary_width // 2
    if first_shape is None or first_shape[-1] != half_width:
        return None

    output_axes = tuple(domain.axis for domain in program.iteration_domains)
    final_axis = output_axes[-1]
    leaf_loads: list[IndexedLoad] = []
    leaf_ids: dict[tuple[str, tuple[AxisExpression, ...]], str] = {}

    def leaf(root_id: str, axes: tuple[AxisExpression, ...]) -> Load:
        key = (root_id, axes)
        if key not in leaf_ids:
            root = graph.values[root_id]
            leaf_ids[key] = f"load:{len(leaf_loads)}"
            leaf_loads.append(
                IndexedLoad(
                    leaf_ids[key],
                    root_id,
                    axes,
                    root.strides or (),
                    root.dtype or "",
                    root.shape,
                )
            )
        return Load(leaf_ids[key], graph.values[root_id].dtype or "")

    def compose_multiply(multiply: Op, branch_start: int) -> ScalarExpression | None:
        mprog = multiply.tensor_program
        assert isinstance(mprog, TensorProgram)
        replacements: dict[str, ScalarExpression] = {}
        for ld in mprog.loads:
            traced = _trace_load_through_slice_unsqueeze(
                ld, mprog.iteration_domains, output_axes, branch_start, graph
            )
            if traced is None:
                return None
            root_id, axes = traced
            replacements[ld.id] = leaf(root_id, axes)
        return substitute_loads(mprog.combine, replacements)

    def compose_binary(op: Op, known: Mapping[str, ScalarExpression]) -> ScalarExpression | None:
        bprog = op.tensor_program
        assert isinstance(bprog, TensorProgram)
        replacements: dict[str, ScalarExpression] = {}
        for ld in bprog.loads:
            if ld.value_id not in known:
                return None
            replacements[ld.id] = known[ld.value_id]
        return substitute_loads(bprog.combine, replacements)

    p0 = compose_multiply(m0, 0)
    p1 = compose_multiply(m1, 0)
    p2 = compose_multiply(m2, half_width)
    p3 = compose_multiply(m3, half_width)
    if p0 is None or p1 is None or p2 is None or p3 is None:
        return None
    first = compose_binary(sub, {m0.results[0]: p0, m1.results[0]: p1})
    second = compose_binary(add, {m2.results[0]: p2, m3.results[0]: p3})
    if first is None or second is None:
        return None

    axis_index = AxisIndex(final_axis, "torch.int64")
    combined: ScalarExpression = Where(
        Binary("lt", axis_index, Constant(half_width, "torch.int64"), "torch.bool"),
        first,
        second,
        output.dtype,
    )

    final_op = concat
    final_operations = operations
    full_width = rotary_width
    if x.shape[-1] > rotary_width:
        x_pass_axes: tuple[AxisExpression, ...] = tuple(
            0 if size == 1 else ax for size, ax in zip(x.shape, output_axes, strict=True)
        )
        absorbed = _absorb_partial_rope_concat(
            concat, combined, x_id, rotary_width, final_axis, leaf(x_id, x_pass_axes), graph
        )
        if absorbed is None:
            return None
        final_op, combined, full_width = absorbed
        final_operations = (*operations, final_op)

    return _finalize_rope_candidate(
        final_op,
        final_operations,
        leaf_loads,
        combined,
        full_width=full_width,
        rotary_width=rotary_width,
        form="split_halves",
        decomposition="paired half-width rotation with composed source rounding",
        graph=graph,
    )


def _rope_operations(
    concat: Op, root_ids: tuple[str, str, str], graph: ComputeGraph
) -> tuple[Op, ...]:
    operation_ids = {concat.id}
    frontier = list(concat.operands)
    roots = set(root_ids)
    while frontier:
        value_id = frontier.pop()
        if value_id in roots:
            continue
        producer = producer_of(value_id, graph)
        if producer is None or producer.id in operation_ids:
            continue
        operation_ids.add(producer.id)
        frontier.extend(producer.operands)
    # Aliasing views cost nothing and need no region; leaving them out lets
    # several RoPE regions share one view of cos/sin.
    return tuple(
        candidate
        for candidate in ordered_operations(tuple(graph.ops[oid] for oid in operation_ids), graph)
        if candidate is concat or producing_view(candidate.results[0], graph) is None
    )


def _last_axis_slice(value_id: str, graph: ComputeGraph) -> tuple[str, int] | None:
    """Return the view root and start offset of a unit-step last-axis slice."""
    start = 0
    while True:
        producer = producer_of(value_id, graph)
        if producer is None:
            return value_id, start
        if matches_target(producer, "aten.unsqueeze.default"):
            source = graph.values[producer.operands[0]]
            arguments = producer.attributes.get("fx_args", ())
            dimension = arguments[1] if len(arguments) > 1 else None
            if (
                source.shape is None
                or not isinstance(dimension, int)
                or dimension % (len(source.shape) + 1) == len(source.shape)
            ):
                return None
        elif matches_target(producer, "aten.slice.Tensor"):
            source = graph.values[producer.operands[0]]
            if source.shape is None:
                return None
            sb = slice_bounds(producer, source.shape)
            if sb is None or sb[3] != 1:
                return None
            dim, slice_start, _end, _step = sb
            if dim == len(source.shape) - 1:
                start += slice_start
            elif slice_start != 0:
                return None
        else:
            return value_id, start
        value_id = producer.operands[0]


def _view_root(value_id: str, graph: ComputeGraph) -> str | None:
    while True:
        producer = producer_of(value_id, graph)
        if producer is None:
            return value_id
        if not matches_target(producer, "aten.slice.Tensor") and not matches_target(
            producer, "aten.unsqueeze.default"
        ):
            return value_id
        value_id = producer.operands[0]


__all__ = ["Rope", "candidates"]
