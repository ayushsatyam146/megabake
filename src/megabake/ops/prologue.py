"""Reduction prologues: elementwise work feeding a reduction, recomputed
inside it.

A reduction that reads the result of an elementwise chain (``sum(a * b)``,
``sum(state * key)``, ``amax(scores * scale)``) otherwise runs the chain as
a body of its own that writes the intermediate to memory, and the
reduction reads it back. Here the chain's expression replaces the
reduction's load of that intermediate: each of the chain's loads is
re-indexed through the reduction's load, so the fused reduction reads the
chain's inputs directly.
"""

from __future__ import annotations

from dataclasses import replace

from ..affine import compose_axis
from ..graph import ComputeGraph, Op, RegionCandidate
from ..ir import (
    AxisAffine,
    AxisIndex,
    IndexedLoad,
    Load,
    ScalarExpression,
    TensorProgram,
    expr_load_ids,
    map_expr,
)
from .elementwise import compose_scalar_chain, scalar_fusion_operations
from .matching import (
    external_inputs_of,
    has_illegal_effects,
    ordered_operations,
    substitute_loads,
)


class _Unmappable(Exception):
    pass


def candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """Recognize single-use elementwise chains feeding a reduction's combine."""
    return tuple(
        candidate
        for operation in graph.ops.values()
        if (candidate := _prologue_candidate(operation, graph)) is not None
    )


def _rename_axis(axis, mapping: dict[str, object]):
    """``axis`` (an index of a chain load) in the reduction's coordinates."""
    rewritten = compose_axis(axis, mapping)
    if rewritten is None:
        raise _Unmappable(repr(axis))
    return rewritten


def _rename_expression(
    expression: ScalarExpression, mapping: dict[str, object]
) -> ScalarExpression:
    def _rewrite(node: ScalarExpression) -> ScalarExpression | None:
        if isinstance(node, AxisIndex):
            target = mapping.get(node.axis)
            if not isinstance(target, str):
                raise _Unmappable(node.axis)
            return replace(node, axis=target)
        return None

    return map_expr(expression, _rewrite)


def _prologue_candidate(reduction: Op, graph: ComputeGraph) -> RegionCandidate | None:
    program = reduction.tensor_program
    if not isinstance(program, TensorProgram) or program.family != "reduction":
        return None
    if program.absorbed_scatters or has_illegal_effects(reduction):
        return None
    loads = list(program.loads)
    replacements: dict[str, ScalarExpression] = {}
    post_loads = expr_load_ids(program.post) if program.post is not None else set()
    fused_ops: list[Op] = []
    for load in program.loads:
        producer_id = graph.values[load.value_id].producer
        if producer_id is None:
            continue
        producer = graph.ops[producer_id]
        result = producer.results[0] if len(producer.results) == 1 else None
        if (
            result is None
            or not isinstance(producer.tensor_program, TensorProgram)
            or producer.tensor_program.family not in {"elementwise", "copy"}
            or result in graph.outputs
            or set(graph.values[result].users) != {reduction.id}
            or any(
                load.value_id == other.value_id for other in program.loads if other is not load
            )
            or any(
                isinstance(axis, AxisAffine) or not isinstance(axis, (str, int))
                for axis in load.axes
            )
            or load.id in post_loads
        ):
            continue
        chain = scalar_fusion_operations(producer, graph)
        if any(has_illegal_effects(operation) for operation in chain):
            continue
        composed = compose_scalar_chain(chain, graph)
        if composed is None:
            continue
        domains = composed.iteration_domains
        shape = graph.values[result].shape
        if (
            composed.reduction_axes
            or shape is None
            or len(domains) != len(load.axes)
            or tuple(domain.size for domain in domains) != tuple(shape)
        ):
            continue
        mapping = {domain.axis: axis for domain, axis in zip(domains, load.axes, strict=True)}
        try:
            prefix = f"{load.id}:"
            renamed = {
                inner.id: IndexedLoad(
                    id=prefix + inner.id,
                    value_id=inner.value_id,
                    axes=tuple(_rename_axis(axis, mapping) for axis in inner.axes),
                    strides=inner.strides,
                    dtype=inner.dtype,
                    source_shape=inner.source_shape,
                )
                for inner in composed.loads
            }
            expression = _rename_expression(composed.combine, mapping)
        except _Unmappable:
            continue
        expression = substitute_loads(
            expression,
            {inner_id: Load(new.id, new.dtype) for inner_id, new in renamed.items()},
        )
        replacements[load.id] = expression
        loads.remove(load)
        loads.extend(renamed.values())
        fused_ops.extend(chain)
    if not replacements:
        return None

    def substitute(expression: ScalarExpression | None) -> ScalarExpression | None:
        if expression is None:
            return None
        return substitute_loads(
            expression,
            {**{load.id: Load(load.id, load.dtype) for load in loads}, **replacements},
        )

    fused = replace(
        program,
        loads=tuple(loads),
        combine=substitute(program.combine),
        post=substitute(program.post),
        init=program.init,
    )
    unique = {operation.id: operation for operation in (*fused_ops, reduction)}
    operations = ordered_operations(tuple(unique.values()), graph)
    return RegionCandidate(
        id=f"region:{reduction.id.removeprefix('op:')}:prologue",
        source_op_ids=tuple(operation.id for operation in operations),
        external_inputs=external_inputs_of(operations, graph),
        live_outputs=(reduction.results[0],),
        tensor_program=fused,
        semantics=None,
    )


__all__ = ["candidates"]
