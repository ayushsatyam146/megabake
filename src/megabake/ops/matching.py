"""Graph queries shared by the semantic family matchers and region formation."""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from math import prod

from ..graph import DTYPE_BYTES, ComputeGraph, Op
from ..ir import (
    Binary,
    Load,
    ScalarExpression,
    TensorProgram,
    map_expr,
)

_OP_POSITIONS_CACHE: dict[int, tuple[weakref.ReferenceType[ComputeGraph], dict[str, int]]] = {}


def op_positions(graph: ComputeGraph) -> dict[str, int]:
    """Cached ``{op_id: graph_order_index}`` map for O(1) topological ordering."""
    graph_id = id(graph)
    entry = _OP_POSITIONS_CACHE.get(graph_id)
    if entry is not None and entry[0]() is graph:
        return entry[1]
    positions = {op_id: index for index, op_id in enumerate(graph.ops)}
    _OP_POSITIONS_CACHE[graph_id] = (
        weakref.ref(graph, lambda _ref, gid=graph_id: _OP_POSITIONS_CACHE.pop(gid, None)),
        positions,
    )
    return positions


def external_inputs_of(operations: tuple[Op, ...], graph: ComputeGraph) -> tuple[str, ...]:
    produced = {result_id for operation in operations for result_id in operation.results}
    inputs: list[str] = []
    for operation in operations:
        for operand_id in operation.operands:
            if operand_id not in produced and operand_id not in inputs:
                inputs.append(operand_id)
    return tuple(inputs)


def live_outputs_of(operations: tuple[Op, ...], graph: ComputeGraph) -> tuple[str, ...]:
    operation_ids = {operation.id for operation in operations}
    produced = {result_id for operation in operations for result_id in operation.results}
    outputs: list[str] = []
    for result_id in graph.outputs:
        if result_id in produced and result_id not in outputs:
            outputs.append(result_id)
    for operation in operations:
        for result_id in operation.results:
            if result_id in outputs:
                continue
            users = graph.values[result_id].users
            if any(user not in operation_ids for user in users):
                outputs.append(result_id)
    return tuple(outputs)


def producer_of(value_id: str, graph: ComputeGraph) -> Op | None:
    value = graph.values.get(value_id)
    if value is None or value.producer is None:
        return None
    return graph.ops.get(value.producer)


def sole_user(operation: Op, graph: ComputeGraph) -> Op | None:
    if not operation.results:
        return None
    users = graph.values[operation.results[0]].users
    if len(users) != 1:
        return None
    return graph.ops.get(users[0])


def matches_target(operation: Op, target: str) -> bool:
    return operation.attributes.get("target") == target


def operation_target(operation: Op) -> object:
    return operation.attributes.get("target")


def binary_operator(operation: Op | None, operator: str) -> bool:
    if operation is None or not isinstance(operation.tensor_program, TensorProgram):
        return False
    return (
        isinstance(operation.tensor_program.combine, Binary)
        and operation.tensor_program.combine.operator == operator
    )


def scalar_operand(operation: Op, index: int) -> object:
    arguments = operation.attributes.get("fx_args", ())
    return arguments[index] if index < len(arguments) else None


def ordered_operations(operations: tuple[Op, ...], graph: ComputeGraph) -> tuple[Op, ...]:
    positions = op_positions(graph)
    seen: dict[str, Op] = {}
    for operation in operations:
        if operation.id in positions and operation.id not in seen:
            seen[operation.id] = operation
    return tuple(sorted(seen.values(), key=lambda operation: positions[operation.id]))


def value_bytes(value_id: str, graph: ComputeGraph) -> int:
    value = graph.values[value_id]
    if value.shape is None or value.dtype is None:
        return 0
    return prod(value.shape) * DTYPE_BYTES.get(value.dtype, 0)


def has_illegal_effects(operation: Op) -> bool:
    """True when ``operation`` has unknown, definite, or possible input-mutating side effects."""
    return operation.effects.has_side_effects


def is_contraction(operation: Op) -> bool:
    return (
        isinstance(operation.tensor_program, TensorProgram)
        and operation.tensor_program.family == "contraction"
    )


def producing_view(value_id: str, graph: ComputeGraph) -> Op | None:
    producer_id = graph.values[value_id].producer
    if producer_id is None:
        return None
    operation = graph.ops[producer_id]
    program = operation.tensor_program
    if (
        not isinstance(program, TensorProgram)
        or program.family != "view"
        or program.store.owns_storage
        or len(program.loads) != 1
        or value_id not in operation.results
    ):
        return None
    return operation


def substitute_loads(
    expression: ScalarExpression, replacements: Mapping[str, ScalarExpression]
) -> ScalarExpression:
    return map_expr(
        expression,
        lambda node: replacements[node.load_id] if isinstance(node, Load) else None,
    )


__all__ = [
    "binary_operator",
    "external_inputs_of",
    "has_illegal_effects",
    "is_contraction",
    "live_outputs_of",
    "matches_target",
    "op_positions",
    "operation_target",
    "ordered_operations",
    "producer_of",
    "producing_view",
    "scalar_operand",
    "sole_user",
    "substitute_loads",
    "value_bytes",
]
