"""Eager softmax attention pattern matcher (``bmm -> softmax -> bmm``).

Delegates mask/bound recognition to ``ops/bounds.py`` (via
``attention._resolve_mask_from_value``), view/cast queries to ``ops/views.py``,
and candidate/scatter finalization to ``attention._finalize_attention_candidate``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..graph import ComputeGraph, Op, RegionCandidate, op_written_storages, storage_roots
from ..ir import (
    Binary,
    Constant,
    Load,
    ScalarExpression,
    TensorProgram,
    Unary,
)
from .attention import (
    CacheEffects,
    HeadGrouping,
    NumericalPolicy,
    _absorb_internal_views,
    _boundary_output_path,
    _finalize_attention_candidate,
    _resolve_mask_from_value,
    attention_tensor_program,
)
from .flex_mod import RAW_SCORE
from .matching import (
    has_illegal_effects,
    is_contraction,
    live_outputs_of,
    matches_target,
    producer_of,
    scalar_operand,
)
from .views import is_cast_op, is_transparent_passthrough


def pattern_candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """Attention written out as ``bmm -> softmax -> bmm`` (eager attention),
    recognized at its value ``bmm``."""
    found: list[RegionCandidate] = []
    for operation in graph.ops.values():
        if matches_target(operation, "aten.bmm.default"):
            matched = _pattern_candidate(operation, graph)
            if matched is not None:
                found.extend(matched)
    return tuple(found)


def _pattern_candidate(
    value_bmm: Op, graph: ComputeGraph
) -> tuple[RegionCandidate, ...] | None:
    """The eager attention candidate at ``value_bmm``, preceded by its
    in-place KV-scatter-absorbing variant when applicable."""
    value_program = value_bmm.tensor_program
    if not is_contraction(value_bmm) or not isinstance(value_program, TensorProgram):
        return None
    if len(value_program.loads) != 2:
        return None

    division = _producer_until(
        value_program.loads[0].value_id,
        lambda operation: matches_target(operation, "aten.div.Tensor"),
        graph,
    )
    if division is None:
        return None
    softmax = _softmax_operations(division, graph)
    if softmax is None:
        return None
    score_value, softmax_operations = softmax
    score_chain = _score_chain(score_value, graph)
    if score_chain is None:
        return None
    (
        score_add,
        scale_operation,
        mask_value,
        score_bmm,
        score_path,
        softcap_ops,
        softcap_val,
    ) = score_chain
    score_program = score_bmm.tensor_program
    if (
        not is_contraction(score_bmm)
        or not isinstance(score_program, TensorProgram)
        or len(score_program.loads) != 2
    ):
        return None
    softmax_input = score_add.results[0] if score_add is not None else scale_operation.results[0]
    softmax_input_cast = producer_of(score_value, graph)
    if (
        softmax_input_cast is not None
        and is_cast_op(softmax_input_cast)
        and softmax_input_cast.operands == (softmax_input,)
    ):
        softmax_input_operations: tuple[Op, ...] = (softmax_input_cast,)
    else:
        softmax_input_operations = ()

    q_root, q_path = _value_root_path(score_program.loads[0].value_id, graph)
    k_root, k_path = _value_root_path(score_program.loads[1].value_id, graph)
    v_root, v_path = _value_root_path(value_program.loads[1].value_id, graph)
    q = graph.values[q_root]
    k = graph.values[k_root]
    v = graph.values[v_root]
    if (
        q.shape is None
        or k.shape is None
        or v.shape is None
        or len(q.shape) != 4
        or len(k.shape) != 4
        or len(v.shape) != 4
    ):
        return None
    scores = graph.values[score_bmm.results[0]].shape
    axes = _attention_axes(q, k, v, scores)
    if axes is None:
        return None
    q_head_axis, k_head_axis, v_head_axis = axes
    query_heads = q.shape[q_head_axis]
    kv_heads = k.shape[k_head_axis]
    head_dim = q.shape[-1]
    if (
        query_heads % kv_heads
        or head_dim != k.shape[-1]
        or head_dim != v.shape[-1]
        or v.shape[v_head_axis] != kv_heads
    ):
        return None

    q_len = q.shape[3 - q_head_axis]
    kv_len = k.shape[3 - k_head_axis]
    mask_desc, bound_mask, vlen_info = _resolve_mask_from_value(mask_value, q_len, kv_len, graph)
    vlen_id = vlen_info[0] if vlen_info is not None else None

    scale = _scale_value(scale_operation)
    if scale is None:
        return None

    probability_value = graph.values[value_program.loads[0].value_id]
    probability_path = _producer_path(value_program.loads[0].value_id, division, graph)
    if probability_path is None:
        return None
    boundary_output, _ = _boundary_output_path(value_bmm.results[0], graph)

    core_ops: tuple[Op, ...] = (
        score_bmm,
        *score_path,
        scale_operation,
        *softcap_ops,
        *(() if score_add is None else (score_add,)),
        *softmax_input_operations,
        *softmax_operations,
        *probability_path,
        value_bmm,
    )
    operations = _absorb_internal_views(core_ops, (*q_path, *k_path, *v_path), graph)

    program = attention_tensor_program(
        value_bmm.results[0],
        q_root,
        k_root,
        v_root,
        q,
        k,
        v,
        axes,
        bound_mask,
        graph,
        valid_length_value=vlen_id,
    )
    if program is None:
        return None

    # Ensure live_outputs strictly matches stored outputs; reject if an
    # intermediate (such as raw scores) escapes outside the attention region.
    computed_live = live_outputs_of(operations, graph)
    output_id = value_bmm.results[0]
    if output_id not in computed_live:
        computed_live = (output_id, *computed_live)
    rejections: list[str] = []
    if any(has_illegal_effects(operation) for operation in operations):
        rejections.append("source effects do not fit a composable attention body")
    if any(vid != output_id for vid in computed_live):
        rejections.append("an attention intermediate value has an external use")

    score_mod_expr: ScalarExpression | None = None
    if softcap_val is not None:
        score_mod_expr = Binary(
            "mul",
            Unary(
                "tanh",
                Binary(
                    "mul",
                    Load(RAW_SCORE, "torch.float32"),
                    Constant(1.0 / softcap_val, "torch.float32"),
                    "torch.float32",
                ),
                "torch.float32",
            ),
            Constant(softcap_val, "torch.float32"),
            "torch.float32",
        )

    score_dtype = graph.values[scale_operation.results[0]].dtype or ""
    return _finalize_attention_candidate(
        candidate_id=f"region:{value_bmm.id.removeprefix('op:')}:attention",
        operations=operations,
        program=program,
        numerics=NumericalPolicy(
            score_dtype,
            graph.values[score_value].dtype,
            probability_value.dtype,
            score_program.accumulator_dtype,
        ),
        grouping=HeadGrouping(q.shape[0], query_heads, kv_heads, head_dim),
        scale=scale,
        mask=mask_desc,
        boundary_output=boundary_output,
        cache=_cache_effects(k_root, v_root, graph),
        q_len=q_len,
        k_root=k_root,
        v_root=v_root,
        valid_length_value=vlen_id,
        graph=graph,
        score_mod_expr=score_mod_expr,
        live_outputs=computed_live,
        rejections=tuple(rejections),
    )


def _attention_head_axes(value: Any) -> tuple[int, ...]:
    if value.strides is None or len(value.strides) != 4:
        return ()
    head_stride = value.shape[3] * value.strides[3]
    return tuple(
        axis for axis in (2, 1) if value.strides[axis] == head_stride or value.shape[axis] == 1
    )


def _attention_axes(
    q: Any, k: Any, v: Any, scores: tuple[int, ...] | None
) -> tuple[int, int, int] | None:
    def consistent(q_axes, k_axes, v_axes):
        for q_axis in q_axes:
            query_heads, query_length = q.shape[q_axis], q.shape[3 - q_axis]
            for k_axis in k_axes:
                kv_heads, kv_length = k.shape[k_axis], k.shape[3 - k_axis]
                for v_axis in v_axes:
                    if (
                        query_heads % kv_heads
                        or v.shape[v_axis] != kv_heads
                        or v.shape[3 - v_axis] != kv_length
                    ):
                        continue
                    if scores is not None and tuple(scores) != (
                        q.shape[0] * query_heads,
                        query_length,
                        kv_length,
                    ):
                        continue
                    yield q_axis, k_axis, v_axis

    by_stride = next(
        consistent(_attention_head_axes(q), _attention_head_axes(k), _attention_head_axes(v)),
        None,
    )
    if by_stride is not None or scores is None:
        return by_stride
    by_shape = set(consistent((2, 1), (2, 1), (2, 1)))
    return by_shape.pop() if len(by_shape) == 1 else None


def _walk_passthrough_until(
    value_id: str,
    stop_predicate: Callable[[Op], bool],
    graph: ComputeGraph,
    *,
    allow_cast: bool,
    include_stop: bool = False,
) -> tuple[Op, tuple[Op, ...]] | None:
    operations: list[Op] = []
    visited: set[str] = set()
    current = value_id
    while current not in visited:
        visited.add(current)
        operation = producer_of(current, graph)
        if operation is None:
            return None
        if stop_predicate(operation):
            path = (*operations, operation) if include_stop else tuple(operations)
            return operation, path
        if not is_transparent_passthrough(operation, allow_copy=True, allow_cast=allow_cast):
            return None
        operations.append(operation)
        current = operation.operands[0]
    return None


def _producer_until(
    value_id: str, predicate: Callable[[Op], bool], graph: ComputeGraph
) -> Op | None:
    found = _walk_passthrough_until(value_id, predicate, graph, allow_cast=True)
    return found[0] if found is not None else None


def _producer_path_until(
    value_id: str, predicate: Callable[[Op], bool], graph: ComputeGraph
) -> tuple[Op, ...] | None:
    found = _walk_passthrough_until(
        value_id, predicate, graph, allow_cast=False, include_stop=True
    )
    return found[1] if found is not None else None


def _producer_path(value_id: str, stop: Op, graph: ComputeGraph) -> tuple[Op, ...] | None:
    found = _walk_passthrough_until(value_id, lambda op: op.id == stop.id, graph, allow_cast=True)
    return found[1] if found is not None else None


def _value_root_path(value_id: str, graph: ComputeGraph) -> tuple[str, tuple[Op, ...]]:
    operations: list[Op] = []
    current = value_id
    while graph.values[current].shape is None or len(graph.values[current].shape) != 4:
        operation = producer_of(current, graph)
        program = operation.tensor_program if operation is not None else None
        if (
            operation is None
            or not isinstance(program, TensorProgram)
            or program.family not in {"view", "copy"}
            or len(operation.operands) != 1
        ):
            return current, tuple(operations)
        operations.append(operation)
        current = operation.operands[0]
    while True:
        operation = producer_of(current, graph)
        program = operation.tensor_program if operation is not None else None
        operand_shape = (
            graph.values[operation.operands[0]].shape
            if operation is not None and operation.operands
            else None
        )
        if (
            operation is None
            or not isinstance(program, TensorProgram)
            or program.family not in {"view", "copy"}
            or len(operation.operands) != 1
            or operand_shape is None
            or len(operand_shape) < 4
        ):
            return current, tuple(operations)
        cur_shape = graph.values[current].shape
        load = program.loads[0] if len(program.loads) == 1 else None
        if cur_shape is not None and len(cur_shape) == 5 and load is not None:
            if (
                len(operand_shape) == 5
                and load.source_shape == operand_shape
                and operand_shape[1] == 1
                and cur_shape[1] > 1
                and load.axes[1] == 0
            ):
                return current, tuple(operations)
            if (
                len(operand_shape) == 4
                and load.source_shape == operand_shape
                and load.axes != ("o0", "o1", "o3", "o4")
            ):
                return current, tuple(operations)
        operations.append(operation)
        current = operation.operands[0]


def _reduces_last_dim_keepdim(op: Op, input_id: str, graph: ComputeGraph) -> bool:
    if not op.operands or op.operands[0] != input_id or not op.results:
        return False
    in_shape = graph.values[input_id].shape
    out_shape = graph.values[op.results[0]].shape
    if in_shape is None or out_shape is None or len(in_shape) < 1:
        return False
    if tuple(out_shape) != (*in_shape[:-1], 1):
        return False
    prog = op.tensor_program
    if isinstance(prog, TensorProgram):
        if len(prog.reduction_axes) != 1 or not prog.loads:
            return False
        red_axis = prog.reduction_axes[0]
        if prog.loads[0].axes[-1] != red_axis:
            return False
    return True


def _softmax_operations(
    division: Op, graph: ComputeGraph
) -> tuple[str, tuple[Op, ...]] | None:
    if not matches_target(division, "aten.div.Tensor") or len(division.operands) != 2:
        return None
    exponential = producer_of(division.operands[0], graph)
    subtraction = producer_of(exponential.operands[0], graph) if exponential is not None else None
    if (
        exponential is None
        or subtraction is None
        or not matches_target(exponential, "aten.exp.default")
        or not matches_target(subtraction, "aten.sub.Tensor")
        or len(subtraction.operands) != 2
    ):
        return None
    maximum = producer_of(subtraction.operands[1], graph)
    denom = producer_of(division.operands[1], graph)
    if (
        maximum is not None
        and matches_target(maximum, "aten.amax.default")
        and _reduces_last_dim_keepdim(maximum, subtraction.operands[0], graph)
        and exponential.operands == (subtraction.results[0],)
        and denom is not None
        and matches_target(denom, "aten.sum.dim_IntList")
        and _reduces_last_dim_keepdim(denom, exponential.results[0], graph)
    ):
        return subtraction.operands[0], (maximum, subtraction, exponential, denom, division)
    return None


def _matches_any(operation: Op | None, targets: tuple[str, ...]) -> bool:
    return operation is not None and any(matches_target(operation, target) for target in targets)


def _scale_value(scale_operation: Op) -> float | None:
    is_div = _matches_any(scale_operation, ("aten.div.Tensor", "aten.div.Scalar"))
    raw = scalar_operand(scale_operation, 1)
    if not isinstance(raw, (int, float)) and not is_div:
        raw = scalar_operand(scale_operation, 0)
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return None
    if is_div:
        return 1.0 / float(raw) if raw != 0 else None
    return float(raw)


def _match_softcap(
    operation: Op | None, graph: ComputeGraph
) -> tuple[Op, tuple[Op, ...], float] | None:
    """Match eager logit softcapping: ``tanh(scores / cap) * cap`` or
    ``tanh(scores * (1 / cap)) * cap``."""
    mul_targets = ("aten.mul.Tensor", "aten.mul.Scalar")
    div_targets = ("aten.div.Tensor", "aten.div.Scalar")
    if not _matches_any(operation, mul_targets):
        return None
    assert operation is not None
    cap = _scale_value(operation)
    if cap is None or cap <= 0.0 or not operation.operands:
        return None
    tanh_op = next(
        (
            cand
            for operand_id in operation.operands
            if (cand := producer_of(operand_id, graph)) is not None
            and matches_target(cand, "aten.tanh.default")
        ),
        None,
    )
    if tanh_op is None:
        return None
    inv_op = producer_of(tanh_op.operands[0], graph)
    if inv_op is None or not _matches_any(inv_op, (*div_targets, *mul_targets)):
        return None
    inv_scale = _scale_value(inv_op)
    if inv_scale is None or abs(inv_scale * cap - 1.0) > 1e-3:
        return None
    inner_op = next(
        (
            cand
            for operand_id in inv_op.operands
            if (cand := producer_of(operand_id, graph)) is not None
        ),
        None,
    )
    if inner_op is None:
        return None
    return inner_op, (inv_op, tanh_op, operation), float(cap)


def _score_chain(
    score_value: str, graph: ComputeGraph
) -> tuple[Op | None, Op, str | None, Op, tuple[Op, ...], tuple[Op, ...], float | None] | None:
    operation = producer_of(score_value, graph)
    if operation is not None and is_cast_op(operation):
        score_value = operation.operands[0]
        operation = producer_of(score_value, graph)
    mask_value: str | None = None
    scale_targets = ("aten.mul.Tensor", "aten.mul.Scalar", "aten.div.Tensor", "aten.div.Scalar")
    softcap_ops: tuple[Op, ...] = ()
    softcap_val: float | None = None
    if operation is not None and matches_target(operation, "aten.add.Tensor"):
        if len(operation.operands) != 2:
            return None
        left = producer_of(operation.operands[0], graph)
        right = producer_of(operation.operands[1], graph)
        left_sc = _match_softcap(left, graph)
        right_sc = _match_softcap(right, graph)
        if left_sc is not None and _matches_any(left_sc[0], scale_targets):
            scale_operation, softcap_ops, softcap_val = left_sc
            mask_value = operation.operands[1]
        elif right_sc is not None and _matches_any(right_sc[0], scale_targets):
            scale_operation, softcap_ops, softcap_val = right_sc
            mask_value = operation.operands[0]
        elif _matches_any(left, scale_targets):
            scale_operation = left
            mask_value = operation.operands[1]
        elif _matches_any(right, scale_targets):
            scale_operation = right
            mask_value = operation.operands[0]
        else:
            return None
    else:
        sc = _match_softcap(operation, graph)
        if sc is not None and _matches_any(sc[0], scale_targets):
            scale_operation, softcap_ops, softcap_val = sc
        else:
            scale_operation = operation
    if scale_operation is None or not _matches_any(scale_operation, scale_targets):
        return None
    score_path = _producer_path_until(
        scale_operation.operands[0],
        lambda candidate: matches_target(candidate, "aten.bmm.default"),
        graph,
    )
    score_bmm = score_path[-1] if score_path is not None else None
    if score_bmm is None or _scale_value(scale_operation) is None:
        return None
    return (
        operation if mask_value is not None else None,
        scale_operation,
        mask_value,
        score_bmm,
        score_path[:-1],
        softcap_ops,
        softcap_val,
    )


def _cache_effects(key_root: str, value_root: str, graph: ComputeGraph) -> CacheEffects:
    updates = tuple(value_id for value_id in (key_root, value_root) if value_id in graph.outputs)
    if updates:
        policy = "functional_append"
    elif _in_place_cache_update((key_root, value_root), graph):
        policy = "in_place"
    else:
        policy = "read_only"
    return CacheEffects(policy, reads=(key_root, value_root), appends=(), updates=updates)


def _in_place_cache_update(cache_values: tuple[str, ...], graph: ComputeGraph) -> bool:
    cache_roots = frozenset().union(*(storage_roots(graph.values, vid) for vid in cache_values))
    return any(
        bool(op_written_storages(graph.values, operation) & cache_roots)
        for operation in graph.ops.values()
    )


__all__ = ["pattern_candidates"]
