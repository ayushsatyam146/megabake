"""Softmax attention descriptors, unified candidate finalization, KV-scatter
absorption, and canonical SDPA / ``flex_attention`` matchers.

Eager ``bmm -> softmax -> bmm`` matching lives in ``ops/attention_eager.py``;
decode attention prologue fusion lives in ``ops/attention_prologues.py``.
"""

from __future__ import annotations

import operator
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from ..graph import ComputeGraph, Op, RegionCandidate, Value
from ..ir import (
    AbsorbedScatter,
    AxisAffine,
    AxisExpression,
    AxisIndex,
    AxisTerm,
    Binary,
    BoundedSliceRead,
    Constant,
    DataIndex,
    ExprIndex,
    FlexAttentionProgram,
    IndexedLoad,
    IterationDomain,
    Load,
    ScalarExpression,
    SdpaProgram,
    TensorProgram,
    TensorStore,
    UnsupportedLowering,
    Where,
    map_expr,
)
from .bounds import solve_graph_cond_bounds, window_from_bounds
from .flex_mod import KeyBounds, flex_key_bounds
from .matching import (
    matches_target,
    operation_target,
    ordered_operations,
    producer_of,
)
from .tile_block_builder import enforce_convexity, verify_inplace_mutation_safety
from .views import (
    is_transparent_passthrough,
    scalar_constant,
    unwrap_single_element_scalar,
)


@dataclass(frozen=True)
class HeadGrouping:
    batch: int
    query_heads: int
    kv_heads: int
    head_dim: int

    @property
    def group_size(self) -> int:
        """Query heads per KV head."""
        return self.query_heads // self.kv_heads


@dataclass(frozen=True)
class NumericalPolicy:
    """The dtypes the scores, softmax statistics, probabilities and value
    accumulators are rounded to."""

    score_dtype: str | None
    statistics_dtype: str | None
    probability_dtype: str | None
    accumulator_dtype: str | None


SDPA_NUMERICS = NumericalPolicy(
    "torch.float32", "torch.float32", "torch.float32", "torch.float32"
)
FLEX_NUMERICS = NumericalPolicy(
    "torch.float32", "torch.float32", "torch.bfloat16", "torch.float32"
)


@dataclass(frozen=True)
class Mask:
    """What is added to the scores before the softmax.

    ``additive_tensor`` adds a bound mask tensor; ``stateful_causal`` masks
    keys past the cache's valid length; ``typed_where`` masks keys according
    to a bound boolean tensor or causal/window offsets.
    """

    kind: Literal["none", "additive_tensor", "typed_where", "stateful_causal"]
    causal_offset: int | None = None
    window_offsets: tuple[int, int] | None = None
    true_value: float | None = None
    false_value: float | None = None
    # Offset added to ``attention:valid_length``[0] to obtain the number of live
    # keys in a decode step (0 for ``k < length``, 1 for ``k <= pos``).
    valid_length_offset: int = 0


@dataclass(frozen=True)
class CacheEffects:
    """How the attention reads and changes a KV cache."""

    policy: str
    reads: tuple[str, ...] = ()
    appends: tuple[str, ...] = ()
    updates: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrologueStage:
    """A source program the attention body evaluates wherever its result is read."""

    program: TensorProgram
    inputs: Mapping[str, int] = field(default_factory=dict)
    offsets: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Prologue:
    """Producers of an attention operand that the body evaluates per row."""

    operand: IndexedLoad
    stages: tuple[PrologueStage, ...]
    offset: int = 0


@dataclass(frozen=True)
class Attention:
    """Softmax attention over the query, key and value accesses."""

    numerics: NumericalPolicy
    q: IndexedLoad
    k: IndexedLoad
    v: IndexedLoad
    grouping: HeadGrouping
    scale: float
    mask: Mask
    outputs: tuple[str, ...]
    boundary_output: str | None
    cache: CacheEffects
    prologues: Mapping[str, Prologue] = field(default_factory=dict)
    score_mod_expr: ScalarExpression | None = None
    mask_mod_expr: ScalarExpression | None = None


def absorbed_kv_scatters(program: TensorProgram) -> dict[str, AbsorbedScatter]:
    """An attention program's absorbed cache scatters keyed by source load ID."""
    return {scatter.source_load_id: scatter for scatter in program.absorbed_scatters}


def attention_access_axes(
    head_axis: int, batch_axis: AxisAffine, head: AxisAffine, sequence_axis: str
) -> tuple[AxisExpression, ...]:
    if head_axis == 2:
        return (batch_axis, sequence_axis, head, "d")
    return (batch_axis, head, sequence_axis, "d")


def attention_tensor_program(
    output_id: str,
    q_root: str,
    k_root: str,
    v_root: str,
    q: Value,
    k: Value,
    v: Value,
    axes: tuple[int, int, int],
    mask_value: str | None,
    graph: ComputeGraph,
    valid_length_value: str | None = None,
) -> TensorProgram | None:
    """Build the ``TensorProgram(family='attention')`` over q, k and v.

    When ``valid_length_value`` is set (one-token decode over a bounded cache),
    K and V carry ``BoundedSliceRead``s along their sequence axis.
    """
    output = graph.values[output_id]
    if output.shape is None or output.dtype is None or output.strides is None:
        return None
    if q.shape is None or k.shape is None or v.shape is None:
        return None
    q_head_axis, k_head_axis, v_head_axis = axes
    batch = q.shape[0]
    query_heads = q.shape[q_head_axis]
    query_length = q.shape[3 - q_head_axis]
    kv_heads = k.shape[k_head_axis]
    kv_length = k.shape[3 - k_head_axis]
    head_dim = q.shape[-1]
    group_size = query_heads // kv_heads
    batch_head = AxisAffine((AxisTerm("bh", divisor=query_heads),))
    query_head = AxisAffine((AxisTerm("bh", modulus=query_heads),))
    kv_head = AxisAffine((AxisTerm("bh", divisor=group_size, modulus=kv_heads),))

    loads: tuple[IndexedLoad, ...] = (
        IndexedLoad(
            "attention:q",
            q_root,
            attention_access_axes(q_head_axis, batch_head, query_head, "s"),
            q.strides or (),
            q.dtype or "",
            q.shape,
        ),
        IndexedLoad(
            "attention:k",
            k_root,
            attention_access_axes(k_head_axis, batch_head, kv_head, "k"),
            k.strides or (),
            k.dtype or "",
            k.shape,
        ),
        IndexedLoad(
            "attention:v",
            v_root,
            attention_access_axes(v_head_axis, batch_head, kv_head, "k"),
            v.strides or (),
            v.dtype or "",
            v.shape,
        ),
    )
    if mask_value is not None:
        mask = graph.values[mask_value]
        if mask.shape is None or mask.strides is None or mask.dtype is None or len(mask.shape) != 4:
            return None
        mask_head: AxisExpression = 0 if mask.shape[1] == 1 else query_head
        loads = (
            *loads,
            IndexedLoad(
                "attention:mask",
                mask_value,
                (batch_head, mask_head, "s", "k"),
                mask.strides,
                mask.dtype,
                mask.shape,
            ),
        )
    bounded_reads: tuple[BoundedSliceRead, ...] = ()
    if valid_length_value is not None:
        vlen = graph.values[valid_length_value]
        if vlen.shape is not None and vlen.strides is not None and vlen.dtype is not None:
            loads = (
                *loads,
                IndexedLoad(
                    "attention:valid_length",
                    valid_length_value,
                    (0,) * len(vlen.shape),
                    vlen.strides,
                    vlen.dtype,
                    vlen.shape,
                ),
            )
            bounded_reads = tuple(
                BoundedSliceRead(
                    load_id,
                    3 - head_axis,
                    "attention:valid_length",
                    kv_length,
                )
                for load_id, head_axis in (
                    ("attention:k", k_head_axis),
                    ("attention:v", v_head_axis),
                )
            )
    zero = Constant(0.0, "torch.float32")
    return TensorProgram(
        family="attention",
        source_target="softmax_attention",
        decomposition="stable softmax attention with grouped heads and typed masks",
        iteration_domains=(
            IterationDomain("bh", batch * query_heads),
            IterationDomain("s", query_length),
            IterationDomain("d", head_dim),
            IterationDomain("k", kv_length),
        ),
        reduction_axes=("k",),
        loads=loads,
        init=zero,
        combine=zero,
        post=zero,
        accumulator_dtype="torch.float32",
        store=TensorStore(
            output.id,
            output.shape,
            output.dtype,
            output.strides,
            True,
        ),
        bounded_reads=bounded_reads,
    )


def _unwrap_gqa_head_view(value_id: str, graph: ComputeGraph) -> tuple[str, tuple[Op, ...]]:
    """Unwrap GQA ``unsqueeze(2) -> expand(B, H_kv, g, S, D) -> reshape(B, H_q, S, D)``
    views on K or V back to their ``[batch, kv_heads, seq, dim]`` root.

    Verifies via source-coordinate ``load.axes`` that any 5-D broadcast expands
    the inner group axis (dim 2, repeat-interleave ``h // g``) and never dim 1
    (cyclic ``h % H_kv``).
    """
    original = graph.values[value_id].shape
    best: tuple[str, tuple[Op, ...]] = (value_id, ())
    ops: list[Op] = []
    current = value_id
    while original is not None and len(original) == 4:
        prod_op = producer_of(current, graph)
        if prod_op is None or len(prod_op.operands) != 1:
            break
        prog = prod_op.tensor_program
        if not isinstance(prog, TensorProgram) or prog.family not in {"view", "copy"}:
            break
        load = prog.loads[0] if len(prog.loads) == 1 else None
        if load is None:
            break
        # Reject slices, transposes, permutes, or selects by inspecting source-coord load.axes.
        if load.source_shape is not None:
            if any(isinstance(ax, AxisAffine) for ax in load.axes):
                break
            non_zero_axes = [ax for ax in load.axes if isinstance(ax, str)]
            out_order = [d.axis for d in prog.iteration_domains]
            out_pos = [out_order.index(ax) for ax in non_zero_axes if ax in out_order]
            if out_pos != sorted(out_pos):
                break
        cur_val = graph.values[current]
        if cur_val.storage_offset not in (0, None):
            break
        parent_id = prod_op.operands[0]
        parent = graph.values[parent_id]
        if parent.shape is None or len(parent.shape) not in {4, 5}:
            break
        # If expanding 5D -> 5D, require the expanded (broadcasted) axis to be dim 2, not dim 1.
        if (
            cur_val.shape is not None
            and len(cur_val.shape) == 5
            and len(parent.shape) == 5
            and load.source_shape == parent.shape
        ):
            if parent.shape[1] == 1 and cur_val.shape[1] > 1 and load.axes[1] == 0:
                break
        # If unsqueezing 4D -> 5D, require inserting the unit dim at axis 2 (after kv_heads).
        if (
            cur_val.shape is not None
            and len(cur_val.shape) == 5
            and len(parent.shape) == 4
            and load.source_shape == parent.shape
            and load.axes != ("o0", "o1", "o3", "o4")
        ):
            break
        ops.append(prod_op)
        current = parent_id
        shape = parent.shape
        if (
            len(shape) == 4
            and (shape[0], shape[2], shape[3]) == (original[0], original[2], original[3])
            and shape[1] > 0
            and original[1] % shape[1] == 0
        ):
            best = (current, tuple(ops))
    return best


def _absorb_internal_views(
    core_ops: Sequence[Op], view_ops: Sequence[Op], graph: ComputeGraph
) -> tuple[Op, ...]:
    """Absorb only those ``view_ops`` whose results are not graph outputs and are
    consumed exclusively inside the region, keeping ``live_outputs`` exact."""
    included = {op.id for op in core_ops}
    pending = list(view_ops)
    changed = True
    while changed:
        changed = False
        remaining: list[Op] = []
        for op in pending:
            if op.id in included:
                continue
            if all(
                rid not in graph.outputs and all(u in included for u in graph.values[rid].users)
                for rid in op.results
            ):
                included.add(op.id)
                changed = True
            else:
                remaining.append(op)
        pending = remaining
    return ordered_operations(tuple(graph.ops[oid] for oid in included), graph)


def _boundary_output_path(value_id: str, graph: ComputeGraph) -> tuple[str, tuple[Op, ...]]:
    operations: list[Op] = []
    current = value_id
    while current not in graph.outputs:
        users = graph.values[current].users
        if len(users) != 1:
            break
        operation = graph.ops.get(users[0])
        program = operation.tensor_program if operation is not None else None
        if (
            operation is None
            or not isinstance(program, TensorProgram)
            or program.family != "view"
            or len(operation.operands) != 1
        ):
            break
        operations.append(operation)
        current = operation.results[0]
    return current, tuple(operations)


# ---------------------------------------------------------------------------
# Unified mask resolution (shared by SDPA and eager attention)
# ---------------------------------------------------------------------------


def _is_valid_causal_mask_pad(
    op: Op, kv_len: int, graph: ComputeGraph, *, allow_bool_false: bool = False
) -> bool:
    """True when ``aten.constant_pad_nd`` only right-pads the trailing KV axis,
    either past ``kv_len`` or with a masked fill value."""
    fx_args = op.attributes.get("fx_args") or ()
    if len(fx_args) < 2:
        return False
    pad = fx_args[1]
    if not isinstance(pad, (list, tuple)) or len(pad) < 2:
        return False
    if pad[0] != 0 or any(p != 0 for p in pad[2:]):
        return False
    if pad[1] == 0:
        return True
    src_val = graph.values.get(op.operands[0]) if op.operands else None
    if src_val is not None and src_val.shape and src_val.shape[-1] >= kv_len:
        return True
    fill = (
        fx_args[2]
        if len(fx_args) >= 3
        else (op.attributes.get("fx_kwargs") or {}).get("value", 0.0)
    )
    if allow_bool_false and fill is False:
        return True
    return isinstance(fill, (int, float)) and not isinstance(fill, bool) and fill <= -1e4


def _walk_causal_mask_where(
    mask_value_id: str | None,
    kv_len: int,
    graph: ComputeGraph,
    *,
    allow_bool_false: bool,
    allow_prefix_slice: bool,
) -> tuple[Op, str] | None:
    """Walk transparent passthroughs and valid causal right-pads from a mask
    tensor to its defining ``aten.where.self`` op."""
    if mask_value_id is None:
        return None
    cur = mask_value_id
    seen: set[str] = set()
    while cur not in seen:
        seen.add(cur)
        op = producer_of(cur, graph)
        if op is None:
            return None
        if matches_target(op, "aten.where.self") and len(op.operands) == 3:
            return op, cur
        if matches_target(op, "aten.constant_pad_nd.default") and op.operands:
            if _is_valid_causal_mask_pad(op, kv_len, graph, allow_bool_false=allow_bool_false):
                cur = op.operands[0]
                continue
            return None
        if is_transparent_passthrough(
            op, allow_copy=True, allow_cast=True, allow_prefix_slice=allow_prefix_slice
        ):
            cur = op.operands[0]
            continue
        return None
    return None


def _where_condition_value(where_op: Op) -> str:
    program = where_op.tensor_program
    if isinstance(program, TensorProgram) and isinstance(program.combine, Where):
        if isinstance(program.combine.condition, Load):
            for load in program.loads:
                if load.id == program.combine.condition.load_id:
                    return load.value_id
    return where_op.operands[0]


def _resolve_mask_from_value(
    mask_value_id: str | None,
    q_len: int,
    kv_len: int,
    graph: ComputeGraph,
) -> tuple[Mask, str | None, tuple[str, int] | None]:
    """Resolve ``mask_value_id`` ONCE into ``(mask_desc, bound_mask_id, vlen_info)``.

    Uses ``ops/bounds.py`` (``solve_graph_cond_bounds`` in exact and partial
    modes) for decode stateful-causal/window bounds as well as prefill causal
    and sliding-window ``where`` masks.
    """
    if mask_value_id is None:
        return Mask("none"), None, None

    # 1. One-token decode exact / partial valid-length extraction.
    vlen_info: tuple[str, int] | None = None
    if q_len == 1 and kv_len > 1:
        exact_where = _walk_causal_mask_where(
            mask_value_id, kv_len, graph, allow_bool_false=False, allow_prefix_slice=True
        )
        if exact_where is not None:
            wop, cur_vid = exact_where
            wval = graph.values.get(cur_vid)
            tval = scalar_constant(wop.operands[1], graph)
            fval = scalar_constant(wop.operands[2], graph)
            if (
                wval is not None
                and wval.shape is not None
                and wval.shape[-1] >= kv_len
                and not isinstance(tval, bool)
                and not isinstance(fval, bool)
                and tval == 0.0
                and isinstance(fval, (int, float))
                and fval <= -1e4
            ):
                bounds = solve_graph_cond_bounds(
                    _where_condition_value(wop), wval.shape[-1], graph, partial=False
                )
                if bounds is not None and bounds.upper is not None:
                    if bounds.lower is None:
                        return (
                            Mask(
                                "stateful_causal",
                                false_value=float("-inf"),
                                valid_length_offset=bounds.upper[1],
                            ),
                            None,
                            bounds.upper,
                        )
                    window = window_from_bounds(bounds.upper, bounds.lower)
                    if window is not None:
                        return (
                            Mask(
                                "stateful_causal",
                                window_offsets=(1 - window, 0),
                                false_value=float("-inf"),
                                valid_length_offset=bounds.upper[1],
                            ),
                            None,
                            bounds.upper,
                        )

        # Partial upper-bound extraction (when other conjuncts stay in mask tensor).
        partial_where = _walk_causal_mask_where(
            mask_value_id, kv_len, graph, allow_bool_false=True, allow_prefix_slice=False
        )
        if partial_where is not None:
            wop, _ = partial_where
            tval = scalar_constant(wop.operands[1], graph)
            fval = scalar_constant(wop.operands[2], graph)
            is_add_causal = (
                not isinstance(tval, bool)
                and not isinstance(fval, bool)
                and tval == 0.0
                and isinstance(fval, (int, float))
                and fval <= -1e4
            )
            is_bool_causal = tval is True and fval is False
            if is_add_causal or is_bool_causal:
                pbounds = solve_graph_cond_bounds(
                    _where_condition_value(wop), kv_len, graph, partial=True
                )
                if pbounds is not None and pbounds.upper is not None:
                    vlen_info = pbounds.upper

    # 2. General typed_where vs additive_tensor mask recognition.
    op = producer_of(mask_value_id, graph)
    if op is not None and matches_target(op, "aten.where.self") and len(op.operands) == 3:
        cond_id = _where_condition_value(op)
        tval = scalar_constant(op.operands[1], graph)
        fval = scalar_constant(op.operands[2], graph)
        true_float = (
            float(tval) if isinstance(tval, (int, float)) and not isinstance(tval, bool) else None
        )
        false_float = (
            float(fval) if isinstance(fval, (int, float)) and not isinstance(fval, bool) else None
        )
        bounds = solve_graph_cond_bounds(
            cond_id,
            kv_len,
            graph,
            q_len=q_len,
            allow_q_lower=True,
            allow_scalar_loads=(q_len == 1),
            partial=False,
        )
        causal_off: int | None = None
        window_offs: tuple[int, int] | None = None
        if bounds is not None:
            if bounds.causal is not None and bounds.causal_lower is not None:
                window_offs = (bounds.causal_lower, bounds.causal)
            elif bounds.causal is not None:
                causal_off = bounds.causal
        mask = Mask(
            "typed_where",
            causal_offset=causal_off,
            window_offsets=window_offs,
            true_value=true_float,
            false_value=false_float,
            valid_length_offset=vlen_info[1] if vlen_info is not None else 0,
        )
        if (
            (causal_off is not None or window_offs is not None)
            and bounds is not None
            and bounds.upper is None
            and bounds.lower is None
        ):
            # Pure causal/window mask needs no bound mask tensor.
            return mask, None, vlen_info
        cond_val = graph.values.get(cond_id)
        if cond_val is not None and cond_val.shape is not None and len(cond_val.shape) == 4:
            return mask, cond_id, vlen_info
        return mask, mask_value_id, vlen_info

    return (
        Mask(
            "additive_tensor",
            valid_length_offset=vlen_info[1] if vlen_info is not None else 0,
        ),
        mask_value_id,
        vlen_info,
    )


# ---------------------------------------------------------------------------
# In-place KV-scatter absorption & unified candidate finalization
# ---------------------------------------------------------------------------


def _try_absorb_kv_scatter(
    candidate: RegionCandidate, k_root: str, v_root: str, graph: ComputeGraph
) -> RegionCandidate:
    """Fold the in-place scatters that write a one-token decode's new key and
    value into the K and V buffers ``k_root`` and ``v_root`` into ``candidate``."""
    program = candidate.tensor_program
    sem = candidate.semantics
    if not isinstance(program, TensorProgram) or not isinstance(sem, Attention) or program.absorbed_scatters:
        return candidate
    loads_by_id = {load.id: load for load in program.loads}
    vlen_load = loads_by_id.get("attention:valid_length")
    if vlen_load is None or not {"attention:k", "attention:v"} <= set(loads_by_id):
        return candidate
    k_op = producer_of(k_root, graph)
    v_op = producer_of(v_root, graph)
    if (
        k_op is None
        or v_op is None
        or k_op.id == v_op.id
        or not k_op.effects.inplace_scatter
        or not v_op.effects.inplace_scatter
        or not k_op.effects.mutated_operands
        or not v_op.effects.mutated_operands
    ):
        return candidate
    k_prog, v_prog = k_op.tensor_program, v_op.tensor_program
    if (
        not isinstance(k_prog, TensorProgram)
        or not isinstance(v_prog, TensorProgram)
        or k_prog.family != "scatter"
        or v_prog.family != "scatter"
    ):
        return candidate
    region_ops = set(candidate.source_op_ids) | {k_op.id, v_op.id}
    for res_id in (k_root, v_root):
        if res_id in graph.outputs:
            return candidate
        if any(user not in region_ops for user in graph.values[res_id].users):
            return candidate
    k_cache_id = k_op.effects.mutated_operands[0]
    v_cache_id = v_op.effects.mutated_operands[0]
    if k_cache_id == v_cache_id:
        return candidate
    k_idx_loads = [ld for ld in k_prog.loads if ld.id.startswith("scatter:index")]
    v_idx_loads = [ld for ld in v_prog.loads if ld.id.startswith("scatter:index")]
    k_src_load = next((ld for ld in k_prog.loads if ld.id == "scatter:src"), None)
    v_src_load = next((ld for ld in v_prog.loads if ld.id == "scatter:src"), None)
    if len(k_idx_loads) != 1 or len(v_idx_loads) != 1 or k_src_load is None or v_src_load is None:
        return candidate
    k_pos = unwrap_single_element_scalar(k_idx_loads[0].value_id, graph)
    v_pos = unwrap_single_element_scalar(v_idx_loads[0].value_id, graph)
    if k_pos is None or k_pos != v_pos:
        return candidate
    pos_root, write_offset = k_pos
    pos_val = graph.values[pos_root]
    k_cache = graph.values[k_cache_id]
    v_cache = graph.values[v_cache_id]
    new_k = graph.values[k_src_load.value_id]
    new_v = graph.values[v_src_load.value_id]
    if (
        pos_root not in graph.inputs
        or pos_val.shape is None
        or pos_val.strides is None
        or pos_val.dtype not in {"torch.int32", "torch.int64"}
        or k_cache.shape is None
        or k_cache.strides is None
        or len(k_cache.shape) != 4
        or v_cache.shape != k_cache.shape
        or v_cache.strides != k_cache.strides
        or new_k.shape is None
        or new_k.strides is None
        or new_v.strides is None
        or new_v.shape != new_k.shape
        or len(new_k.shape) != 4
    ):
        return candidate
    grouping = sem.grouping
    k_load = loads_by_id["attention:k"]
    kv_bhsd = len(k_load.axes) == 4 and k_load.axes[2] == "k"
    seq_dim = 2 if kv_bhsd else 1
    head_axis = 1 if kv_bhsd else 2
    scatter_axes = k_prog.store.axes or ()
    if (
        len(scatter_axes) != 4
        or not isinstance(scatter_axes[seq_dim], DataIndex)
        or any(isinstance(axis, DataIndex) for i, axis in enumerate(scatter_axes) if i != seq_dim)
        or (v_prog.store.axes or ()) != scatter_axes
        or new_k.shape[seq_dim] != 1
        or any(new_k.shape[i] != k_cache.shape[i] for i in range(4) if i != seq_dim)
        or new_k.shape[head_axis] != grouping.kv_heads
        or new_k.shape[3] != grouping.head_dim
        or new_k.strides[-1] != 1
        or new_v.strides[-1] != 1
    ):
        return candidate
    if pos_root == vlen_load.value_id:
        write_load_id = "attention:valid_length"
        write_loads: tuple[IndexedLoad, ...] = ()
    elif any(load.value_id == pos_root for load in program.loads):
        return candidate
    else:
        write_load_id = "attention:write_pos"
        write_loads = (
            IndexedLoad(
                write_load_id,
                pos_root,
                (0,) * len(pos_val.shape),
                pos_val.strides,
                pos_val.dtype,
                pos_val.shape,
            ),
        )
    batch_head = AxisAffine((AxisTerm("bh", divisor=grouping.query_heads),))
    kv_head = AxisAffine(
        (AxisTerm("bh", divisor=grouping.group_size, modulus=grouping.kv_heads),)
    )
    new_kv_axes: tuple[AxisExpression, ...] = (
        (batch_head, kv_head, 0, "d") if kv_bhsd else (batch_head, 0, kv_head, "d")
    )
    new_loads: list[IndexedLoad] = []
    for ld in program.loads:
        if ld.id == "attention:k":
            new_loads.append(
                replace(ld, value_id=k_cache_id, strides=k_cache.strides, source_shape=k_cache.shape)
            )
        elif ld.id == "attention:v":
            new_loads.append(
                replace(ld, value_id=v_cache_id, strides=v_cache.strides, source_shape=v_cache.shape)
            )
        else:
            new_loads.append(ld)
    new_loads.extend(
        (
            IndexedLoad(
                "attention:new_k",
                new_k.id,
                new_kv_axes,
                new_k.strides,
                new_k.dtype or "",
                new_k.shape,
            ),
            IndexedLoad(
                "attention:new_v",
                new_v.id,
                new_kv_axes,
                new_v.strides,
                new_v.dtype or "",
                new_v.shape,
            ),
            *write_loads,
        )
    )
    if any(
        load.value_id in {new_k.id, new_v.id, k_cache_id, v_cache_id}
        for load in program.loads
        if load.id not in {"attention:k", "attention:v"}
    ):
        return candidate
    scatters = (
        AbsorbedScatter(
            k_cache_id,
            "attention:new_k",
            write_load_id,
            seq_dim,
            write_offset,
            rows=new_k.shape[seq_dim],
        ),
        AbsorbedScatter(
            v_cache_id,
            "attention:new_v",
            write_load_id,
            seq_dim,
            write_offset,
            rows=new_v.shape[seq_dim],
        ),
    )
    new_prog = replace(program, loads=tuple(new_loads), absorbed_scatters=scatters)
    new_sem = replace(
        sem,
        k=next(ld for ld in new_loads if ld.id == "attention:k"),
        v=next(ld for ld in new_loads if ld.id == "attention:v"),
        cache=CacheEffects(
            "stateful",
            reads=(k_cache_id, v_cache_id),
            appends=(new_k.id, new_v.id),
            updates=(k_cache_id, v_cache_id),
        ),
    )
    merged_ops = ordered_operations(
        tuple(graph.ops[oid] for oid in (*candidate.source_op_ids, k_op.id, v_op.id)),
        graph,
    )
    merged_ids = {o.id for o in merged_ops}
    if enforce_convexity(merged_ids, graph) != merged_ids:
        return candidate
    if not verify_inplace_mutation_safety(
        merged_ids,
        ((k_root, k_cache_id), (v_root, v_cache_id)),
        graph,
        allow_disjoint_mutators=True,
    ):
        return candidate
    return replace(
        candidate,
        id=f"{candidate.id}:static_cache",
        source_op_ids=tuple(o.id for o in merged_ops),
        external_inputs=tuple(dict.fromkeys(ld.value_id for ld in new_loads)),
        tensor_program=new_prog,
        semantics=new_sem,
    )


def _finalize_attention_candidate(
    *,
    candidate_id: str,
    operations: tuple[Op, ...],
    program: TensorProgram,
    numerics: NumericalPolicy,
    grouping: HeadGrouping,
    scale: float,
    mask: Mask,
    boundary_output: str | None,
    cache: CacheEffects,
    q_len: int,
    k_root: str,
    v_root: str,
    valid_length_value: str | None,
    graph: ComputeGraph,
    score_mod_expr: ScalarExpression | None = None,
    mask_mod_expr: ScalarExpression | None = None,
    live_outputs: tuple[str, ...] | None = None,
    rejections: tuple[str, ...] = (),
) -> tuple[RegionCandidate, ...]:
    """Unified attention ``RegionCandidate`` assembly shared by SDPA,
    ``flex_attention``, and eager attention matchers.

    When ``q_len == 1`` with a dynamic ``valid_length_value`` and no rejections,
    emits the absorbed KV-scatter variant before the read-only fallback so the
    planner prefers the fused variant and falls back cleanly if rejected.
    """
    loads = {load.id: load for load in program.loads}
    output_id = program.store.value_id
    cand_live_outputs = (output_id,) if live_outputs is None else live_outputs
    cand = RegionCandidate(
        id=candidate_id,
        source_op_ids=tuple(op.id for op in operations),
        external_inputs=tuple(dict.fromkeys(ld.value_id for ld in program.loads)),
        live_outputs=cand_live_outputs,
        tensor_program=program,
        semantics=Attention(
            numerics=numerics,
            q=loads["attention:q"],
            k=loads["attention:k"],
            v=loads["attention:v"],
            grouping=grouping,
            scale=scale,
            mask=mask,
            outputs=cand_live_outputs,
            boundary_output=boundary_output if boundary_output in graph.outputs else None,
            cache=cache,
            score_mod_expr=score_mod_expr,
            mask_mod_expr=mask_mod_expr,
        ),
        rejections=rejections,
    )
    if q_len == 1 and valid_length_value is not None and not rejections:
        absorbed = _try_absorb_kv_scatter(cand, k_root, v_root, graph)
        if absorbed is not cand:
            return (absorbed, cand)
    return (cand,)


# ---------------------------------------------------------------------------
# Canonical 4-D projection helpers: SDPA and flex_attention
# ---------------------------------------------------------------------------


def _build_4d_attention_program(
    label: str,
    q_id: str,
    k_id: str,
    v_id: str,
    result: Value,
    graph: ComputeGraph,
    *,
    mask_value: str | None,
    valid_length_value: str | None,
) -> tuple[TensorProgram, tuple[Op, ...], tuple[Op, ...], tuple[Op, ...]]:
    """Shared 4-D BHSD Q/K/V unwrap, shape check, and ``[B*H, S, D]`` store view
    for both SDPA and ``flex_attention`` projections (unwraps GQA views once)."""
    q_root, q_views = _unwrap_gqa_head_view(q_id, graph)
    k_root, k_views = _unwrap_gqa_head_view(k_id, graph)
    v_root, v_views = _unwrap_gqa_head_view(v_id, graph)
    q, k, v = graph.values[q_root], graph.values[k_root], graph.values[v_root]
    if (
        q.shape is None
        or k.shape is None
        or v.shape is None
        or len(q.shape) != 4
        or len(k.shape) != 4
        or len(v.shape) != 4
    ):
        raise UnsupportedLowering(f"{label} requires 4-D Q, K, and V tensors")
    if result.shape != q.shape or result.strides is None:
        raise UnsupportedLowering(f"{label} output shape does not match query")
    batch, q_heads, q_len, head_dim = q.shape
    kv_heads = k.shape[1]
    if q_heads % kv_heads != 0 or v.shape != k.shape or k.shape[3] != head_dim:
        raise UnsupportedLowering(f"{label} K/V head shapes are incompatible with Q")
    prog = attention_tensor_program(
        result.id,
        q_root,
        k_root,
        v_root,
        q,
        k,
        v,
        (1, 1, 1),
        mask_value,
        graph,
        valid_length_value=valid_length_value,
    )
    if prog is None:
        raise UnsupportedLowering(f"{label} operands lack static layouts")
    batch_stride, head_stride, seq_stride, dim_stride = result.strides
    if batch > 1 and batch_stride != q_heads * head_stride:
        raise UnsupportedLowering(f"{label} output does not merge batch and heads")
    shaped_prog = replace(
        prog,
        store=replace(
            prog.store,
            shape=(batch * q_heads, q_len, head_dim),
            strides=(head_stride, seq_stride, dim_stride),
            target_shape=result.shape,
        ),
    )
    return shaped_prog, q_views, k_views, v_views


def _iter_attention_projection_ops(
    graph: ComputeGraph, prog_type: type[SdpaProgram | FlexAttentionProgram]
) -> Iterator[tuple[Op, Op]]:
    """Yield ``(getitem_op, attn_op)`` pairs for a typed canonical attention op
    whose auxiliary tuple outputs have no other readers."""
    for operation in graph.ops.values():
        if operation_target(operation) != str(operator.getitem) or not operation.operands:
            continue
        attn_op = producer_of(operation.operands[0], graph)
        if (
            attn_op is None
            or not isinstance(attn_op.tensor_program, prog_type)
            or not isinstance(operation.tensor_program, TensorProgram)
        ):
            continue
        other_users = [
            u
            for res_id in attn_op.results[1:]
            for u in graph.values[res_id].users
            if u != operation.id
        ]
        if not other_users:
            yield operation, attn_op


def _resolve_sdpa_projection(
    sdpa_op: Op, result: Value, graph: ComputeGraph
) -> tuple[TensorProgram, tuple[Op, ...], tuple[Op, ...], tuple[Op, ...], Mask, str | None]:
    sem = sdpa_op.tensor_program
    if not isinstance(sem, SdpaProgram):
        raise UnsupportedLowering("expected SdpaProgram")
    q_root, _ = _unwrap_gqa_head_view(sem.q, graph)
    k_root, _ = _unwrap_gqa_head_view(sem.k, graph)
    q, k = graph.values[q_root], graph.values[k_root]
    q_len = q.shape[2] if q.shape is not None and len(q.shape) == 4 else 0
    kv_len = k.shape[2] if k.shape is not None and len(k.shape) == 4 else 0

    if sem.is_causal:
        mask_desc = Mask("typed_where", causal_offset=kv_len - q_len, false_value=float("-inf"))
        bound_mask: str | None = None
        vlen_id: str | None = None
    else:
        mask_desc, bound_mask, vlen_info = _resolve_mask_from_value(sem.mask, q_len, kv_len, graph)
        vlen_id = vlen_info[0] if vlen_info is not None else None

    program, q_views, k_views, v_views = _build_4d_attention_program(
        "SDPA",
        sem.q,
        sem.k,
        sem.v,
        result,
        graph,
        mask_value=bound_mask,
        valid_length_value=vlen_id,
    )
    return program, q_views, k_views, v_views, mask_desc, vlen_id


def sdpa_candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """Fuse each ``sdpa -> getitem(..., 0)`` pair into an ``Attention`` region."""
    found: list[RegionCandidate] = []
    for operation, sdpa_op in _iter_attention_projection_ops(graph, SdpaProgram):
        try:
            program, q_views, k_views, v_views, mask_desc, vlen_id = _resolve_sdpa_projection(
                sdpa_op, graph.values[operation.results[0]], graph
            )
        except UnsupportedLowering:
            continue
        sem = sdpa_op.tensor_program
        assert isinstance(sem, SdpaProgram)
        loads = {load.id: load for load in program.loads}
        q_load, k_load, v_load = loads["attention:q"], loads["attention:k"], loads["attention:v"]
        assert q_load.source_shape is not None and k_load.source_shape is not None
        batch, q_heads, q_len, head_dim = q_load.source_shape
        kv_heads = k_load.source_shape[1]
        scale = float(sem.scale) if sem.scale is not None else float(head_dim**-0.5)
        output_id = operation.results[0]
        boundary_output, _ = _boundary_output_path(output_id, graph)
        ops = _absorb_internal_views((sdpa_op, operation), (*q_views, *k_views, *v_views), graph)
        found.extend(
            _finalize_attention_candidate(
                candidate_id=f"region:{operation.id.removeprefix('op:')}:sdpa_attention",
                operations=ops,
                program=program,
                numerics=SDPA_NUMERICS,
                grouping=HeadGrouping(batch, q_heads, kv_heads, head_dim),
                scale=scale,
                mask=mask_desc,
                boundary_output=boundary_output,
                cache=CacheEffects("read_only"),
                q_len=q_len,
                k_root=k_load.value_id,
                v_root=v_load.value_id,
                valid_length_value=vlen_id,
                graph=graph,
            )
        )
    return tuple(found)


def _rewrite_bh_mod_loads(
    loads: Sequence[IndexedLoad], q_heads: int
) -> tuple[IndexedLoad, ...]:
    """Rewrite ``flex_attention`` mod buffer loads from ``(b, h)`` to ``bh``."""
    coordinates: dict[str, AxisExpression] = {
        "b": AxisAffine((AxisTerm("bh", divisor=q_heads),)),
        "h": AxisAffine((AxisTerm("bh", modulus=q_heads),)),
    }

    def _rewrite_bh_expr(expr: ScalarExpression) -> ScalarExpression:
        def _sub(node: ScalarExpression) -> ScalarExpression | None:
            if isinstance(node, AxisIndex) and node.axis in {"b", "h"}:
                op_name = "floor_div" if node.axis == "b" else "remainder"
                out: ScalarExpression = Binary(
                    op_name,
                    AxisIndex("bh", node.dtype),
                    Constant(q_heads, node.dtype),
                    node.dtype,
                )
                if node.step != 1:
                    out = Binary("mul", out, Constant(node.step, node.dtype), node.dtype)
                if node.start != 0:
                    out = Binary("add", Constant(node.start, node.dtype), out, node.dtype)
                return out
            return None

        return map_expr(expr, _sub)

    def _rewrite_axis(axis: AxisExpression) -> AxisExpression:
        if isinstance(axis, str):
            return coordinates.get(axis, axis)
        if isinstance(axis, ExprIndex):
            return ExprIndex(_rewrite_bh_expr(axis.expr))
        return axis

    return tuple(
        replace(load, axes=tuple(_rewrite_axis(axis) for axis in load.axes)) for load in loads
    )


def _flex_mod_attributes(flex_op: Op, graph: ComputeGraph) -> tuple[Op, ...]:
    """The ``get_attr`` ops of a flex call's ``score_mod`` and ``mask_mod`` graphs."""
    owned: list[Op] = []
    for value_id in dict.fromkeys(flex_op.operands):
        value = graph.values[value_id]
        producer = producer_of(value_id, graph)
        if (
            value.kind == "attribute"
            and value.shape is None
            and producer is not None
            and set(value.users) == {flex_op.id}
        ):
            owned.append(producer)
    return tuple(owned)


def _flex_mask_descriptor(bounds: KeyBounds, q_len: int) -> tuple[Mask, str | None]:
    """Derive ``(Mask, valid_length_value_id)`` from ``KeyBounds`` solved over
    the canonicalized ``FlexAttentionProgram.mask_mod_expr``."""
    upper = bounds.upper if q_len == 1 else None
    if upper is not None:
        win: tuple[int, int] | None = (1 - bounds.window, 0) if bounds.window else None
        return (
            Mask(
                "stateful_causal",
                window_offsets=win,
                false_value=float("-inf"),
                valid_length_offset=int(upper[1]),
            ),
            upper[0],
        )
    if bounds.causal is not None:
        return Mask("typed_where", causal_offset=int(bounds.causal), false_value=float("-inf")), None
    return Mask("none"), None


def _resolve_flex_projection(
    flex_op: Op, result: Value, graph: ComputeGraph
) -> tuple[
    TensorProgram,
    tuple[Op, ...],
    tuple[Op, ...],
    tuple[Op, ...],
    Mask,
    str | None,
    ScalarExpression | None,
]:
    sem = flex_op.tensor_program
    if not isinstance(sem, FlexAttentionProgram):
        raise UnsupportedLowering("expected FlexAttentionProgram")
    q_root, _ = _unwrap_gqa_head_view(sem.q, graph)
    k_root, _ = _unwrap_gqa_head_view(sem.k, graph)
    q = graph.values[q_root]
    k = graph.values[k_root]
    q_len = q.shape[2] if q.shape is not None and len(q.shape) == 4 else 0
    kv_len = k.shape[2] if k.shape is not None and len(k.shape) == 4 else 0
    bounds = flex_key_bounds(sem.mask_mod_expr, sem.mask_mod_loads, kv_len, q_len)
    mask_desc, vlen_id = _flex_mask_descriptor(bounds, q_len)
    program, q_views, k_views, v_views = _build_4d_attention_program(
        "flex_attention",
        sem.q,
        sem.k,
        sem.v,
        result,
        graph,
        mask_value=None,
        valid_length_value=vlen_id,
    )
    if vlen_id is not None and not any(
        load.id == "attention:valid_length" for load in program.loads
    ):
        raise UnsupportedLowering("flex_attention valid length lacks static metadata")
    q_load = next(ld for ld in program.loads if ld.id == "attention:q")
    assert q_load.source_shape is not None
    q_heads = q_load.source_shape[1]
    mod_loads = _rewrite_bh_mod_loads((*sem.score_mod_loads, *bounds.remaining_loads), q_heads)
    program = replace(program, loads=(*program.loads, *mod_loads))
    return program, q_views, k_views, v_views, mask_desc, vlen_id, bounds.remaining_expr


def flex_candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """Fuse ``flex_attention -> getitem(..., 0)`` into an ``Attention`` region."""
    found: list[RegionCandidate] = []
    for operation, flex_op in _iter_attention_projection_ops(graph, FlexAttentionProgram):
        try:
            program, q_views, k_views, v_views, mask_desc, vlen_id, mask_mod_expr = (
                _resolve_flex_projection(flex_op, graph.values[operation.results[0]], graph)
            )
        except UnsupportedLowering:
            continue
        sem = flex_op.tensor_program
        assert isinstance(sem, FlexAttentionProgram)
        loads = {load.id: load for load in program.loads}
        q_load, k_load, v_load = loads["attention:q"], loads["attention:k"], loads["attention:v"]
        assert q_load.source_shape is not None and k_load.source_shape is not None
        batch, q_heads, q_len, head_dim = q_load.source_shape
        kv_heads = k_load.source_shape[1]
        scale = float(sem.scale) if sem.scale is not None else float(head_dim**-0.5)
        output_id = operation.results[0]
        boundary_output, _ = _boundary_output_path(output_id, graph)
        core = (*_flex_mod_attributes(flex_op, graph), flex_op, operation)
        ops = _absorb_internal_views(core, (*q_views, *k_views, *v_views), graph)
        numerics = (
            FLEX_NUMERICS
            if q_load.dtype == FLEX_NUMERICS.probability_dtype
            else NumericalPolicy(
                FLEX_NUMERICS.score_dtype,
                FLEX_NUMERICS.statistics_dtype,
                q_load.dtype,
                FLEX_NUMERICS.accumulator_dtype,
            )
        )
        found.extend(
            _finalize_attention_candidate(
                candidate_id=f"region:{operation.id.removeprefix('op:')}:flex_attention",
                operations=ops,
                program=program,
                numerics=numerics,
                grouping=HeadGrouping(batch, q_heads, kv_heads, head_dim),
                scale=scale,
                mask=mask_desc,
                boundary_output=boundary_output,
                cache=CacheEffects("read_only"),
                q_len=q_len,
                k_root=k_load.value_id,
                v_root=v_load.value_id,
                valid_length_value=vlen_id,
                graph=graph,
                score_mod_expr=sem.score_mod_expr,
                mask_mod_expr=mask_mod_expr,
            )
        )
    return tuple(found)


__all__ = [
    "FLEX_NUMERICS",
    "SDPA_NUMERICS",
    "Attention",
    "CacheEffects",
    "HeadGrouping",
    "Mask",
    "NumericalPolicy",
    "Prologue",
    "PrologueStage",
    "absorbed_kv_scatters",
    "attention_access_axes",
    "attention_tensor_program",
    "flex_candidates",
    "sdpa_candidates",
]
