"""Softmax attention: the ``Attention`` region descriptor that device bodies
implement, and how regions recognize it in the captured post-grad graph.

A region is attention in one of three ways, all plain PyTorch: ATen's SDPA
kernels (``sdpa_candidates``), ``flex_attention`` with its score and mask
mods (``flex_candidates``), or the lowered graph spelling it out as ``bmm ->
softmax -> bmm`` (eager attention, ``pattern_candidates``). A one-token
decode over buffers the graph scatters its new key and value into in place
(a Hugging Face ``StaticCache``) can absorb those scatters, and then the
elementwise producers of its query and new key (RoPE) as prologues.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from ..graph import ComputeGraph, Op, RegionCandidate, Value
from ..ir import (
    AbsorbedScatter,
    AxisAffine,
    AxisExpression,
    AxisPredicate,
    AxisTerm,
    BoundedSliceRead,
    CanonicalProgram,
    Constant,
    IndexedLoad,
    DataIndex,
    IterationDomain,
    Load,
    ScalarExpression,
    TensorProgram,
    TensorStore,
    UnsupportedLowering,
    Where,
)
from .matching import (
    has_illegal_effects,
    is_contraction,
    live_outputs_of,
    matches_target,
    operation_target,
    ordered_operations,
    producer_of,
    scalar_operand,
    value_bytes,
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


# Hugging Face eager attention, which the declared ops' references implement.
HF_EAGER_NUMERICS = NumericalPolicy(
    "torch.bfloat16", "torch.float32", "torch.bfloat16", "torch.float32"
)

# PyTorch's fused SDPA kernels keep Q @ K.T and the softmax in float32: no
# score is rounded to BF16, before scaling or after, and no normalized
# probability is (only the MMA operand exp(s - m) is, unnormalized).
SDPA_NUMERICS = NumericalPolicy(
    "torch.float32", "torch.float32", "torch.float32", "torch.float32"
)
# flex_attention's reference (torch._higher_order_ops.flex_attention's math
# path, what an uncompiled call and teacher-forced verification evaluate):
# float32 scores and softmax, normalized probabilities rounded to the query
# dtype before ``@ value``.
FLEX_NUMERICS = NumericalPolicy(
    "torch.float32", "torch.float32", "torch.bfloat16", "torch.float32"
)


@dataclass(frozen=True)
class Mask:
    """What is added to the scores before the softmax.

    ``additive_tensor`` adds a bound mask tensor; ``stateful_causal`` masks
    keys past the cache's valid length. ``typed_where`` adds ``false_value``
    where a condition fails: a bound boolean tensor, or keys past
    ``causal_offset`` (or outside ``window_offsets``) of the query.
    """

    kind: Literal["none", "additive_tensor", "typed_where", "stateful_causal"]
    causal_offset: int | None = None
    window_offsets: tuple[int, int] | None = None
    true_value: float | None = None
    false_value: float | None = None
    # Offset added to ``attention:valid_length``[0] to obtain the number of live
    # keys in a StaticCache decode step (0 for ``k < length``, 1 for ``k <= pos``).
    valid_length_offset: int = 0


@dataclass(frozen=True)
class CacheEffects:
    """How the attention reads and changes a KV cache.

    ``policy`` is ``read_only``, ``functional_append`` (the appended cache is
    a graph output), ``in_place`` (another op updates the cache) or
    ``stateful`` (the attention appends to the cache itself).
    """

    policy: str
    reads: tuple[str, ...] = ()
    appends: tuple[str, ...] = ()
    updates: tuple[str, ...] = ()


@dataclass(frozen=True)
class PrologueStage:
    """A source program the attention body evaluates wherever its result is
    read: elementwise, or a row reduction (``combine`` summed over its
    reduction axis, then ``post``) such as a q/k RMSNorm.

    ``inputs`` maps a load of ``program`` to the earlier stage whose result
    it reads (through views), and ``offsets`` gives that load's storage
    offset from the stage result's storage. Other loads read memory."""

    program: TensorProgram
    inputs: Mapping[str, int] = field(default_factory=dict)
    offsets: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Prologue:
    """Producers of an attention operand that the body evaluates for each
    row it needs, in place of reading the operand. The last stage produces
    the operand's storage; ``operand`` is the attention's own load of it, at
    ``offset`` from that storage."""

    operand: IndexedLoad
    stages: tuple[PrologueStage, ...]
    offset: int = 0


@dataclass(frozen=True)
class Attention:
    """Softmax attention over the query, key and value accesses.

    A ``flex_attention`` region carries its ``score_mod`` and ``mask_mod`` as
    scalar expressions (ops.flex_mod): ``score_mod_expr`` (FP32) over the
    scaled score ``Load(RAW_SCORE)`` and the axes ``b``, ``h`` (query head),
    ``s`` (query index) and ``k`` (key index), and ``mask_mod_expr`` (bool)
    over the same axes; their buffer reads are loads of the program. Keys the
    mask leaves out score ``-inf``. ``mask`` still describes what was
    recognized structurally (a decode's valid length, a causal offset), which
    bodies use to bound their key loops."""

    algorithm: Literal["stable_softmax", "online_softmax"]
    numerics: NumericalPolicy
    q: IndexedLoad
    k: IndexedLoad
    v: IndexedLoad
    grouping: HeadGrouping
    scale: float
    mask: Mask
    # The values the region must produce; ``boundary_output`` is the graph
    # output a trailing view of the attention result reaches, if any.
    outputs: tuple[str, ...]
    boundary_output: str | None
    cache: CacheEffects
    # Keyed by the operand load they replace: attention:q or attention:new_k.
    prologues: Mapping[str, Prologue] = field(default_factory=dict)
    score_mod_expr: ScalarExpression | None = None
    mask_mod_expr: ScalarExpression | None = None


def absorbed_kv_scatters(program: TensorProgram) -> dict[str, AbsorbedScatter]:
    """An attention program's absorbed cache scatters by the load of the rows
    they write (``attention:new_k``, ``attention:new_v``)."""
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
    q: Any,
    k: Any,
    v: Any,
    axes: tuple[int, int, int],
    mask_value: str | None,
    graph: ComputeGraph,
    valid_length_value: str | None = None,
    valid_length_offset: int = 0,
) -> TensorProgram | None:
    """The attention program over q, k and v (``axes`` are their head axes).

    With ``valid_length_value`` (one-token decode over a static cache whose
    mask shows keys ``[0, valid_length[0] + valid_length_offset)``) K and V
    are bounded slice reads along their sequence axis."""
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
    kv_head = AxisAffine((AxisTerm("bh", divisor=query_heads, modulus=group_size),))

    loads = (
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
        if mask.shape is None or mask.strides is None or mask.dtype is None:
            return None
        mask_head = 0 if mask.shape[1] == 1 else query_head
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
                    valid_length_offset,
                    kv_length,
                )
                for load_id, head_axis in (("attention:k", k_head_axis), ("attention:v", v_head_axis))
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
        predicates=(
            AxisPredicate("bh", batch * query_heads),
            AxisPredicate("s", query_length),
            AxisPredicate("d", head_dim),
        ),
        bounded_reads=bounded_reads,
    )


def _unwrap_gqa_head_view(value_id: str, graph: ComputeGraph) -> tuple[str, tuple[Op, ...]]:
    """Unwrap GQA ``unsqueeze -> expand -> reshape`` views on K or V back to
    their ``[batch, kv_heads, seq, dim]`` root so MegaBake's grouped-head
    attention reads K/V without materializing expanded copies.

    The root is the deepest producer along the view chain that keeps batch,
    sequence and head dim on their axes (only the head count may shrink by a
    whole group), so it is read with the operand's [B, H, S, D] access map; a
    transpose back to [B, S, H, D] stops the walk below it."""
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
        parent_id = prod_op.operands[0]
        parent = graph.values[parent_id]
        if parent.shape is None or len(parent.shape) not in {4, 5}:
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


def _absorbed_kv_scatter(
    candidate: RegionCandidate, k_root: str, v_root: str, graph: ComputeGraph
) -> tuple[RegionCandidate, ...]:
    """The scatter-absorbing variant of ``candidate``, if any. Callers keep
    ``candidate`` too: the planner prefers the variant, which covers more ops,
    and falls back to the read-only attention when a provider rejects it."""
    absorbed = _try_absorb_kv_scatter(candidate, k_root, v_root, graph)
    return () if absorbed is candidate else (absorbed,)


def _try_absorb_kv_scatter(
    candidate: RegionCandidate, k_root: str, v_root: str, graph: ComputeGraph
) -> RegionCandidate:
    """Fold the in-place scatters that write a one-token decode's new key and
    value into the K and V buffers ``k_root`` and ``v_root`` (graph inputs the
    graph mutates: a Hugging Face ``StaticCache``'s ``index_copy_``, or any
    ``index_put_`` / ``index_copy_`` / ``scatter_`` of one row) into the
    read-only decode attention that reads those buffers (SDPA, flex or eager).

    Nothing here knows about caches: the result records two
    ``AbsorbedScatter``s, ``target[.., index[0] + offset, ..] = new rows``
    along the buffers' sequence axis, and keeps the read-only attention's
    semantics unchanged: its visible keys still come from its own bound
    (``attention:valid_length``, the program's ``BoundedSliceRead``s, whatever
    the mask makes of it). The body performs the scatter first: ``new_k`` and
    ``new_v`` are written at the scatter index, then every visible key, the
    new one included, is read from the buffer. Nothing ties the scatter index
    to the bound: each layer of a StaticCache scatters at its own counter
    while the mask reads layer 0's, and flex's mask sees one key past the
    written one. The graph's own ops still update any counters.

    The index binds as ``attention:write_pos`` (or reuses the bound's load
    when it is the same tensor). Exposing ``new_k`` lets
    ``prologue_candidates`` fuse its RoPE and norms."""
    program = candidate.tensor_program
    sem = candidate.semantics
    if program is None or not isinstance(sem, Attention) or program.absorbed_scatters:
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
        or not k_op.effects.get("inplace_scatter")
        or not v_op.effects.get("inplace_scatter")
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
    # Neither scatter result may be a graph output or read outside this region.
    region_ops = set(candidate.source_op_ids) | {k_op.id, v_op.id}
    for res_id in (k_root, v_root):
        if res_id in graph.outputs:
            return candidate
        if any(user not in region_ops for user in graph.values[res_id].users):
            return candidate
    k_cache_id = k_op.effects["mutated_operands"][0]
    v_cache_id = v_op.effects["mutated_operands"][0]
    if k_cache_id == v_cache_id:
        return candidate
    k_idx_loads = [ld for ld in k_prog.loads if ld.id.startswith("scatter:index")]
    v_idx_loads = [ld for ld in v_prog.loads if ld.id.startswith("scatter:index")]
    k_src_load = next((ld for ld in k_prog.loads if ld.id == "scatter:src"), None)
    v_src_load = next((ld for ld in v_prog.loads if ld.id == "scatter:src"), None)
    if len(k_idx_loads) != 1 or len(v_idx_loads) != 1 or k_src_load is None or v_src_load is None:
        return candidate
    # Both scatters write one slot, the same one: root[0] + offset.
    k_pos = _unwrap_single_element_scalar_tensor(k_idx_loads[0].value_id, graph)
    v_pos = _unwrap_single_element_scalar_tensor(v_idx_loads[0].value_id, graph)
    if k_pos is None or k_pos != v_pos:
        return candidate
    pos_root, write_offset = k_pos
    pos_val = graph.values[pos_root]
    k_cache = graph.values[k_cache_id]
    v_cache = graph.values[v_cache_id]
    new_k = graph.values[k_src_load.value_id]
    new_v = graph.values[v_src_load.value_id]
    if (
        # The index is a boundary tensor the plan binds, like the bound.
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
    # The scatter writes new_k[b, h, 0, d] (BHSD; BSHD alike) at cache[b, h, pos, d]:
    # one data-dependent index on the sequence axis, identity elsewhere.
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
    # The index reuses the bound's load when it is that tensor; any other
    # load of it would bind the same value twice with another access map.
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
    kv_head = AxisAffine((AxisTerm("bh", divisor=grouping.query_heads, modulus=grouping.group_size),))
    new_kv_axes = (batch_head, kv_head, 0, "d") if kv_bhsd else (batch_head, 0, kv_head, "d")
    new_loads = []
    for ld in program.loads:
        if ld.id == "attention:k":
            new_loads.append(replace(ld, value_id=k_cache_id, strides=k_cache.strides, source_shape=k_cache.shape))
        elif ld.id == "attention:v":
            new_loads.append(replace(ld, value_id=v_cache_id, strides=v_cache.strides, source_shape=v_cache.shape))
        else:
            new_loads.append(ld)
    new_loads.extend(
        (
            IndexedLoad("attention:new_k", new_k.id, new_kv_axes, new_k.strides, new_k.dtype or "", new_k.shape),
            IndexedLoad("attention:new_v", new_v.id, new_kv_axes, new_v.strides, new_v.dtype or "", new_v.shape),
            *write_loads,
        )
    )
    if any(load.value_id in {new_k.id, new_v.id, k_cache_id, v_cache_id} for load in program.loads if load.id not in {"attention:k", "attention:v"}):
        return candidate
    scatters = (
        AbsorbedScatter(k_cache_id, "attention:new_k", write_load_id, seq_dim, write_offset, rows=new_k.shape[seq_dim]),
        AbsorbedScatter(v_cache_id, "attention:new_v", write_load_id, seq_dim, write_offset, rows=new_v.shape[seq_dim]),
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
    return replace(
        candidate,
        id=f"{candidate.id}:static_cache",
        source_op_ids=tuple(o.id for o in merged_ops),
        external_inputs=tuple(dict.fromkeys(ld.value_id for ld in new_loads)),
        tensor_program=new_prog,
        semantics=new_sem,
        cost_bytes=candidate.cost_bytes + 2 * grouping.batch * grouping.kv_heads * grouping.head_dim * 2,
    )


def sdpa_projection_program(
    sdpa_op: Op, result: Value, graph: ComputeGraph
) -> TensorProgram:
    """Build the ``TensorProgram(family='attention')`` for ``getitem(sdpa, 0)``.

    ATen SDPA inputs have shape ``[batch, heads, seq, head_dim]``; its output
    is ``[batch, heads, query_len, head_dim]``—which in contiguous memory is
    identical to ``[batch * heads, query_len, head_dim]`` when reshaped by its
    consumers. We expose ``[batch * heads, query_len, head_dim]`` or preserve
    4-D views seamlessly.
    """
    sem = sdpa_op.tensor_program.semantics
    q_root, _ = _unwrap_gqa_head_view(sem["q"], graph)
    k_root, _ = _unwrap_gqa_head_view(sem["k"], graph)
    v_root, _ = _unwrap_gqa_head_view(sem["v"], graph)
    q, k, v = graph.values[q_root], graph.values[k_root], graph.values[v_root]
    if (
        q.shape is None
        or k.shape is None
        or v.shape is None
        or len(q.shape) != 4
        or len(k.shape) != 4
        or len(v.shape) != 4
    ):
        raise UnsupportedLowering("SDPA requires 4-D Q, K, and V tensors")
    if result.shape != q.shape or result.strides is None:
        raise UnsupportedLowering("SDPA output shape does not match query")
    batch, q_heads, q_len, head_dim = q.shape
    kv_heads = k.shape[1]
    kv_len = k.shape[2]
    if q_heads % kv_heads != 0 or v.shape != k.shape or k.shape[3] != head_dim:
        raise UnsupportedLowering("SDPA K/V head shapes are incompatible with Q")
    mask_id = sem["mask"]
    exact_mask = _infer_exact_decode_mask(mask_id, kv_len, graph) if q_len == 1 else None
    vlen_info = (
        (exact_mask[0], exact_mask[1])
        if exact_mask is not None
        else (_infer_mask_valid_length(mask_id, kv_len, graph) if q_len == 1 else None)
    )
    vlen_id = vlen_info[0] if vlen_info is not None else None
    bound_mask = None
    if not sem["is_causal"] and exact_mask is None and mask_id is not None:
        _, bound_mask = _mask(mask_id, graph)
    prog = attention_tensor_program(
        result.id,
        q_root,
        k_root,
        v_root,
        q,
        k,
        v,
        (1, 1, 1),
        bound_mask,
        graph,
        valid_length_value=vlen_id,
        valid_length_offset=vlen_info[1] if vlen_info is not None else 0,
    )
    if prog is None:
        raise UnsupportedLowering("SDPA operands lack static layouts")
    # SDPA returns [B, H, S, D] (the efficient kernel strides it as BSHD), but
    # attention iterates rows of B * H: store through the [B*H, S, D] view of
    # the same storage, which exists when the batch stride is H head strides.
    batch_stride, head_stride, seq_stride, dim_stride = result.strides
    if batch > 1 and batch_stride != q_heads * head_stride:
        raise UnsupportedLowering("SDPA output does not merge batch and heads")
    return replace(
        prog,
        store=replace(
            prog.store,
            shape=(batch * q_heads, q_len, head_dim),
            strides=(head_stride, seq_stride, dim_stride),
            # The value itself stays [B, H, S, D]: runtime bindings use its
            # graph layout, so the body indexes the output in four dimensions.
            target_shape=result.shape,
        ),
    )


def sdpa_candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """Fuse each ``sdpa -> getitem(..., 0)`` pair into an ``Attention`` region."""
    found: list[RegionCandidate] = []
    for operation in graph.ops.values():
        if operation_target(operation) != str(operator.getitem):
            continue
        if not operation.operands:
            continue
        sdpa_op = producer_of(operation.operands[0], graph)
        if (
            sdpa_op is None
            or not isinstance(sdpa_op.tensor_program, CanonicalProgram)
            or sdpa_op.tensor_program.family != "sdpa"
        ):
            continue
        if not isinstance(operation.tensor_program, TensorProgram):
            continue
        # The projection lists every tuple result as an operand; any *other*
        # reader of the auxiliary outputs (logsumexp, RNG state) blocks fusion.
        other_users = [
            u
            for res_id in sdpa_op.results[1:]
            for u in graph.values[res_id].users
            if u != operation.id
        ]
        if other_users:
            continue
        # Rebuild against the lowered graph: lowering saw unlowered producers,
        # so only now can GQA expand/reshape views be unwrapped to K/V roots.
        try:
            program = sdpa_projection_program(
                sdpa_op, graph.values[operation.results[0]], graph
            )
        except UnsupportedLowering:
            continue
        sem = sdpa_op.tensor_program.semantics
        loads = {load.id: load for load in program.loads}
        q_load, k_load, v_load = loads["attention:q"], loads["attention:k"], loads["attention:v"]
        batch, q_heads, q_len, head_dim = q_load.source_shape
        kv_heads = k_load.source_shape[1]
        kv_len = k_load.source_shape[2]
        scale = sem["scale"] if sem["scale"] is not None else head_dim**-0.5
        mask_id = sem["mask"]
        exact_mask = _infer_exact_decode_mask(mask_id, kv_len, graph) if q_len == 1 else None
        vlen_info = (
            (exact_mask[0], exact_mask[1])
            if exact_mask is not None
            else (_infer_mask_valid_length(mask_id, kv_len, graph) if q_len == 1 else None)
        )
        if sem["is_causal"]:
            mask_desc = Mask("typed_where", causal_offset=kv_len - q_len, false_value=float("-inf"))
        elif exact_mask is not None:
            window = exact_mask[2]
            mask_desc = Mask(
                "stateful_causal",
                window_offsets=(1 - window, 0) if window else None,
                false_value=float("-inf"),
                valid_length_offset=exact_mask[1],
            )
        elif mask_id is not None:
            mask_desc, bound_mask = _mask(mask_id, graph)
            if vlen_info is not None:
                mask_desc = replace(mask_desc, valid_length_offset=vlen_info[1])
            if bound_mask is None and "attention:mask" in loads:
                program = replace(
                    program,
                    loads=tuple(ld for ld in program.loads if ld.id != "attention:mask"),
                )
        else:
            mask_desc = Mask("none")
        _, q_views = _unwrap_gqa_head_view(sem["q"], graph)
        _, k_views = _unwrap_gqa_head_view(sem["k"], graph)
        _, v_views = _unwrap_gqa_head_view(sem["v"], graph)
        output_id = operation.results[0]
        boundary_output, out_views = _boundary_output_path(output_id, graph)
        ops = ordered_operations((*q_views, *k_views, *v_views, sdpa_op, operation), graph)
        cand = (
            RegionCandidate(
                id=f"region:{operation.id.removeprefix('op:')}:sdpa_attention",
                source_op_ids=tuple(o.id for o in ops),
                external_inputs=tuple(dict.fromkeys(ld.value_id for ld in program.loads)),
                live_outputs=(output_id,),
                tensor_program=program,
                semantics=Attention(
                    algorithm="stable_softmax",
                    numerics=SDPA_NUMERICS,
                    q=q_load,
                    k=k_load,
                    v=v_load,
                    grouping=HeadGrouping(batch, q_heads, kv_heads, head_dim),
                    scale=float(scale),
                    mask=mask_desc,
                    outputs=(output_id,),
                    boundary_output=boundary_output if boundary_output in graph.outputs else None,
                    cache=CacheEffects("read_only"),
                ),
                cost_bytes=0,
            )
        )
        if q_len == 1 and vlen_info is not None:
            found.extend(
                _absorbed_kv_scatter(cand, k_load.value_id, v_load.value_id, graph)
            )
        found.append(cand)
    return tuple(found)


def flex_projection_program(
    flex_op: Op, result: Value, graph: ComputeGraph
) -> TensorProgram:
    """Build the ``TensorProgram(family='attention')`` for ``getitem(flex_attention, 0)``."""
    sem = flex_op.tensor_program.semantics
    q_root, _ = _unwrap_gqa_head_view(sem["q"], graph)
    k_root, _ = _unwrap_gqa_head_view(sem["k"], graph)
    v_root, _ = _unwrap_gqa_head_view(sem["v"], graph)
    q, k, v = graph.values[q_root], graph.values[k_root], graph.values[v_root]
    if (
        q.shape is None
        or k.shape is None
        or v.shape is None
        or len(q.shape) != 4
        or len(k.shape) != 4
        or len(v.shape) != 4
    ):
        raise UnsupportedLowering("flex_attention requires 4-D Q, K, and V tensors")
    if result.shape != q.shape or result.strides is None:
        raise UnsupportedLowering("flex_attention output shape does not match query")
    batch, q_heads, q_len, head_dim = q.shape
    kv_heads, kv_len = k.shape[1], k.shape[2]
    if q_heads % kv_heads != 0 or v.shape != k.shape or k.shape[3] != head_dim:
        raise UnsupportedLowering("flex_attention K/V head shapes are incompatible with Q")
    valid_length = sem.get("valid_length")
    prog = attention_tensor_program(
        result.id,
        q_root,
        k_root,
        v_root,
        q,
        k,
        v,
        (1, 1, 1),
        None,
        graph,
        valid_length_value=valid_length if q_len == 1 else None,
        valid_length_offset=int(sem.get("valid_length_offset") or 0),
    )
    if valid_length is not None and not any(
        load.id == "attention:valid_length" for load in prog.loads
    ):
        # The mask is the valid length: without it every key would be seen.
        raise UnsupportedLowering("flex_attention valid length lacks static metadata")
    if prog is None:
        raise UnsupportedLowering("flex_attention operands lack static layouts")
    batch_stride, head_stride, seq_stride, dim_stride = result.strides
    if batch > 1 and batch_stride != q_heads * head_stride:
        raise UnsupportedLowering("flex_attention output does not merge batch and heads")
    # The mods' buffer reads (ops.flex_mod) index by b and h; the program
    # iterates their product bh.
    coordinates = {
        "b": AxisAffine((AxisTerm("bh", divisor=q_heads),)),
        "h": AxisAffine((AxisTerm("bh", modulus=q_heads),)),
    }
    mod_loads = tuple(
        replace(load, axes=tuple(coordinates.get(axis, axis) if isinstance(axis, str) else axis for axis in load.axes))
        for key in ("score_mod_loads", "mask_mod_loads")
        for load in sem.get(key, ())
    )
    return replace(
        prog,
        loads=(*prog.loads, *mod_loads),
        store=replace(
            prog.store,
            shape=(batch * q_heads, q_len, head_dim),
            strides=(head_stride, seq_stride, dim_stride),
            target_shape=result.shape,
        ),
    )


def _flex_mod_attributes(flex_op: Op, graph: ComputeGraph) -> tuple[Op, ...]:
    """The ``get_attr`` ops of a flex call's ``score_mod`` and ``mask_mod``
    graphs, which only this call reads. They are compile-time subgraphs
    (lowering._flex_submodule) with no device value, so the region that
    evaluates the mods owns them."""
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


def flex_candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """Fuse ``flex_attention -> getitem(..., 0)`` into an ``Attention`` region."""
    found: list[RegionCandidate] = []
    for operation in graph.ops.values():
        if operation_target(operation) != str(operator.getitem) or not operation.operands:
            continue
        flex_op = producer_of(operation.operands[0], graph)
        if (
            flex_op is None
            or not isinstance(flex_op.tensor_program, CanonicalProgram)
            or flex_op.tensor_program.family != "flex_attention"
        ):
            continue
        if not isinstance(operation.tensor_program, TensorProgram):
            continue
        other_users = [
            u
            for res_id in flex_op.results[1:]
            for u in graph.values[res_id].users
            if u != operation.id
        ]
        if other_users:
            continue
        try:
            program = flex_projection_program(flex_op, graph.values[operation.results[0]], graph)
        except UnsupportedLowering:
            continue
        sem = flex_op.tensor_program.semantics
        loads = {load.id: load for load in program.loads}
        q_load, k_load, v_load = loads["attention:q"], loads["attention:k"], loads["attention:v"]
        batch, q_heads, q_len, head_dim = q_load.source_shape
        kv_heads = k_load.source_shape[1]
        scale = sem["scale"] if sem["scale"] is not None else head_dim**-0.5
        # The key bounds the mask implies (lowering, ops.flex_mod.flex_key_bounds)
        # bound the bodies' key loops; mask_mod_expr tests the rest.
        if sem.get("valid_length") is not None:
            # One-token decode over keys [valid - window, valid).
            window = int(sem.get("window") or 0)
            mask_desc = Mask(
                "stateful_causal",
                window_offsets=(1 - window, 0) if window else None,
                false_value=float("-inf"),
                valid_length_offset=int(sem.get("valid_length_offset") or 0),
            )
        elif sem.get("causal_offset") is not None:
            # Key k is masked past query s + causal_offset.
            mask_desc = Mask(
                "typed_where", causal_offset=int(sem["causal_offset"]), false_value=float("-inf")
            )
        else:
            mask_desc = Mask("none")
        _, q_views = _unwrap_gqa_head_view(sem["q"], graph)
        _, k_views = _unwrap_gqa_head_view(sem["k"], graph)
        _, v_views = _unwrap_gqa_head_view(sem["v"], graph)
        output_id = operation.results[0]
        boundary_output, _ = _boundary_output_path(output_id, graph)
        ops = ordered_operations(
            (*q_views, *k_views, *v_views, *_flex_mod_attributes(flex_op, graph), flex_op, operation),
            graph,
        )
        cand = (
            RegionCandidate(
                id=f"region:{operation.id.removeprefix('op:')}:flex_attention",
                source_op_ids=tuple(o.id for o in ops),
                external_inputs=tuple(dict.fromkeys(ld.value_id for ld in program.loads)),
                live_outputs=(output_id,),
                tensor_program=program,
                semantics=Attention(
                    algorithm="stable_softmax",
                    numerics=FLEX_NUMERICS,
                    q=q_load,
                    k=k_load,
                    v=v_load,
                    grouping=HeadGrouping(batch, q_heads, kv_heads, head_dim),
                    scale=float(scale),
                    mask=mask_desc,
                    outputs=(output_id,),
                    boundary_output=boundary_output if boundary_output in graph.outputs else None,
                    cache=CacheEffects("read_only"),
                    score_mod_expr=sem.get("score_mod_expr"),
                    mask_mod_expr=sem.get("mask_mod_expr"),
                ),
                cost_bytes=0,
            )
        )
        vlen_id = sem.get("valid_length")
        if q_len == 1 and vlen_id is not None:
            found.extend(
                _absorbed_kv_scatter(cand, k_load.value_id, v_load.value_id, graph)
            )
        found.append(cand)
    return tuple(found)


# Prologue limits: stages per operand, and the elements a reduction stage's
# row may span (OLMo-2 normalizes the whole projection, 2,048-4,096 wide).
PROLOGUE_STAGES = 12
PROLOGUE_ROW_ELEMENTS = 8192


def prologue_enabled() -> bool:
    """``MEGABAKE_ATTENTION_PROLOGUE=0`` keeps the query and key producers
    as their own regions (an A/B switch)."""
    import os

    return os.environ.get("MEGABAKE_ATTENTION_PROLOGUE", "1") != "0"


def dense_axes(store: TensorStore) -> tuple[tuple[int, int], ...] | None:
    """(stride, size) per store axis when the store is dense, so that axis j
    of the element at storage offset e is ``e // stride % size``; size-1
    axes get (0, 1) and are always 0. None for any other layout."""
    if len(store.shape) != len(store.strides):
        return None
    wide = sorted(
        (stride, size) for stride, size in zip(store.strides, store.shape) if size != 1
    )
    expected = 1
    for stride, size in wide:
        if stride != expected:
            return None
        expected *= size
    return tuple(
        (stride, size) if size != 1 else (0, 1)
        for stride, size in zip(store.strides, store.shape)
    )


def axis_value(axis: AxisExpression, coordinates: Mapping[str, int]) -> int:
    """An access axis at integer iteration coordinates."""
    if isinstance(axis, str):
        return coordinates[axis]
    if isinstance(axis, int):
        return axis
    if not isinstance(axis, AxisAffine):
        raise UnsupportedLowering(f"prologue axis {axis!r} is data dependent")
    value = axis.offset
    for term in axis.terms:
        coordinate = coordinates[term.axis] // term.divisor
        if term.modulus:
            coordinate %= term.modulus
        value += coordinate * term.scale
    return value


def output_axes(program: TensorProgram) -> tuple[str, ...]:
    return tuple(
        domain.axis
        for domain in program.iteration_domains
        if domain.axis not in program.reduction_axes
    )


def _translate(
    load: IndexedLoad, offset: int, coordinates: Mapping[str, int], stage: PrologueStage
) -> dict[str, int] | None:
    """The coordinates of ``stage`` that ``load`` reads at ``coordinates``;
    None where the load is out of its bounds (it then reads zero)."""
    values = [axis_value(axis, coordinates) for axis in load.axes]
    if load.source_shape is not None and any(
        not 0 <= value < size for value, size in zip(values, load.source_shape)
    ):
        return None
    element = offset + sum(value * stride for value, stride in zip(values, load.strides))
    axes = dense_axes(stage.program.store)
    assert axes is not None
    return {
        axis: (element // stride % size if stride else 0)
        for axis, (stride, size) in zip(output_axes(stage.program), axes)
    }


def _reduction_rows(
    stages: tuple[PrologueStage, ...], index: int, coordinates: Mapping[str, int],
    path: tuple[str, ...], found: dict[int, dict[tuple[str, ...], tuple[int, ...]]],
) -> None:
    """Record the row of every reduction stage that evaluating stage
    ``index`` at ``coordinates`` reads, keyed by the load path to it."""
    stage = stages[index]
    program = stage.program
    if program.reduction_axes:
        found.setdefault(index, {})[path] = tuple(coordinates[axis] for axis in row_axes(program))
    for load in program.loads:
        if load.id in stage.inputs and not _load_axes(load) & set(program.reduction_axes):
            inner = _translate(load, stage.offsets[load.id], coordinates, stages[stage.inputs[load.id]])
            if inner is not None:
                _reduction_rows(stages, stage.inputs[load.id], inner, (*path, load.id), found)


def operand_coordinates(prologue: Prologue, b: int, head: int, d: int) -> dict[str, int]:
    """Coordinates of the last stage at operand element (b, 0, head, d) for
    BSHD or (b, head, 0, d) for BHSD."""
    coords = (b, head, 0, d) if len(prologue.operand.axes) == 4 and prologue.operand.axes[2] in {0, "s", "k"} else (b, 0, head, d)
    element = prologue.offset + sum(
        value * stride for value, stride in zip(coords, prologue.operand.strides)
    )
    program = prologue.stages[-1].program
    axes = dense_axes(program.store)
    assert axes is not None
    return {
        axis: (element // stride % size if stride else 0)
        for axis, (stride, size) in zip(output_axes(program), axes)
    }


def _load_axes(load: IndexedLoad) -> set[str]:
    axes: set[str] = set()
    for axis in load.axes:
        if isinstance(axis, str):
            axes.add(axis)
        elif isinstance(axis, AxisAffine):
            axes.update(term.axis for term in axis.terms)
    return axes


def row_axes(program: TensorProgram) -> tuple[str, ...]:
    """Output axes of a reduction stage that select its row: those its
    reduction loads read besides the reduction axis."""
    axes: set[str] = set()
    for load in program.loads:
        used = _load_axes(load)
        if used & set(program.reduction_axes):
            axes |= used
    return tuple(axis for axis in output_axes(program) if axis in axes)


def reduction_witnesses(
    prologue: Prologue, heads: int, batch: int, head_dim: int
) -> dict[int, tuple[int, tuple[str, ...]]] | None:
    """For each reduction stage, a head dimension d and a load path from the
    last stage that reach it in bounds for every (batch, head); the body
    finds the head's row there. None if a (batch, head) reads more than one
    row of a stage at any head dimension, so one statistic per head row
    cannot serve it."""
    witnesses: dict[int, set[tuple[int, tuple[str, ...]]]] = {}
    for b in range(batch):
        for head in range(heads):
            rows: dict[int, set[tuple[int, ...]]] = {}
            reached: dict[int, set[tuple[int, tuple[str, ...]]]] = {}
            for d in range(head_dim):
                found: dict[int, dict[tuple[str, ...], tuple[int, ...]]] = {}
                _reduction_rows(
                    prologue.stages, len(prologue.stages) - 1,
                    operand_coordinates(prologue, b, head, d), (), found,
                )
                for index, paths in found.items():
                    rows.setdefault(index, set()).update(paths.values())
                    reached.setdefault(index, set()).update((d, path) for path in paths)
            if any(len(values) != 1 for values in rows.values()):
                return None
            for index, pairs in reached.items():
                witnesses[index] = witnesses[index] & pairs if index in witnesses else pairs
    reductions = [
        index for index, stage in enumerate(prologue.stages) if stage.program.reduction_axes
    ]
    if any(not witnesses.get(index) for index in reductions):
        return None
    return {index: min(witnesses[index]) for index in reductions}


def _prologue_units(
    graph: ComputeGraph, producers: tuple[RegionCandidate, ...]
) -> dict[str, tuple[TensorProgram, tuple[str, ...]]]:
    """Programs a prologue may absorb, keyed by the value they produce:
    recognized candidates (RoPE, RMSNorm, elementwise chains), largest
    first, then single elementwise ops."""
    units: dict[str, tuple[TensorProgram, tuple[str, ...]]] = {}
    for candidate in sorted(producers, key=lambda item: -len(item.source_op_ids)):
        program = candidate.tensor_program
        if (
            not candidate.executable
            or program is None
            or len(candidate.live_outputs) != 1
            or program.store.value_id != candidate.live_outputs[0]
        ):
            continue
        if program.family in {"elementwise", "copy"} or program.source_target == "rms_norm":
            units.setdefault(program.store.value_id, (program, candidate.source_op_ids))
    for operation in graph.ops.values():
        program = operation.tensor_program
        if (
            isinstance(program, TensorProgram)
            and program.family in {"elementwise", "copy"}
            and len(operation.results) == 1
            and program.store.value_id == operation.results[0]
            and not has_illegal_effects(operation)
        ):
            units.setdefault(operation.results[0], (program, (operation.id,)))
    return units


def _storage(value_id: str, graph: ComputeGraph) -> str | None:
    relation = graph.values[value_id].storage_relation
    if relation.unknown:
        return None
    return relation.storage_id or value_id


def _build_prologues(
    graph: ComputeGraph,
    operands: Mapping[str, IndexedLoad],
    units: Mapping[str, tuple[TensorProgram, tuple[str, ...]]],
    banned: set[str],
) -> tuple[dict[str, Prologue], dict[str, tuple[str, ...]]]:
    """One prologue per operand from the absorbable producers not in
    ``banned``, and the source ops each absorbed storage value brings."""
    prologues: dict[str, Prologue] = {}
    absorbed: dict[str, tuple[str, ...]] = {}
    for load_id, operand in operands.items():
        stages: list[PrologueStage] = []
        index_of: dict[str, int] = {}

        def absorb(owner: str) -> int | None:
            if owner in index_of:
                return index_of[owner]
            unit = units.get(owner)
            if unit is None or owner in banned or owner in graph.outputs:
                return None
            program, op_ids = unit
            if (
                dense_axes(program.store) is None
                or program.store.value_id != owner
                or any(
                    not isinstance(axis, (str, int, AxisAffine))
                    for load in program.loads
                    for axis in load.axes
                )
                or (
                    program.reduction_axes
                    and (
                        program.accumulator_dtype != "torch.float32"
                        or not _is_sum(program.combine)
                        or len(program.reduction_axes) != 1
                        or next(
                            domain.size
                            for domain in program.iteration_domains
                            if domain.axis == program.reduction_axes[0]
                        ) > PROLOGUE_ROW_ELEMENTS
                    )
                )
            ):
                return None
            inputs: dict[str, int] = {}
            offsets: dict[str, int] = {}
            for load in program.loads:
                base = _storage(load.value_id, graph)
                inner = None if base is None else absorb(base)
                if inner is None:
                    continue
                if program.reduction_axes and _has_reduction(stages, inner):
                    # One statistic level: the body sums a row of plain stages.
                    return None
                store = stages[inner].program.store
                offset = graph.values[load.value_id].storage_offset - graph.values[base].storage_offset
                if (
                    load.dtype != store.dtype
                    or load.source_shape is None
                    or any(stride < 0 for stride in load.strides)
                    or offset < 0
                    or offset + sum((size - 1) * stride for size, stride in zip(load.source_shape, load.strides))
                    >= _elements(store.shape)
                ):
                    return None
                inputs[load.id] = inner
                offsets[load.id] = offset
            if len(stages) >= PROLOGUE_STAGES:
                return None
            stages.append(PrologueStage(program, inputs, offsets))
            index_of[owner] = len(stages) - 1
            absorbed[owner] = op_ids
            return len(stages) - 1

        owner = _storage(operand.value_id, graph)
        if owner is None or absorb(owner) is None or index_of[owner] != len(stages) - 1:
            continue
        store = stages[-1].program.store
        offset = graph.values[operand.value_id].storage_offset - graph.values[owner].storage_offset
        if (
            operand.dtype != store.dtype
            or operand.source_shape is None
            or offset + sum((size - 1) * stride for size, stride in zip(operand.source_shape, operand.strides))
            >= _elements(store.shape)
        ):
            continue
        prologues[load_id] = Prologue(operand, tuple(stages), offset)
    return prologues, absorbed


def _has_reduction(stages: list[PrologueStage], index: int) -> bool:
    stage = stages[index]
    return bool(stage.program.reduction_axes) or any(
        _has_reduction(stages, inner) for inner in stage.inputs.values()
    )


def _elements(shape: tuple[int, ...]) -> int:
    count = 1
    for size in shape:
        count *= size
    return count


def _is_sum(combine: ScalarExpression) -> bool:
    from ..ir import Accumulator, Binary

    return (
        isinstance(combine, Binary)
        and combine.operator == "add"
        and isinstance(combine.lhs, Accumulator) != isinstance(combine.rhs, Accumulator)
    )


def prologue_candidates(
    graph: ComputeGraph,
    producers: tuple[RegionCandidate, ...],
    attention_bases: tuple[RegionCandidate, ...] = (),
) -> tuple[RegionCandidate, ...]:
    """One-token decode attention (over a bounded slice of its K/V) that
    computes its query and new key from their producers instead of reading
    them: RoPE, and before it q/k norms (Qwen3, OLMo-2, Gemma-3), their
    weight scales and casts.

    From each operand the walk follows storage (so views between producer
    and attention are transparent) back through absorbable producers. A
    producer is absorbed only while every use of its result, and of every
    view of it, is in the region; the walk repeats without any producer that
    fails this. The attention binds the remaining leaf inputs, and its body
    evaluates the stages for the rows it needs (``Attention.prologues``):
    each reduction stage once per head row, checked here to read one row.
    """
    if not prologue_enabled():
        return ()
    units = _prologue_units(graph, producers)
    views_of: dict[str, list[str]] = {}
    for value in graph.values.values():
        owner = _storage(value.id, graph)
        if owner is not None and owner != value.id:
            views_of.setdefault(owner, []).append(value.id)
    base_list: list[RegionCandidate] = []
    for cand in attention_bases:
        prog = cand.tensor_program
        if (
            prog is not None
            and prog.family == "attention"
            and any(ld.id == "attention:valid_length" for ld in prog.loads)
            and isinstance(cand.semantics, Attention)
            and cand.semantics.q.source_shape is not None
            and cand.semantics.q.source_shape[2 if (len(cand.semantics.q.axes) == 4 and cand.semantics.q.axes[2] == "s") else 1] == 1
        ):
            base_list.append(cand)
    candidates = []
    for attention in base_list:
        program = attention.tensor_program
        assert program is not None
        loads = list(program.loads)
        operands = {load.id: load for load in loads if load.id in ("attention:q", "attention:new_k")}
        grouping = attention.semantics.grouping
        heads = {"attention:q": grouping.query_heads, "attention:new_k": grouping.kv_heads}
        banned: set[str] = set()
        while True:
            prologues, absorbed = _build_prologues(graph, operands, units, banned)
            try:
                prologues = {
                    load_id: prologue
                    for load_id, prologue in prologues.items()
                    if reduction_witnesses(
                        prologue, heads[load_id], grouping.batch, grouping.head_dim
                    )
                    is not None
                }
            except UnsupportedLowering:
                prologues = {}
            used = {
                stage.program.store.value_id: absorbed[stage.program.store.value_id]
                for prologue in prologues.values()
                for stage in prologue.stages
            }
            members = {op_id for op_ids in used.values() for op_id in op_ids}
            members |= {
                graph.values[view].producer
                for owner in used
                for view in views_of.get(owner, ())
                if graph.values[view].producer is not None
            }
            members.update(attention.source_op_ids)
            # An absorbed result, and each of its views, is used only in the
            # region and is no graph output.
            leaking = {
                owner
                for owner in used
                if any(
                    value_id in graph.outputs
                    or any(user not in members for user in graph.values[value_id].users)
                    for value_id in (owner, *views_of.get(owner, ()))
                )
            }
            if not leaking:
                break
            banned |= leaking
        if not prologues:
            continue
        # Leaf loads of every stage. Each prologued operand becomes a point
        # access to a leaf of its own prologue, which keeps the attention's
        # access maps valid (the body reads operands through the stages);
        # phase slots are per value, so every load must bind its own value.
        point: dict[str, dict[str, IndexedLoad]] = {}
        for load_id, prologue in prologues.items():
            leaves = point.setdefault(load_id, {})
            for stage in prologue.stages:
                for load in stage.program.loads:
                    if load.id not in stage.inputs:
                        leaves.setdefault(load.value_id, replace(load, axes=(0,) * len(load.strides)))
        bound = {load.value_id for load in loads if load.id not in prologues}
        rebound = True
        for position, load in enumerate(loads):
            if load.id in prologues:
                leaf = next((item for value_id, item in point[load.id].items() if value_id not in bound), None)
                if leaf is None:
                    rebound = False
                    break
                loads[position] = replace(leaf, id=load.id)
                bound.add(leaf.value_id)
        if not rebound:
            continue
        for leaves in point.values():
            for value_id, load in leaves.items():
                if value_id not in bound:
                    loads.append(replace(load, id=f"prologue:{len(loads)}"))
                    bound.add(value_id)
        fused = replace(program, loads=tuple(loads))
        candidates.append(
            RegionCandidate(
                id=f"{attention.id}:attention_prologue",
                source_op_ids=tuple(item.id for item in graph.ops.values() if item.id in members),
                external_inputs=tuple(dict.fromkeys(load.value_id for load in fused.loads)),
                live_outputs=attention.live_outputs,
                tensor_program=fused,
                semantics=replace(attention.semantics, prologues=prologues),
                cost_bytes=attention.cost_bytes
                + sum(
                    2 * value_bytes(owner, graph)
                    for prologue in prologues.values()
                    for stage in prologue.stages
                    for owner in (stage.program.store.value_id,)
                ),
            )
        )
    return tuple(candidates)


def pattern_candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """Attention written out as ``bmm -> softmax -> bmm`` (eager attention),
    recognized at its value ``bmm``."""
    candidates = []
    for operation in graph.ops.values():
        if matches_target(operation, "aten.bmm.default"):
            found = _pattern_candidate(operation, graph)
            if found is not None:
                candidates.extend(found)
    return tuple(candidates)


def _pattern_candidate(
    value_bmm: Op, graph: ComputeGraph
) -> tuple[RegionCandidate, ...] | None:
    """The eager attention candidate at ``value_bmm``, preceded by its
    StaticCache-absorbing variant when there is one."""
    value_program = value_bmm.tensor_program
    if not is_contraction(value_bmm) or not isinstance(value_program, TensorProgram):
        return None
    if len(value_program.loads) != 2:
        return None

    probability_root = _producer_until(
        value_program.loads[0].value_id,
        lambda operation: matches_target(operation, "aten.div.Tensor"),
        graph,
    )
    if probability_root is None:
        return None
    division = probability_root
    softmax = _softmax_operations(division, graph)
    if softmax is None:
        return None
    algorithm, score_value, softmax_operations = softmax
    score_chain = _score_chain(score_value, graph)
    if score_chain is None:
        return None
    score_add, scale_operation, mask_value, score_bmm, score_path = score_chain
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
        and matches_target(softmax_input_cast, "prims.convert_element_type.default")
        and softmax_input_cast.operands == (softmax_input,)
    ):
        softmax_input_operations = (softmax_input_cast,)
    else:
        softmax_input_operations = ()

    q_root, q_path = _value_root_path(score_program.loads[0].value_id, graph)
    k_root, k_path = _value_root_path(score_program.loads[1].value_id, graph)
    v_root, v_path = _value_root_path(value_program.loads[1].value_id, graph)
    q = graph.values[q_root]
    k = graph.values[k_root]
    v = graph.values[v_root]
    if any(value.shape is None or len(value.shape) != 4 for value in (q, k, v)):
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

    group_size = query_heads // kv_heads
    batch_head = AxisAffine((AxisTerm("bh", divisor=query_heads),))
    query_head = AxisAffine((AxisTerm("bh", modulus=query_heads),))
    kv_head = AxisAffine((AxisTerm("bh", divisor=query_heads, modulus=group_size),))
    q_load = IndexedLoad(
        "attention:q",
        q_root,
        attention_access_axes(q_head_axis, batch_head, query_head, "s"),
        q.strides or (),
        q.dtype or "",
        q.shape,
    )
    k_load = IndexedLoad(
        "attention:k",
        k_root,
        attention_access_axes(k_head_axis, batch_head, kv_head, "k"),
        k.strides or (),
        k.dtype or "",
        k.shape,
    )
    v_load = IndexedLoad(
        "attention:v",
        v_root,
        attention_access_axes(v_head_axis, batch_head, kv_head, "k"),
        v.strides or (),
        v.dtype or "",
        v.shape,
    )
    score_dtype = graph.values[scale_operation.results[0]].dtype or ""
    mask, attention_mask = _mask(mask_value, graph)
    q_len = q.shape[3 - q_head_axis]
    kv_len = k.shape[3 - k_head_axis]
    exact_mask = _infer_exact_decode_mask(mask_value, kv_len, graph) if q_len == 1 else None
    if exact_mask is not None:
        vlen_info: tuple[str, int] | None = (exact_mask[0], exact_mask[1])
        window = exact_mask[2]
        mask = Mask(
            "stateful_causal",
            window_offsets=(1 - window, 0) if window else None,
            false_value=float("-inf"),
            valid_length_offset=exact_mask[1],
        )
        attention_mask = None
    else:
        vlen_info = _infer_mask_valid_length(mask_value, kv_len, graph) if q_len == 1 else None
        if vlen_info is not None:
            mask = replace(mask, valid_length_offset=vlen_info[1])

    probability_value = graph.values[value_program.loads[0].value_id]
    probability_path = _producer_path(value_program.loads[0].value_id, division, graph)
    if probability_path is None:
        return None
    boundary_output, output_path = _boundary_output_path(value_bmm.results[0], graph)
    operations = ordered_operations(
        (
            *q_path,
            *k_path,
            *v_path,
            score_bmm,
            *score_path,
            scale_operation,
            *(() if score_add is None else (score_add,)),
            *softmax_input_operations,
            *softmax_operations,
            *probability_path,
            value_bmm,
            *output_path,
        ),
        graph,
    )
    attention_live_outputs = live_outputs_of(operations, graph)
    if value_bmm.results[0] not in attention_live_outputs:
        attention_live_outputs = (
            value_bmm.results[0],
            *attention_live_outputs,
        )
    rejections: list[str] = []
    if any(has_illegal_effects(operation) for operation in operations):
        rejections.append("source effects do not fit a composable attention body")
    external_inputs = tuple(
        dict.fromkeys(
            (
                q_root,
                k_root,
                v_root,
                *((attention_mask,) if attention_mask is not None else ()),
                *((vlen_info[0],) if vlen_info is not None else ()),
            )
        )
    )
    cand = RegionCandidate(
        id=f"region:{value_bmm.id.removeprefix('op:')}:attention",
        source_op_ids=tuple(operation.id for operation in operations),
        external_inputs=external_inputs,
        live_outputs=attention_live_outputs,
        tensor_program=attention_tensor_program(
            value_bmm.results[0],
            q_root,
            k_root,
            v_root,
            q,
            k,
            v,
            axes,
            attention_mask,
            graph,
            valid_length_value=vlen_info[0] if vlen_info is not None else None,
            valid_length_offset=vlen_info[1] if vlen_info is not None else 0,
        ),
        semantics=Attention(
            algorithm=algorithm,
            numerics=NumericalPolicy(
                score_dtype,
                graph.values[score_value].dtype,
                probability_value.dtype,
                score_program.accumulator_dtype,
            ),
            q=q_load,
            k=k_load,
            v=v_load,
            grouping=HeadGrouping(q.shape[0], query_heads, kv_heads, head_dim),
            scale=scalar_operand(scale_operation, 1),
            mask=mask,
            outputs=attention_live_outputs,
            boundary_output=boundary_output,
            cache=_cache_effects(k_root, v_root, graph),
        ),
        cost_bytes=sum(
            value_bytes(operation.results[0], graph)
            for operation in operations[:-1]
            if isinstance(operation.tensor_program, TensorProgram)
            and operation.tensor_program.store.owns_storage
        ),
        rejections=tuple(rejections),
    )
    if q_len == 1 and vlen_info is not None and not rejections:
        return (*_absorbed_kv_scatter(cand, k_root, v_root, graph), cand)
    return (cand,)


def _attention_head_axes(value: Any) -> tuple[int, ...]:
    """Axes that can hold the heads: their stride steps over one head dim.

    A size-1 axis has no meaningful stride, so with one KV head (MQA) or one
    token both axes can qualify; the caller resolves that with the score shape.
    """
    if value.strides is None or len(value.strides) != 4:
        return ()
    head_stride = value.shape[3] * value.strides[3]
    return tuple(
        axis for axis in (2, 1) if value.strides[axis] == head_stride or value.shape[axis] == 1
    )


def _attention_axes(
    q: Any, k: Any, v: Any, scores: tuple[int, ...] | None
) -> tuple[int, int, int] | None:
    """Head axes of q, k and v that agree with each other and with the
    ``[batch * query_heads, query_length, kv_length]`` score matrix.

    Axes whose stride steps over one head dim come first. A head-major cache
    (StaticCache's ``[batch, kv_heads, capacity, head_dim]``, read by eager
    attention) has no such head axis: its sequence axis steps one head dim.
    Without a stride match the shapes decide, when exactly one assignment of
    head and sequence axes fits the scores (head and key counts differ)."""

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


def _producer_until(
    value_id: str, predicate: Callable[[Op], bool], graph: ComputeGraph
) -> Op | None:
    visited: set[str] = set()
    while value_id not in visited:
        visited.add(value_id)
        operation = producer_of(value_id, graph)
        if operation is None:
            return None
        if predicate(operation):
            return operation
        program = operation.tensor_program
        if (
            not isinstance(program, TensorProgram)
            or program.family not in {"view", "copy", "elementwise"}
            or len(operation.operands) != 1
        ):
            return None
        value_id = operation.operands[0]
    return None


def _producer_path_until(
    value_id: str, predicate: Callable[[Op], bool], graph: ComputeGraph
) -> tuple[Op, ...] | None:
    operations: list[Op] = []
    visited: set[str] = set()
    while value_id not in visited:
        visited.add(value_id)
        operation = producer_of(value_id, graph)
        if operation is None:
            return None
        if predicate(operation):
            return (*operations, operation)
        program = operation.tensor_program
        if (
            not isinstance(program, TensorProgram)
            or program.family not in {"view", "copy"}
            or len(operation.operands) != 1
        ):
            return None
        operations.append(operation)
        value_id = operation.operands[0]
    return None


def _producer_path(value_id: str, stop: Op, graph: ComputeGraph) -> tuple[Op, ...] | None:
    operations: list[Op] = []
    visited: set[str] = set()
    while value_id not in visited:
        visited.add(value_id)
        operation = producer_of(value_id, graph)
        if operation is None:
            return None
        if operation.id == stop.id:
            return tuple(operations)
        program = operation.tensor_program
        if (
            not isinstance(program, TensorProgram)
            or program.family not in {"view", "copy", "elementwise"}
            or len(operation.operands) != 1
        ):
            return None
        operations.append(operation)
        value_id = operation.operands[0]
    return None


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
        operations.append(operation)
        current = operation.operands[0]


def _softmax_operations(
    division: Op, graph: ComputeGraph
) -> tuple[str, str, tuple[Op, ...]] | None:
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
    if (
        maximum is not None
        and matches_target(maximum, "aten.amax.default")
        and exponential.operands == (subtraction.results[0],)
        and producer_of(division.operands[1], graph) is not None
        and matches_target(producer_of(division.operands[1], graph), "aten.sum.dim_IntList")
        and producer_of(producer_of(division.operands[1], graph).operands[0], graph) is exponential
    ):
        return (
            "stable_softmax",
            subtraction.operands[0],
            (
                maximum,
                subtraction,
                exponential,
                producer_of(division.operands[1], graph),
                division,
            ),
        )

    maximum_projection = producer_of(subtraction.operands[1], graph)
    sum_projection = producer_of(division.operands[1], graph)
    if (
        maximum_projection is None
        or sum_projection is None
        or operation_target(maximum_projection) != str(operator.getitem)
        or operation_target(sum_projection) != str(operator.getitem)
    ):
        return None
    statistics = producer_of(maximum_projection.operands[0], graph)
    if (
        statistics is None
        or not matches_target(statistics, "prims.prepare_softmax_online.default")
        or maximum_projection.operands[0] != statistics.results[0]
        or maximum_projection.attributes.get("fx_args", (None, None))[1] != 0
        or sum_projection.attributes.get("fx_args", (None, None))[1] != 1
        or statistics.results[1] not in sum_projection.operands
        or statistics.operands != (subtraction.operands[0],)
        or exponential.operands != (subtraction.results[0],)
    ):
        return None
    return (
        "online_softmax",
        subtraction.operands[0],
        (
            statistics,
            maximum_projection,
            sum_projection,
            subtraction,
            exponential,
            division,
        ),
    )


def _score_chain(
    score_value: str, graph: ComputeGraph
) -> tuple[Op | None, Op, str | None, Op, tuple[Op, ...]] | None:
    operation = producer_of(score_value, graph)
    if (
        operation is not None
        and matches_target(operation, "prims.convert_element_type.default")
        and len(operation.operands) == 1
    ):
        score_value = operation.operands[0]
        operation = producer_of(score_value, graph)
    mask_value: str | None = None
    if operation is not None and matches_target(operation, "aten.add.Tensor"):
        if len(operation.operands) != 2:
            return None
        mask_value = operation.operands[1]
        scale_operation = producer_of(operation.operands[0], graph)
    else:
        scale_operation = operation
    if scale_operation is None or not matches_target(scale_operation, "aten.mul.Tensor"):
        return None
    score_path = _producer_path_until(
        scale_operation.operands[0],
        lambda candidate: matches_target(candidate, "aten.bmm.default"),
        graph,
    )
    score_bmm = score_path[-1] if score_path is not None else None
    if score_bmm is None or not isinstance(scalar_operand(scale_operation, 1), (int, float)):
        return None
    return (
        operation if mask_value is not None else None,
        scale_operation,
        mask_value,
        score_bmm,
        score_path[:-1],
    )


def _mask(value_id: str | None, graph: ComputeGraph) -> tuple[Mask, str | None]:
    """The mask added to the scores, and the tensor the body reads for it."""
    if value_id is None:
        return Mask("none"), None
    operation = producer_of(value_id, graph)
    if operation is not None and matches_target(operation, "aten.where.self"):
        program = operation.tensor_program
        if isinstance(program, TensorProgram):
            cond_id = _condition_value(program, graph)
            condition = producer_of(cond_id, graph)
            condition_program = condition.tensor_program if condition is not None else None
            condition_loads = (
                condition_program.loads if isinstance(condition_program, TensorProgram) else ()
            )
            causal_offset = _causal_offset(condition, graph)
            window_offsets = _window_offsets(condition, graph)
            true_value = _scalar_mask_value(program.loads[1], graph)
            false_value = _scalar_mask_value(program.loads[2], graph)
            mask = Mask(
                "typed_where",
                causal_offset=causal_offset,
                window_offsets=window_offsets,
                true_value=true_value,
                false_value=false_value,
            )
            if causal_offset is not None or window_offsets is not None:
                return mask, None
            bound_id = cond_id
            if (
                condition_program is not None
                and condition_program.family in {"view", "copy"}
                and len(condition_loads) == 1
            ):
                src_val = graph.values.get(condition_loads[0].value_id)
                cond_val = graph.values.get(cond_id)
                if (
                    src_val is not None
                    and cond_val is not None
                    and src_val.dtype == "torch.bool"
                    and src_val.shape == cond_val.shape
                ):
                    bound_id = src_val.id
            bound_val = graph.values.get(bound_id)
            if (
                bound_val is None
                or bound_val.dtype != "torch.bool"
                or len(bound_val.shape or ()) != 4
            ):
                if true_value in (0, 0.0) and isinstance(false_value, (int, float)):
                    return Mask("additive_tensor"), value_id
                return mask, None
            return mask, bound_id
    return Mask("additive_tensor"), value_id


def _unwrap_single_element_scalar_tensor(value_id: str, graph: ComputeGraph) -> tuple[str, int] | None:
    """Trace a 1-element integer tensor back through views, casts, and ``+ c``
    offsets to a 1-element integer tensor (such as ``cache_position`` or
    ``cumulative_length``). Returns ``(tensor_value_id, added_const_offset)``."""
    offset = 0
    current = value_id
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        val = graph.values.get(current)
        if val is None or val.shape is None:
            return None
        numel = 1
        for s in val.shape:
            numel *= s
        if numel != 1:
            return None
        if current in graph.inputs and val.dtype in {"torch.int32", "torch.int64"}:
            return current, offset
        op = producer_of(current, graph)
        if op is None:
            return (current, offset) if val.dtype in {"torch.int32", "torch.int64"} else None
        prog = op.tensor_program
        if isinstance(prog, TensorProgram) and prog.family in {"view", "copy"} and len(op.operands) == 1:
            current = op.operands[0]
            continue
        if matches_target(op, "prims.convert_element_type.default") and len(op.operands) == 1:
            current = op.operands[0]
            continue
        if matches_target(op, "aten.add.Tensor") or matches_target(op, "aten.sub.Tensor"):
            c = scalar_operand(op, 1)
            if isinstance(c, int) and len(op.operands) == 1:
                offset += -c if matches_target(op, "aten.sub.Tensor") else c
                current = op.operands[0]
                continue
            # ``arange(1) + past_length``: HF's one-token cache_position.
            if matches_target(op, "aten.add.Tensor") and len(op.operands) == 2:
                lhs, rhs = op.operands
                if _is_iota(lhs, 1, graph):
                    current = rhs
                    continue
                if _is_iota(rhs, 1, graph):
                    current = lhs
                    continue
        if val.dtype in {"torch.int32", "torch.int64"}:
            return current, offset
        return None
    return None


def _is_kv_iota(value_id: str, kv_len: int, graph: ComputeGraph) -> bool:
    """Whether ``value_id`` is ``arange(0, kv_len)`` (through views/casts)."""
    return _is_iota(value_id, kv_len, graph)


def _is_iota(value_id: str, length: int, graph: ComputeGraph) -> bool:
    """Whether ``value_id`` is ``arange(0, length)`` through views, casts and
    ``+ 0`` (HF adds a zero ``kv_offset`` to the key indices)."""
    kv_len = length
    current = value_id
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        op = producer_of(current, graph)
        if op is None:
            return False
        if matches_target(op, "prims.iota.default"):
            args = op.attributes.get("fx_args", ())
            kwargs = op.attributes.get("fx_kwargs", {}) or {}
            return (
                bool(args)
                and args[0] == kv_len
                and kwargs.get("start", 0) == 0
                and kwargs.get("step", 1) == 1
            )
        if (
            matches_target(op, "aten.add.Tensor")
            and len(op.operands) == 1
            and scalar_operand(op, 1) == 0
        ):
            current = op.operands[0]
            continue
        prog = op.tensor_program
        if (
            isinstance(prog, TensorProgram)
            and (prog.family in {"view", "copy"} or matches_target(op, "prims.convert_element_type.default"))
            and len(op.operands) == 1
        ):
            current = op.operands[0]
            continue
        return False
    return False


def _scalar_const_number(value_id: str, graph: ComputeGraph) -> int | float | bool | None:
    """Scalar value of a 1-element constant tensor through views, copies and casts."""
    cur = value_id
    seen: set[str] = set()
    while cur not in seen:
        seen.add(cur)
        val = graph.values.get(cur)
        if val is None or val.shape is None:
            return None
        numel = 1
        for dim in val.shape:
            numel *= dim
        if numel != 1:
            return None
        if _is_iota(cur, 1, graph):
            return 0
        op = producer_of(cur, graph)
        if op is None:
            return None
        prog = op.tensor_program
        if isinstance(prog, TensorProgram) and isinstance(prog.combine, Constant):
            const = prog.combine.value
            return const if isinstance(const, (bool, int, float)) else None
        if matches_target(op, "aten.full.default") and len(op.attributes.get("fx_args", ())) >= 2:
            const = op.attributes["fx_args"][1]
            return const if isinstance(const, (bool, int, float)) else None
        if matches_target(op, "aten.scalar_tensor.default") and op.attributes.get("fx_args"):
            const = op.attributes["fx_args"][0]
            return const if isinstance(const, (bool, int, float)) else None
        if (
            isinstance(prog, TensorProgram)
            and (prog.family in {"view", "copy"} or matches_target(op, "prims.convert_element_type.default"))
            and len(op.operands) == 1
        ):
            cur = op.operands[0]
            continue
        return None
    return None


def _linear_kv_form(
    value_id: str, kv_len: int, graph: ComputeGraph
) -> tuple[int, str | None, int, int] | None:
    """``(kv_coeff, vlen_id, vlen_coeff, const)`` for ``kv_coeff * iota(kv_len) +
    vlen_coeff * vlen[0] + const`` with coefficients in ``{-1, 0, 1}``."""
    val = graph.values.get(value_id)
    if val is None or val.shape is None or val.dtype not in {"torch.int32", "torch.int64"}:
        return None
    if _is_kv_iota(value_id, kv_len, graph):
        return (1, None, 0, 0)
    const = _scalar_const_number(value_id, graph)
    if isinstance(const, int) and not isinstance(const, bool):
        return (0, None, 0, const)
    scalar = _unwrap_single_element_scalar_tensor(value_id, graph)
    if scalar is not None:
        return (0, scalar[0], 1, scalar[1])
    op = producer_of(value_id, graph)
    if op is None:
        return None
    prog = op.tensor_program
    if matches_target(op, "aten.slice.Tensor"):
        args = op.attributes.get("fx_args", ())
        start = args[2] if len(args) > 2 else 0
        step = args[4] if len(args) > 4 else 1
        if start not in (None, 0) or step not in (None, 1):
            return None
    if (
        isinstance(prog, TensorProgram)
        and (prog.family in {"view", "copy"} or matches_target(op, "prims.convert_element_type.default"))
        and len(op.operands) == 1
    ):
        return _linear_kv_form(op.operands[0], kv_len, graph)
    if matches_target(op, "aten.neg.default") and len(op.operands) == 1:
        inner = _linear_kv_form(op.operands[0], kv_len, graph)
        return None if inner is None else (-inner[0], inner[1], -inner[2], -inner[3])
    is_add = matches_target(op, "aten.add.Tensor") or matches_target(op, "aten.add.Scalar")
    is_sub = matches_target(op, "aten.sub.Tensor") or matches_target(op, "aten.sub.Scalar")
    if (is_add or is_sub) and (op.attributes.get("fx_kwargs") or {}).get("alpha", 1) == 1 and op.operands:
        left = _linear_kv_form(op.operands[0], kv_len, graph)
        if len(op.operands) == 2:
            right = _linear_kv_form(op.operands[1], kv_len, graph)
        elif len(op.operands) == 1:
            rhs_scalar = scalar_operand(op, 1)
            right = (
                (0, None, 0, rhs_scalar)
                if isinstance(rhs_scalar, int) and not isinstance(rhs_scalar, bool)
                else None
            )
        else:
            right = None
        if left is None or right is None:
            return None
        sign = -1 if is_sub else 1
        kv_c = left[0] + sign * right[0]
        if kv_c not in {-1, 0, 1}:
            return None
        if left[1] is not None and right[1] is not None and left[1] != right[1]:
            return None
        v_c = left[2] + sign * right[2]
        if v_c not in {-1, 0, 1}:
            return None
        v_id = None if v_c == 0 else (left[1] or right[1])
        return (kv_c, v_id, v_c, left[3] + sign * right[3])
    return None


def _exact_decode_cond_bounds(
    cond_id: str, kv_len: int, graph: ComputeGraph
) -> tuple[tuple[str, int] | None, tuple[str, int] | None] | None:
    """``(upper, lower)`` when ``cond_id`` is an exact conjunction of causal /
    sliding-window bounds on ``iota(kv_len)`` and trivial-true terms."""
    if _scalar_const_number(cond_id, graph) is True:
        return (None, None)
    op = producer_of(cond_id, graph)
    if op is None:
        return None
    if matches_target(op, "aten.slice.Tensor"):
        args = op.attributes.get("fx_args", ())
        start = args[2] if len(args) > 2 else 0
        step = args[4] if len(args) > 4 else 1
        if start not in (None, 0) or step not in (None, 1):
            return None
    prog = op.tensor_program
    if (
        isinstance(prog, TensorProgram)
        and (
            prog.family in {"view", "copy"}
            or matches_target(op, "aten.view.dtype")
            or matches_target(op, "prims.convert_element_type.default")
        )
        and len(op.operands) == 1
    ):
        return _exact_decode_cond_bounds(op.operands[0], kv_len, graph)
    if (
        matches_target(op, "aten.bitwise_and.Tensor")
        or matches_target(op, "aten.logical_and.default")
    ) and len(op.operands) == 2:
        left_b = _exact_decode_cond_bounds(op.operands[0], kv_len, graph)
        right_b = _exact_decode_cond_bounds(op.operands[1], kv_len, graph)
        if left_b is None or right_b is None:
            return None
        up_l, low_l = left_b
        up_r, low_r = right_b
        if up_l is not None and up_r is not None:
            if up_l[0] != up_r[0]:
                return None
            upper: tuple[str, int] | None = (up_l[0], min(up_l[1], up_r[1]))
        else:
            upper = up_l or up_r
        if low_l is not None and low_r is not None:
            if low_l[0] != low_r[0]:
                return None
            lower: tuple[str, int] | None = (low_l[0], max(low_l[1], low_r[1]))
        else:
            lower = low_l or low_r
        return (upper, lower)
    cmp_kind = next(
        (
            kind
            for kind in ("le", "lt", "ge", "gt")
            if matches_target(op, f"aten.{kind}.Tensor") or matches_target(op, f"aten.{kind}.Scalar")
        ),
        None,
    )
    if cmp_kind is None or not op.operands:
        return None
    left = _linear_kv_form(op.operands[0], kv_len, graph)
    if len(op.operands) == 2:
        right = _linear_kv_form(op.operands[1], kv_len, graph)
    elif len(op.operands) == 1:
        rhs_scalar = scalar_operand(op, 1)
        right = (
            (0, None, 0, rhs_scalar)
            if isinstance(rhs_scalar, int) and not isinstance(rhs_scalar, bool)
            else None
        )
    else:
        right = None
    if left is None or right is None:
        return None
    kv_c = left[0] - right[0]
    if kv_c not in {-1, 0, 1} or (left[1] is not None and right[1] is not None and left[1] != right[1]):
        return None
    v_c = left[2] - right[2]
    if v_c not in {-1, 0, 1}:
        return None
    v_id = None if v_c == 0 else (left[1] or right[1])
    diff_c = left[3] - right[3]
    if kv_c == 0:
        if v_c != 0:
            return None
        ok = (
            (cmp_kind == "le" and diff_c <= 0)
            or (cmp_kind == "lt" and diff_c < 0)
            or (cmp_kind == "ge" and diff_c >= 0)
            or (cmp_kind == "gt" and diff_c > 0)
        )
        return (None, None) if ok else None
    if kv_c == -1:
        v_c = -v_c
        diff_c = -diff_c
        cmp_kind = {"le": "ge", "lt": "gt", "ge": "le", "gt": "lt"}[cmp_kind]
    if cmp_kind in {"lt", "le"}:
        stop = -diff_c + (1 if cmp_kind == "le" else 0)
        if v_c == 0 and stop >= kv_len:
            return (None, None)
        if v_c == -1 and v_id is not None:
            return ((v_id, stop), None)
        return None
    start = -diff_c + (1 if cmp_kind == "gt" else 0)
    if v_c == 0 and start <= 0:
        return (None, None)
    if v_c == -1 and v_id is not None:
        return (None, (v_id, start))
    return None


def _infer_exact_decode_mask(
    mask_value_id: str | None, kv_len: int, graph: ComputeGraph
) -> tuple[str, int, int] | None:
    """``(valid_length_id, offset, window)`` when ``mask_value_id`` is an exact
    1-token causal (or sliding-window causal) ``where(cond, 0, -inf)`` mask
    whose tensor need not be materialized."""
    if mask_value_id is None or kv_len <= 1:
        return None
    cur = mask_value_id
    seen: set[str] = set()
    while cur not in seen:
        seen.add(cur)
        op = producer_of(cur, graph)
        if op is None:
            return None
        if matches_target(op, "aten.where.self") and len(op.operands) == 3:
            where_val = graph.values.get(cur)
            if where_val is None or where_val.shape is None or where_val.shape[-1] < kv_len:
                return None
            true_val = _scalar_const_number(op.operands[1], graph)
            false_val = _scalar_const_number(op.operands[2], graph)
            if (
                isinstance(true_val, bool)
                or isinstance(false_val, bool)
                or true_val != 0.0
                or not isinstance(false_val, (int, float))
                or false_val > -1e4
            ):
                return None
            bounds = _exact_decode_cond_bounds(op.operands[0], where_val.shape[-1], graph)
            if bounds is None or bounds[0] is None:
                return None
            upper, lower = bounds
            if lower is not None:
                if lower[0] != upper[0] or upper[1] - lower[1] <= 0:
                    return None
                return (upper[0], upper[1], upper[1] - lower[1])
            return (upper[0], upper[1], 0)
        if matches_target(op, "aten.constant_pad_nd.default") and op.operands:
            pad = (op.attributes.get("fx_args") or ((), ()))[1]
            if isinstance(pad, (list, tuple)) and all(p == 0 for p in pad[0::2]):
                cur = op.operands[0]
                continue
            return None
        if matches_target(op, "aten.slice.Tensor"):
            args = op.attributes.get("fx_args", ())
            start = args[2] if len(args) > 2 else 0
            step = args[4] if len(args) > 4 else 1
            if start not in (None, 0) or step not in (None, 1):
                return None
        prog = op.tensor_program
        if (
            isinstance(prog, TensorProgram)
            and (prog.family in {"view", "copy"} or matches_target(op, "prims.convert_element_type.default"))
            and len(op.operands) == 1
        ):
            cur = op.operands[0]
            continue
        return None
    return None


def _infer_mask_valid_length(
    mask_value_id: str | None, kv_len: int, graph: ComputeGraph
) -> tuple[str, int] | None:
    """Infer ``(valid_length_tensor_id, offset)`` from Hugging Face's causal
    StaticCache mask so 1-token decode only attends over ``0 .. valid_length - 1``
    instead of reading all ``kv_len`` slots of ``StaticCache``.

    Recognizes masks built from ``where(cond, 0, -inf)`` (or casts/slices of it)
    where ``cond`` compares ``iota(kv_len)`` against a 1-element position/length
    tensor (e.g. ``iota <= cache_position`` -> ``offset = 1``;
    ``iota < cumulative_length`` -> ``offset = 0``), including ``bitwise_and``
    with sliding-window or causal bounds.
    """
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
            return _extract_upper_bound_from_cond(op.operands[0], kv_len, graph)
        if matches_target(op, "aten.constant_pad_nd.default") and op.operands:
            # The efficient SDPA kernel pads the mask's key axis up to a
            # multiple of 8 and slices it back; padding only at the end keeps
            # key k at index k, so the bound is unchanged.
            pad = (op.attributes.get("fx_args") or ((), ()))[1]
            if isinstance(pad, (list, tuple)) and all(p == 0 for p in pad[0::2]):
                cur = op.operands[0]
                continue
            return None
        prog = op.tensor_program
        if (
            isinstance(prog, TensorProgram)
            and (prog.family in {"view", "copy"} or matches_target(op, "prims.convert_element_type.default"))
            and len(op.operands) == 1
        ):
            cur = op.operands[0]
            continue
        return None
    return None


def _extract_upper_bound_from_cond(
    cond_id: str, kv_len: int, graph: ComputeGraph
) -> tuple[str, int] | None:
    op = producer_of(cond_id, graph)
    if op is None:
        return None
    if matches_target(op, "aten.bitwise_and.Tensor") and len(op.operands) == 2:
        return _extract_upper_bound_from_cond(op.operands[0], kv_len, graph) or (
            _extract_upper_bound_from_cond(op.operands[1], kv_len, graph)
        )
    if (
        (matches_target(op, "aten.view.dtype") or matches_target(op, "prims.convert_element_type.default"))
        and len(op.operands) == 1
    ):
        return _extract_upper_bound_from_cond(op.operands[0], kv_len, graph)
    prog = op.tensor_program
    if isinstance(prog, TensorProgram) and prog.family in {"view", "copy"} and len(op.operands) == 1:
        return _extract_upper_bound_from_cond(op.operands[0], kv_len, graph)
    if len(op.operands) != 2:
        return None
    lhs, rhs = op.operands
    # Match: iota <= pos (valid_len = pos + 1), iota < len (valid_len = len),
    # pos >= iota (valid_len = pos + 1), len > iota (valid_len = len).
    if matches_target(op, "aten.le.Tensor") and _is_kv_iota(lhs, kv_len, graph):
        found = _unwrap_single_element_scalar_tensor(rhs, graph)
        return (found[0], found[1] + 1) if found is not None else None
    if matches_target(op, "aten.lt.Tensor") and _is_kv_iota(lhs, kv_len, graph):
        return _unwrap_single_element_scalar_tensor(rhs, graph)
    if matches_target(op, "aten.ge.Tensor") and _is_kv_iota(rhs, kv_len, graph):
        found = _unwrap_single_element_scalar_tensor(lhs, graph)
        return (found[0], found[1] + 1) if found is not None else None
    if matches_target(op, "aten.gt.Tensor") and _is_kv_iota(rhs, kv_len, graph):
        return _unwrap_single_element_scalar_tensor(lhs, graph)
    return None


def _scalar_mask_value(load: IndexedLoad, graph: ComputeGraph) -> float | None:
    operation = producer_of(load.value_id, graph)
    if (
        operation is not None
        and isinstance(operation.tensor_program, TensorProgram)
        and operation.tensor_program.family == "copy"
    ):
        source = producer_of(operation.tensor_program.loads[0].value_id, graph)
        if (
            source is not None
            and isinstance(source.tensor_program, TensorProgram)
            and isinstance(source.tensor_program.combine, Constant)
        ):
            value = source.tensor_program.combine.value
            return value if isinstance(value, (int, float)) else None
    if (
        operation is not None
        and matches_target(operation, "aten.full.default")
        and len(operation.attributes.get("fx_args", ())) >= 2
    ):
        value = operation.attributes["fx_args"][1]
        return value if isinstance(value, (int, float)) else None
    if (
        operation is None
        or not matches_target(operation, "aten.scalar_tensor.default")
        or not operation.attributes.get("fx_args")
    ):
        return None
    value = operation.attributes["fx_args"][0]
    return value if isinstance(value, (int, float)) else None


def _condition_value(program: TensorProgram, graph: ComputeGraph) -> str:
    condition = program.combine
    if isinstance(condition, Where) and isinstance(condition.condition, Load):
        return next(
            load.value_id for load in program.loads if load.id == condition.condition.load_id
        )
    return program.loads[0].value_id


def _causal_offset(condition: Op | None, graph: ComputeGraph) -> int | None:
    if condition is None or not matches_target(condition, "aten.le.Tensor"):
        return None
    return _comparison_offset(condition, graph)


def _window_offsets(condition: Op | None, graph: ComputeGraph) -> tuple[int, int] | None:
    if condition is None or not matches_target(condition, "aten.bitwise_and.Tensor"):
        return None
    if len(condition.operands) != 2:
        return None
    upper = producer_of(condition.operands[0], graph)
    lower = producer_of(condition.operands[1], graph)
    if (
        upper is None
        or lower is None
        or not matches_target(upper, "aten.le.Tensor")
        or not matches_target(lower, "aten.ge.Tensor")
    ):
        return None
    lower_offset = _comparison_offset(lower, graph)
    upper_offset = _comparison_offset(upper, graph)
    if lower_offset is None or upper_offset is None:
        return None
    return lower_offset, upper_offset


def _comparison_offset(condition: Op, graph: ComputeGraph) -> int | None:
    program = condition.tensor_program
    if not isinstance(program, TensorProgram) or len(program.loads) != 2:
        return None
    offset = producer_of(program.loads[1].value_id, graph)
    if offset is None or not (
        matches_target(offset, "aten.add.Tensor") or matches_target(offset, "aten.sub.Tensor")
    ):
        return None
    value = scalar_operand(offset, 1)
    if not isinstance(value, int):
        return None
    return -value if matches_target(offset, "aten.sub.Tensor") else value


def _cache_effects(key_root: str, value_root: str, graph: ComputeGraph) -> CacheEffects:
    key_state, key_append = _cache_access(key_root, graph)
    value_state, value_append = _cache_access(value_root, graph)
    updates = tuple(value_id for value_id in (key_root, value_root) if value_id in graph.outputs)
    if updates:
        policy = "functional_append"
    elif _in_place_cache_update((key_state, value_state, key_root, value_root), graph):
        policy = "in_place"
    else:
        policy = "read_only"
    return CacheEffects(
        policy,
        reads=(key_state, value_state),
        appends=tuple(value_id for value_id in (key_append, value_append) if value_id is not None),
        updates=updates,
    )


def _cache_access(value_id: str, graph: ComputeGraph) -> tuple[str, str | None]:
    operation = producer_of(value_id, graph)
    if (
        operation is not None
        and matches_target(operation, "aten.cat.default")
        and len(operation.operands) == 2
        and _is_sequence_append(operation, graph)
    ):
        return operation.operands[0], operation.operands[1]
    return value_id, None


def _is_sequence_append(operation: Op, graph: ComputeGraph) -> bool:
    # A cache append extends a boundary cache along a non-feature axis; a
    # feature-axis cat (for example rotate-half RoPE) is ordinary computation.
    cache = graph.values.get(operation.operands[0])
    if cache is None or cache.shape is None:
        return False
    arguments = operation.attributes.get("fx_args", ())
    dimension = arguments[1] if len(arguments) > 1 else 0
    if not isinstance(dimension, int):
        return False
    if dimension % len(cache.shape) == len(cache.shape) - 1:
        return False
    seen: set[str] = set()
    pending = [cache.id]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current in graph.inputs:
            return True
        value = graph.values.get(current)
        if value is None:
            continue
        pending.extend(value.storage_relation.aliases)
        producer = producer_of(current, graph)
        if producer is not None and len(producer.operands) == 1:
            program = producer.tensor_program
            if isinstance(program, TensorProgram) and program.family in {"view", "copy"}:
                pending.append(producer.operands[0])
    return False


def _in_place_cache_update(cache_values: tuple[str, ...], graph: ComputeGraph) -> bool:
    return any(
        operation.effects.get("mutates_inputs")
        and operation.operands
        and operation.operands[0] in cache_values
        for operation in graph.ops.values()
    )
