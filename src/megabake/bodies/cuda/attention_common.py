"""Softmax attention device bodies shared by the Hopper (``sm90a``) and
Blackwell (``sm100``) providers.

Every body here is CUDA-core / warp-MMA CuTe code (FP32 statistics, BF16
operands, ``mma.sync`` and ``cp.async`` where staged), so one emitter serves
both generations; each generation's module only names its provider and the
targets it accepts (sm90/attention.py, sm100/attention.py).

- Rows (prefill, and decode without a split): each warp owns one query row
  and walks its keys in tiles of ``PREFILL_KV_TILE`` keys, so shared scratch
  is constant in the key count (online statistics, see ``_row_body``).
- Split-context decode (table launch): a decode row's visible keys split
  over CTAs (flash decoding), with optional absorbed K/V scatters and
  q/new-key prologues (``_split_decode_attention_body``).

``flex_attention``'s ``score_mod`` and ``mask_mod`` (``Attention.score_mod_expr``
and ``mask_mod_expr``) are evaluated on every score both bodies compute.
"""

from __future__ import annotations

import os
import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from typing import Any, Sequence

from ...graph import Region
from ...ir import IndexedLoad
from ...ops import RAW_SCORE, Attention, HeadGrouping, NumericalPolicy, Prologue
from ...ops.attention import absorbed_kv_scatters
from ..interface import (
    BodyConfig,
    CandidateSet,
    CompletionContract,
    LayoutContract,
    ParticipantContract,
    PipelineContract,
    ProviderRejection,
    ResourceEvidence,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    SyncContract,
    TargetFacts,
    TensorLayout,
    TileContract,
    access_effects,
    widened_participants,
)
from .generic import binding_indices


def split_decode_head_dim(head_dim: int) -> bool:
    """Head dims the split-context decode body serves: whole 16-byte vectors,
    at most one per lane of a warp."""
    return head_dim % 8 == 0 and head_dim <= 256


def _numerics_supported(numerics: NumericalPolicy) -> bool:
    """Whether the bodies honor ``numerics``: each score and probability
    rounded to BF16 (Hugging Face eager) or kept in float32 (PyTorch's SDPA
    and flex_attention scores), softmax statistics and value sums float32."""
    return (
        numerics.score_dtype in _ROUNDINGS
        and numerics.probability_dtype in _ROUNDINGS
        and numerics.statistics_dtype == "torch.float32"
        and numerics.accumulator_dtype == "torch.float32"
    )


# Each policy dtype as the conversions that round a Float32 to it.
_ROUNDINGS = {
    "torch.bfloat16": ".to(cutlass.BFloat16).to(cutlass.Float32)",
    "torch.float16": ".to(cutlass.Float16).to(cutlass.Float32)",
    "torch.float32": "",
}
# The CuTe type of each 16-bit tensor dtype the bodies read and store.
_ELEMENTS = {"torch.bfloat16": "cutlass.BFloat16", "torch.float16": "cutlass.Float16"}


def _mask_rounding(score_round: str) -> str:
    """HF eager adds the mask to the rounded scaled score and keeps its dtype."""
    for dtype, rounding in _ROUNDINGS.items():
        if rounding and rounding == score_round:
            return f".to({_ELEMENTS[dtype]})"
    return ""


def decode_window(attention: Attention) -> int:
    """Keys a decode query sees (its own included), 0 for all."""
    offsets = attention.mask.window_offsets
    return 1 - offsets[0] if offsets is not None else 0


def _float_literal(value: float) -> str:
    """A CuTe-traceable FP32 constant (``inf`` and ``nan`` included)."""
    value = float(value)
    if value != value:
        return 'cutlass.Float32(float("nan"))'
    if value in (float("inf"), float("-inf")):
        return f'cutlass.Float32(float("{value}"))'
    return f"cutlass.Float32({value!r})"


class UnsupportedAttentionBody(ValueError):
    pass


def _attention_sequence_length(load: Any) -> int | None:
    if load.source_shape is None:
        return None
    for index, axis in enumerate(load.axes):
        if axis in {"s", "k"}:
            return load.source_shape[index]
    return None


def _attention_shape_is_valid(
    load: Any, batch: int, length: int, heads: int, head_dim: int
) -> bool:
    return load.source_shape in {
        (batch, length, heads, head_dim),
        (batch, heads, length, head_dim),
    }


def _attention_access(
    load: Any, head_variable: str, binding_index: int, dimension_variable: str = "d"
) -> str:
    indices = []
    for axis in load.axes:
        if isinstance(axis, str):
            if axis == "k":
                indices.append("key")
            elif axis == "d":
                indices.append(dimension_variable)
            else:
                indices.append(axis)
        elif isinstance(axis, int):
            indices.append(str(axis))
        elif axis.terms[0].modulus == 0:
            indices.append("b")
        else:
            indices.append(head_variable)
    return f"tensor_bindings[{binding_index}][{', '.join(indices)}]"


def attention_input_value_ids(program: Any) -> tuple[str, ...]:
    """Canonical input value_id order for attention programs so layers with
    absorbed KV scatters sharing valid_length vs a separate write_pos bind
    identical tensor_bindings indices (write-slot value always at the end)."""
    scatters = absorbed_kv_scatters(program)
    if scatters and "attention:new_k" in scatters:
        w_id = scatters["attention:new_k"].index_load_id
        w_load = next((load for load in program.loads if load.id == w_id), None)
        if w_load is not None:
            base = tuple(
                dict.fromkeys(
                    load.value_id
                    for load in program.loads
                    if load.id != "attention:write_pos"
                )
            )
            return (*base, w_load.value_id)
    return tuple(dict.fromkeys(load.value_id for load in program.loads))


def _bindings(program: Any) -> tuple[dict[str, int], int]:
    """Each load's ``tensor_bindings`` index and the output's: codegen binds
    a program's distinct input values once each, in load order
    (``codegen.program_input_ids``), then the output."""
    scatters = absorbed_kv_scatters(program)
    if scatters and "attention:new_k" in scatters:
        w_id = scatters["attention:new_k"].index_load_id
        w_load = next((load for load in program.loads if load.id == w_id), None)
        if w_load is not None:
            base_loads = [load for load in program.loads if load.id != "attention:write_pos"]
            base = list(dict.fromkeys(load.value_id for load in base_loads))
            indices = {load.id: base.index(load.value_id) for load in base_loads}
            if w_id == "attention:write_pos":
                indices[w_id] = len(base)
            indices["__kv_write_slot__"] = len(base)
            return indices, len(base) + 1
    indices = binding_indices(program.loads)
    return indices, len(dict.fromkeys(load.value_id for load in program.loads))


def output_is_4d(program: Any, attention: Attention | None = None) -> bool:
    """Whether the output is bound in four dimensions: as memory binds it.
    A graph output (``attention.boundary_output``) is bound in its own
    [B, H, S, D] shape whatever its strides (memory._make_boundary_binding);
    an internal value in that shape when it is a dense reshape of the body's
    [B*H, S, D] layout (memory._value_shaped), else in that layout."""
    from ...plan import TensorBufferLayout

    store = program.store
    if len(store.shape) == 4:
        return True
    target = store.target_shape
    if not target or len(target) != 4:
        return False
    if attention is not None and attention.boundary_output == store.value_id:
        return True
    if len(store.shape) != 3:
        return False
    head_stride, seq_stride, dim_stride = store.strides
    flat = TensorBufferLayout(store.dtype, tuple(store.shape), tuple(store.strides), 16)
    shaped = TensorBufferLayout(
        store.dtype, tuple(target), (target[1] * head_stride, head_stride, seq_stride, dim_stride), 16
    )
    return flat.same_dense_memory(shaped)


def mod_statements(
    attention: Attention,
    program: Any,
    coordinates: Mapping[str, str],
    indent: str,
    score: str = "score",
) -> str:
    """Statements applying ``flex_attention``'s ``score_mod`` and ``mask_mod``
    to the scaled FP32 score ``score`` at ``coordinates`` (``b``, ``h``, ``s``,
    ``k`` as code): the modified score, or ``-inf`` where the mask fails."""
    if attention.score_mod_expr is None and attention.mask_mod_expr is None:
        return ""
    from .generic import _HOISTED_LOADS, _cast_expression, _emit_expression

    loads = (*program.loads, IndexedLoad(RAW_SCORE, f"<{RAW_SCORE}>", (), (), "torch.float32"))
    base_indices, next_index = _bindings(program)
    indices = {**base_indices, RAW_SCORE: next_index}
    token = _HOISTED_LOADS.set({RAW_SCORE: score})
    try:
        lines = []
        if attention.score_mod_expr is not None:
            value = _emit_expression(attention.score_mod_expr, indices, coordinates, loads)
            lines.append(f"{indent}{score} = {_cast_expression(value, 'torch.float32').code}\n")
        if attention.mask_mod_expr is not None:
            keep = _emit_expression(attention.mask_mod_expr, indices, coordinates, loads)
            lines.append(
                f"{indent}if not ({_cast_expression(keep, 'torch.bool').code}):\n"
                f"{indent}    {score} = {_float_literal(float('-inf'))}\n"
            )
    finally:
        _HOISTED_LOADS.reset(token)
    return "".join(lines)


@dataclass(frozen=True)
class GeneratedAttentionBody:
    source: str
    function_name: str = "run"
    threads_per_cta: int = 128
    tile_count: int = 1
    # Work-iterator stride between tiles (``GeneratedBody.work_step``).
    work_step: int = 1
    work_iterator_dtype: str = "torch.int64"
    work_iterator_encoding: str = "one row-block base per CTA tile"
    # Phase scratch (FP32 elements, Int32 counters) the body takes as its
    # epilogue argument: (floats, counters, float offset, counter offset).
    phase_floats: int = 0
    phase_counters: int = 0
    # Whether the body stages key and value rows in shared memory the
    # enclosing kernel lends it: its epilogue argument then ends with that
    # memory's pointer, and the module defines ATTENTION_STAGING_SYMBOL.
    staging: bool = False
    internal_turnstile: bool = False
    # A body backed by a host-prepared CuTe object: (module symbol, spec).
    # Codegen instantiates it and passes its ``prepare(...)`` result as the
    # epilogue argument's last element.
    flash: tuple[str, dict[str, Any]] | None = None
    # For prologue-hoisted FlashDecodeSm90 phases: (k_slot_col, v_slot_col)
    # within the phase's resolved tensor binding columns.
    flash_kv_columns: tuple[int, int] | None = None


class AttentionProviderBase:
    """The attention provider of one GPU generation: ``provider_name`` names
    it in body configs and ``target_supported`` says which targets it serves;
    candidates, configs and bodies are shared."""

    provider_name = "attention"
    # Whether decode may stage K/V rows in shared memory the kernel lends
    # (the Hopper table launch's producer ring, codegen.ATTENTION_STAGING_SYMBOL).
    staged_rows = True

    def target_supported(self, target: TargetFacts) -> str | None:
        """Why ``target`` is not served, or None."""
        raise NotImplementedError

    def decode_item_extra_s(self, config: BodyConfig, tree: Any) -> float:
        """Extra seconds per decode item beyond the device's attention rates."""
        return 0.0

    def describe_work(self, program: Any, config: BodyConfig, ctx: Any) -> Any:
        """Decode attention over a KV cache as split rows
        (``costmodel.attention_work``); other attention as generic work."""
        from ..catalog import generic_phase_work

        if not (program.family == "attention" and program.absorbed_scatters and program.bounded_reads):
            return generic_phase_work(program, config, ctx)
        from ...costmodel import attention_work

        capacity = program.bounded_reads[0].capacity
        keys = capacity if ctx.kv_valid_length is None else min(ctx.kv_valid_length, capacity)
        split = decode_row_split(config, ctx.workers, keys)
        return attention_work(
            ctx.region_id,
            ctx.tree,
            rows=split.rows,
            chunks=split.chunks,
            keys=keys,
            heads=split.heads,
            head_dim=split.head_dim,
            row_bytes=ctx.bytes_moved / max(1, split.rows),
            item_extra_s=self.decode_item_extra_s(config, ctx.tree),
        )

    def emit(
        self,
        program: Any,
        config: BodyConfig,
        *,
        workers: int | None = None,
        publish_heads: bool = False,
        turnstile_wait: bool = False,
    ) -> GeneratedAttentionBody:
        return emit_attention_body(
            program,
            config,
            workers=workers,
            publish_heads=publish_heads,
            allow_staging=self.staged_rows,
            turnstile_wait=turnstile_wait,
        )

    def widen(self, program: Any, config: BodyConfig, threads: int) -> BodyConfig:
        # Decode attention keeps a statistic and a head-dim row of value
        # partials per warp in its shared scratch; the row body a tile of
        # scores and the query row.
        head_dim = config.tiles.cta_shape[-1]
        added_warps = (threads - config.participants.participating_threads) // 32
        split = config.tiles.work_partition.startswith("one (row, key chunk)")
        per_warp = 1 + head_dim if split else row_tile(config.tiles.reduction_tile[0]) + head_dim
        return replace(
            config,
            participants=widened_participants(config, threads),
            scratch=replace(
                config.scratch,
                size_bytes=config.scratch.size_bytes + added_warps * per_warp * 4,
            ),
        )

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        def reject(reason: str) -> CandidateSet:
            return CandidateSet((), (ProviderRejection(self.provider_name, reason),))

        if not policy.allow_tuned:
            return reject("tuned providers disabled")
        if not region.tensor_programs or len(region.tensor_programs) != 1:
            return reject("region has no single tensor program")

        program = region.tensor_programs[0]
        if program.family != "attention":
            return reject("provider supports attention only")
        attention = region.semantics
        if not isinstance(attention, Attention):
            return reject("region semantics are not attention")

        if not _numerics_supported(attention.numerics):
            return reject(
                "provider rounds scores and probabilities to BF16 or keeps them in "
                "float32, with float32 statistics and accumulators only"
            )
        if program.accumulator_dtype != "torch.float32":
            return reject("attention accumulator must be float32")
        if program.store.dtype not in _ELEMENTS:
            return reject("attention output must be BF16 or FP16")
        allowed_outputs = {
            (program.store.value_id,),
        }
        if attention.boundary_output is not None:
            allowed_outputs.update(
                (
                    (attention.boundary_output,),
                    (program.store.value_id, attention.boundary_output),
                )
            )
        if attention.outputs not in allowed_outputs:
            return reject("materialized scores and extra attention outputs are unsupported")

        loads = {load.id: load for load in program.loads}
        # A prologued operand is read through its stages; its own access map
        # is the one the shape checks need.
        loads.update({load_id: prologue.operand for load_id, prologue in attention.prologues.items()})
        if not {"attention:q", "attention:k", "attention:v"} <= set(loads):
            return reject("attention program lacks Q/K/V accesses")
        if any(
            loads[load_id].dtype != program.store.dtype
            for load_id in ("attention:q", "attention:k", "attention:v")
        ):
            return reject("provider supports Q/K/V of the output's 16-bit dtype only")

        grouping = attention.grouping
        batch, query_heads, kv_heads, head_dim = (
            grouping.batch,
            grouping.query_heads,
            grouping.kv_heads,
            grouping.head_dim,
        )
        if min(batch, query_heads, kv_heads, head_dim) <= 0 or query_heads % kv_heads:
            return reject("attention head grouping is invalid")

        q_load = loads["attention:q"]
        k_load = loads["attention:k"]
        v_load = loads["attention:v"]
        query_length = _attention_sequence_length(q_load)
        kv_length = _attention_sequence_length(k_load)
        if (
            query_length is None
            or kv_length is None
            or not _attention_shape_is_valid(q_load, batch, query_length, query_heads, head_dim)
            or not _attention_shape_is_valid(k_load, batch, kv_length, kv_heads, head_dim)
            or not _attention_shape_is_valid(v_load, batch, kv_length, kv_heads, head_dim)
            or program.store.shape not in {
                (batch * query_heads, query_length, head_dim),
                (batch, query_heads, query_length, head_dim),
            }
        ):
            return reject("attention shapes do not match the captured access maps")

        vlen_bound = query_length == 1 and "attention:valid_length" in loads
        split = policy.table_launch and split_decode_head_dim(head_dim) and vlen_bound
        mask = attention.mask
        if mask.kind == "additive_tensor":
            if "attention:mask" not in loads:
                return reject("additive mask is not bound")
        elif mask.kind == "stateful_causal":
            if not vlen_bound:
                return reject("a valid-length mask needs one-token decode and its bound")
        elif mask.kind == "typed_where":
            if mask.window_offsets is not None or not isinstance(mask.false_value, (int, float)):
                return reject("provider supports additive tensors and causal masks only")
            if mask.causal_offset is None and (
                "attention:mask" not in loads or mask.true_value not in (0, 0.0)
            ):
                return reject("typed mask lacks a bound boolean condition and zero true value")
        elif mask.kind != "none":
            return reject("unsupported attention mask hook")

        cache = attention.cache
        stateful = bool(program.absorbed_scatters)
        if (
            cache.policy != ("stateful" if stateful else "read_only")
            or (stateful and cache.updates == ())
            or (not stateful and cache.appends != ())
            or (not stateful and cache.updates != ())
        ):
            return reject("provider supports read-only or scatter-absorbing K/V only")
        if stateful and not split:
            # Only the split-context decode body runs the scatter's write pass.
            return reject("absorbed K/V scatters need the split-context decode body")
        if attention.prologues and not split:
            # Only the table launch's split-context decode body computes them.
            return reject("query and key prologues need the split-context decode body")

        unsupported = self.target_supported(target)
        if unsupported is not None:
            return reject(unsupported)
        body_name = (
            "attention_stateful_decode_rows"
            if stateful
            else "attention_decode_rows"
            if query_length == 1
            else "attention_prefill_rows"
        )
        return CandidateSet(
            (
                _attention_config(
                    region,
                    program,
                    body_name,
                    target.multiprocessor_count,
                    split,
                    DecodeRates.from_tree(policy.device)
                    if policy.device is not None and policy.device.body("attention_decode")
                    else None,
                    provider=self.provider_name,
                    tensor_core_prefill=policy.table_launch,
                ),
            ),
            (),
        )


# The row body walks a row's keys in tiles of this many keys: each warp keeps
# one tile of FP32 scores (and its query row) in shared scratch, so 8 warps
# need 8 * (128 + head_dim) * 4 bytes whatever the key count.
PREFILL_KV_TILE = 128
_ROW_WARPS = 4


def row_tile(kv_length: int) -> int:
    """Keys per tile of the row body: ``PREFILL_KV_TILE``, or fewer (whole
    warps of lanes) when the row has fewer keys."""
    return min(PREFILL_KV_TILE, max(32, -(-kv_length // 32) * 32))


def row_scratch_bytes(head_dim: int, kv_length: int, warps: int = _ROW_WARPS) -> int:
    """The row body's shared scratch: per warp a tile of scores and the
    query row, at most ``PREFILL_KV_TILE`` keys whatever the key count."""
    return warps * (row_tile(kv_length) + head_dim) * 4


# Keys per warp iteration of the split-context decode value sum.
_VALUE_UNROLL = int(os.environ.get("MEGABAKE_ATTENTION_VALUE_UNROLL", "16"))


def attention_sync_contract(program: Any, name: str) -> SyncContract:
    """Split-context decode attention over a contiguous row-major output
    publishes one counter per query head (``head_dim`` elements) once that
    head's row is final; other attention bodies do not publish."""
    store = program.store
    shape = tuple(store.shape)
    is_split_decode = name in {"attention_stateful_decode_rows", "attention_decode_rows"} and any(
        load.id == "attention:valid_length" for load in program.loads
    )
    contiguous_rows = (
        len(shape) == 3
        and len(store.strides) == 3
        and store.strides[0] == shape[1] * shape[2]
        and store.strides[2] == 1
        and (shape[1] == 1 or store.strides[1] == shape[2])
    )
    if is_split_decode and contiguous_rows and split_decode_head_dim(shape[-1]):
        return SyncContract(publish_block_elements=shape[-1])
    return SyncContract()


def _attention_config(
    region: Region,
    program: Any,
    name: str,
    workers: int,
    split: bool,
    rates: DecodeRates | None = None,
    *,
    provider: str = "attention",
    tensor_core_prefill: bool = True,
) -> BodyConfig:
    """``split`` sizes the scratch for the table launch's split-context decode
    body, which ``workers`` CTAs run."""
    attention = region.semantics
    stateful = bool(program.absorbed_scatters)
    threads = 32 * _ROW_WARPS
    warp_roles = ("one query row at a time: lanes split keys, then head dimensions",) * _ROW_WARPS
    kv_capacity = next(
        length
        for load in program.loads
        if load.id == "attention:k"
        for length in (_attention_sequence_length(load),)
        if length is not None
    )
    scratch_bytes = row_scratch_bytes(attention.grouping.head_dim, kv_capacity)
    query_length = _attention_sequence_length(attention.q)
    # The tensor-core prefill body's staged tiles (24 KiB at head_dim 64):
    # table launches only, whose GEMMs share one smaller layout. Next to a
    # standalone launch's 13-stage GEMM they overflowed shared memory, and the
    # row body runs instead (_tensor_core_prefill_body falls back).
    if (
        tensor_core_prefill
        and not split
        and isinstance(query_length, int)
        and _prefill_mma_rejection(program, attention, query_length) is None
    ):
        scratch_bytes = max(scratch_bytes, prefill_mma_scratch_bytes(attention.grouping.head_dim))
    if split:
        # The split-context decode body's statistics, query rows and a
        # chunk's scores when ``workers`` CTAs run it (see _DecodeScratch).
        # Sized for the widest CTA the body may be widened to: widening adds
        # a statistic and a head-dim row per warp (``widen``), and a wider
        # CTA may split into item units with their own scratch
        # (decode_item_units).
        visible = min(kv_capacity, decode_window(attention) or kv_capacity)
        per_warp = (1 + attention.grouping.head_dim) * 4
        if attention.grouping.batch == 1 and attention.grouping.head_dim in {64, 128}:
            scratch_bytes = max(scratch_bytes, (512 + 8 * attention.grouping.head_dim) * 4)
        scratch_bytes = max(
            scratch_bytes,
            *(
                decode_scratch_bytes(attention.grouping, visible, cta_threads, workers, rates)
                # One item per CTA: widening adds the extra warps' rows. With
                # item units the whole size is reserved here, since the units'
                # slices must hold their scores whatever widening adds.
                - (
                    0
                    if decode_item_units(
                        attention.grouping.batch, attention.grouping.kv_heads,
                        attention.grouping.group_size, attention.grouping.head_dim,
                        cta_threads, workers, visible, rates,
                    ) > 1
                    else (cta_threads - threads) // 32 * per_warp
                )
                for cta_threads in range(threads, DECODE_WIDEST_CTA + 1, 128)
            ),
        )
    layouts = {
        load.value_id: TensorLayout(
            load.dtype,
            load.axes,
            load.strides,
            16,
            load.source_shape,
        )
        for load in program.loads
    }
    out_axes = (
        ("b", "h", "s", "d")
        if len(program.store.shape) == 4
        else ("bh", "s", "d")
    )
    layouts[program.store.value_id] = TensorLayout(
        program.store.dtype,
        out_axes,
        program.store.strides,
        16,
        program.store.shape,
    )
    return BodyConfig(
        sync=attention_sync_contract(program, name),
        provider=provider,
        name=name,
        semantic=SemanticContract(
            operation_family="attention",
            source_op_ids=region.source_op_ids,
            numerical_policy="source_semantics",
            expression_hooks=("score", "mask"),
            access_effects=access_effects(program),
            semantics=attention,
        ),
        layouts=LayoutContract(layouts, {program.store.value_id: layouts[program.store.value_id]}),
        tiles=TileContract(
            cta_shape=(1, 1, attention.grouping.head_dim),
            cluster_shape=(1, 1, 1),
            work_partition=(
                "one (row, key chunk) item per CTA" if split else "one query row per warp"
            ),
            mma_family=None,
            reduction_tile=(kv_capacity if split else row_tile(kv_capacity),),
        ),
        participants=ParticipantContract(
            participating_threads=threads,
            waiting_threads=0,
            warp_roles=warp_roles,
            registers_per_thread=48,
        ),
        pipeline=PipelineContract(
            stage_count=3,
            barriers=(),
            async_operations=(),
            drain_rule=(
                "the score-maximum, softmax-denominator, and value-accumulation "
                "passes complete before return"
            ),
        ),
        scratch=ScratchContract(
            owner="cta",
            size_bytes=scratch_bytes,
            alignment_bytes=16,
        ),
        completion=CompletionContract(
            outputs_ready=(
                "assigned rows and all absorbed K/V scatters are stored when run returns"
                if stateful
                else "assigned rows are stored when run returns"
            ),
            scratch_reusable="scratch is reusable when run returns",
            register_fragments="row score, softmax maximum and total, and value accumulators",
        ),
        evidence=ResourceEvidence(
            measured=not stateful and provider == "attention",
            source=(
                "scatter-absorbing decode extension of the CuTe row pipeline adapted "
                "from Mirage multitoken Hopper attention"
                if stateful
                else "CuTe row pipeline adapted from Mirage multitoken Hopper attention"
            ),
            revision=(
                "mirage@f9eb70c254acefc9f3667b2a973d0dcf25471fce; absorbed-scatter"
                if stateful
                else "mirage@f9eb70c254acefc9f3667b2a973d0dcf25471fce; online-rows"
            ),
            resources={
                "threads": threads,
                "shared_bytes": scratch_bytes,
                "registers_per_thread": 48,
                # Measured on Hopper only.
                **({"active_blocks_per_sm": 10} if provider == "attention" else {}),
            },
            measurements={
                **(
                    {
                        "target": "NVIDIA H200 MIG 3g.71GB",
                        "workload": "batch=2, query=5, kv=7, query_heads=4, kv_heads=2, head_dim=8",
                        "samples": 8,
                        "median_isolated_launch_us": 16.794,
                        "median_device_event_span_us": 137.040,
                        "median_complete_call_us": 150.397,
                    }
                    if provider == "attention"
                    else {}
                ),
                # The split cost model's rates on the launch's device.
                **({"decode_rates": rates} if rates is not None else {}),
            },
        ),
    )


# Split-context decode: a query row's visible keys split into up to this many
# chunks, each one CTA work item; ``decode_split_steps`` picks how many.
# MEGABAKE_ATTENTION_MAX_CHUNKS=0 caps them only by the worker count
# (docs/decode-dataflow-plan.md, step 6 item 3). On Llama-3.2-1B batch-1
# decode on 132 SMs the split model picks 16 either way: 8 rows of 16 chunks
# fill one pass, and 17 or more need two.
DECODE_MAX_CHUNKS = int(os.environ.get("MEGABAKE_ATTENTION_MAX_CHUNKS", "16"))
# Packed rows: the query heads of an item stay within this many FP32 query
# elements, and an item packs its heads from this many visible keys per head.
# shortcut: fitted on SmolLM-135M, Qwen2-0.5B, gemma-2b and Qwen3.5-0.8B
# decode, 60-SM H200 slice (2026-10-27); replace with step 11's cost model.
DECODE_PACKED_FLOATS = 512
DECODE_PACKED_HEAD_DIM = 128

# Keys each lane of the coalesced score loop has in flight.
DECODE_SCORE_UNROLL = int(os.environ.get("MEGABAKE_ATTENTION_SCORE_UNROLL", "4"))
# Value sum: each lane takes contiguous head dimensions and reads them with
# one vector load per key, converted to FP32 only at use, and reads each
# probability from scratch at its use, so a lane keeps one register per key
# of the iteration in flight; sums keep their key and warp order (bit-equal).
# With the scalar form (one 2-byte load per dimension, probabilities loaded
# up front), ptxas issued 23 of an iteration's 32 value loads before the
# first use once the split-K owner fixup left the kernel (its register count
# fell from 168 to 135), and Llama-3.2-1B batch-32 decode at 2,048 keys ran
# 2,803 -> 3,101 us; vector values ran it at 2,587 us (2026-11-26). L2
# prefetches of the value rows from the score loop, and of key rows ahead,
# measured slower (2,810 -> 2,953-3,000 us), as did 32 keys per iteration.
DECODE_VALUE_VECTOR = os.environ.get("MEGABAKE_ATTENTION_VALUE_VECTOR", "1") == "1"

# Staged rows (step 6, runtime.attention_staged_enabled): at long contexts
# decode attention copies key and value rows into shared memory with
# cp.async, DECODE_STAGED_KEYS keys per stage and several stages in flight,
# and computes scores and value sums on tensor cores (mma.sync m16n8k16).
# The register loops it replaces kept at most ~16 KB per CTA in flight,
# depending on the kernel-wide register count, and were instruction-bound
# besides (~220-300 instructions per thread per 64 keys, 2026-11-26):
# Llama-3.2-1B decode at 2,048 keys ran 2,583 -> 1,970 us at batch 32 and
# 4,112 -> 2,913 us at batch 64. Scores and probabilities keep their BF16
# rounding points; only the FP32 summation order changes.
#
# The memory is lent by the kernel (the producer ring's B slots and
# epilogue stages, unused outside GEMM phases): the generated module
# defines its size in bytes as ATTENTION_STAGING_SYMBOL (0 without it), and
# the body falls back to the register loops at trace time when fewer than
# DECODE_STAGED_MIN stages fit.
ATTENTION_STAGING_SYMBOL = "_ATTENTION_STAGING_BYTES"
DECODE_STAGED_KEYS = 64
DECODE_STAGED_MIN = 4
DECODE_STAGED_MAX = int(os.environ.get("MEGABAKE_ATTENTION_STAGES", "12"))
# Short rows have nothing to pipeline: only kernels whose rows can reach this
# many visible keys stage them.
DECODE_STAGED_MIN_KEYS = 256

# Diagnostics: force the chunks in use for split-cost sweeps.
_FORCE_CHUNKS = int(os.environ.get("MEGABAKE_ATTENTION_FORCE_CHUNKS", "0"))
# Split cost model (X2a, 2026-11-07). An item costs a fixed time plus its
# key work, which is at least one load round; a split row also pays one
# statistics exchange and a value merge that grow with chunks, heads and
# head_dim, and items past one wave of CTAs run in another pass.
#
# The rates are this body's on one device, so they live in the device tree
# (``DeviceTree.bodies["attention_decode"]``; megabake/devices/h100.yaml holds
# the values fitted on the 60-SM H200 slice). They are not HBM rates: at
# head_dim 64 a CTA reads K and V at ~16 GB/s against a ~59 GB/s HBM share.


@dataclass(frozen=True)
class DecodeRates:
    item_fixed_s: float
    item_min_work_s: float
    exchange_s: float
    merge_head_s: float
    merge_dim_s: float
    # (head_dim, seconds per visible key for one head), ascending.
    key_s: tuple[tuple[int, float], ...]
    head_key_s: float
    # Each extra pass of items re-enters the item loop late.
    pass_s: float

    @classmethod
    def from_tree(cls, tree: Any) -> DecodeRates:
        rates = tree.body("attention_decode")
        return cls(
            item_fixed_s=rates["item_fixed_s"],
            item_min_work_s=rates["item_min_work_s"],
            exchange_s=rates["exchange_s"],
            merge_head_s=rates["merge_head_s"],
            merge_dim_s=rates["merge_dim_s"],
            key_s=tuple(sorted(
                (int(name.removeprefix("key_s_")), value)
                for name, value in rates.items()
                if name.startswith("key_s_")
            )),
            head_key_s=rates["head_key_s"],
            pass_s=rates["pass_s"],
        )

    def key_seconds(self, heads: int, head_dim: int) -> float:
        base = dict(self.key_s).get(head_dim)
        if base is None:
            # Nearest measured head_dim, scaled by bytes.
            nearest, value = min(self.key_s, key=lambda item: abs(item[0] - head_dim))
            base = value * head_dim / nearest
        return base + (heads - 1) * self.head_key_s


@cache
def default_decode_rates() -> DecodeRates:
    """The Hopper spec file's rates: what a launch without a device tree uses."""
    from ...device import load_spec

    return DecodeRates.from_tree(load_spec("h100"))


def decode_rates_of(config: BodyConfig) -> DecodeRates:
    """The rates a decode body was configured with."""
    return config.evidence.measurements.get("decode_rates") or default_decode_rates()


def emit_attention_body(
    program: Any,
    config: BodyConfig,
    *,
    workers: int | None = None,
    publish_heads: bool = False,
    allow_staging: bool = True,
    turnstile_wait: bool = False,
) -> GeneratedAttentionBody:
    """Emit an attention device body.

    One-token decode over a bounded slice of K/V (``attention:valid_length``)
    runs the split-context decode body when ``workers`` CTAs are given (the
    table launch); absorbed K/V scatters always do. Everything else runs the
    row body (``_row_body``).

    With ``publish_heads`` the split-context decode body publishes one
    counter per query head once that head's output is final, for a counted
    consumer in its interval (schedule._count_gemm_inputs); its epilogue
    argument then carries the counters' base as a fifth element.
    """
    if program.family != "attention":
        raise UnsupportedAttentionBody("program is not attention")
    attention = config.semantic.semantics
    if not isinstance(attention, Attention):
        raise UnsupportedAttentionBody("attention body lacks its attention semantics")
    grouping = attention.grouping
    batch, query_heads, group_size, head_dim = (
        grouping.batch,
        grouping.query_heads,
        grouping.group_size,
        grouping.head_dim,
    )
    scale = attention.scale
    if not isinstance(scale, (int, float)):
        raise UnsupportedAttentionBody("attention scale must be static")
    if not _numerics_supported(attention.numerics):
        raise UnsupportedAttentionBody("attention numerics are not BF16-or-float32 rounding")
    score_round = _ROUNDINGS[attention.numerics.score_dtype]
    probability_round = _ROUNDINGS[attention.numerics.probability_dtype]

    loads, _ = _bindings(program)
    required_loads = ("attention:q", "attention:k", "attention:v")
    if not set(required_loads) <= set(loads):
        raise UnsupportedAttentionBody("attention body lacks Q/K/V bindings")
    query_load = attention.q
    key_load = next(load for load in program.loads if load.id == "attention:k")
    query_length = _attention_sequence_length(query_load)
    kv_length = _attention_sequence_length(key_load)
    if not isinstance(query_length, int) or not isinstance(kv_length, int):
        raise UnsupportedAttentionBody("attention sequence lengths must be static")

    vlen_bound = "attention:valid_length" in loads and query_length == 1
    scatters = absorbed_kv_scatters(program)
    if scatters:
        # Absorbed K/V scatters (ops.attention._try_absorb_kv_scatter): the
        # read-only decode body over the buffers, after it writes the new key
        # and value rows at the scatter index. The graph's own ops advance
        # any counter.
        if not {"attention:new_k", "attention:new_v"} <= set(scatters) or not vlen_bound:
            raise UnsupportedAttentionBody("absorbed K/V scatters lack their new rows or bound")
        if workers is None or not split_decode_head_dim(head_dim):
            raise UnsupportedAttentionBody(
                "absorbed K/V scatters need the split-context decode body"
            )
        write = scatters["attention:new_k"]
        if (scatters["attention:new_v"].index_load_id, scatters["attention:new_v"].index_offset) != (
            write.index_load_id,
            write.index_offset,
        ):
            raise UnsupportedAttentionBody("absorbed K and V scatters write different slots")
        return _split_decode_attention_body(
            program, loads, batch, query_heads // group_size, group_size, head_dim,
            kv_length, scale, config.participants.participating_threads, workers,
            config.scratch.size_bytes, attention.prologues,
            decode_window(attention), attention,
            decode_rates_of(config), publish_heads,
            valid_length_offset=attention.mask.valid_length_offset,
            kv_write=(write.index_load_id, write.index_offset),
            round_scores=bool(score_round),
            round_probabilities=bool(probability_round),
            allow_staging=allow_staging,
            turnstile_wait=turnstile_wait,
        )
    if attention.prologues:
        raise UnsupportedAttentionBody("query and key prologues need the split-context decode body")
    if (
        vlen_bound
        and workers is not None
        and split_decode_head_dim(head_dim)
        and attention.mask.kind in {"none", "additive_tensor", "typed_where", "stateful_causal"}
    ):
        return _split_decode_attention_body(
            program, loads, batch, query_heads // group_size, group_size, head_dim,
            kv_length, scale, config.participants.participating_threads, workers,
            config.scratch.size_bytes, attention.prologues,
            decode_window(attention), attention,
            decode_rates_of(config), publish_heads,
            valid_length_offset=attention.mask.valid_length_offset,
            round_scores=bool(score_round),
            round_probabilities=bool(probability_round),
            allow_staging=allow_staging,
            turnstile_wait=turnstile_wait,
        )
    if publish_heads:
        # A counted consumer would wait forever on counters this body never bumps.
        raise UnsupportedAttentionBody("only split-context decode publishes head counters")
    if (
        _prefill_mma_rejection(program, attention, query_length) is None
        and config.scratch.size_bytes >= prefill_mma_scratch_bytes(head_dim)
    ):
        return _tensor_core_prefill_body(
            program,
            attention,
            config,
            query_length=query_length,
            kv_length=kv_length,
            score_round=score_round,
            probability_round=probability_round,
            workers=workers,
        )
    return _row_body(
        program,
        attention,
        config,
        query_length=query_length,
        kv_length=kv_length,
        score_round=score_round,
        probability_round=probability_round,
    )


# Tensor-core prefill attention (``_tensor_core_prefill_body``): query rows
# per warp (one MMA M tile), keys per staged tile, and the compute warps of a
# CTA tile at most (their query rows' tile and the K and V tiles must fit the
# phase scratch).
PREFILL_MMA_ROWS = 16
PREFILL_MMA_KEYS = 64
PREFILL_MMA_MAX_WARPS = 4
PREFILL_MMA_MAX_HEAD_DIM = 256
# Past this head_dim (Gemma's 256) the body takes narrower tiles: at most
# PREFILL_MMA_WIDE_WARPS warps and PREFILL_MMA_WIDE_KEYS keys per K/V tile
# (48 KiB at 256), Q fragments reloaded per K step rather than held, and
# P V in parts of PREFILL_MMA_PART_DIM dimensions, each re-forming P, so a
# thread's accumulators stay at 64 FP32 registers.
PREFILL_MMA_WIDE_WARPS = 2
PREFILL_MMA_WIDE_KEYS = 32
PREFILL_MMA_PART_DIM = 128
_MMA_ELEMENTS = {"torch.bfloat16": "cutlass.BFloat16", "torch.float16": "cutlass.Float16"}


def tensor_core_prefill_enabled() -> bool:
    """MEGABAKE_PREFILL_MMA=0 keeps prefill attention on the scalar row body."""
    return os.environ.get("MEGABAKE_PREFILL_MMA", "1") == "1"


def _prefill_row_chunks(head_dim: int) -> int:
    """16-byte chunks per staged row: a power of two of at least 8, so the
    XOR swizzle of the low three chunk bits stays inside the row."""
    chunks = head_dim // 8
    padded = 8
    while padded < chunks:
        padded *= 2
    return padded


def _prefill_geometry(head_dim: int) -> tuple[int, int, int]:
    """(compute warps at most, keys per K/V tile, P V parts) at ``head_dim``."""
    if head_dim <= PREFILL_MMA_PART_DIM:
        return PREFILL_MMA_MAX_WARPS, PREFILL_MMA_KEYS, 1
    return PREFILL_MMA_WIDE_WARPS, PREFILL_MMA_WIDE_KEYS, -(-head_dim // PREFILL_MMA_PART_DIM)


def prefill_mma_scratch_bytes(head_dim: int) -> int:
    """Shared scratch of the tensor-core prefill body at its widest tile: the
    query rows of its most compute warps, then a K and a V tile."""
    row_bytes = _prefill_row_chunks(head_dim) * 16
    max_warps, key_tile, _ = _prefill_geometry(head_dim)
    return (max_warps * PREFILL_MMA_ROWS + 2 * key_tile) * row_bytes


def _prefill_mma_rejection(program: Any, attention: Attention, query_length: int) -> str | None:
    """Why the tensor-core prefill body does not take ``program``, or None."""
    if not tensor_core_prefill_enabled():
        return "tensor-core prefill is off (MEGABAKE_PREFILL_MMA=0)"
    if query_length < 2:
        return "one query row is decode"
    head_dim = attention.grouping.head_dim
    if head_dim % 16 or head_dim > PREFILL_MMA_MAX_HEAD_DIM:
        return f"head_dim {head_dim} is not a multiple of 16 up to {PREFILL_MMA_MAX_HEAD_DIM}"
    if head_dim > PREFILL_MMA_PART_DIM and head_dim % PREFILL_MMA_PART_DIM:
        return f"head_dim {head_dim} past {PREFILL_MMA_PART_DIM} must split into {PREFILL_MMA_PART_DIM}-dim parts"
    loads = {load.id: load for load in program.loads}
    dtypes = {loads[name].dtype for name in ("attention:q", "attention:k", "attention:v")}
    if len(dtypes) != 1 or next(iter(dtypes)) not in _MMA_ELEMENTS:
        return "Q, K and V must share one 16-bit dtype"
    if program.store.dtype not in _MMA_ELEMENTS:
        return "output must be 16-bit"
    for name in ("attention:q", "attention:k", "attention:v"):
        load = loads[name]
        if load.strides is None or len(load.axes) != len(load.strides):
            return f"{name} has no strides"
        strides = dict(zip([str(axis) for axis in load.axes], load.strides, strict=True))
        if strides.get("d") != 1:
            return f"{name} rows must be contiguous"
        if any(stride % 8 for axis, stride in zip(load.axes, load.strides, strict=True) if axis != "d"):
            return f"{name} rows must be 16-byte aligned"
    mask = attention.mask
    if mask.kind == "typed_where" and not isinstance(mask.causal_offset, int):
        if "attention:mask" not in loads:
            return "a boolean-tensor mask must be bound"
        if not isinstance(mask.false_value, (int, float)):
            return "attention mask lacks a fill value"
    if mask.kind not in {"none", "typed_where", "additive_tensor"}:
        return f"mask {mask.kind} stays on the row body"
    if mask.window_offsets is not None:
        return "windowed masks stay on the row body"
    return None


def _tensor_core_prefill_body(
    program: Any,
    attention: Attention,
    config: BodyConfig,
    *,
    query_length: int,
    kv_length: int,
    score_round: str,
    probability_round: str,
    workers: int | None,
) -> GeneratedAttentionBody:
    """Prefill attention on tensor cores (FlashAttention-2's two-pass form).

    A CTA tile is ``16 W`` query rows of one (batch, head), 16 per compute
    warp. Q, then 64-key tiles of K and V, are staged into XOR-swizzled
    shared memory with ``cp.async`` (``warp_mma.cp_async_16``; rows past the
    sequence zero-filled). S = Q K^T runs on ``mma.sync.m16n8k16``: Q's A
    fragments come from ``ldmatrix.x4`` once per tile, K's B fragments from
    ``ldmatrix.x4`` (two 8-key tiles per load). Each score element takes the
    captured program's hooks in the row body's order (score rounding,
    scale, mask, flex score/mask mods) at its own (row, key). A first pass
    keeps every row's running maximum and exponential sum; the second
    recomputes S, forms ``p = exp(s - m) / l`` (rounded as the captured
    probabilities are, then to the 16-bit MMA operand) in the S accumulator
    registers, which are the A fragments of O += P V, V's B fragments coming
    from ``ldmatrix.x4.trans``. Normalizing before P V keeps eager's
    rounding point; with FP32 probabilities (SDPA) the operand rounding is
    FlashAttention's."""
    reason = _prefill_mma_rejection(program, attention, query_length)
    if reason is not None:
        raise UnsupportedAttentionBody(reason)
    grouping = attention.grouping
    batch, query_heads, group_size, head_dim = (
        grouping.batch, grouping.query_heads, grouping.group_size, grouping.head_dim,
    )
    scale = attention.scale
    loads, output_index = _bindings(program)
    by_id = {load.id: load for load in program.loads}
    element = _MMA_ELEMENTS[by_id["attention:q"].dtype]
    out_element = _MMA_ELEMENTS[program.store.dtype]
    mask = attention.mask
    mask_round = _mask_rounding(score_round)
    out_element = _ELEMENTS.get(program.store.dtype, "cutlass.BFloat16")
    if mask.kind == "additive_tensor":
        if "attention:mask" not in loads:
            raise UnsupportedAttentionBody("additive mask is not bound")
        mask_load = by_id["attention:mask"]
        if mask_load.source_shape is None or len(mask_load.source_shape) != 4:
            raise UnsupportedAttentionBody("additive mask must be four-dimensional")
        head_index = "0" if mask_load.source_shape[1] == 1 else "h"
        mask_code = (
            f"score = (score.to(cutlass.Float32) + (tensor_bindings[{loads['attention:mask']}]"
            f"[b, {head_index}, mask_s, mask_key]).to(cutlass.Float32)){mask_round}"
        )
        causal_stop = ""
    elif mask.kind == "typed_where" and not isinstance(mask.causal_offset, int):
        # A boolean-tensor mask (Hugging Face eager's causal mask): the fill
        # where it is false, read at the element's own (row, key).
        fill = _float_literal(mask.false_value)
        mask_access = _attention_access(by_id["attention:mask"], "h", loads["attention:mask"])
        mask_access = re.sub(r"\bkey\b", "mask_key", re.sub(r"\bs\b", "mask_s", mask_access))
        mask_code = f"score = (score.to(cutlass.Float32) + {fill}){mask_round} if not {mask_access} else score"
        causal_stop = ""
    elif mask.kind == "typed_where":
        fill = _float_literal(mask.false_value)
        mask_code = (
            f"score = (score.to(cutlass.Float32) + {fill}){mask_round} "
            f"if key > s + {mask.causal_offset} else score"
        )
        # Rows row0 .. row0 + BM - 1 see keys up to row0 + BM - 1 + offset.
        causal_stop = f"row0 + cutlass.Int32({mask.causal_offset}) + "
    else:
        mask_code = "pass"
        causal_stop = ""

    threads = config.participants.participating_threads
    warps = threads // 32
    heads_rows = batch * query_heads
    max_warps, key_tile, parts = _prefill_geometry(head_dim)
    reload_query = parts > 1
    compute_warps = min(max_warps, warps)
    available = workers or 132
    # Fewer query rows per tile while the tiles leave half the CTAs idle.
    while (
        compute_warps > 1
        and heads_rows * -(-query_length // (PREFILL_MMA_ROWS * compute_warps)) * 2 <= available
    ):
        compute_warps //= 2
    block_rows = PREFILL_MMA_ROWS * compute_warps
    row_blocks = -(-query_length // block_rows)
    tile_count = heads_rows * row_blocks
    row_chunks = _prefill_row_chunks(head_dim)
    row_bytes = row_chunks * 16
    data_chunks = head_dim // 8
    key_tiles_max = -(-kv_length // key_tile)
    k_offset = block_rows * row_bytes
    v_offset = k_offset + key_tile * row_bytes
    if v_offset + key_tile * row_bytes > config.scratch.size_bytes:
        raise UnsupportedAttentionBody("phase scratch cannot hold the staged Q, K and V tiles")
    ksteps = head_dim // 16
    d_tiles = head_dim // 8
    part_tiles = d_tiles // parts  # 8-dim output tiles per P V part
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1))
    out_4d = output_is_4d(program, attention)

    def row_slice(name: str, head: str, position: str) -> str:
        load = by_id[name]
        indices = []
        for axis in load.axes:
            if isinstance(axis, str):
                indices.append({"k": position, "s": position, "d": "None"}.get(axis, axis))
            elif isinstance(axis, int):
                indices.append(str(axis))
            elif axis.terms[0].modulus == 0:
                indices.append("b")
            else:
                indices.append(head)
        return f"tensor_bindings[{loads[name]}][({', '.join(indices)})]"

    def swizzled(row: str, chunk: str) -> str:
        return f"(({row}) * {row_bytes} + ((({chunk}) ^ (({row}) & 7)) * 16))"

    def stage(name: str, head: str, first: str, rows: int, offset: int, limit: str, indent: str) -> str:
        return (
            f"{indent}for copy in cutlass.range(thread, {rows * data_chunks}, {threads}):\n"
            f"{indent}    copy_row = copy // {data_chunks}\n"
            f"{indent}    copy_chunk = copy % {data_chunks}\n"
            f"{indent}    position = {first} + copy_row\n"
            f"{indent}    valid = position < {limit}\n"
            f"{indent}    if not valid:\n"
            f"{indent}        position = cutlass.Int32(0)\n"
            f"{indent}    cp_async_16(\n"
            f"{indent}        smem + {offset} + {swizzled('copy_row', 'copy_chunk')},\n"
            f"{indent}        ({row_slice(name, head, 'position')}.iterator + copy_chunk * 8).toint(),\n"
            f"{indent}        valid,\n"
            f"{indent}        {element},\n"
            f"{indent}    )\n"
            f"{indent}cute.arch.cp_async_commit_group()\n"
        )

    mods = mod_statements(attention, program, {"bh": "bh", "b": "b", "h": "h", "s": "s", "k": "key"}, "")

    def query_row(ks: int) -> str:
        """This lane's ldmatrix row of Q's 16 x 16 A tile at K step ``ks``."""
        return swizzled(
            f"(warp % {compute_warps}) * {PREFILL_MMA_ROWS} + (mma_j % 2) * 8 + mma_r", f"{2 * ks} + mma_j // 2"
        )

    def scores(indent: str) -> str:
        """S for this warp's 16 rows and the staged key tile, then each
        element through the captured hooks."""
        out = "".join(f"{indent}score_{nt} = accumulator_fragment()\n" for nt in range(key_tile // 8))
        out += f"{indent}key_frag = a_fragment({element})\n"
        for pair, ks in (
            [(pair, ks) for ks in range(ksteps) for pair in range(key_tile // 16)]
            if reload_query
            else [(pair, ks) for pair in range(key_tile // 16) for ks in range(ksteps)]
        ):
            if reload_query and pair == 0:
                out += (
                    f"{indent}ldmatrix_x4(query_frag_0, smem + "
                    f"{query_row(ks)}, False, {element})\n"
                )
            if True:
                out += (
                    f"{indent}ldmatrix_x4(key_frag, smem + {k_offset} + "
                    f"{swizzled(f'{pair * 16} + (mma_j // 2) * 8 + mma_r', f'{2 * ks} + mma_j % 2')}, False, {element})\n"
                    f"{indent}mma_16816(score_{2 * pair}, query_frag_{ks if not reload_query else 0}, "
                    f"cute.make_tensor(key_frag.iterator, cute.make_layout((4, 1, 1))), {element})\n"
                    f"{indent}mma_16816(score_{2 * pair + 1}, query_frag_{ks if not reload_query else 0}, "
                    f"cute.make_tensor(key_frag.iterator + 4, cute.make_layout((4, 1, 1))), {element})\n"
                )
        hooks = textwrap.indent(
            f"score = score{score_round}\n"
            f"score = (score * cutlass.Float32({scale!r})){mask_round}\n"
            f"{mask_code}\n"
            "score = score.to(cutlass.Float32)\n"
            + mods
            + f"if key >= cutlass.Int32({kv_length}):\n"
            "    score = cutlass.Float32(-1.0e30)\n",
            indent,
        )
        # A mask tensor is read at in-bounds (row, key) only: padded rows
        # and keys past the cache clamp (their scores are discarded).
        clamp = (
            f"{indent}mask_s = s\n"
            f"{indent}if mask_s > cutlass.Int32({query_length - 1}):\n"
            f"{indent}    mask_s = cutlass.Int32({query_length - 1})\n"
            f"{indent}mask_key = key\n"
            f"{indent}if mask_key > cutlass.Int32({kv_length - 1}):\n"
            f"{indent}    mask_key = cutlass.Int32({kv_length - 1})\n"
            if "mask_" in mask_code
            else ""
        )
        for nt in range(key_tile // 8):
            for e in range(4):
                out += (
                    f"{indent}s = row0 + warp * {PREFILL_MMA_ROWS} + mma_g + {8 * (e // 2)}\n"
                    f"{indent}key = key0 + {nt * 8 + (e % 2)} + mma_t * 2\n"
                    f"{indent}score = score_{nt}[{e}]\n"
                    + clamp
                    + hooks
                    + f"{indent}score_{nt}[{e}] = score\n"
                )
        return out

    def statistics(indent: str) -> str:
        out = ""
        for nt in range(key_tile // 8):
            for e in range(4):
                half = "hi" if e >= 2 else "lo"
                out += (
                    f"{indent}grown = cute.arch.fmax(maximum_{half}, score_{nt}[{e}], nan=True)\n"
                    f"{indent}total_{half} = total_{half} * cute.exp(maximum_{half} - grown) + cute.exp(score_{nt}[{e}] - grown)\n"
                    f"{indent}maximum_{half} = grown\n"
                )
        return out

    def value_sums(indent: str, part: int = 0) -> str:
        out = f"{indent}probability_frag = a_fragment({element})\n{indent}value_frag = a_fragment({element})\n"
        for kstep in range(key_tile // 16):
            for half_tile, nt in enumerate((2 * kstep, 2 * kstep + 1)):
                for e in range(4):
                    half = "hi" if e >= 2 else "lo"
                    out += (
                        f"{indent}probability = (cute.exp(score_{nt}[{e}] - maximum_{half}) / denominator_{half}){probability_round}\n"
                        f"{indent}probability_frag[{4 * half_tile + e}] = probability.to({element})\n"
                    )
            for local in range(part_tiles // 2):
                pair = part * (part_tiles // 2) + local
                out += (
                    f"{indent}ldmatrix_x4(value_frag, smem + {v_offset} + "
                    f"{swizzled(f'{kstep * 16} + (mma_j % 2) * 8 + mma_r', f'{2 * pair} + mma_j // 2')}, True, {element})\n"
                    f"{indent}mma_16816(output_{2 * local}, probability_frag, "
                    f"cute.make_tensor(value_frag.iterator, cute.make_layout((4, 1, 1))), {element})\n"
                    f"{indent}mma_16816(output_{2 * local + 1}, probability_frag, "
                    f"cute.make_tensor(value_frag.iterator + 4, cute.make_layout((4, 1, 1))), {element})\n"
                )
        return out

    def out_elem(dimension: str) -> str:
        coordinates = "b, h, s" if out_4d else "bh, s"
        return f"tensor_bindings[{output_index}][{coordinates}, {dimension}]"

    def stores(part: int) -> str:
        return "".join(
            f"                s = row0 + warp * {PREFILL_MMA_ROWS} + mma_g + {8 * (e // 2)}\n"
            f"                if s < {query_length}:\n"
            f"                    {out_elem(f'{(part * part_tiles + nt) * 8 + (e % 2)} + mma_t * 2')} = output_{nt}[{e}].to({out_element})\n"
            for nt in range(part_tiles)
            for e in range(4)
        )
    key_stop = (
        f"            key_stop = {causal_stop}cutlass.Int32({block_rows})\n"
        f"            if key_stop > cutlass.Int32({kv_length}):\n"
        f"                key_stop = cutlass.Int32({kv_length})\n"
        if causal_stop
        else f"            key_stop = cutlass.Int32({kv_length})\n"
    )
    query_frags = (
        f"            query_frag_0 = a_fragment({element})\n"
        if reload_query
        else "".join(
            f"            query_frag_{ks} = a_fragment({element})\n"
            f"            ldmatrix_x4(query_frag_{ks}, smem + {query_row(ks)}, False, {element})\n"
            for ks in range(ksteps)
        )
    )
    quad_reduce = "".join(
        f"                other = cute.arch.shuffle_sync_bfly(maximum_{half}, offset={o})\n"
        f"                other_total = cute.arch.shuffle_sync_bfly(total_{half}, offset={o})\n"
        f"                grown = cute.arch.fmax(maximum_{half}, other, nan=True)\n"
        f"                total_{half} = total_{half} * cute.exp(maximum_{half} - grown) + other_total * cute.exp(other - grown)\n"
        f"                maximum_{half} = grown\n"
        for half in ("lo", "hi")
        for o in (1, 2)
    )
    # Pass 2 (per P V part): normalized probabilities times the values.
    pass_two = "".join(
        f"            # Pass 2, dimensions {part * part_tiles * 8} .. {(part + 1) * part_tiles * 8 - 1}.\n"
        + "".join(f"            output_{nt} = accumulator_fragment()\n" for nt in range(part_tiles))
        + "            for key_tile_index in cutlass.range(key_tiles, unroll=1):\n"
        f"                key0 = key_tile_index * {key_tile}\n"
        "                cute.arch.sync_threads()\n"
        + stage("attention:k", "kv_head", "key0", key_tile, k_offset, f"cutlass.Int32({kv_length})", "                ")
        + stage("attention:v", "kv_head", "key0", key_tile, v_offset, f"cutlass.Int32({kv_length})", "                ")
        + "                cute.arch.cp_async_wait_group(0)\n"
        "                cute.arch.sync_threads()\n"
        f"                if warp < {compute_warps}:\n"
        + scores("                    ")
        + value_sums("                    ", part)
        + f"            if warp < {compute_warps}:\n"
        + stores(part)
        for part in range(parts)
    )
    source = f"""import cutlass
import cutlass.cute as cute
from megabake.bodies.cuda.warp_mma import a_fragment, accumulator_fragment, cp_async_16, ldmatrix_x4, mma_16816


@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch: cute.Tensor,
    epilogue,
):
    # Tensor-core prefill: {block_rows} query rows of one head per CTA tile,
    # {compute_warps} compute warps of 16 rows, {key_tile}-key K/V tiles.
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    warp = thread // 32
    lane = thread % 32
    mma_g = lane // 4
    mma_t = lane % 4
    mma_j = lane // 8
    mma_r = lane % 8
    smem = scratch.iterator.toint()
    for tile in cutlass.range(block, {tile_count}, workers):
        bh = tile // {row_blocks}
        row0 = (tile % {row_blocks}) * {block_rows}
        b = bh // {query_heads}
        h = bh % {query_heads}
        kv_head = h // {group_size}
        cute.arch.sync_threads()
{stage("attention:q", "h", "row0", block_rows, 0, f"cutlass.Int32({query_length})", "        ")}        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if True:
{key_stop}            key_tiles = (key_stop + cutlass.Int32({key_tile - 1})) // cutlass.Int32({key_tile})
            # Every warp holds Q fragments (idle warps a compute warp's rows),
            # so they exist before the run-time branches that use them.
{query_frags}            maximum_lo = cutlass.Float32(-1.0e30)
            maximum_hi = cutlass.Float32(-1.0e30)
            total_lo = cutlass.Float32(0.0)
            total_hi = cutlass.Float32(0.0)
            # Pass 1: each row's maximum and exponential sum.
            for key_tile_index in cutlass.range(key_tiles, unroll=1):
                key0 = key_tile_index * {key_tile}
                cute.arch.sync_threads()
{stage("attention:k", "kv_head", "key0", key_tile, k_offset, f"cutlass.Int32({kv_length})", "                ")}                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if warp < {compute_warps}:
{scores("                    ")}{statistics("                    ")}            if warp < {compute_warps}:
{quad_reduce}            denominator_lo = total_lo
            if denominator_lo <= cutlass.Float32(0.0):
                denominator_lo = cutlass.Float32(1.0)
            denominator_hi = total_hi
            if denominator_hi <= cutlass.Float32(0.0):
                denominator_hi = cutlass.Float32(1.0)
{pass_two}"""
    return GeneratedAttentionBody(
        source=source,
        threads_per_cta=threads,
        tile_count=tile_count,
        work_iterator_encoding="one (batch-head, query-row block) per CTA tile",
    )


def _row_body(
    program: Any,
    attention: Attention,
    config: BodyConfig,
    *,
    query_length: int,
    kv_length: int,
    score_round: str,
    probability_round: str,
) -> GeneratedAttentionBody:
    """Each warp owns one query row: lanes split the row's keys for scores,
    then the head dimensions for the value sum, over tiles of
    ``PREFILL_KV_TILE`` keys, so shared scratch holds one tile of scores and
    the query row per warp whatever the key count.

    With rounded probabilities (Hugging Face eager, flex_attention: each
    normalized probability is rounded to BF16 before ``@ value``) a first
    pass computes each lane's running maximum and exponential sum (rescaled
    when its maximum grows) and merges them over the warp; a second pass
    recomputes each tile's scores and sums the rounded normalized
    probabilities times the values. With FP32 probabilities (SDPA) one pass
    keeps the running maximum ``m``, sum ``l`` and value accumulator ``o``
    of the warp and rescales them by ``exp(m_old - m_new)`` per tile
    (online softmax). Scores keep the captured rounding points either way;
    the value sum runs in key order."""
    grouping = attention.grouping
    batch, query_heads, group_size, head_dim = (
        grouping.batch,
        grouping.query_heads,
        grouping.group_size,
        grouping.head_dim,
    )
    scale = attention.scale
    loads, output_index = _bindings(program)
    mask = attention.mask
    # HF eager adds the mask to the BF16 scaled score and keeps BF16.
    mask_round = _mask_rounding(score_round)
    out_element = _ELEMENTS.get(program.store.dtype, "cutlass.BFloat16")
    vlen_bound = "attention:valid_length" in loads and query_length == 1
    key_stop_clamp = ""
    if mask.kind == "additive_tensor":
        if "attention:mask" not in loads:
            raise UnsupportedAttentionBody("additive mask is not bound")
        mask_load = next(load for load in program.loads if load.id == "attention:mask")
        if mask_load.source_shape is None or len(mask_load.source_shape) != 4:
            raise UnsupportedAttentionBody("additive mask must be four-dimensional")
        mask_head_is_broadcast = mask_load.source_shape[1] == 1
        mask_access = (
            f"tensor_bindings[{loads['attention:mask']}][b, 0, s, key]"
            if mask_head_is_broadcast
            else f"tensor_bindings[{loads['attention:mask']}][b, h, s, key]"
        )
        mask_code = f"score = (score.to(cutlass.Float32) + ({mask_access}).to(cutlass.Float32)){mask_round}"
    elif mask.kind == "typed_where":
        causal_offset = mask.causal_offset
        masked_value = mask.false_value
        if not isinstance(masked_value, (int, float)):
            raise UnsupportedAttentionBody("attention mask lacks a fill value")
        fill = _float_literal(masked_value)
        if isinstance(causal_offset, int):
            mask_code = f"score = (score.to(cutlass.Float32) + {fill}){mask_round} if key > s + {causal_offset} else score"
            if causal_offset >= 0:
                # Key 0 stays visible, so the masked keys' exponentials are 0
                # and the loops may stop at the row's last visible key.
                key_stop_clamp = (
                    f"                causal_stop = (s + {causal_offset + 1}).to(cutlass.Int32)\n"
                    "                if key_stop > causal_stop:\n"
                    "                    key_stop = causal_stop\n"
                )
        else:
            if "attention:mask" not in loads:
                raise UnsupportedAttentionBody("typed attention mask is not bound")
            mask_load = next(load for load in program.loads if load.id == "attention:mask")
            mask_access = _attention_access(mask_load, "h", loads["attention:mask"])
            mask_code = f"score = (score.to(cutlass.Float32) + {fill}){mask_round} if not {mask_access} else score"
    elif mask.kind == "none":
        mask_code = "pass"
    elif mask.kind == "stateful_causal" and vlen_bound:
        # The key loops cover the visible keys [key_start, key_stop) only.
        mask_code = "pass"
    else:
        raise UnsupportedAttentionBody("unsupported attention mask hook")

    threads = config.participants.participating_threads
    warps = threads // 32
    tile = row_tile(kv_length)
    if config.scratch.size_bytes < row_scratch_bytes(head_dim, kv_length, warps):
        warps = config.scratch.size_bytes // ((tile + head_dim) * 4)
    if warps < 1:
        raise UnsupportedAttentionBody("attention scratch must hold one score tile per warp")
    row_count = batch * query_heads * query_length
    tile_count = (row_count + warps - 1) // warps
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1))
    q_access = _attention_access(attention.q, "h", loads["attention:q"])
    key_load = next(load for load in program.loads if load.id == "attention:k")
    k_access = _attention_access(key_load, "kv_head", loads["attention:k"])
    value_load = next(load for load in program.loads if load.id == "attention:v")
    out_store_4d = output_is_4d(program, attention)
    window = decode_window(attention) if mask.kind == "stateful_causal" else 0
    if vlen_bound:
        vlen_load = next(load for load in program.loads if load.id == "attention:valid_length")
        vlen_zeros = ", ".join("0" for _ in range(len(vlen_load.axes))) or "0"
        limit_lines = (
            f"    kv_limit = tensor_bindings[{loads['attention:valid_length']}][{vlen_zeros}].to(cutlass.Int32) + cutlass.Int32({mask.valid_length_offset})\n"
            "    if kv_limit < cutlass.Int32(0):\n"
            "        kv_limit = cutlass.Int32(0)\n"
            f"    if kv_limit > cutlass.Int32({kv_length}):\n"
            f"        kv_limit = cutlass.Int32({kv_length})\n"
        )
    else:
        limit_lines = f"    kv_limit = cutlass.Int32({kv_length})\n"
    window_lines = (
        f"                if key_stop > cutlass.Int32({window}):\n"
        f"                    key_start = key_stop - cutlass.Int32({window})\n"
        if window
        else ""
    )
    mods = mod_statements(
        attention, program, {"bh": "bh", "b": "b", "h": "h", "s": "s", "k": "key"}, ""
    )
    dims_per_lane = -(-head_dim // 32)
    dim_tail = head_dim % 32

    def dim(j: int, *, store: bool = False) -> str:
        # A partial last dimension (head_dim not a multiple of 32) reads a
        # wrapped, in-row index so its loads stay in bounds; stores are guarded.
        if dim_tail and j == dims_per_lane - 1 and not store:
            return f"(lane + {32 * j}) % {head_dim}"
        return f"lane + {32 * j}"

    def v_elem(j: int) -> str:
        return _attention_access(value_load, "kv_head", loads["attention:v"], dim(j))

    def out_elem(j: int) -> str:
        coordinates = "b, h, s" if out_store_4d else "bh, s"
        return f"tensor_bindings[{output_index}][{coordinates}, {dim(j, store=True)}]"

    def guarded_store(j: int, value: str, indent: str) -> str:
        if dim_tail and j == dims_per_lane - 1:
            return f"{indent}if lane + {32 * j} < {head_dim}:\n{indent}    {out_elem(j)} = {value}\n"
        return f"{indent}{out_elem(j)} = {value}\n"

    # A key's score, the captured program's rounding points included; the
    # query row is read from this warp's scratch, in the source's d order.
    score_lines = textwrap.indent(
        "score = cutlass.Float32(0.0)\n"
        f"for d in cutlass.range_constexpr({head_dim}):\n"
        f"    score = score + scratch[query_base + d] * {k_access}.to(cutlass.Float32)\n"
        f"score = score{score_round}\n"
        f"score = (score * cutlass.Float32({scale!r})){mask_round}\n"
        f"{mask_code}\n"
        "score = score.to(cutlass.Float32)\n"
        + mods,
        "                    ",
    )
    accumulate = "".join(
        f"                        value_{j} = value_{j} + probability * {v_elem(j)}.to(cutlass.Float32)\n"
        for j in range(dims_per_lane)
    )
    zero_values = "".join(
        f"                value_{j} = cutlass.Float32(0.0)\n" for j in range(dims_per_lane)
    )
    if probability_round:
        statistics = (
            "                lane_maximum = cutlass.Float32(-1.0e30)\n"
            "                lane_total = cutlass.Float32(0.0)\n"
            "                for key in cutlass.range(key_start + lane, key_stop, 32):\n"
            f"{score_lines}"
            "                    grown = cute.arch.fmax(lane_maximum, score, nan=True)\n"
            "                    lane_total = lane_total * cute.exp(lane_maximum - grown) + cute.exp(score - grown)\n"
            "                    lane_maximum = grown\n"
            "                maximum = cute.arch.warp_reduction_max(lane_maximum)\n"
            "                total = cute.arch.warp_reduction_sum(lane_total * cute.exp(lane_maximum - maximum))\n"
            "                denominator = total\n"
            "                if total <= cutlass.Float32(0.0):\n"
            "                    denominator = cutlass.Float32(1.0)\n"
        )
        tiles = (
            f"{zero_values}"
            f"                for tile_start in cutlass.range(key_start, key_stop, {tile}):\n"
            f"                    tile_stop = tile_start + {tile}\n"
            "                    if tile_stop > key_stop:\n"
            "                        tile_stop = key_stop\n"
            "                    for key in cutlass.range(tile_start + lane, tile_stop, 32):\n"
            + textwrap.indent(score_lines, "    ")
            + f"                        scratch[score_base + key - tile_start] = (cute.exp(score - maximum) / denominator){probability_round}\n"
            "                    cute.arch.sync_warp()\n"
            "                    for key in cutlass.range(tile_start, tile_stop):\n"
            "                        probability = scratch[score_base + key - tile_start]\n"
            f"{accumulate}"
            "                    cute.arch.sync_warp()\n"
            + "".join(guarded_store(j, f"value_{j}.to({out_element})", "                ") for j in range(dims_per_lane))
        )
        passes = statistics + tiles
    else:
        rescale = "".join(
            f"                    value_{j} = value_{j} * correction\n" for j in range(dims_per_lane)
        )
        passes = (
            f"{zero_values}"
            "                maximum = cutlass.Float32(-1.0e30)\n"
            "                total = cutlass.Float32(0.0)\n"
            f"                for tile_start in cutlass.range(key_start, key_stop, {tile}):\n"
            f"                    tile_stop = tile_start + {tile}\n"
            "                    if tile_stop > key_stop:\n"
            "                        tile_stop = key_stop\n"
            "                    tile_maximum = cutlass.Float32(-1.0e30)\n"
            "                    for key in cutlass.range(tile_start + lane, tile_stop, 32):\n"
            + textwrap.indent(score_lines, "    ")
            + "                        scratch[score_base + key - tile_start] = score\n"
            "                        tile_maximum = cute.arch.fmax(tile_maximum, score, nan=True)\n"
            "                    grown = cute.arch.fmax(maximum, cute.arch.warp_reduction_max(tile_maximum), nan=True)\n"
            "                    correction = cute.exp(maximum - grown)\n"
            "                    maximum = grown\n"
            "                    cute.arch.sync_warp()\n"
            "                    tile_total = cutlass.Float32(0.0)\n"
            "                    for key in cutlass.range(tile_start + lane, tile_stop, 32):\n"
            "                        probability = cute.exp(scratch[score_base + key - tile_start] - maximum)\n"
            "                        scratch[score_base + key - tile_start] = probability\n"
            "                        tile_total = tile_total + probability\n"
            "                    total = total * correction + cute.arch.warp_reduction_sum(tile_total)\n"
            f"{rescale}"
            "                    cute.arch.sync_warp()\n"
            "                    for key in cutlass.range(tile_start, tile_stop):\n"
            "                        probability = scratch[score_base + key - tile_start]\n"
            f"{accumulate}"
            "                    cute.arch.sync_warp()\n"
            "                denominator = total\n"
            "                if total <= cutlass.Float32(0.0):\n"
            "                    denominator = cutlass.Float32(1.0)\n"
            + "".join(
                guarded_store(j, f"(value_{j} / denominator).to({out_element})", "                ")
                for j in range(dims_per_lane)
            )
        )
    source = f"""import cutlass
import cutlass.cute as cute


@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch: cute.Tensor,
    epilogue,
):
    # Each CTA tile covers {warps} query rows, one per warp: lanes split the
    # keys for scores and the head dimensions for the value sum, one tile of
    # {tile} keys at a time; the tile's scores and the query row stay in that
    # warp's scratch slice. Rounding points match the captured program.
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    warp = thread // 32
    lane = thread % 32
    row_count = {row_count}
{limit_lines}    for tile in cutlass.range(block, cute.size(work_iterator), workers):
        row = work_iterator[tile] * {warps} + warp
        if warp < {warps}:
            if row < row_count:
                bh = row // {query_length}
                s = row % {query_length}
                b = bh // {query_heads}
                h = bh % {query_heads}
                kv_head = h // {group_size}
                score_base = warp * {tile}
                query_base = {warps * tile} + warp * {head_dim}
                for d in cutlass.range(lane, {head_dim}, 32):
                    scratch[query_base + d] = {q_access}.to(cutlass.Float32)
                cute.arch.sync_warp()
                key_start = cutlass.Int32(0)
                key_stop = kv_limit
{key_stop_clamp}{window_lines}{passes}                cute.arch.sync_warp()
"""
    return GeneratedAttentionBody(
        source=source,
        threads_per_cta=threads,
        tile_count=tile_count,
        work_iterator_encoding="one query-row block base per CTA tile",
    )


class _PrologueEmitter:
    """Statements evaluating a prologue's stages inside the decode body.

    A stage is evaluated where its result is read: a load of an earlier
    stage becomes that stage's expression at the coordinates the load
    addresses (storage offset, then the stage's dense axes), zero where the
    load is out of bounds, and rounded as the stage stores. A reduction stage
    reads its row's statistic from ``stats``."""

    def __init__(self, prologue: Prologue, program: Any, name: str) -> None:
        self.stats: dict[int, str] = {}
        self.prologue = prologue
        indices, _ = _bindings(program)
        self.bindings = {
            load.value_id: indices[load.id]
            for load in program.loads
            if load.id != "attention:write_pos"
        }
        self.name = name
        self.count = 0

    def fresh(self) -> str:
        self.count += 1
        return f"{self.name}_{self.count}"

    def unravel(
        self, element: str, stage: int, lines: list[str], indent: str
    ) -> dict[str, str]:
        from ...ops.attention import dense_axes, output_axes

        program = self.prologue.stages[stage].program
        axes = dense_axes(program.store)
        assert axes is not None
        coordinates = {}
        for axis, (stride, size) in zip(output_axes(program), axes):
            if not stride:
                coordinates[axis] = "0"
                continue
            name = self.fresh()
            lines.append(f"{indent}{name} = {element} // {stride} % {size}\n")
            coordinates[axis] = name
        return coordinates

    def operand(
        self, b: str, head: str, d: str, lines: list[str], indent: str
    ) -> dict[str, str]:
        """Coordinates of the last stage at operand element (b, 0, head, d) for
        BSHD or (b, head, 0, d) for BHSD."""
        op_axes = self.prologue.operand.axes
        coords = (
            (b, head, "0", d)
            if len(op_axes) == 4 and op_axes[2] in {0, "s", "k"}
            else (b, "0", head, d)
        )
        terms = [
            f"({value}) * {stride}"
            for value, stride in zip(coords, self.prologue.operand.strides)
            if stride and value != "0"
        ]
        element = self.fresh()
        lines.append(f"{indent}{element} = {' + '.join([str(self.prologue.offset), *terms])}\n")
        return self.unravel(element, len(self.prologue.stages) - 1, lines, indent)

    def translate(
        self, stage: int, load: Any, coordinates: Mapping[str, str], lines: list[str], indent: str
    ) -> tuple[dict[str, str], str | None]:
        """Coordinates of the stage ``load`` reads, and its bounds condition."""
        from .generic import _axis_code

        current = self.prologue.stages[stage]
        values = [_axis_code(axis, coordinates, ()) for axis in load.axes]
        bounds = [
            f"0 <= ({value}) < {size}"
            for axis, value, size in zip(load.axes, values, load.source_shape)
            if not isinstance(axis, int)
        ]
        terms = [f"({value}) * {stride}" for value, stride in zip(values, load.strides) if stride]
        element = " + ".join([str(current.offsets[load.id]), *terms])
        condition = " and ".join(bounds) or None
        name = self.fresh()
        # Out of bounds reads element 0, so the inner loads stay in range.
        lines.append(
            f"{indent}{name} = {element}\n"
            if condition is None
            else f"{indent}{name} = ({element}) if ({condition}) else 0\n"
        )
        return self.unravel(name, current.inputs[load.id], lines, indent), condition

    def evaluate(
        self,
        stage: int,
        expression: Any,
        coordinates: Mapping[str, str],
        accumulator: str | None,
        lines: list[str],
        indent: str,
        dtype: str | None,
    ) -> str:
        """A variable holding ``expression`` of ``stage`` at ``coordinates``
        (``accumulator`` names the reduction's statistic or running sum),
        cast to ``dtype`` when given."""
        from ...ir import IndexedLoad
        from .generic import _HOISTED_LOADS, _cast_expression, _cutlass_type, _emit_expression, _load_access

        current = self.prologue.stages[stage]
        program = current.program
        expression = _accumulator_as_load(expression)
        referenced = _referenced_loads(expression)
        loads = (
            *program.loads,
            IndexedLoad("prologue:accumulator", "", (), (), program.accumulator_dtype or "torch.float32"),
        )
        indices = {load.id: index for index, load in enumerate(loads)}
        hoisted: dict[str, str] = {}
        for load in program.loads:
            if load.id not in referenced:
                continue
            name = self.fresh()
            if load.id in current.inputs:
                inner_coordinates, condition = self.translate(stage, load, coordinates, lines, indent)
                inner_program = self.prologue.stages[current.inputs[load.id]].program
                inner = self.evaluate(
                    current.inputs[load.id],
                    inner_program.post if inner_program.reduction_axes else inner_program.combine,
                    inner_coordinates,
                    self.stats.get(current.inputs[load.id]),
                    lines,
                    indent,
                    inner_program.store.dtype,
                )
                lines.append(
                    f"{indent}{name} = {inner}\n"
                    if condition is None
                    else f"{indent}{name} = {inner} if ({condition}) else {_cutlass_type(load.dtype)}(0)\n"
                )
            else:
                access = _load_access(load, self.bindings[load.value_id], program.loads, coordinates)
                lines.append(f"{indent}{name} = {access.code}\n")
            hoisted[load.id] = name
        if accumulator is not None:
            hoisted["prologue:accumulator"] = accumulator
        token = _HOISTED_LOADS.set(hoisted)
        try:
            value = _emit_expression(expression, indices, coordinates, loads)
        finally:
            _HOISTED_LOADS.reset(token)
        if dtype is not None:
            value = _cast_expression(value, dtype)
        name = self.fresh()
        lines.append(f"{indent}{name} = {value.code}\n")
        return name


def _accumulator_as_load(expression: Any) -> Any:
    from ...ir import Accumulator, Binary, Cast, Load, Unary, Where

    if isinstance(expression, Accumulator):
        return Load("prologue:accumulator", expression.dtype)
    if isinstance(expression, Binary):
        return replace(
            expression, lhs=_accumulator_as_load(expression.lhs), rhs=_accumulator_as_load(expression.rhs)
        )
    if isinstance(expression, (Unary, Cast)):
        return replace(expression, operand=_accumulator_as_load(expression.operand))
    if isinstance(expression, Where):
        return replace(
            expression,
            condition=_accumulator_as_load(expression.condition),
            true_value=_accumulator_as_load(expression.true_value),
            false_value=_accumulator_as_load(expression.false_value),
        )
    return expression


def _referenced_loads(expression: Any) -> set[str]:
    from ...ir import Binary, Cast, Load, Unary, Where

    if isinstance(expression, Load):
        return {expression.load_id}
    if isinstance(expression, Binary):
        return _referenced_loads(expression.lhs) | _referenced_loads(expression.rhs)
    if isinstance(expression, (Unary, Cast)):
        return _referenced_loads(expression.operand)
    if isinstance(expression, Where):
        return (
            _referenced_loads(expression.condition)
            | _referenced_loads(expression.true_value)
            | _referenced_loads(expression.false_value)
        )
    return set()


def _prologue_staging(
    targets: Sequence[tuple[str, Prologue, str, str, int]],
    program: Any,
    batch: int,
    head_dim: int,
    threads: int,
    warps: int,
    partial_base: int,
) -> str:
    """Staging lines for ``targets`` (name, prologue, head expression, FP32
    shared-scratch row offset expression, heads of that operand): first each
    reduction stage's statistic for the head's row, summed by the whole CTA
    (per-warp partials at ``partial_base``, combined in warp order, so every
    CTA computing a row gets the same value), then each operand row."""
    from ...ops.attention import reduction_witnesses, row_axes, output_axes

    indent = "            "
    inner = indent + "    "
    lines: list[str] = []
    emitters = []
    tasks: list[tuple[_PrologueEmitter, int, str, dict[str, str]]] = []
    for name, prologue, head, _, heads in targets:
        emitter = _PrologueEmitter(prologue, program, name)
        emitters.append(emitter)
        witnesses = reduction_witnesses(prologue, heads, batch, head_dim)
        if witnesses is None:
            raise UnsupportedAttentionBody("a prologue reduction reads several rows per head")
        for stage, (d, path) in sorted(witnesses.items()):
            # The head's row: follow the witness path at head dimension d.
            coordinates = emitter.operand("b", head, str(d), lines, indent)
            current = len(prologue.stages) - 1
            for load_id in path:
                load = next(item for item in prologue.stages[current].program.loads if item.id == load_id)
                coordinates, _ = emitter.translate(current, load, coordinates, lines, indent)
                current = prologue.stages[current].inputs[load_id]
            assert current == stage
            reduction = prologue.stages[stage].program
            rows = row_axes(reduction)
            row = {axis: (coordinates[axis] if axis in rows else "0") for axis in output_axes(reduction)}
            tasks.append((emitter, stage, f"{name}_stat_{stage}", row))
    if len(tasks) > head_dim:
        raise UnsupportedAttentionBody("too many prologue statistics for the warp scratch")
    if tasks:
        for task, (emitter, stage, stat, row) in enumerate(tasks):
            reduction = emitter.prologue.stages[stage].program
            axis = reduction.reduction_axes[0]
            width = next(domain.size for domain in reduction.iteration_domains if domain.axis == axis)
            init = reduction.init.value if reduction.init is not None else 0
            lines.append(f"{indent}{stat} = cutlass.Float32({float(init)!r})\n")
            lines.append(f"{indent}for {stat}_r in cutlass.range(thread, {width}, {threads}):\n")
            body: list[str] = []
            value = emitter.evaluate(
                stage, reduction.combine, {**row, axis: f"{stat}_r"}, stat, body, inner, "torch.float32"
            )
            lines.extend(body)
            lines.append(f"{inner}{stat} = {value}\n")
            for offset in (16, 8, 4, 2, 1):
                lines.append(f"{indent}{stat} = {stat} + cute.arch.shuffle_sync_bfly({stat}, offset={offset})\n")
        lines.append(f"{indent}if lane == 0:\n")
        for task, (_, _, stat, _) in enumerate(tasks):
            lines.append(f"{inner}scratch[{partial_base} + warp * {len(tasks)} + {task}] = {stat}\n")
        lines.append(f"{indent}cute.arch.sync_threads()\n")
        for task, (emitter, stage, stat, _) in enumerate(tasks):
            lines.append(f"{indent}{stat} = scratch[{partial_base + task}]\n")
            lines.append(f"{indent}for {stat}_w in cutlass.range_constexpr(1, {warps}):\n")
            lines.append(f"{inner}{stat} = {stat} + scratch[{partial_base} + {stat}_w * {len(tasks)} + {task}]\n")
            emitter.stats[stage] = stat
    for emitter, (name, prologue, head, target, _) in zip(emitters, targets):
        lines.append(f"{indent}for d in cutlass.range(thread, {head_dim}, {threads}):\n")
        last = len(prologue.stages) - 1
        program = prologue.stages[last].program
        coordinates = emitter.operand("b", head, "d", lines, inner)
        value = emitter.evaluate(
            last,
            program.post if program.reduction_axes else program.combine,
            coordinates,
            emitter.stats.get(last),
            lines,
            inner,
            program.store.dtype,
        )
        lines.append(f"{inner}scratch[{target} + d] = ({value}).to(cutlass.Float32)\n")
    return "".join(lines)


@cache
def decode_split_steps(
    rows: int,
    workers: int,
    heads: int,
    head_dim: int,
    kv_length: int,
    rates: DecodeRates | None = None,
) -> tuple[tuple[int, int], ...]:
    """(first visible key count, chunks in use) steps of the split cost model:
    for each key count the chunk count with the least modeled interval time,
    never decreasing as keys grow. Empty means one chunk at every length.

    c chunks of ceil(K / c) keys leave none empty when (c - 1)**2 < K, and K
    only grows within a step, so a step to c starts past (c - 1)**2 keys. An
    empty last chunk would take the new key a second time (X2a: Gemma-3 at
    143 keys in 14 chunks); recomputing the chunk count on the device instead
    cost ~0.8 µs per layer."""
    return _decode_split_steps(rows, workers, heads, head_dim, kv_length, rates or default_decode_rates())


def _split_seconds(
    rows: int, workers: int, heads: int, head_dim: int, keys: int, chunks: int, rates: DecodeRates
) -> float:
    """Modeled interval time of ``rows`` items of ``heads`` query heads each,
    with ``keys`` visible keys split into ``chunks``."""
    passes = -(-rows * chunks // workers)
    work = max(rates.item_min_work_s, rates.key_seconds(heads, head_dim) * -(-keys // chunks))
    exchange = (
        rates.exchange_s + chunks * (rates.merge_head_s * heads + rates.merge_dim_s * head_dim)
        if chunks > 1
        else 0.0
    )
    return passes * (rates.item_fixed_s + work + exchange) + (passes - 1) * rates.pass_s


@cache
def _decode_split_steps(
    rows: int, workers: int, heads: int, head_dim: int, kv_length: int, rates: DecodeRates
) -> tuple[tuple[int, int], ...]:
    limit = min(DECODE_MAX_CHUNKS, workers) if DECODE_MAX_CHUNKS else workers
    if _FORCE_CHUNKS:
        forced = min(_FORCE_CHUNKS, limit)
        return tuple(((count - 1) ** 2 + 1, count) for count in range(2, forced + 1))
    steps: list[tuple[int, int]] = []
    current = 1
    for keys in range(1, kv_length + 1):
        allowed = [chunks for chunks in range(1, limit + 1) if chunks == 1 or (chunks - 1) ** 2 < keys]
        best = min(
            allowed,
            key=lambda chunks: (_split_seconds(rows, workers, heads, head_dim, keys, chunks, rates), chunks),
        )
        if best > current:
            steps.append((keys, best))
            current = best
    return tuple(steps)


def _chunks_at(steps: tuple[tuple[int, int], ...], keys: int) -> int:
    return max((count for first, count in steps if keys >= first), default=1)


@cache
def decode_packed_from(
    batch: int,
    kv_heads: int,
    group_size: int,
    head_dim: int,
    workers: int,
    kv_length: int,
    rates: DecodeRates | None = None,
) -> int:
    """The visible key count from which a row packs the query heads of its KV
    group (``decode_packed_heads``) instead of taking one head.

    Packing reads each key and value once for the group but leaves a quarter
    of the items (for a group of four), so it pays once the unpacked items
    take more passes over the CTAs than the packed ones, or once the keys
    dominate the item cost. Both variants are modeled with their own split
    steps, and the packed one is taken from the smallest key count above
    which it is modeled faster at every count up to ``kv_length``; ties keep
    one head per row. kv_length + 1 means never.

    Measured on Llama-3.2-1B, 132-SM H200 (Nsight, 2026-11-25): at batch 64
    and 16 keys packing took the kernel 2,736 -> 2,338 us, and at batch 1 and
    512 keys one head per row took it 1,121 -> 1,072 us; the fixed threshold
    this replaces (128 keys per packed head) was wrong both ways."""
    packed = decode_packed_heads(group_size, head_dim)
    if packed == 1:
        return kv_length + 1
    if packed > 1 and kv_length < DECODE_STAGED_MIN_KEYS and batch * kv_heads < workers and batch * kv_heads * group_size > workers:
        return 1
    rates = rates or default_decode_rates()
    rows = batch * kv_heads * group_size
    one_steps = _decode_split_steps(rows, workers, 1, head_dim, kv_length, rates)
    packed_steps = _decode_split_steps(rows // packed, workers, packed, head_dim, kv_length, rates)
    first = kv_length + 1
    for keys in range(kv_length, 0, -1):
        one = _split_seconds(rows, workers, 1, head_dim, keys, _chunks_at(one_steps, keys), rates)
        grouped = _split_seconds(
            rows // packed, workers, packed, head_dim, keys, _chunks_at(packed_steps, keys), rates
        )
        if grouped >= one:
            break
        first = keys
    return first


@dataclass(frozen=True)
class RowSplit:
    rows: int  # query rows (items before splitting)
    chunks: int  # chunks each row's keys are split into
    heads: int  # query heads one row packs
    head_dim: int


def decode_row_split(config: BodyConfig, workers: int, keys: int) -> RowSplit:
    """How an attention body divides its work with ``keys`` visible keys on
    ``workers`` CTAs: what the kernel does at run time, for the cost model."""
    attention = config.semantic.semantics
    grouping = attention.grouping
    rows = grouping.batch * grouping.query_heads
    if config.name != "attention_stateful_decode_rows" or not split_decode_head_dim(grouping.head_dim):
        return RowSplit(rows, 1, 1, grouping.head_dim)
    visible = max(1, min(keys, decode_window(attention) or keys))
    packed = decode_packed_heads(grouping.group_size, grouping.head_dim)
    rates = decode_rates_of(config)
    packs = visible >= decode_packed_from(
        grouping.batch, grouping.kv_heads, grouping.group_size, grouping.head_dim, workers, visible, rates
    )
    heads = packed if packs else 1
    rows //= heads
    steps = decode_split_steps(rows, workers, heads, grouping.head_dim, visible, rates)
    return RowSplit(rows, _chunks_at(steps, visible), heads, grouping.head_dim)


@cache
def _modeled_capacity(steps: tuple[tuple[int, int], ...], kv_length: int) -> int:
    capacity, in_use, index = 1, 1, 0
    for keys in range(1, kv_length + 1):
        while index < len(steps) and keys >= steps[index][0]:
            in_use = steps[index][1]
            index += 1
        capacity = max(capacity, -(-keys // in_use))
    return capacity


@dataclass(frozen=True)
class _DecodeScratch:
    """Shared-scratch layout of the split-context decode body, in FP32
    elements: a flag slot per warp, one head's warp value partials (which
    hold every head's per-warp statistics before the value sum), the group's
    query rows, the computed new-key row, each head's row maximum and
    denominator, then the chunk's scores. Per warp it takes one statistic and
    a head-dim row, as codegen assumes when it widens the body to the CTA."""

    warps: int
    groups: int
    head_dim: int

    @property
    def values(self) -> int:
        return self.warps

    @property
    def query_rows(self) -> int:
        return self.values + self.warps * self.head_dim

    @property
    def key_row(self) -> int:
        return self.query_rows + self.groups * self.head_dim

    @property
    def row_stats(self) -> int:
        return self.key_row + self.head_dim

    @property
    def scores(self) -> int:
        return self.row_stats + 2 * self.groups

    def bytes(self, chunk_keys: int = 0) -> int:
        return (self.scores + self.groups * chunk_keys) * 4


def decode_packed_heads(group_size: int, head_dim: int) -> int:
    """Query heads one item serves at long contexts: the largest divisor of the
    KV group whose query rows fit in DECODE_PACKED_FLOATS. Wider items keep
    more FP32 accumulators live than registers hold.

    Rows wider than DECODE_PACKED_HEAD_DIM already keep a whole FP32 key row
    per thread, and a second variant pushes the whole kernel into spills:
    Qwen3.5-0.8B decode ran +1.4% at short contexts with it, so those models
    keep one query head per row until per-role register budgets (step R1)."""
    if head_dim > DECODE_PACKED_HEAD_DIM:
        return 1
    return max(
        heads
        for heads in range(1, group_size + 1)
        if group_size % heads == 0 and heads * head_dim <= DECODE_PACKED_FLOATS
    )


def decode_scratch_bytes(
    head_grouping: HeadGrouping,
    kv_length: int,
    threads: int,
    workers: int,
    rates: DecodeRates | None = None,
) -> int:
    """Shared scratch the split-context decode body needs to keep a chunk's
    scores in shared memory when ``workers`` CTAs run it."""
    full = _decode_unit_scratch_bytes(head_grouping, kv_length, threads, workers, rates, scores=True)
    units = decode_item_units(
        head_grouping.batch, head_grouping.kv_heads, head_grouping.group_size,
        head_grouping.head_dim, threads, workers, kv_length, rates,
    )
    if units == 1:
        return full
    # decode_item_units only splits a CTA when every unit's chunk scores fit;
    # each unit's slice is rounded up to the 16 bytes the body aligns it to.
    return max(full, units * _unit_slice_bytes(head_grouping, kv_length, threads // units, workers * units, rates))


def _unit_slice_bytes(
    head_grouping: HeadGrouping, kv_length: int, threads: int, workers: int, rates: DecodeRates | None
) -> int:
    return -(-_decode_unit_scratch_bytes(head_grouping, kv_length, threads, workers, rates, scores=True) // 16) * 16


def _decode_unit_scratch_bytes(
    head_grouping: HeadGrouping,
    kv_length: int,
    threads: int,
    workers: int,
    rates: DecodeRates | None,
    *,
    scores: bool,
) -> int:
    packed = decode_packed_heads(head_grouping.group_size, head_grouping.head_dim)
    sizes = []
    for heads in dict.fromkeys((1, packed)):
        rows = head_grouping.batch * head_grouping.query_heads // heads
        layout = _DecodeScratch(threads // 32, heads, head_grouping.head_dim)
        steps = decode_split_steps(rows, workers, heads, head_grouping.head_dim, kv_length, rates)
        sizes.append(layout.bytes(_modeled_capacity(steps, kv_length) if scores else 0))
    return max(sizes)


# Items one CTA runs at a time in the split-context decode body. A CTA-wide
# item spends most of a short-context round on latency (staging, statistics
# and value syncs: ~3.3-4.2 us per round on Llama-3.2-1B, 2026-11-25), so
# with enough items the CTA splits into units of DECODE_UNIT_MIN_THREADS or
# more threads that each run their own item, synchronized by named barriers
# (ids DECODE_UNIT_BARRIER and up; the GEMM uses 1-2, the producer 7).
DECODE_MAX_UNITS = 8
DECODE_UNIT_MIN_THREADS = 32
# The widest CTA a decode attention config is sized for (codegen widens a
# body to the launch's CTA: 256 or 384 threads today).
DECODE_WIDEST_CTA = 512
DECODE_UNIT_BARRIER = 8
# All units' scratch must stay within this to keep chunk scores in shared memory.
DECODE_UNIT_SCRATCH_BYTES = 32 * 1024


@cache
def decode_item_units(
    batch: int,
    kv_heads: int,
    group_size: int,
    head_dim: int,
    threads: int,
    workers: int,
    kv_length: int,
    rates: DecodeRates | None = None,
) -> int:
    """How many independent items a CTA runs at once: the most units (a
    power of two up to DECODE_MAX_UNITS, each of at least
    DECODE_UNIT_MIN_THREADS threads and whole key-lane groups) such that the
    items of the shortest-context variant still fill three quarters of the
    units of every CTA. Units only pay when there are more items than CTAs;
    with fewer, units would put several items on one SM while others idle."""
    packed = decode_packed_heads(group_size, head_dim)
    first = decode_packed_from(batch, kv_heads, group_size, head_dim, workers, kv_length, rates)
    rows = batch * kv_heads * group_size // (packed if first <= 1 else 1)
    key_lanes = 1 << max(0, (head_dim // 8 - 1).bit_length())
    units = 1
    candidate = 2
    while candidate <= DECODE_MAX_UNITS:
        unit_threads = threads // candidate
        if (
            threads % candidate
            or unit_threads < DECODE_UNIT_MIN_THREADS
            or unit_threads % 32
            or unit_threads % key_lanes
            or rows <= workers
            or (4 * rows < 3 * candidate * workers and (candidate // 2) * workers >= rows)
            # Every unit keeps its chunk scores in shared memory: with scores
            # in phase scratch (L2) instead, 4 units at 2,048 keys ran Llama-1B
            # batch-64 decode 4,638 -> 4,763 us (Nsight, 2026-11-25).
            or candidate * _unit_slice_bytes(
                HeadGrouping(batch, kv_heads * group_size, kv_heads, head_dim),
                kv_length, unit_threads, workers * candidate, rates,
            ) > DECODE_UNIT_SCRATCH_BYTES
        ):
            break
        units = candidate
        candidate *= 2
    return units


@dataclass(frozen=True)
class _DecodeVariant:
    block: str
    tile_count: int
    phase_floats: int
    phase_counters: int
    # Whether the block stages rows when the kernel lends the memory.
    staged: bool = False


def _split_decode_attention_body(
    program: Any,
    loads: Mapping[str, int],
    batch: int,
    kv_heads: int,
    group_size: int,
    head_dim: int,
    kv_length: int,
    scale: float,
    threads: int,
    workers: int,
    scratch_bytes: int = 0,
    prologues: Mapping[str, Prologue] | None = None,
    window: int = 0,
    attention: Attention | None = None,
    rates: DecodeRates | None = None,
    publish_heads: bool = False,
    valid_length_offset: int = 0,
    round_scores: bool = True,
    round_probabilities: bool = True,
    kv_write: tuple[str, int] | None = None,
    allow_staging: bool = True,
    turnstile_wait: bool = False,
) -> GeneratedAttentionBody:
    """One-token decode with each row's visible keys split into chunks that
    run on different CTAs (flash decoding), keeping the captured rounding
    points: scores and normalized probabilities rounded to BF16 (or kept in
    FP32 without ``round_scores`` / ``round_probabilities``), FP32 softmax
    statistics, and an FP32 value sum.

    A row is one query head where spreading heads over CTAs pays more than
    sharing their key and value reads; from ``decode_packed_from`` visible
    keys (a cost-model choice per batch, shape and SM count) a row is the
    query heads of a KV group that ``decode_packed_heads`` packs together, so
    each cached key and value is read once for all of them (see
    _decode_variant). Every CTA reads the same valid length, so all take the
    same variant; the variants share scratch and counters.

    The visible keys are the last ``window`` keys when ``window`` is set
    (sliding-window attention over a linear cache), else all of them; the
    ``attention``'s flex ``score_mod`` and ``mask_mod`` apply to each scaled
    score (``mod_statements``).

    ``kv_write`` is the load and offset of the slot that the new key and
    value (``attention:new_k`` / ``new_v``, or the key's prologue) are
    written to before any key is read: absorbed K/V scatters
    (_decode_variant's write pass).
    """
    length_index = loads["attention:valid_length"]
    _, output_index = _bindings(program)
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1))
    packed = decode_packed_heads(group_size, head_dim)
    visible_limit = min(kv_length, window) if window else kv_length
    packed_from = decode_packed_from(batch, kv_heads, group_size, head_dim, workers, visible_limit, rates)
    # Only the variants some visible key count reaches are compiled: each one
    # adds to the whole kernel's register allocation.
    reached = tuple(
        heads
        for heads, used in ((1, packed_from > 1), (packed, packed_from <= visible_limit))
        if used
    )
    # Independent items per CTA (decode_item_units), fewer if the scratch the
    # config was given cannot hold every unit's statistics and query rows.
    units = decode_item_units(batch, kv_heads, group_size, head_dim, threads, workers, visible_limit, rates)
    while units > 1 and any(
        _DecodeScratch(threads // units // 32, heads, head_dim).bytes() > scratch_bytes // units // 16 * 16
        for heads in reached
    ):
        units //= 2
    unit_threads, unit_workers = threads // units, workers * units
    unit_scratch = scratch_bytes // units // 16 * 16
    from .runtime_ops import attention_staged_enabled

    fast_short_eligible = (
        os.environ.get("MEGABAKE_ATTN_FAST_SHORT", "1") == "1"
        and allow_staging
        and attention_staged_enabled()
        and batch == 1
        and kv_write is not None
        and units == 1
        and threads == 256
        and window == 0
        and head_dim in {64, 128}
        and (attention is None or (attention.score_mod_expr is None and attention.mask_mod_expr is None))
        and scratch_bytes >= (512 + 8 * head_dim) * 4
        and bool(prologues)
        and "attention:q" in (prologues or {})
        and "attention:new_k" in (prologues or {})
        and "attention:new_v" in loads
    )
    kv_group_unit_bytes = -(-_DecodeScratch(1, 1, head_dim).bytes(visible_limit) // 16) * 16
    kv_group_units = (
        units == 1
        and not fast_short_eligible
        and visible_limit < DECODE_STAGED_MIN_KEYS
        and batch * kv_heads < workers
        and group_size > 1
        and threads >= group_size * 32
        and group_size * kv_group_unit_bytes <= scratch_bytes
    )
    if kv_group_units:
        reached = (1,)
        unit_threads = 32
        unit_workers = workers * group_size
        unit_scratch = kv_group_unit_bytes
    single_warp_cta = (
        units == 1
        and not fast_short_eligible
        and not kv_group_units
        and threads > 32
        and visible_limit < DECODE_STAGED_MIN_KEYS
        and batch * kv_heads < workers
        and reached == (1,)
    )
    if single_warp_cta:
        unit_threads = 32

    variants = [
        _decode_variant(
            program, loads, batch, kv_heads, group_size, head_dim, kv_length, scale,
            unit_threads, unit_workers, unit_scratch, prologues or {}, heads,
            window, attention, rates, publish_heads,
            # One item per CTA: a unit's slice of the staging memory and
            # its smaller thread count are not modeled.
            allow_staging
            and attention_staged_enabled()
            and units == 1
            and not kv_group_units
            and not single_warp_cta,
            round_scores=round_scores,
            round_probabilities=round_probabilities,
            kv_write=kv_write is not None,
        )
        for heads in dict.fromkeys(reached)
    ]
    staged = any(variant.staged for variant in variants)
    if units > 1:
        variants = [replace(variant, block=_unit_block(variant.block, unit_threads)) for variant in variants]
    elif kv_group_units:
        variants = [
            replace(
                variant,
                tile_count=batch * kv_heads,
                block=f"    if unit < cutlass.Int32({group_size}):\n"
                + textwrap.indent(_unit_block(variant.block, 32), "    "),
            )
            for variant in variants
        ]
    elif single_warp_cta:
        variants = [
            replace(
                variant,
                block="    if warp == 0:\n"
                + textwrap.indent(
                    variant.block.replace("cute.arch.sync_threads()", "cute.arch.sync_warp()"),
                    "    ",
                ),
            )
            for variant in variants
        ]
    window_lines = (
        f"    if keys > cutlass.Int32({window}):\n        first = keys - cutlass.Int32({window})\n"
        if window
        else ""
    )
    blocks = variants[0].block
    if len(variants) == 2:
        blocks = (
            f"    if visible < cutlass.Int32({packed_from}):\n"
            + textwrap.indent(variants[0].block, "    ")
            + "    else:\n"
            + textwrap.indent(variants[1].block, "    ")
        )
    # Staged rows: the kernel appends its lent memory's pointer to the
    # epilogue argument; the stages are its size over a tile's bytes.
    staged_bytes = DECODE_STAGED_KEYS * head_dim * 2
    staged_when = f"cutlass.const_expr({ATTENTION_STAGING_SYMBOL} // {staged_bytes} >= {DECODE_STAGED_MIN})"
    staging_lines = (
        f"    staged_stages = min({DECODE_STAGED_MAX}, {ATTENTION_STAGING_SYMBOL} // {staged_bytes})\n"
        "    staging = cutlass.Int32(0)\n"
        f"    if {staged_when}:\n"
        "        staging = staging_memory.toint()\n"
        # The previous GEMM phase's TMA writes and WGMMA reads of this
        # memory (async proxy) come before this body's copies and reads.
        '        cute.arch.fence_proxy("async.shared", space="cta")\n'
        if staged
        else ""
    )
    staging_done = (
        f"    if {staged_when}:\n"
        # The next GEMM phase's TMA loads (async proxy) reuse the memory.
        '        cute.arch.fence_proxy("async.shared", space="cta")\n'
        if staged
        else ""
    )
    kv_group_preamble = (
        f"    unit = thread // 32\n"
        f"    thread = thread % 32\n"
        f"    block = block * cutlass.Int32({group_size}) + unit\n"
        f"    workers = workers * cutlass.Int32({group_size})\n"
        f"    unit_scratch_base = unit * {unit_scratch // 4}\n"
        if kv_group_units
        else ""
    )
    # Short-context B=1 pre-turnstile fast path:
    # - Idle CTAs (block >= query_heads, e.g. 100 free o_proj CTAs) exit
    #   immediately with ZERO turnstile wait and ZERO sync_threads, so o_proj
    #   streams 100% of W_o concurrently with QKV and Attention.
    # - Active Attention CTAs (block < query_heads) issue 128-bit cp.async to
    #   stream historical K[0..keys-2] and V[0..keys-2] into SMEM staging
    #   BEFORE waiting on QKV's turnstile, then fuse 128-bit vectorized
    #   Q/K-RoPE + single-CTA-per-KV-head cache scatter + SMEM-only Q.K,
    #   softmax, and P.V with a single warp-0 output write + head release.
    fast_short_code = ""
    if fast_short_eligible and not kv_group_units and not single_warp_cta:
        from .sm90.flash_attention import _extract_rope_bindings

        q_rope = _extract_rope_bindings(prologues["attention:q"], program, head_dim)
        k_rope = _extract_rope_bindings(prologues["attention:new_k"], program, head_dim)
        k_ld = next(load for load in program.loads if load.id == "attention:k")
        v_ld = next(load for load in program.loads if load.id == "attention:v")
        nv_ld = next(load for load in program.loads if load.id == "attention:new_v")
        kv_bhsd_fast = len(k_ld.axes) == 4 and k_ld.axes[2] == "k"
        if (
            q_rope is not None
            and k_rope is not None
            and kv_bhsd_fast
            and k_ld.dtype == "torch.bfloat16"
            and v_ld.dtype == "torch.bfloat16"
            and nv_ld.dtype == "torch.bfloat16"
            and k_ld.strides and k_ld.strides[-1] == 1
            and v_ld.strides and v_ld.strides[-1] == 1
            and nv_ld.strides and nv_ld.strides[-1] == 1
        ):
            qx_i, qc_i, qs_i, qx_st, _ = q_rope
            kx_i, kc_i, ks_i, kx_st, _ = k_rope
            k_i = loads["attention:k"]
            v_i = loads["attention:v"]
            nv_i = loads["attention:new_v"]
            k_st = tuple(k_ld.strides)
            v_st = tuple(v_ld.strides)
            nv_st = tuple(nv_ld.strides)
            query_heads_f = kv_heads * group_size
            fast_max_keys = min(256, 32768 // (head_dim * 2))
            fast_stage_bytes = 2 * fast_max_keys * head_dim * 2
            d_vecs = head_dim // 8
            half_d = head_dim // 2
            vecs_per_half = half_d // 8
            rows_per_iter = threads // d_vecs
            r_per_warp = 32 // d_vecs
            dims_per_lane_out = head_dim // 32
            out_4d_f = output_is_4d(program, attention)
            out_el = _ELEMENTS.get(program.store.dtype, "cutlass.BFloat16")
            sc_rnd = ".to(cutlass.BFloat16).to(cutlass.Float32)" if round_scores else ""
            pr_rnd = ".to(cutlass.BFloat16).to(cutlass.Float32)" if round_probabilities else ""
            align_slots = list(dict.fromkeys([qx_i, qc_i, qs_i, kx_i, kc_i, ks_i, k_i, v_i, nv_i]))
            align_expr = " | ".join(f"tensor_bindings[{idx}].iterator.toint()" for idx in align_slots)
            ts_wait_fast = (
                "            if ts_wait_epoch != cutlass.Int32(0):\n"
                "                if thread == 0:\n"
                '                    while cute.arch.load(counters.iterator + ts_slot, cutlass.Int32, sem="acquire", scope="gpu") < ts_wait_epoch:\n'
                "                        pass\n"
                "                cute.arch.sync_threads()\n"
                if turnstile_wait
                else ""
            )
            score_bfly = "".join(
                f"                _dot = _dot + cute.arch.shuffle_sync_bfly(_dot, offset={o})\n"
                for o in ([8, 4, 2, 1] if d_vecs == 16 else [4, 2, 1])
            )
            v_bfly = "".join(
                f"                _vt = _vt + cute.arch.shuffle_sync_bfly(_vt, offset={o})\n"
                for o in ([16] if r_per_warp == 2 else [16, 8])
            )
            out_store_stmt = (
                f"                    tensor_bindings[{output_index}][0, _head, 0, _d_out] = _o_val.to({out_el})\n"
                if out_4d_f
                else f"                    tensor_bindings[{output_index}][_head, 0, _d_out] = _o_val.to({out_el})\n"
            )
            pub_stmt = (
                "                if publish_base != cutlass.Int32(0) and lane == 0:\n"
                '                    cute.arch.red(counters.iterator + publish_base + _head, cutlass.Int32(1), op="add", dtype="s32", sem="release", scope="gpu")\n'
                if publish_heads
                else ""
            )
            fast_short_code = (
                f"    _fast_ok = cutlass.const_expr({ATTENTION_STAGING_SYMBOL} >= {fast_stage_bytes})\n"
                "    _fast_short = False\n"
                "    if cutlass.const_expr(_fast_ok):\n"
                f"        _fast_misaligned = cute.arch.make_warp_uniform(({align_expr}) & cutlass.Int64(15))\n"
                f"        _fast_short = visible <= cutlass.Int32({fast_max_keys}) and write_pos >= cutlass.Int32(0) and write_pos < keys and _fast_misaligned == cutlass.Int64(0)\n"
                "    if _fast_short:\n"
                f"        if block < cutlass.Int32({query_heads_f}):\n"
                "            _head = block\n"
                f"            _kv_head = block // cutlass.Int32({group_size})\n"
                f"            _k_hist_base = (tensor_bindings[{k_i}].iterator + cutlass.Int64(_kv_head) * {k_st[1]}).toint()\n"
                f"            _v_hist_base = (tensor_bindings[{v_i}].iterator + cutlass.Int64(_kv_head) * {v_st[1]}).toint()\n"
                "            _sk_base = staging_memory.toint()\n"
                f"            _sv_base = _sk_base + cutlass.Int32({fast_max_keys * head_dim * 2})\n"
                f"            _d_vec = thread % {d_vecs}\n"
                f"            _r_slot = thread // {d_vecs}\n"
                f"            for _kr in cutlass.range(_r_slot, write_pos, {rows_per_iter}, unroll=1):\n"
                f"                cp_async_16(_sk_base + _kr * {head_dim * 2} + _d_vec * 16, _k_hist_base + cutlass.Int64(_kr) * {k_st[2] * 2} + cutlass.Int64(_d_vec * 16), cutlass.Boolean(True), cutlass.BFloat16)\n"
                f"                cp_async_16(_sv_base + _kr * {head_dim * 2} + _d_vec * 16, _v_hist_base + cutlass.Int64(_kr) * {v_st[2] * 2} + cutlass.Int64(_d_vec * 16), cutlass.Boolean(True), cutlass.BFloat16)\n"
                "            if write_pos + cutlass.Int32(1) < keys:\n"
                f"                for _kr in cutlass.range(write_pos + cutlass.Int32(1) + _r_slot, keys, {rows_per_iter}, unroll=1):\n"
                f"                    cp_async_16(_sk_base + _kr * {head_dim * 2} + _d_vec * 16, _k_hist_base + cutlass.Int64(_kr) * {k_st[2] * 2} + cutlass.Int64(_d_vec * 16), cutlass.Boolean(True), cutlass.BFloat16)\n"
                f"                    cp_async_16(_sv_base + _kr * {head_dim * 2} + _d_vec * 16, _v_hist_base + cutlass.Int64(_kr) * {v_st[2] * 2} + cutlass.Int64(_d_vec * 16), cutlass.Boolean(True), cutlass.BFloat16)\n"
                "            cute.arch.cp_async_commit_group()\n"
                f"{ts_wait_fast}"
                f"            if thread < {vecs_per_half}:\n"
                "                _d_lo = thread * 8\n"
                f"                _d_hi = _d_lo + {half_d}\n"
                f"                _qx_off = cutlass.Int64(_head) * {qx_st[1]}\n"
                f"                _q_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qx_i}].iterator + _qx_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _q_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qx_i}].iterator + _qx_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _qc_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qc_i}].iterator + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _qc_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qc_i}].iterator + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _qs_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qs_i}].iterator + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _qs_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{qs_i}].iterator + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                "                for _j in cutlass.range_constexpr(8):\n"
                "                    _ql = _q_lo[_j].to(cutlass.Float32)\n"
                "                    _qh = _q_hi[_j].to(cutlass.Float32)\n"
                "                    scratch[_d_lo + _j] = ((_ql * _qc_lo[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32) + ((-_q_hi[_j]).to(cutlass.Float32) * _qs_lo[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)\n"
                "                    scratch[_d_hi + _j] = ((_qh * _qc_hi[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32) + (_ql * _qs_hi[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)\n"
                f"            elif thread < {2 * vecs_per_half}:\n"
                f"                _d_lo = (thread - {vecs_per_half}) * 8\n"
                f"                _d_hi = _d_lo + {half_d}\n"
                f"                _kx_off = cutlass.Int64(_kv_head) * {kx_st[1]}\n"
                f"                _k_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{kx_i}].iterator + _kx_off + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _k_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{kx_i}].iterator + _kx_off + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _kc_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{kc_i}].iterator + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _kc_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{kc_i}].iterator + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _ks_lo = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{ks_i}].iterator + _d_lo).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                _ks_hi = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{ks_i}].iterator + _d_hi).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                "                _ko_lo = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)\n"
                "                _ko_hi = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)\n"
                "                for _j in cutlass.range_constexpr(8):\n"
                "                    _kl = _k_lo[_j].to(cutlass.Float32)\n"
                "                    _kh = _k_hi[_j].to(cutlass.Float32)\n"
                "                    _ko_lo[_j] = ((_kl * _kc_lo[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32) + ((-_k_hi[_j]).to(cutlass.Float32) * _ks_lo[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)).to(cutlass.BFloat16)\n"
                "                    _ko_hi[_j] = ((_kh * _kc_hi[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32) + (_kl * _ks_hi[_j].to(cutlass.Float32)).to(cutlass.BFloat16).to(cutlass.Float32)).to(cutlass.BFloat16)\n"
                f"                cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sk_base + write_pos * {head_dim * 2} + _d_lo * 2, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_ko_lo.load())\n"
                f"                cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sk_base + write_pos * {head_dim * 2} + _d_hi * 2, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_ko_hi.load())\n"
                f"                if (_head % cutlass.Int32({group_size})) == cutlass.Int32(0):\n"
                f"                    _kdst = _k_hist_base + cutlass.Int64(write_pos) * {k_st[2] * 2}\n"
                "                    cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _kdst + cutlass.Int64(_d_lo * 2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(_ko_lo.load())\n"
                "                    cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _kdst + cutlass.Int64(_d_hi * 2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(_ko_hi.load())\n"
                f"            elif thread < {2 * vecs_per_half + d_vecs}:\n"
                f"                _dv = (thread - {2 * vecs_per_half}) * 8\n"
                f"                _nv_off = cutlass.Int64(_kv_head) * {nv_st[1]}\n"
                f"                _vv = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, (tensor_bindings[{nv_i}].iterator + _nv_off + _dv).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                f"                cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sv_base + write_pos * {head_dim * 2} + _dv * 2, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_vv)\n"
                f"                if (_head % cutlass.Int32({group_size})) == cutlass.Int32(0):\n"
                f"                    _vdst = _v_hist_base + cutlass.Int64(write_pos) * {v_st[2] * 2}\n"
                "                    cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _vdst + cutlass.Int64(_dv * 2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(_vv)\n"
                "            cute.arch.cp_async_wait_group(0)\n"
                "            cute.arch.sync_threads()\n"
                "            _q_vec = cute.make_tensor(scratch.iterator + _d_vec * 8, cute.make_layout(8)).load()\n"
                "            _my_max = cutlass.Float32(-1.0e30)\n"
                f"            for _kb in cutlass.range(0, keys, {rows_per_iter}, unroll=1):\n"
                "                _kr = _kb + _r_slot\n"
                "                _kr_clamped = _kr\n"
                "                if _kr_clamped >= keys:\n"
                "                    _kr_clamped = keys - cutlass.Int32(1)\n"
                f"                _k_vec = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sk_base + _kr_clamped * {head_dim * 2} + _d_vec * 16, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).load().to(cutlass.Float32)\n"
                "                _dot = cutlass.Float32((_q_vec * _k_vec).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0))\n"
                f"{score_bfly}"
                "                if _d_vec == 0 and _kr < keys:\n"
                f"                    _sc = _dot{sc_rnd} * cutlass.Float32({scale!r})\n"
                "                    scratch[136 + _kr] = _sc\n"
                "                    _my_max = cute.arch.fmax(_my_max, _sc, nan=True)\n"
                "            _w_max = cute.arch.warp_reduction_max(_my_max)\n"
                "            if lane == 0:\n"
                "                scratch[128 + warp] = _w_max\n"
                "            cute.arch.sync_threads()\n"
                "            _row_max = scratch[128]\n"
                "            for _mw in cutlass.range_constexpr(1, 8):\n"
                "                _row_max = cute.arch.fmax(_row_max, scratch[128 + _mw], nan=True)\n"
                "            _p_val = cutlass.Float32(0.0)\n"
                "            if thread < keys:\n"
                "                _p_val = cute.math.exp2((scratch[136 + thread] - _row_max) * cutlass.Float32(1.4426950408889634), fastmath=True)\n"
                "                scratch[136 + thread] = _p_val\n"
                "            _w_sum = cute.arch.warp_reduction_sum(_p_val)\n"
                "            if lane == 0:\n"
                "                scratch[128 + warp] = _w_sum\n"
                "            cute.arch.sync_threads()\n"
                "            _row_sum = scratch[128]\n"
                "            for _sw in cutlass.range_constexpr(1, 8):\n"
                "                _row_sum = _row_sum + scratch[128 + _sw]\n"
                "            _inv_sum = cutlass.Float32(1.0) / _row_sum\n"
                "            _acc = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)\n"
                "            _acc.fill(0.0)\n"
                f"            for _kr in cutlass.range(_r_slot, keys, {rows_per_iter}, unroll=1):\n"
                f"                _prob = (scratch[136 + _kr] * _inv_sum){pr_rnd}\n"
                f"                _v_vec = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, _sv_base + _kr * {head_dim * 2} + _d_vec * 16, cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).load().to(cutlass.Float32)\n"
                "                for _j in cutlass.range_constexpr(8):\n"
                "                    _acc[_j] = _acc[_j] + _prob * _v_vec[_j]\n"
                "            for _j in cutlass.range_constexpr(8):\n"
                "                _vt = _acc[_j]\n"
                f"{v_bfly}"
                "                _acc[_j] = _vt\n"
                f"            if lane < {d_vecs}:\n"
                f"                cute.make_tensor(cute.make_ptr(cutlass.Float32, (scratch.iterator + 512 + warp * {head_dim} + lane * 8).toint(), cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_acc.load())\n"
                "            cute.arch.sync_threads()\n"
                "            if warp == 0:\n"
                f"                for _di in cutlass.range_constexpr({dims_per_lane_out}):\n"
                "                    _d_out = lane + _di * 32\n"
                "                    _o_val = scratch[512 + _d_out]\n"
                "                    for _ow in cutlass.range_constexpr(1, 8):\n"
                f"                        _o_val = _o_val + scratch[512 + _ow * {head_dim} + _d_out]\n"
                f"{out_store_stmt}"
                "                cute.arch.sync_warp()\n"
                f"{pub_stmt}"
            )
    need_staging = staged or bool(fast_short_code)
    fallback_tiles = max(variant.tile_count for variant in variants)
    ts_wait_fallback = (
        "    if ts_wait_epoch != cutlass.Int32(0):\n"
        "        if thread == 0:\n"
        '            while cute.arch.load(counters.iterator + ts_slot, cutlass.Int32, sem="acquire", scope="gpu") < ts_wait_epoch:\n'
        "                pass\n"
        "        cute.arch.sync_threads()\n"
        if turnstile_wait
        else ""
    )
    if fast_short_code:
        body_core = (
            f"{fast_short_code}"
            "    else:\n"
            + textwrap.indent(f"{ts_wait_fallback}{staging_lines}{blocks}{staging_done}", "    ")
        )
    else:
        body_core = f"{ts_wait_fallback}{staging_lines}{blocks}{staging_done}"
    ts_epilogue_unpack = ", ts_slot, ts_wait_epoch" if turnstile_wait else ""
    source = f"""import cutlass
import cutlass.cute as cute
from megabake.bodies.cuda.warp_mma import a_fragment, accumulator_fragment, b_fragment, cp_async_16, ldmatrix_x4, mma_16816
from megabake.bodies.cuda.runtime_ops import poll_at_least, stall_base_from_counters, trap_if

# Shared memory the enclosing kernel lends for staged rows (none standalone).
{ATTENTION_STAGING_SYMBOL} = 0


@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch: cute.Tensor,
    epilogue,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    floats, counters, float_base, counter_base{", publish_base" if publish_heads else ""}{", staging_memory" if need_staging else ""}{ts_epilogue_unpack} = epilogue
{_split_length_preamble(program, length_index, kv_length, valid_length_offset)}
{_write_position_preamble(program, loads, kv_write, kv_length) if kv_write is not None else ""}    first = cutlass.Int32(0)
{window_lines}    visible = keys - first
{_unit_preamble(units, unit_threads, unit_scratch) if units > 1 else kv_group_preamble}    warp = thread // 32
    lane = thread % 32
{body_core}"""
    return GeneratedAttentionBody(
        source=source,
        threads_per_cta=threads,
        tile_count=fallback_tiles,
        work_iterator_encoding="one (row, key chunk) item per CTA tile",
        phase_floats=max(variant.phase_floats for variant in variants),
        phase_counters=max(variant.phase_counters for variant in variants),
        staging=need_staging,
        internal_turnstile=turnstile_wait,
    )


def _write_position_preamble(
    program: Any, loads: Mapping[str, int], kv_write: tuple[str, int], kv_length: int
) -> str:
    """``write_pos``: the slot of an absorbed scatter, trapping out of bounds
    as ``index_put_`` raises."""
    load_id, offset = kv_write
    load = next(load for load in program.loads if load.id == load_id)
    index = loads.get("__kv_write_slot__", loads[load_id])
    zeros = ", ".join("0" for _ in range(len(load.axes))) or "0"
    return (
        f"    write_pos = tensor_bindings[{index}][{zeros}].to(cutlass.Int32) + cutlass.Int32({offset})\n"
        f"    trap_if(write_pos < 0 or write_pos >= cutlass.Int32({kv_length}))\n"
    )


def _split_length_preamble(
    program: Any, length_index: int, kv_length: int, valid_length_offset: int
) -> str:
    vlen_load = next(load for load in program.loads if load.id == "attention:valid_length")
    zeros = ", ".join("0" for _ in range(len(vlen_load.axes))) or "0"
    # Every visible row lives in the buffers (the graph's own scatter, or
    # the write pass, stored the new one): cached_stop == stop.
    return (
        f"    keys = tensor_bindings[{length_index}][{zeros}].to(cutlass.Int32) + cutlass.Int32({valid_length_offset})\n"
        "    if keys < cutlass.Int32(1):\n"
        "        keys = cutlass.Int32(1)\n"
        f"    if keys > cutlass.Int32({kv_length}):\n"
        f"        keys = cutlass.Int32({kv_length})\n"
        "    current_length = keys"
    )


def _unit_preamble(units: int, unit_threads: int, unit_scratch_bytes: int) -> str:
    """Renumber a CTA as ``units`` item units (decode_item_units): each unit is
    a worker of its own, with its own threads, shared scratch slice and named
    barrier, so the item loop, scratch offsets and syncs below are per unit."""
    barrier_line = (
        f"    unit_barrier = unit + {DECODE_UNIT_BARRIER}\n"
        if unit_threads > 32
        else ""
    )
    return (
        f"    unit = thread // {unit_threads}\n"
        f"    thread = thread % {unit_threads}\n"
        f"    block = unit * workers + block\n"
        f"    workers = workers * {units}\n"
        f"    unit_scratch_base = unit * {unit_scratch_bytes // 4}\n"
        f"{barrier_line}"
    )


def _unit_block(block: str, unit_threads: int) -> str:
    """A variant's item loop run by one item unit: CTA barriers become the
    unit's named barrier (or sync_warp for single-warp units) and shared
    scratch is the unit's slice."""
    sync_rep = (
        "cute.arch.sync_warp()"
        if unit_threads == 32
        else f"cute.arch.barrier(barrier_id=unit_barrier, number_of_threads={unit_threads})"
    )
    replacements = (
        ("cute.arch.sync_threads()", sync_rep),
        ("scratch.iterator + ", "scratch.iterator + unit_scratch_base + "),
        ("scratch[", "scratch[unit_scratch_base + "),
        ("cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 0", "warp == 0"),
    )
    for old, new in replacements:
        block = block.replace(old, new)
    return block


def _decode_variant(
    program: Any,
    loads: Mapping[str, int],
    batch: int,
    kv_heads: int,
    group_size: int,
    head_dim: int,
    kv_length: int,
    scale: float,
    threads: int,
    workers: int,
    scratch_bytes: int,
    prologues: Mapping[str, Prologue],
    heads_per_item: int,
    window: int = 0,
    attention: Attention | None = None,
    rates: DecodeRates | None = None,
    publish_heads: bool = False,
    staged_allowed: bool = False,
    round_scores: bool = True,
    round_probabilities: bool = True,
    kv_write: bool = False,
) -> _DecodeVariant:
    """The item loop of split-context decode with ``heads_per_item`` query
    heads of one KV group per row, so each cached key and value row is read
    once per chunk for all of them. Work item ``row * CHUNKS + chunk`` covers
    one chunk of one row. Warps take keys; in the value sum lanes take head
    dimensions.

    Each chunk publishes its per-head maxima and exponential sums (against its
    own maximum) to phase scratch and waits until every chunk in use has; the
    row maximum and denominator then follow from the chunk statistics. The
    wait cannot deadlock because a row's items are consecutive and there are
    at most as many chunks as CTAs, so a waiting CTA only waits on items that
    are some CTA's current or next item. The last chunk to finish sums the
    chunks' FP32 value partials in chunk order, so the result does not depend
    on which CTA finishes last, and resets the row's counters. A single chunk
    in use skips the exchange and its fences.

    A chunk's scores, then its probabilities, are read only by the CTA that
    computes them, so they stay in shared scratch whenever they fit there;
    otherwise they go through phase scratch.

    ``prologues`` computes the query or new key from its elementwise producer
    (RoPE) into shared scratch, rounded as the producer stores it; the new key
    appended to the cache is that row.

    With ``kv_write`` (read-only decode extended by an absorbed StaticCache
    scatter) a write pass runs before the item loop: for each of its items
    whose keys include ``write_pos`` (or, when no item's do, each KV head's
    chunk-0 item), a CTA writes the new key and value rows to cache slot
    ``write_pos``, then every key is read from the cache. A CTA reads that
    slot only after writing it itself; CTAs that write it concurrently store
    the same bytes, so every read sees the new row, wherever ``write_pos``
    falls among the visible keys (or past them).
    """
    kv_element = _ELEMENTS.get(
        next(load for load in program.loads if load.id == "attention:k").dtype, "cutlass.BFloat16"
    )
    out_element = _ELEMENTS.get(program.store.dtype, "cutlass.BFloat16")
    warps = threads // 32
    # Each item serves ``groups`` query heads of one KV head: a tile of its group.
    groups = heads_per_item
    tiles = group_size // groups
    query_heads = kv_heads * group_size
    rows = batch * kv_heads * tiles
    # At most this many keys are visible to a row.
    visible_limit = min(kv_length, window) if window else kv_length
    steps = decode_split_steps(rows, workers, groups, head_dim, visible_limit, rates)
    chunks = steps[-1][1] if steps else 1
    capacity = _modeled_capacity(steps, visible_limit)
    choose_in_use = "    in_use = cutlass.Int32(1)\n" + "".join(
        f"    if visible >= cutlass.Int32({first}):\n        in_use = cutlass.Int32({count})\n"
        for first, count in steps
    )
    layout = _DecodeScratch(warps, groups, head_dim)
    if layout.bytes() > scratch_bytes:
        raise UnsupportedAttentionBody("attention scratch cannot hold the decode statistics")
    scores_in_shared = layout.bytes(capacity) <= scratch_bytes
    q_index = loads["attention:q"]
    k_index = loads["attention:k"]
    v_index = loads["attention:v"]
    new_k_index = loads.get("attention:new_k", k_index)
    new_v_index = loads.get("attention:new_v", v_index)
    _, output_index = _bindings(program)
    q_load_desc = next(load for load in program.loads if load.id == "attention:q")
    k_load_desc = next(load for load in program.loads if load.id == "attention:k")
    q_bhsd = len(q_load_desc.axes) == 4 and q_load_desc.axes[2] == "s"
    kv_bhsd = len(k_load_desc.axes) == 4 and k_load_desc.axes[2] == "k"
    out_4d = output_is_4d(program, attention)

    def kv_row_slice(idx: int, batch_expr: str, key_expr: str, head_expr: str) -> str:
        if kv_bhsd:
            return f"tensor_bindings[{idx}][({batch_expr}, {head_expr}, {key_expr}, None)]"
        return f"tensor_bindings[{idx}][({batch_expr}, {key_expr}, {head_expr}, None)]"

    def kv_elem(idx: int, batch_expr: str, key_expr: str, head_expr: str, dim_expr: str) -> str:
        if kv_bhsd:
            return f"tensor_bindings[{idx}][{batch_expr}, {head_expr}, {key_expr}, {dim_expr}]"
        return f"tensor_bindings[{idx}][{batch_expr}, {key_expr}, {head_expr}, {dim_expr}]"

    def out_elem(batch_expr: str, head_expr: str, dim_expr: str) -> str:
        if out_4d:
            return f"tensor_bindings[{output_index}][{batch_expr}, {head_expr}, 0, {dim_expr}]"
        return f"tensor_bindings[{output_index}][{batch_expr} * {query_heads} + {head_expr}, 0, {dim_expr}]"

    # Phase scratch: scores (rows x chunks x heads x chunk keys) when they do
    # not fit in shared scratch, per-chunk statistics and value partials for
    # every head; two counters per row.
    score_floats = 0 if scores_in_shared else rows * chunks * groups * capacity
    stats_base = score_floats
    partial_base = stats_base + rows * chunks * groups * 2
    floats = partial_base + rows * chunks * groups * head_dim
    dims_per_lane = -(-head_dim // 32)
    dim_tail = head_dim % 32
    # Value accumulators of one pass stay in registers: heads share a pass in
    # tiles, and fewer keys are unrolled when a tile is wide.
    head_tile = max(t for t in range(1, groups + 1) if groups % t == 0 and t * dims_per_lane <= 64)
    unroll = max(1, min(_VALUE_UNROLL, 72 // dims_per_lane - head_tile))

    value_load = next(load for load in program.loads if load.id == "attention:v")
    value_strides = (
        dict(zip(value_load.axes, value_load.strides, strict=True)) if value_load.strides else {}
    )
    vector_values = (
        DECODE_VALUE_VECTOR
        # Only rows that stay whole: chunked rows run the value loop about
        # once per item, where the per-use probability reads cost more than
        # the saved registers (batch-1 decode at 2,048 keys in 16 chunks:
        # 1,154 -> 1,200 us). MEGABAKE_DECODE_VECTOR_CHUNKS=1 lifts this
        # for A/B runs.
        and (chunks == 1 or os.environ.get("MEGABAKE_DECODE_VECTOR_CHUNKS") == "1")
        and not dim_tail
        and value_load.strides is not None
        and value_strides.get("d") == 1
        and all(stride % dims_per_lane == 0 for axis, stride in value_strides.items() if axis != "d")
    )
    if vector_values:
        # A key's row takes one register per lane, its probability none until
        # used: the register cap above is for scalar rows and loaded weights.
        unroll = max(1, min(_VALUE_UNROLL, 64))
    if warps == 1:
        unroll = min(unroll, 4)

    def lines(template: str, indent: str, *, store: bool = False, **values: object) -> str:
        """One line per head dimension a lane holds. A partial last dimension
        (head_dim not a multiple of 32) reads a wrapped, in-row index, so its
        loads stay in bounds and its sums are never used, and guards stores.
        With vector values a lane holds dims_per_lane contiguous dimensions."""
        out = []
        for j in range(dims_per_lane):
            partial = dim_tail and j == dims_per_lane - 1
            d = f"(lane + {32 * j}) % {head_dim}" if partial and not store else f"lane + {32 * j}"
            if vector_values:
                d = f"lane * {dims_per_lane} + {j}"
            line = indent + template.format(j=j, d=d, **values)
            if partial and store:
                line = f"{indent}if lane < {dim_tail}:\n    {line}"
            out.append(line)
        return "\n".join(out)

    def score_load(g: int, key: str) -> str:
        if scores_in_shared:
            return f"scratch[{layout.scores + g * capacity} + {key} - start]"
        return (
            f"cute.arch.load(floats.iterator + scores + {g * capacity} + {key} - start, "
            'cutlass.Float32, cop="cg")'
        )

    def score_store(g: int, key: str, value: str) -> str:
        if scores_in_shared:
            return f"scratch[{layout.scores + g * capacity} + {key} - start] = {value}"
        return (
            f"cute.arch.store(floats.iterator + scores + {g * capacity} + {key} - start, "
            f'{value}, cop="cg")'
        )

    def score_store_dynamic(head: str, key: str, value: str) -> str:
        """score_store for a run-time head (staged rows keep scores shared)."""
        return f"scratch[{layout.scores} + {head} * {capacity} + {key} - start] = {value}"

    def shared_row(offset: int) -> str:
        return f"cute.make_tensor(scratch.iterator + {offset}, cute.make_layout({head_dim})).load()"

    def per_head(template: str, indent: str) -> str:
        return "\n".join(indent + template.format(g=g) for g in range(groups))

    # The group's query rows, and the computed new key, in shared scratch.
    staging = "".join(
        f"            head_{g} = head_base + {g}\n" for g in range(groups)
    )
    targets = []
    for g in range(groups):
        if "attention:q" in prologues:
            targets.append(
                (f"query_{g}", prologues["attention:q"], f"head_{g}", str(layout.query_rows + g * head_dim), query_heads)
            )
        else:
            q_elem = (
                f"tensor_bindings[{q_index}][b, head_{g}, 0, d]"
                if q_bhsd
                else f"tensor_bindings[{q_index}][b, 0, head_{g}, d]"
            )
            staging += (
                f"            for d in cutlass.range(thread, {head_dim}, {threads}):\n"
                f"                scratch[{layout.query_rows + g * head_dim} + d] = "
                f"{q_elem}.to(cutlass.Float32)\n"
            )
    key_target = (
        ("key", prologues["attention:new_k"], "kv_head", str(layout.key_row), kv_heads)
        if "attention:new_k" in prologues
        else None
    )
    if key_target is not None and not kv_write:
        targets.append(key_target)
    if targets:
        # Statistic partials use the value-partial scratch, which is free
        # until this item's scores.
        staging += _prologue_staging(targets, program, batch, head_dim, threads, warps, layout.values)
    write_pass = ""
    if kv_write:
        key_staging = (
            _prologue_staging([key_target], program, batch, head_dim, threads, warps, layout.values)
            if key_target is not None
            else ""
        )
        written_key = (
            f"scratch[{layout.key_row} + d].to({kv_element})"
            if key_target is not None
            else kv_elem(new_k_index, "b", "0", "kv_head", "d")
        )
        # The items of a row cover keys first .. keys, so chunk 0 only writes
        # a slot outside them (a layer whose counter is past layer 0's).
        # No fence follows the rows: only a CTA that wrote slot write_pos
        # reads it, and its loads and cp.async copies are generic-proxy reads
        # issued after the CTA barrier behind warp 0's stores (PTX ISA 8.6,
        # 8.9.1.1), so that barrier orders them; the phase's closing grid
        # barrier (a CTA barrier, then an acq_rel.gpu arrival) publishes the
        # rows to later phases. A fence_acq_rel_gpu after the pass cost every
        # CTA a MEMBAR.GPU, the ~100 of 132 without items at short contexts
        # included.
        write_pass = (
            "    # Write pass (kv_write): the absorbed scatter's new rows, by every\n"
            "    # item that reads slot write_pos, or by each KV head's chunk-0 item\n"
            "    # when no item reads it.\n"
            f"    for item in cutlass.range(block, cutlass.Int32({rows}) * in_use, workers):\n"
            "        row = item // in_use\n"
            "        chunk = item % in_use\n"
            f"        b = row // {kv_heads * tiles}\n"
            f"        kv_head = row // {tiles} % {kv_heads}\n"
            "        start = first + chunk * chunk_keys\n"
            "        stop = start + chunk_keys\n"
            "        if stop > keys:\n"
            "            stop = keys\n"
            "        writes = cutlass.Int32(0)\n"
            "        if write_pos >= start and write_pos < stop:\n"
            "            writes = cutlass.Int32(1)\n"
            f"        if chunk == 0 and row % {tiles} == 0:\n"
            "            if write_pos < first or write_pos >= keys:\n"
            "                writes = cutlass.Int32(1)\n"
            "        if writes == cutlass.Int32(1):\n"
            f"{key_staging}"
            "            cute.arch.sync_threads()\n"
            "            if warp == 0:\n"
            f"                for d in cutlass.range(lane, {head_dim}, 32):\n"
            f"                    {kv_elem(k_index, 'b', 'write_pos', 'kv_head', 'd')} = {written_key}\n"
            f"                    {kv_elem(v_index, 'b', 'write_pos', 'kv_head', 'd')} = {kv_elem(new_v_index, 'b', '0', 'kv_head', 'd')}\n"
            "            # The rows (and warp 0's reads of the shared key row) come\n"
            "            # before this CTA's reads and scratch writes.\n"
            "            cute.arch.sync_threads()\n"
        )

    # One query row stays in registers across the key loop; a group's rows
    # would spill, so each key reloads them from shared scratch (measured
    # faster than a key pass per head).
    hoisted_query = (
        f"            query_0 = {shared_row(layout.query_rows)}\n" if groups == 1 else ""
    )

    def query(g: int) -> str:
        return "query_0" if groups == 1 else shared_row(layout.query_rows + g * head_dim)

    def modded(indent: str, head: str, key: str) -> str:
        """flex_attention's score_mod and mask_mod on ``score`` of query head
        ``head`` (one query: q_idx 0) and key ``key``."""
        if attention is None:
            return ""
        # Parenthesized: head and key may be compound (staged scores use
        # "head_base + score_head"), and a mod's h * 2 must multiply all of it.
        coordinates = {
            "bh": f"(b * {query_heads} + ({head}))",
            "b": "b",
            "h": f"({head})",
            "s": "0",
            "k": f"({key})",
        }
        return mod_statements(attention, program, coordinates, indent)

    # The captured policy's rounding (HF eager: BF16 scores and probabilities;
    # PyTorch SDPA: neither).
    score_round = f".to({kv_element}).to(cutlass.Float32)" if round_scores else ""
    probability_round = f".to({kv_element}).to(cutlass.Float32)" if round_probabilities else ""

    def scores_for(row: str, key: str, indent: str) -> str:
        return "\n".join(
            f"{indent}score = cutlass.Float32(({query(g)} * {row})"
            ".reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0))\n"
            f"{indent}score = score{score_round}\n"
            f"{indent}score = score * cutlass.Float32({scale!r})\n"
            + modded(indent, f"head_{g}", key)
            + f"{indent}{score_store(g, key, 'score')}\n"
            f"{indent}maximum_{g} = cute.arch.fmax(maximum_{g}, score, nan=True)"
            for g in range(groups)
        )

    # Coalesced scores: a key row is read by ``key_lanes`` lanes with one
    # 16-byte load each, then summed with butterfly shuffles. One thread per
    # key with a whole-row load issues head_dim scalar 2-byte loads whose
    # lanes are a KV row apart (X2a: 5.2 of 7.4 µs per item on Llama-1B).
    key_load = next(load for load in program.loads if load.id == "attention:k")
    key_strides = dict(zip(key_load.axes, key_load.strides, strict=True)) if key_load.strides else {}
    # Lanes per key: the 16-byte vectors of a row, rounded up to a power of
    # two for the shuffles; lanes past the row read its last vector and count
    # zero.
    key_vectors = head_dim // 8
    key_lanes = 1 << max(0, (key_vectors - 1).bit_length())
    vector_keys = (
        head_dim % 8 == 0
        and key_lanes <= 32
        and key_load.strides is not None
        and key_strides.get("d") == 1
        and all(stride % 8 == 0 for axis, stride in key_strides.items() if axis != "d")
    )
    key_slots = threads // key_lanes
    score_unroll = max(1, DECODE_SCORE_UNROLL)
    weight = "" if key_lanes == key_vectors else " * score_weight"
    # Staged rows (DECODE_STAGED_KEYS): one stage holds a tile of key or value
    # rows; staged_when is true at trace time when the kernel lends enough
    # memory for DECODE_STAGED_MIN stages (staged_stages, set by the body).
    # Scores and value sums run on tensor cores (mma.sync m16n8k16): an
    # iteration of staged_keys keys gives each warp 16 keys of scores, and
    # each warp a 16-dimension tile of the value sum over 1/value_parts of
    # the keys.
    row_bytes = head_dim * 2
    row_chunks = head_dim // 8
    staged_tile = DECODE_STAGED_KEYS
    staged_bytes = staged_tile * row_bytes
    staged_keys = 2 * staged_tile
    staged_copies = staged_tile * row_chunks // threads if threads else 0
    value_tiles_m = head_dim // 16
    value_parts = warps // value_tiles_m if value_tiles_m else 0
    staged = (
        staged_allowed
        and key_load.dtype in {"torch.bfloat16", "torch.float16"}
        and value_load.dtype == key_load.dtype
        and visible_limit >= DECODE_STAGED_MIN_KEYS
        and scores_in_shared
        and warps * 16 == staged_keys
        and head_dim % 64 == 0
        and groups <= 8
        and value_parts >= 1
        and warps % value_tiles_m == 0
        and staged_keys % (value_parts * 16) == 0
        and value_parts * groups <= warps
        and staged_tile * row_chunks % threads == 0
        and key_load.strides is not None
        and key_strides.get("d") == 1
        and all(stride % 8 == 0 for axis, stride in key_strides.items() if axis != "d")
        and value_load.strides is not None
        and value_strides.get("d") == 1
        and all(stride % 8 == 0 for axis, stride in value_strides.items() if axis != "d")
    )
    staged_when = f"cutlass.const_expr({ATTENTION_STAGING_SYMBOL} // {staged_bytes} >= {DECODE_STAGED_MIN})"
    # The staged rows' element type: the MMAs take the K/V dtype itself.
    staged_element = {"torch.bfloat16": "cutlass.BFloat16", "torch.float16": "cutlass.Float16"}.get(
        key_load.dtype, "cutlass.BFloat16"
    )

    def lane_clamp(indent: str) -> str:
        if key_lanes == key_vectors:
            return f"{indent}score_vector = score_lane\n"
        return (
            f"{indent}score_vector = score_lane\n"
            f"{indent}score_weight = cutlass.Float32(1.0)\n"
            f"{indent}if score_lane >= {key_vectors}:\n"
            f"{indent}    score_vector = cutlass.Int32({key_vectors - 1})\n"
            f"{indent}    score_weight = cutlass.Float32(0.0)\n"
        )

    def score_heads(indent: str, unroll: int) -> str:
        """Scores of keys ``score_key_<u>`` from their 16-byte vectors
        ``key_part_<u>``, for every head of the group."""
        shuffles = []
        offset = key_lanes // 2
        while offset:
            shuffles.append(offset)
            offset //= 2
        return "".join(
            (f"{indent}key_value_{u} = key_part_{u}.to(cutlass.Float32)\n" if g == 0 else "")
            + f"{indent}score_key = score_key_{u}\n"
            f"{indent}score_valid = score_key < cached_stop and score_lane == 0\n"
            f"{indent}partial = cutlass.Float32((query_part_{g} * key_value_{u}).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)){weight}\n"
            + "".join(
                f"{indent}partial = partial + cute.arch.shuffle_sync_bfly(partial, offset={o})\n" for o in shuffles
            )
            + f"{indent}if score_valid:\n"
            f"{indent}    score = partial{score_round}\n"
            f"{indent}    score = score * cutlass.Float32({scale!r})\n"
            + modded(f"{indent}    ", f"head_{g}", "score_key")
            + f"{indent}    {score_store(g, 'score_key', 'score')}\n"
            f"{indent}    maximum_{g} = cute.arch.fmax(maximum_{g}, score, nan=True)\n"
            for u in range(unroll)
            for g in range(groups)
        )

    def score_setup(indent: str) -> str:
        return (
            f"{indent}score_lane = thread % {key_lanes}\n"
            f"{indent}score_slot = thread // {key_lanes}\n"
            + lane_clamp(indent)
            + "".join(
                f"{indent}query_part_{g} = cute.make_tensor(scratch.iterator + {layout.query_rows + g * head_dim} + score_vector * 8, cute.make_layout(8)).load()\n"
                for g in range(groups)
            )
        )

    def staged_advance(name: str, indent: str, step: int = 1) -> str:
        return (
            f"{indent}{name} = {name} + cutlass.Int32({step})\n"
            f"{indent}if {name} >= cutlass.Int32(staged_stages):\n"
            f"{indent}    {name} = {name} - cutlass.Int32(staged_stages)\n"
        )

    def staged_issue(
        indent: str, tile: str, stage: str, index: int, item: tuple[str, str, str, str] = ("start", "cached_stop", "b", "kv_head")
    ) -> str:
        """One cp.async group: tile ``tile`` (relative to ``start``) of the
        key (or value) rows into stage ``stage``, every thread copying
        ``staged_copies`` 16-byte chunks. Chunk c of a tile row r lands at
        chunk c ^ (r % 8) of the row, so the eight rows an ldmatrix reads
        hit distinct banks. Keys past the cached range read nothing and
        zero-fill their chunks."""
        item_start, item_stop, item_batch, item_head = item
        out = ""
        for i in range(staged_copies):
            out += (
                f"{indent}issue_key = {item_start} + ({tile}) * {staged_tile} + copy_row_{i}\n"
                f"{indent}issue_bytes = cutlass.Int32(16)\n"
                f"{indent}if issue_key >= {item_stop}:\n"
                f"{indent}    issue_key = cutlass.Int32(0)\n"
                f"{indent}    issue_bytes = cutlass.Int32(0)\n"
                f"{indent}cp_async_16(staging + ({stage}) * {staged_bytes} + copy_offset_{i}, "
                f"({kv_row_slice(index, item_batch, 'issue_key', item_head)}.iterator + copy_chunk_{i} * 8).toint(), "
                f"issue_bytes != cutlass.Int32(0), {staged_element})\n"
            )
        return out + f"{indent}cute.arch.cp_async_commit_group()\n"

    def staged_setup(indent: str) -> str:
        """Per-thread copy slots and mma lane coordinates (constant per item)."""
        out = (
            f"{indent}mma_g = lane // 4\n"
            f"{indent}mma_t = lane % 4\n"
            f"{indent}mma_j = lane // 8\n"
            f"{indent}mma_r = lane % 8\n"
        )
        for i in range(staged_copies):
            out += (
                f"{indent}copy_row_{i} = (thread + {i * threads}) // {row_chunks}\n"
                f"{indent}copy_chunk_{i} = (thread + {i * threads}) % {row_chunks}\n"
                f"{indent}copy_offset_{i} = copy_row_{i} * {row_bytes} + ((copy_chunk_{i} ^ (copy_row_{i} & 7)) * 16)\n"
            )
        return out

    def staged_pipeline(indent: str, index: int, consume: str, prologue: bool = True) -> str:
        """The multistage loop over ``staged_iterations`` iterations of
        ``staged_keys`` keys (two stages): wait for this thread's copies of
        the iteration's stages, a CTA sync (every thread's copies landed,
        every thread left the previous iteration's stages), refill those two
        stages, then ``consume``. Stages: staged_stages - 2 lead the two in
        use."""
        body = indent + "    "
        return (
            (
                f"{indent}if next_ready == cutlass.Int32(0):\n"
                f"{body}for prologue_tile in cutlass.range_constexpr(staged_stages - 2):\n"
                + staged_issue(body + "    ", "prologue_tile", "prologue_tile", index)
                if prologue
                else ""
            )
            + f"{indent}issue_stage = cutlass.Int32(staged_stages - 2)\n"
            f"{indent}read_stage = cutlass.Int32(0)\n"
            f"{indent}for staged_iteration in cutlass.range(0, staged_iterations, 1, unroll=1):\n"
            f"{body}cute.arch.cp_async_wait_group(staged_stages - 4)\n"
            f"{body}cute.arch.sync_threads()\n"
            + "".join(
                staged_issue(body, f"staged_iteration * 2 + staged_stages - {2 - u}", "issue_stage", index)
                + staged_advance("issue_stage", body)
                for u in range(2)
            )
            + consume
            + staged_advance("read_stage", body, 2)
            # Zero-fill copies past the end still write: none may land after
            # the CTA sync that lets the next loop reuse the stages.
            + f"{indent}cute.arch.cp_async_wait_group(0)\n"
        )

    def staged_scores(indent: str) -> str:
        """Scores on tensor cores: warp w takes keys 16w..16w+15 of each
        iteration, S^T = K Q^T with the group's heads as N (padded to 8);
        each score is the FP32 dot product rounded to BF16 as before."""
        body = indent + "    "
        ksteps = head_dim // 16
        # B fragments of Q^T: lane (g, t) holds dimensions 2t, 2t + 1,
        # 2t + 8, 2t + 9 of each 16-dimension step of head g (zero past the
        # group's heads).
        query = "".join(
            f"{indent}query_frag_{ks} = b_fragment({staged_element})\n"
            f"{indent}query_frag_{ks}.fill(0.0)\n"
            for ks in range(ksteps)
        ) + f"{indent}if mma_g < {groups}:\n" + "".join(
            f"{indent}    query_frag_{ks}[{e}] = "
            f"scratch[{layout.query_rows} + mma_g * {head_dim} + {16 * ks + offset} + mma_t * 2].to({staged_element})\n"
            for ks in range(ksteps)
            for e, offset in enumerate((0, 1, 8, 9))
        )
        consume = (
            f"{body}tile_stage = read_stage + warp // 4\n"
            f"{body}if tile_stage >= cutlass.Int32(staged_stages):\n"
            f"{body}    tile_stage = tile_stage - cutlass.Int32(staged_stages)\n"
            f"{body}score_row = (warp % 4) * 16 + mma_r + (mma_j % 2) * 8\n"
            f"{body}score_tile = staging + tile_stage * {staged_bytes} + score_row * {row_bytes}\n"
            f"{body}score_acc = accumulator_fragment()\n"
            f"{body}key_frag = a_fragment({staged_element})\n"
            + "".join(
                f"{body}ldmatrix_x4(key_frag, score_tile + ((({2 * ks} + mma_j // 2) ^ (score_row & 7)) * 16), False, {staged_element})\n"
                f"{body}mma_16816(score_acc, key_frag, query_frag_{ks}, {staged_element})\n"
                for ks in range(ksteps)
            )
            + f"{body}score_key0 = start + staged_iteration * {staged_keys} + warp * 16 + mma_g\n"
            + "".join(
                f"{body}score_key = score_key0 + {8 * (i // 2)}\n"
                f"{body}score_head = mma_t * 2 + {i % 2}\n"
                f"{body}if score_key < cached_stop and score_head < {groups}:\n"
                f"{body}    score = score_acc[{i}]{score_round}\n"
                f"{body}    score = score * cutlass.Float32({scale!r})\n"
                + modded(f"{body}    ", "head_base + score_head", "score_key")
                + f"{body}    {score_store_dynamic('score_head', 'score_key', 'score')}\n"
                f"{body}    score_max_{i % 2} = cute.arch.fmax(score_max_{i % 2}, score, nan=True)\n"
                for i in range(4)
            )
        )
        return (
            query
            + f"{indent}score_max_0 = cutlass.Float32(-1.0e30)\n"
            f"{indent}score_max_1 = cutlass.Float32(-1.0e30)\n"
            + staged_pipeline(indent, k_index, consume)
            # Each lane's maxima are its two heads': mma_t * 2 and + 1.
            + "".join(
                f"{indent}if mma_t == {g // 2}:\n"
                f"{indent}    maximum_{g} = score_max_{g % 2}\n"
                for g in range(groups)
            )
            # The new key's score (below) uses the coalesced loop's lanes.
            + score_setup(indent)
        )

    def vector_scores(indent: str) -> str:
        # The key vectors stay BF16 until their first use, so every key's load
        # is issued before any conversion waits on one. Converting at the load
        # let ptxas wait on each load in turn: Llama-3.2-1B batch-64 decode at
        # 2,048 keys ran 5,470 -> 4,569 us with the conversion at use, batch 8
        # 1,462 -> 1,443 us (Nsight, 2026-11-25).
        head_lines = score_heads(indent + "    ", score_unroll)
        return (
            score_setup(indent)
            + f"{indent}for score_base in cutlass.range(start, cached_stop, {key_slots * score_unroll}):\n"
            + "".join(
                f"{indent}    score_key_{u} = score_base + {u * key_slots} + score_slot\n"
                f"{indent}    score_row = score_key_{u}\n"
                f"{indent}    if score_row >= cached_stop:\n"
                f"{indent}        score_row = cached_stop - cutlass.Int32(1)\n"
                f"{indent}    key_view = {kv_row_slice(k_index, 'b', 'score_row', 'kv_head')}\n"
                f"{indent}    key_part_{u} = cute.make_tensor(cute.make_ptr({kv_element}, (key_view.iterator + score_vector * 8).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                for u in range(score_unroll)
            )
            + head_lines
        )

    def warp_statistics(name: str, combine: str) -> str:
        return (
            per_head(
                f"{name}_{{g}} = cute.arch.warp_reduction_{combine}({name}_{{g}})", "            "
            )
            + "\n            cute.arch.sync_threads()\n            if lane == 0:\n"
            + per_head(
                f"scratch[{layout.values} + warp * {groups} + {{g}}] = {name}_{{g}}",
                "                ",
            )
            + "\n            cute.arch.sync_threads()\n"
        )

    def staged_values(tile: range) -> str:
        """Value sums on tensor cores, O^T = V^T P^T with the group's heads as
        N: warp w takes dimensions 16 (w % value_tiles_m) onwards and part
        w // value_tiles_m of each iteration's keys; P is the BF16
        probabilities (zero past the cached keys; the new key's value is
        added below, as before). The parts' FP32 sums meet in shared
        scratch."""
        body = "                "
        part_keys = staged_keys // value_parts
        consume = (
            f"{body}value_part_base = (warp // {value_tiles_m}) * {part_keys}\n"
            + "".join(
                f"{body}value_local = value_part_base + {16 * ks}\n"
                f"{body}value_stage = read_stage + value_local // {staged_tile}\n"
                f"{body}if value_stage >= cutlass.Int32(staged_stages):\n"
                f"{body}    value_stage = value_stage - cutlass.Int32(staged_stages)\n"
                f"{body}value_row = value_local % {staged_tile} + mma_r + (mma_j // 2) * 8\n"
                f"{body}ldmatrix_x4(value_frag, staging + value_stage * {staged_bytes} + value_row * {row_bytes} + "
                f"(((((warp % {value_tiles_m}) * 2) + mma_j % 2) ^ (value_row & 7)) * 16), True, {staged_element})\n"
                f"{body}value_key = staged_iteration * {staged_keys} + value_local + mma_t * 2\n"
                + "".join(
                    f"{body}probability_{h} = cutlass.Float32(0.0)\n"
                    f"{body}if mma_g < {groups} and start + value_key + {h} < cached_stop:\n"
                    f"{body}    probability_{h} = scratch[{layout.scores} + mma_g * {capacity} + value_key + {h}]\n"
                    for h in (0, 1, 8, 9)
                )
                + "".join(
                    f"{body}probability_frag[{e}] = probability_{h}.to({staged_element})\n"
                    for e, h in enumerate((0, 1, 8, 9))
                )
                + f"{body}mma_16816(value_acc, value_frag, probability_frag, {staged_element})\n"
                for ks in range(part_keys // 16)
            )
        )
        sums = groups * head_dim
        # Every warp has left the stages: the next item's first key stages
        # load during this item's tail (sums, stores, merge, cache append)
        # and the next item's staging.
        next_names = ("next_start", "next_cached_stop", "next_b", "next_kv_head")
        next_prefetch = (
            "            next_ready = cutlass.Int32(0)\n"
            f"            next_item = item + workers\n"
            f"            if next_item < cutlass.Int32({rows}) * in_use:\n"
            "                next_row = next_item // in_use\n"
            f"                next_b = next_row // {kv_heads * tiles}\n"
            f"                next_kv_head = next_row // {tiles} % {kv_heads}\n"
            "                next_start = first + (next_item % in_use) * chunk_keys\n"
            "                next_cached_stop = next_start + chunk_keys\n"
            "                if next_cached_stop > current_length:\n"
            "                    next_cached_stop = current_length\n"
            "                for prologue_tile in cutlass.range_constexpr(staged_stages - 2):\n"
            + staged_issue("                    ", "prologue_tile", "prologue_tile", k_index, next_names)
            + "                next_ready = cutlass.Int32(1)\n"
        )
        return (
            "            value_acc = accumulator_fragment()\n"
            f"            value_frag = a_fragment({staged_element})\n"
            f"            probability_frag = b_fragment({staged_element})\n"
            + staged_pipeline("            ", v_index, consume, prologue=False)
            # Lane (g, t) holds dimensions g and g + 8 of the warp's tile for
            # heads 2t and 2t + 1.
            + "".join(
                f"            value_head = mma_t * 2 + {i % 2}\n"
                f"            if value_head < {groups}:\n"
                f"                scratch[{layout.values} + (warp // {value_tiles_m}) * {sums} + value_head * {head_dim} + "
                f"(warp % {value_tiles_m}) * 16 + mma_g + {8 * (i // 2)}] = value_acc[{i}]\n"
                for i in range(4)
            )
            + "            cute.arch.sync_threads()\n"
            + next_prefetch
            + f"            for index in cutlass.range(thread, {sums}, {threads}):\n"
            f"                value_head = index // {head_dim}\n"
            f"                value_dim = index % {head_dim}\n"
            f"                value = scratch[{layout.values} + index]\n"
            + "".join(
                f"                value = value + scratch[{layout.values} + {part * sums} + index]\n"
                for part in range(1, value_parts)
            )
            + "                if in_use == cutlass.Int32(1):\n"
            f"                    {out_elem('b', 'head_base + value_head', 'value_dim')} = value.to({out_element})\n"
            "                else:\n"
            "                    cute.arch.store(\n"
            f'                        floats.iterator + partials + chunk * {sums} + index, value, cop="cg"\n'
            "                    )\n"
            "            cute.arch.sync_threads()\n"
        )

    def value_pass(tile: range) -> str:
        if vector_values:
            # Loads first, one vector per key, then the sums: a key past the
            # cached range reads the last cached row with weight 0, and each
            # probability is read from scratch at its use, so only the rows
            # stay live while the iteration's loads are in flight.
            loads_ = "\n".join(
                f"                key_{u} = base + {u * warps}\n"
                f"                weight_{u} = cutlass.Float32(1.0)\n"
                f"                if key_{u} >= cached_stop:\n"
                f"                    key_{u} = cached_stop - cutlass.Int32(1)\n"
                f"                    weight_{u} = cutlass.Float32(0.0)\n"
                f"                vrow_{u} = cute.make_tensor(cute.make_ptr({kv_element}, "
                f"({kv_row_slice(v_index, 'b', f'key_{u}', 'kv_head')}.iterator + lane * {dims_per_lane}).toint(), "
                f"cute.AddressSpace.gmem, assumed_align={2 * dims_per_lane}), cute.make_layout({dims_per_lane})).load()"
                for u in range(unroll)
            )
            sums = "\n".join(
                "\n".join(
                    f"                row_{u}_{j} = vrow_{u}[{j}].to(cutlass.Float32)"
                    for j in range(dims_per_lane)
                )
                + "\n"
                + "\n".join(
                    f"                probability_{u}_{g} = {score_load(g, f'key_{u}')} * weight_{u}\n"
                    + lines(
                        "value_{g}_{j} = value_{g}_{j} + probability_{u}_{g} * row_{u}_{j}",
                        "                ",
                        u=u,
                        g=g,
                    )
                    for g in tile
                )
                for u in range(unroll)
            )
        else:
            loads_ = "\n".join(
                f"                key_{u} = base + {u * warps}\n"
                + "\n".join(f"                probability_{u}_{g} = cutlass.Float32(0.0)" for g in tile)
                + f"\n                if key_{u} < cached_stop:\n"
                + "\n".join(
                    f"                    probability_{u}_{g} = {score_load(g, f'key_{u}')}"
                    for g in tile
                )
                + f"\n                else:\n                    key_{u} = cached_stop - cutlass.Int32(1)\n"
                + lines(
                    "row_{u}_{j} = " + kv_elem(v_index, "b", "key_{u}", "kv_head", "{d}") + ".to(cutlass.Float32)",
                    "                ",
                    u=u,
                )
                for u in range(unroll)
            )
            sums = "\n".join(
                lines(
                    "value_{g}_{j} = value_{g}_{j} + probability_{u}_{g} * row_{u}_{j}",
                    "                ",
                    u=u,
                    g=g,
                )
                for u in range(unroll)
                for g in tile
            )
        if warps == 1:
            if chunks == 1:
                reduce_heads = "".join(
                    lines(
                        out_elem("b", f"head_{g}", "{d}") + " = value_{g}_{j}.to(" + out_element + ")",
                        "            ",
                        store=True,
                        g=g,
                    )
                    + "\n"
                    for g in tile
                )
            else:
                reduce_heads = "".join(
                    "            if in_use == cutlass.Int32(1):\n"
                    + lines(
                        out_elem("b", f"head_{g}", "{d}") + " = value_{g}_{j}.to(" + out_element + ")",
                        "                ",
                        store=True,
                        g=g,
                    )
                    + "\n            else:\n"
                    + lines(
                        'cute.arch.store(floats.iterator + partials + (chunk * '
                        + str(groups)
                        + f" + {g}) * {head_dim} + {{d}}, value_{{g}}_{{j}}, cop=\"cg\")",
                        "                ",
                        store=True,
                        g=g,
                    )
                    + "\n"
                    for g in tile
                )
        else:
            reduce_heads = "".join(
                lines("scratch[" + str(layout.values) + " + warp * " + str(head_dim) + " + {d}] = value_{g}_{j}", "            ", store=True, g=g)
                + "\n            cute.arch.sync_threads()\n"
                f"            for d in cutlass.range(thread, {head_dim}, {threads}):\n"
                f"                value = scratch[{layout.values} + d]\n"
                f"                for other in cutlass.range_constexpr(1, {warps}):\n"
                f"                    value = value + scratch[{layout.values} + other * {head_dim} + d]\n"
                "                if in_use == cutlass.Int32(1):\n"
                f"                    {out_elem('b', f'head_{g}', 'd')} = value.to({out_element})\n"
                "                else:\n"
                "                    cute.arch.store(\n"
                f'                        floats.iterator + partials + (chunk * {groups} + {g}) * {head_dim} + d, value, cop="cg"\n'
                "                    )\n"
                "            cute.arch.sync_threads()\n"
                for g in tile
            )
        return (
            "\n".join(
                lines("value_{g}_{j} = cutlass.Float32(0.0)", "            ", g=g) for g in tile
            )
            + f"\n            for base in cutlass.range(start + warp, cached_stop, {unroll * warps}):\n"
            + loads_
            + "\n"
            + sums
            + "\n"
            + reduce_heads
        )

    exponentials = "\n".join(
        f"                _exp_{g} = cute.exp({score_load(g, 'key')} - "
        + (f"maximum_{g}" if warps == 1 else f"scratch[{layout.row_stats + 2 * g}]")
        + ")\n"
        f"                {score_store(g, 'key', f'_exp_{g}')}\n"
        f"                total_{g} = total_{g} + _exp_{g}"
        for g in range(groups)
    )
    probabilities = "\n".join(
        (
            f"                denominator = total_{g}\n"
            if warps == 1
            else f"                denominator = scratch[{layout.row_stats + 2 * g + 1}]\n"
        )
        + "                if denominator <= cutlass.Float32(0.0):\n"
        + "                    denominator = cutlass.Float32(1.0)\n"
        + f"                probability = ({score_load(g, 'key')} / denominator)"
        + f"{probability_round}\n"
        + f"                {score_store(g, 'key', 'probability')}"
        for g in range(groups)
    )

    cached_scores = (
        vector_scores("            ")
        if vector_keys
        else (
            f"{hoisted_query}            for key in cutlass.range(start + thread, cached_stop, {threads}):\n"
            f"                key_row = {kv_row_slice(k_index, 'b', 'key', 'kv_head')}.load().to(cutlass.Float32)\n"
            f"{scores_for('key_row', 'key', '                ')}\n"
        )
    )
    if staged:
        # Staged rows only for chunks of at least DECODE_STAGED_MIN_KEYS keys
        # (decided at run time, the same for every item of a call): a
        # 65-key chunk would zero-fill most of its 128-key iterations.
        cached_scores = (
            f"            if {staged_when}:\n"
            "                if staged_chunks:\n"
            + staged_scores("                    ")
            + "                else:\n"
            + textwrap.indent(cached_scores, "        ")
            + "            else:\n"
            + textwrap.indent(cached_scores, "    ")
        )
    # The first value stages load while the softmax statistics run: every
    # thread has left the score loop (and its copies landed) at the CTA sync
    # of the maxima, so the stages are free.
    value_prefetch = (
        f"            if {staged_when}:\n"
        "                if staged_chunks:\n"
        "                    for prologue_tile in cutlass.range_constexpr(staged_stages - 2):\n"
        + staged_issue("                        ", "prologue_tile", "prologue_tile", v_index)
        if staged
        else ""
    )
    # Merges read every chunk's statistics and partials with loads whose
    # count is the compile-time chunk bound, so they issue together; chunks
    # past ``in_use`` are read but not used. A loop to the run-time ``in_use``
    # issued one coherent L2 load at a time (X2a: ~2 µs per exchange).
    pad = "                    "
    stats_merge = (
        "".join(
            f"{pad}stat_max_{o} = cute.arch.load(floats.iterator + stats + ({o} * {groups} + thread) * 2, cutlass.Float32, cop=\"cg\")\n"
            f"{pad}stat_sum_{o} = cute.arch.load(floats.iterator + stats + ({o} * {groups} + thread) * 2 + 1, cutlass.Float32, cop=\"cg\")\n"
            for o in range(chunks)
        )
        + f"{pad}row_maximum = stat_max_0\n"
        + "".join(
            f"{pad}if in_use > cutlass.Int32({o}):\n"
            f"{pad}    row_maximum = cute.arch.fmax(row_maximum, stat_max_{o}, nan=True)\n"
            for o in range(1, chunks)
        )
        + f"{pad}row_total = cutlass.Float32(0.0)\n"
        + "".join(
            f"{pad}if in_use > cutlass.Int32({o}):\n"
            f"{pad}    row_total = row_total + stat_sum_{o} * cute.exp(stat_max_{o} - row_maximum)\n"
            for o in range(chunks)
        )
    )
    # Chunk o's partial is normalized by its own statistics; its weight in
    # the row is l_o exp(m_o - m) / l (zero for chunks past ``in_use``), kept
    # per head in the value scratch, which is free once the value sums are.
    chunk_weights = (
        f"{pad}if row_total <= cutlass.Float32(0.0):\n"
        f"{pad}    row_total = cutlass.Float32(1.0)\n"
        + "".join(
            f"{pad}weight_{o} = cutlass.Float32(0.0)\n"
            f"{pad}if in_use > cutlass.Int32({o}):\n"
            f"{pad}    weight_{o} = stat_sum_{o} * cute.exp(stat_max_{o} - row_maximum) / row_total\n"
            f"{pad}scratch[{layout.values} + {o * groups} + thread] = weight_{o}\n"
            for o in range(chunks)
        )
    )
    vpad = "                        "
    value_merge = (
        "".join(
            f"{vpad}part_{o} = cute.arch.load(floats.iterator + partials + {o * groups * head_dim} + index, cutlass.Float32, cop=\"cg\")\n"
            for o in range(chunks)
        )
        + f"{vpad}value = cutlass.Float32(0.0)\n"
        + "".join(
            f"{vpad}if in_use > cutlass.Int32({o}):\n"
            f"{vpad}    value = value + part_{o} * scratch[{layout.values} + {o * groups} + merge_head]\n"
            for o in range(chunks)
        )
    )
    # A counted consumer (schedule._count_gemm_inputs) waits on one counter
    # per query head. The row's output is final once its single chunk or the
    # merging last chunk has stored it and passed the CTA barrier after the
    # stores, so thread 0's release is cumulative over every thread's store.
    publish = (
        ("            cute.arch.sync_warp()\n" if warps == 1 else "")
        + "            if publish_base != cutlass.Int32(0):\n"
        "                if thread == 0:\n"
        "                    final = cutlass.Int32(1)\n"
        + (
            "                    if in_use > cutlass.Int32(1):\n"
            "                        if scratch[0] == cutlass.Float32(0.0):\n"
            "                            final = cutlass.Int32(0)\n"
            if chunks > 1
            else ""
        )
        + "                    if final == cutlass.Int32(1):\n"
        f"                        for g in cutlass.range_constexpr({groups}):\n"
        "                            cute.arch.red(\n"
        f"                                counters.iterator + publish_base + b * {query_heads} + head_base + g,\n"
        "                                cutlass.Int32(1),\n"
        '                                op="add",\n'
        '                                dtype="s32",\n'
        '                                sem="release",\n'
        '                                scope="gpu",\n'
        "                            )\n"
        if publish_heads
        else ""
    )
    value_passes = "".join(value_pass(range(first, first + head_tile)) for first in range(0, groups, head_tile))
    if staged:
        value_passes = (
            f"            if {staged_when}:\n"
            "                if staged_chunks:\n"
            + textwrap.indent(staged_values(range(groups)), "        ")
            + "                else:\n"
            + textwrap.indent(value_passes, "        ")
            + "            else:\n"
            + textwrap.indent(value_passes, "    ")
        )
    # Staged rows: whether the previous item issued this item's key prologue.
    # Copy slots and mma lane coordinates depend only on the thread: set
    # once, before the run-time staged branches that use them.
    next_ready_init = (
        "    next_ready = cutlass.Int32(0)\n"
        f"    staged_chunks = chunk_keys >= cutlass.Int32({DECODE_STAGED_MIN_KEYS})\n"
        + staged_setup("    ")
        if staged
        else ""
    )
    max_reduce_block = (
        per_head("maximum_{g} = cute.arch.warp_reduction_max(maximum_{g})", "            ")
        + "\n            cute.arch.sync_warp()\n"
        if warps == 1
        else (
            f"{warp_statistics('maximum', 'max')}{value_prefetch}            if thread < {groups}:\n"
            f"                chunk_maximum = scratch[{layout.values} + thread]\n"
            f"                for other in cutlass.range_constexpr(1, {warps}):\n"
            f"                    chunk_maximum = cute.arch.fmax(chunk_maximum, scratch[{layout.values} + other * {groups} + thread], nan=True)\n"
            f"                scratch[{layout.row_stats} + thread * 2] = chunk_maximum\n"
            "            cute.arch.sync_threads()\n"
        )
    )
    sum_reduce_block = (
        per_head("total_{g} = cute.arch.warp_reduction_sum(total_{g})", "            ")
        + "\n"
        + (
            "            if in_use > cutlass.Int32(1) and lane == 0:\n"
            + "".join(
                f"                cute.arch.store(floats.iterator + stats + (chunk * {groups} + {g}) * 2, maximum_{g}, cop=\"cg\")\n"
                f"                cute.arch.store(floats.iterator + stats + (chunk * {groups} + {g}) * 2 + 1, total_{g}, cop=\"cg\")\n"
                for g in range(groups)
            )
            if chunks > 1
            else ""
        )
        if warps == 1
        else (
            f"{warp_statistics('total', 'sum')}            if thread < {groups}:\n"
            f"                chunk_total = scratch[{layout.values} + thread]\n"
            f"                for other in cutlass.range_constexpr(1, {warps}):\n"
            f"                    chunk_total = chunk_total + scratch[{layout.values} + other * {groups} + thread]\n"
            f"                scratch[{layout.row_stats} + thread * 2 + 1] = chunk_total\n"
            + (
                "                if in_use > cutlass.Int32(1):\n"
                f"                    cute.arch.store(floats.iterator + stats + (chunk * {groups} + thread) * 2, scratch[{layout.row_stats} + thread * 2], cop=\"cg\")\n"
                f"                    cute.arch.store(floats.iterator + stats + (chunk * {groups} + thread) * 2 + 1, chunk_total, cop=\"cg\")\n"
                if chunks > 1
                else ""
            )
            + "            # One pass (online FlashDecoding): each chunk normalizes by its\n"
            + "            # own maximum and sum; the last chunk to arrive rescales.\n"
            + "            cute.arch.sync_threads()\n"
        )
    )
    merge_block = (
        f'''            if in_use > cutlass.Int32(1):
                cute.arch.fence_acq_rel_gpu()
                cute.arch.sync_threads()
                if thread == 0:
                    arrived = cute.arch.atomic_add(
                        counters.iterator + counter_base + row,
                        cutlass.Int32(1),
                        sem="acq_rel",
                        scope="gpu",
                    )
                    scratch[0] = cutlass.Float32(0.0)
                    if arrived == in_use - cutlass.Int32(1):
                        scratch[0] = cutlass.Float32(1.0)
                cute.arch.sync_threads()
                # Only the last chunk merges; the others leave without waiting.
                if scratch[0] != cutlass.Float32(0.0):
                    cute.arch.fence_acq_rel_gpu()
                    if thread < {groups}:
{textwrap.indent(stats_merge + chunk_weights, "    ")}                    cute.arch.sync_threads()
                    for index in cutlass.range(thread, {groups * head_dim}, {threads}):
                        merge_head = index // {head_dim}
{value_merge}                        {out_elem('b', f'head_base + index // {head_dim}', f'index % {head_dim}')} = value.to({out_element})
                    if thread == 0:
                        # Every chunk has arrived: reset for the next phase.
                        cute.arch.atomic_exch(
                            counters.iterator + counter_base + row,
                            cutlass.Int32(0),
                            sem="relaxed",
                            scope="gpu",
                        )
                cute.arch.sync_threads()
'''
        if chunks > 1
        else ""
    )
    block = f'''{choose_in_use}    chunk_keys = (visible + in_use - cutlass.Int32(1)) // in_use
{write_pass}{next_ready_init}    # Only the chunks in use are items, row-major so a row's items are
    # consecutive (see the deadlock note above).
    for item in cutlass.range(block, cutlass.Int32({rows}) * in_use, workers):
        row = item // in_use
        chunk = item % in_use
        if True:
            b = row // {kv_heads * tiles}
            kv_head = row // {tiles} % {kv_heads}
            head_base = kv_head * {group_size} + row % {tiles} * {groups}
            start = first + chunk * chunk_keys
            stop = start + chunk_keys
            if stop > keys:
                stop = keys
            # Cached keys come from the cache; the new key at current_length
            # (in the last chunk) from new_k and new_v.
            cached_stop = stop
            if cached_stop > current_length:
                cached_stop = current_length
{f"            staged_iterations = (cached_stop - start + {staged_keys - 1}) // {staged_keys}{chr(10)}" if staged else ""}            scores = float_base + (row * {chunks} + chunk) * {groups * capacity}
            stats = float_base + {stats_base} + row * {chunks * groups * 2}
            partials = float_base + {partial_base} + row * {chunks * groups * head_dim}
{staging}            cute.arch.sync_threads()
            # Scores: one key per thread, whole rows per load, every head of
            # the group per row.
{per_head("maximum_{g} = cutlass.Float32(-1.0e30)", "            ")}
{cached_scores}{max_reduce_block}            # Exponentials against the chunk maximum and their sums.
{per_head("total_{g} = cutlass.Float32(0.0)", "            ")}
            for key in cutlass.range(start + thread, stop, {threads}):
{exponentials}
{sum_reduce_block}            # Normalized BF16 probabilities replace the scores.
            for key in cutlass.range(start + thread, stop, {threads}):
{probabilities}
            cute.arch.sync_threads()
            # Value sum: warps take keys, lanes the head dimensions; each
            # iteration issues the loads of several keys before accumulating
            # them in key order. Keys past the cached range read the last
            # cached key with probability 0. Each head's warp partials are
            # summed in warp order through shared scratch.
{value_passes}{merge_block}{publish}            cute.arch.sync_threads()

'''
    return _DecodeVariant(block, rows * chunks, floats, rows, staged)
