"""Shared CUDA softmax attention contracts, geometry planning, and provider base.

Provides ``AttentionProviderBase`` (parameterizable directly for ``sm80``,
``sm90``, and ``sm100`` without per-generation boilerplate subclasses),
``plan_attention_body`` (single source of truth for ``BodyPlan`` geometry,
tiling, and scratch shared identically by planning and emission), and
``emit_attention_body``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Any

from .....graph import Region
from .....ir import IndexedLoad
from .....ops import RAW_SCORE, Attention, NumericalPolicy
from .....ops.attention import absorbed_kv_scatters
from ....interface import (
    BodyConfig,
    BodyPlan,
    CandidateSet,
    LayoutContract,
    ParticipantContract,
    PipelineContract,
    ProviderRejection,
    ResourceEvidence,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    SyncContract,
    TensorLayout,
    TileContract,
)
from ...config import attention_staged_enabled
from ...interface import FlashDecodeAdapter, TableGemmAdapter, TargetFacts, widened_participants
from ..expr_emit import (
    HALF_DTYPES,
    binding_indices,
    cast_expression,
    cutlass_dtype,
    emit_expression,
    float32_literal,
)

if TYPE_CHECKING:
    from ...hardware.device import DeviceTree

# Architectures served by the non-staged sm80+ attention provider.
SM80_ATTENTION_ARCHITECTURES = frozenset({"sm80", "sm86", "sm89", "sm103", "sm120", "sm121"})

# Row-wise online attention tile & default warp count.
PREFILL_KV_TILE = 128
_ROW_WARPS = 4

# Keys per warp iteration of the split-context decode value sum.
_VALUE_UNROLL = 16

# Split-context decode constants.
DECODE_MAX_CHUNKS = 16
DECODE_PACKED_FLOATS = 512
DECODE_PACKED_HEAD_DIM = 128
DECODE_SCORE_UNROLL = 4
DECODE_VALUE_VECTOR = True

ATTENTION_STAGING_SYMBOL = "_ATTENTION_STAGING_BYTES"
DECODE_STAGED_KEYS = 64
DECODE_STAGED_MIN = 4
DECODE_STAGED_MAX = 12
DECODE_STAGED_MIN_KEYS = 256

_STATIC_SHORT_CACHE_LIMIT = 256
_TRAJECTORY_PLANNING_FLOOR = 1024

# Each policy dtype as the conversions that round a Float32 to it.
_ROUNDINGS = {
    "torch.bfloat16": ".to(cutlass.BFloat16).to(cutlass.Float32)",
    "torch.float16": ".to(cutlass.Float16).to(cutlass.Float32)",
    "torch.float32": "",
}


class UnsupportedAttentionBody(ValueError):
    """Raised when an attention program cannot be lowered to a CUDA attention body."""


# --------------------------------------------------------------------------
# Split-context decode timing rates (device-tree backed, zero circular imports)


@dataclass(frozen=True)
class DecodeRates:
    """Measured per-device split-context decode attention rates from
    ``DeviceTree.bodies["attention_decode"]``."""

    item_fixed_s: float
    item_min_work_s: float
    exchange_s: float
    merge_head_s: float
    merge_dim_s: float
    key_s: tuple[tuple[int, float], ...]
    head_key_s: float
    pass_s: float

    @classmethod
    def from_tree(cls, tree: DeviceTree) -> DecodeRates:
        rates = tree.body("attention_decode")
        return cls(
            item_fixed_s=rates["item_fixed_s"],
            item_min_work_s=rates["item_min_work_s"],
            exchange_s=rates["exchange_s"],
            merge_head_s=rates["merge_head_s"],
            merge_dim_s=rates["merge_dim_s"],
            key_s=tuple(
                sorted(
                    (int(name.removeprefix("key_s_")), value)
                    for name, value in rates.items()
                    if name.startswith("key_s_")
                )
            ),
            head_key_s=rates["head_key_s"],
            pass_s=rates["pass_s"],
        )

    def key_seconds(self, heads: int, head_dim: int) -> float:
        base = dict(self.key_s).get(head_dim)
        if base is None:
            nearest, value = min(self.key_s, key=lambda item: abs(item[0] - head_dim))
            base = value * head_dim / nearest
        return base + (heads - 1) * self.head_key_s


@cache
def default_decode_rates() -> DecodeRates:
    """Hopper spec file's decode rates: fallback when no device tree is given."""
    from ...hardware.device import load_spec

    return DecodeRates.from_tree(load_spec("h100"))


def decode_split_seconds(
    rows: int,
    workers: int,
    heads: int,
    head_dim: int,
    keys: int,
    chunks: int,
    rates: DecodeRates,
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


def decode_rates_of(config: BodyConfig) -> DecodeRates:
    """The rates a decode body was configured with."""
    return config.evidence.measurements.get("decode_rates") or default_decode_rates()


# --------------------------------------------------------------------------
# Canonical eligibility, geometry, and binding helpers


def fast_short_max_keys(head_dim: int) -> int:
    """Maximum keys supported by the SMEM-staged ``fast_short`` decode path."""
    return min(256, 32768 // (head_dim * 2))


def is_fast_short_eligible(
    *,
    batch: int,
    head_dim: int,
    has_rope_prologues: bool,
    has_reduction_prologue: bool = False,
    allow_staging: bool = True,
    window: int = 0,
    has_mods: bool = False,
) -> bool:
    """Single canonical eligibility check shared by ``plan_body``, ``decode``,
    and autotuners so body selection and tuning never disagree."""
    return (
        allow_staging
        and attention_staged_enabled()
        and batch == 1
        and head_dim in {64, 128}
        and window == 0
        and not has_mods
        and has_rope_prologues
        and not has_reduction_prologue
    )


def planning_kv_length(capacity: int | None, observed_valid: int | None) -> int | None:
    """Effective KV length for planning a static-shape CUDA decode cache.

    When ``capacity <= 256``, decode stays in the short-context regime and uses
    ``min(capacity, observed)``. When ``capacity > 256``, a single compiled
    megakernel serves growth up to ``capacity`` without recapture, lifting
    small trace-time lengths to ``min(capacity, 1024)``.
    """
    if observed_valid is None:
        return capacity
    if capacity is None:
        return max(1, observed_valid)
    clamped = min(capacity, max(1, observed_valid))
    if capacity <= _STATIC_SHORT_CACHE_LIMIT:
        return clamped
    return max(clamped, min(capacity, _TRAJECTORY_PLANNING_FLOOR))


def split_decode_head_dim(head_dim: int) -> bool:
    """Head dims served by split-context decode: whole 16-byte vectors up to 256."""
    return head_dim % 8 == 0 and head_dim <= 256


def _numerics_supported(numerics: NumericalPolicy) -> bool:
    return (
        numerics.score_dtype in _ROUNDINGS
        and numerics.probability_dtype in _ROUNDINGS
        and numerics.statistics_dtype == "torch.float32"
        and numerics.accumulator_dtype == "torch.float32"
    )


def _mask_rounding(score_round: str) -> str:
    """HF eager adds the mask to the rounded scaled score and keeps its dtype."""
    for dtype, rounding in _ROUNDINGS.items():
        if rounding and rounding == score_round:
            return f".to({cutlass_dtype(dtype)})"
    return ""


def decode_window(attention: Attention) -> int:
    """Keys a decode query sees (its own included), 0 for unbounded."""
    offsets = attention.mask.window_offsets
    return 1 - offsets[0] if offsets is not None else 0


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
    load: Any,
    head_variable: str,
    binding_index: int,
    dimension_variable: str = "d",
    *,
    s_variable: str = "s",
    k_variable: str = "key",
) -> str:
    indices = []
    for axis in load.axes:
        if isinstance(axis, str):
            if axis == "k":
                indices.append(k_variable)
            elif axis == "s":
                indices.append(s_variable)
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
    """Canonical input ``value_id`` order for attention programs so layers with
    absorbed KV scatters sharing ``valid_length`` vs a separate ``write_pos``
    bind identical ``tensor_bindings`` indices (write-slot always last)."""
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


def attention_bindings(program: Any) -> tuple[dict[str, int], int]:
    """Each load's ``tensor_bindings`` index and the output binding index."""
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


_bindings = attention_bindings


def output_is_4d(program: Any, attention: Attention | None = None) -> bool:
    """Whether the attention output is bound in 4-D ``[B, H, S, D]`` form."""
    from .....plan import TensorBufferLayout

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
        store.dtype,
        tuple(target),
        (target[1] * head_stride, head_stride, seq_stride, dim_stride),
        16,
    )
    return flat.same_dense_memory(shaped)


def mod_statements(
    attention: Attention,
    program: Any,
    coordinates: Mapping[str, str],
    indent: str,
    score: str = "score",
) -> str:
    """Emit statements applying ``flex_attention``'s ``score_mod`` and
    ``mask_mod`` to FP32 ``score`` at ``coordinates`` using explicit
    ``load_exprs`` (zero global ``ContextVar`` state)."""
    if attention.score_mod_expr is None and attention.mask_mod_expr is None:
        return ""
    loads = (*program.loads, IndexedLoad(RAW_SCORE, f"<{RAW_SCORE}>", (), (), "torch.float32"))
    base_indices, next_index = attention_bindings(program)
    indices = {**base_indices, RAW_SCORE: next_index}
    hoisted = {RAW_SCORE: score}
    lines: list[str] = []
    if attention.score_mod_expr is not None:
        value = emit_expression(
            attention.score_mod_expr, indices, coordinates, loads, load_exprs=hoisted
        )
        lines.append(f"{indent}{score} = {cast_expression(value, 'torch.float32').code}\n")
    if attention.mask_mod_expr is not None:
        keep = emit_expression(
            attention.mask_mod_expr, indices, coordinates, loads, load_exprs=hoisted
        )
        lines.append(
            f"{indent}if not ({cast_expression(keep, 'torch.bool').code}):\n"
            f"{indent}    {score} = {float32_literal(float('-inf'))}\n"
        )
    return "".join(lines)


def row_tile(kv_length: int) -> int:
    """Keys per tile of the row body (whole warps up to ``PREFILL_KV_TILE``)."""
    return min(PREFILL_KV_TILE, max(32, -(-kv_length // 32) * 32))


def row_scratch_bytes(head_dim: int, kv_length: int, warps: int = _ROW_WARPS) -> int:
    """Shared scratch of the warp-per-row body (scores + query row per warp)."""
    return warps * (row_tile(kv_length) + head_dim) * 4


def attention_sync_contract(program: Any, name: str) -> SyncContract:
    """Split-context decode over contiguous row-major output publishes one
    counter per query head (``head_dim`` elements)."""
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


# --------------------------------------------------------------------------
# Generated body, BodyPlan details, and single-source-of-truth planner


@dataclass(frozen=True)
class GeneratedAttentionBody:
    """Device-callable CUDA attention body implementing ``GeneratedBody``."""

    source: str
    threads_per_worker: int = 128
    tile_count: int = 1
    work_step: int = 1
    # Phase scratch (FP32 elements, Int32 counters) passed via epilogue.
    phase_floats: int = 0
    phase_counters: int = 0
    # Whether the body uses kernel-lent shared staging memory.
    staging: bool = False
    internal_turnstile: bool = False
    # Optional host-prepared CuTe object: ``(module_symbol, spec)``.
    flash: tuple[str, dict[str, Any]] | None = None
    # For prologue-hoisted FlashDecodeSm90 phases: ``(k_col, v_col)``.
    flash_kv_columns: tuple[int, int] | None = None


@dataclass(frozen=True)
class AttentionBodyPlan:
    """Typed plan details stored on ``BodyPlan.details`` for attention bodies."""

    mode: str  # "split_decode" | "tensor_core_prefill" | "row"
    is_split_decode: bool
    query_length: int
    kv_length: int
    score_round: str
    probability_round: str
    kv_write: tuple[str, int] | None
    allow_staging: bool
    plan: Any  # SplitDecodePlan | PrefillMmaPlan | RowAttentionPlan


def plan_attention_body(
    program: Any,
    config: BodyConfig,
    *,
    workers: int | None = None,
    allow_staging: bool = True,
) -> BodyPlan:
    """Single source of truth for attention geometry, tiling, and scratch.

    Consumed identically by ``AttentionProviderBase.plan_body`` (scheduling /
    costing) and ``emit_attention_body`` (code emission) so planning and
    emission can never drift. Honors ``allow_staging`` faithfully.
    """
    from .decode import plan_split_decode
    from .prefill import (
        _prefill_mma_rejection,
        plan_row_attention,
        plan_tensor_core_prefill,
        prefill_mma_scratch_bytes,
    )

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
    if not isinstance(attention.scale, (int, float)):
        raise UnsupportedAttentionBody("attention scale must be static")
    if not _numerics_supported(attention.numerics):
        raise UnsupportedAttentionBody("attention numerics are not BF16-or-float32 rounding")
    score_round = _ROUNDINGS[attention.numerics.score_dtype]
    probability_round = _ROUNDINGS[attention.numerics.probability_dtype]

    loads, _ = attention_bindings(program)
    if not {"attention:q", "attention:k", "attention:v"} <= set(loads):
        raise UnsupportedAttentionBody("attention body lacks Q/K/V bindings")
    query_length = _attention_sequence_length(attention.q)
    key_load = next(load for load in program.loads if load.id == "attention:k")
    kv_length = _attention_sequence_length(key_load)
    if not isinstance(query_length, int) or not isinstance(kv_length, int):
        raise UnsupportedAttentionBody("attention sequence lengths must be static")

    vlen_bound = "attention:valid_length" in loads and query_length == 1
    scatters = absorbed_kv_scatters(program)
    kv_write: tuple[str, int] | None = None
    is_split_decode = False

    if scatters:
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
        kv_write = (write.index_load_id, write.index_offset)
        is_split_decode = True
    elif attention.prologues:
        raise UnsupportedAttentionBody("query and key prologues need the split-context decode body")
    elif (
        vlen_bound
        and workers is not None
        and split_decode_head_dim(head_dim)
        and attention.mask.kind in {"none", "additive_tensor", "typed_where", "stateful_causal"}
    ):
        is_split_decode = True

    threads = config.participants.participating_threads
    if is_split_decode:
        assert workers is not None
        split_plan = plan_split_decode(
            program=program,
            loads=loads,
            batch=batch,
            kv_heads=query_heads // group_size,
            group_size=group_size,
            head_dim=head_dim,
            kv_length=kv_length,
            threads=threads,
            workers=workers,
            scratch_bytes=config.scratch.size_bytes,
            prologues=attention.prologues,
            window=decode_window(attention),
            attention=attention,
            rates=decode_rates_of(config),
            has_kv_write=kv_write is not None,
            allow_staging=allow_staging,
        )
        return BodyPlan(
            tile_count=split_plan.tile_count,
            threads_per_worker=threads,
            scratch_bytes=split_plan.scratch_bytes,
            work_step=1,
            details=AttentionBodyPlan(
                mode="split_decode",
                is_split_decode=True,
                query_length=query_length,
                kv_length=kv_length,
                score_round=score_round,
                probability_round=probability_round,
                kv_write=kv_write,
                allow_staging=allow_staging,
                plan=split_plan,
            ),
        )

    if (
        _prefill_mma_rejection(program, attention, query_length) is None
        and config.scratch.size_bytes >= prefill_mma_scratch_bytes(head_dim)
    ):
        mma_plan = plan_tensor_core_prefill(
            attention,
            config,
            query_length=query_length,
            probability_round=probability_round,
            workers=workers,
        )
        return BodyPlan(
            tile_count=mma_plan.tile_count,
            threads_per_worker=mma_plan.threads,
            scratch_bytes=mma_plan.scratch_bytes,
            work_step=1,
            details=AttentionBodyPlan(
                mode="tensor_core_prefill",
                is_split_decode=False,
                query_length=query_length,
                kv_length=kv_length,
                score_round=score_round,
                probability_round=probability_round,
                kv_write=None,
                allow_staging=allow_staging,
                plan=mma_plan,
            ),
        )

    row_plan = plan_row_attention(
        attention, config, query_length=query_length, kv_length=kv_length
    )
    return BodyPlan(
        tile_count=row_plan.tile_count,
        threads_per_worker=row_plan.threads,
        scratch_bytes=row_plan.scratch_bytes,
        work_step=1,
        details=AttentionBodyPlan(
            mode="row",
            is_split_decode=False,
            query_length=query_length,
            kv_length=kv_length,
            score_round=score_round,
            probability_round=probability_round,
            kv_write=None,
            allow_staging=allow_staging,
            plan=row_plan,
        ),
    )


def emit_attention_body(
    program: Any,
    config: BodyConfig,
    *,
    workers: int | None = None,
    publish_heads: bool = False,
    allow_staging: bool = True,
    turnstile_wait: bool = False,
    body_plan: BodyPlan | None = None,
) -> GeneratedAttentionBody:
    """Emit an attention device body from its single-source-of-truth ``BodyPlan``."""
    from .decode import _split_decode_attention_body
    from .prefill import _row_body, _tensor_core_prefill_body

    planned = (
        body_plan
        if body_plan is not None
        else plan_attention_body(
            program, config, workers=workers, allow_staging=allow_staging
        )
    )
    details = planned.details
    assert isinstance(details, AttentionBodyPlan)
    attention = config.semantic.semantics
    assert isinstance(attention, Attention)
    grouping = attention.grouping
    loads, _ = attention_bindings(program)

    if details.mode == "split_decode":
        assert workers is not None
        return _split_decode_attention_body(
            program,
            loads,
            grouping.batch,
            grouping.kv_heads,
            grouping.group_size,
            grouping.head_dim,
            details.kv_length,
            attention.scale,
            config.participants.participating_threads,
            workers,
            config.scratch.size_bytes,
            attention.prologues,
            decode_window(attention),
            attention,
            decode_rates_of(config),
            publish_heads,
            valid_length_offset=attention.mask.valid_length_offset,
            kv_write=details.kv_write,
            round_scores=bool(details.score_round),
            round_probabilities=bool(details.probability_round),
            allow_staging=details.allow_staging,
            turnstile_wait=turnstile_wait,
            plan=details.plan,
        )

    if publish_heads:
        raise UnsupportedAttentionBody("only split-context decode publishes head counters")

    if details.mode == "tensor_core_prefill":
        return _tensor_core_prefill_body(
            program,
            attention,
            config,
            query_length=details.query_length,
            kv_length=details.kv_length,
            score_round=details.score_round,
            probability_round=details.probability_round,
            workers=workers,
            plan=details.plan,
        )

    return _row_body(
        program,
        attention,
        config,
        query_length=details.query_length,
        kv_length=details.kv_length,
        score_round=details.score_round,
        probability_round=details.probability_round,
        plan=details.plan,
    )


# --------------------------------------------------------------------------
# Parameterized AttentionProviderBase (serves sm80, sm90, sm100 directly)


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
    leaf_capacity_bytes: int = 0,
) -> BodyConfig:
    from .decode import (
        DECODE_WIDEST_CTA,
        decode_item_units,
        decode_scratch_bytes,
        fast_short_scratch_bytes,
    )
    from .prefill import _prefill_mma_rejection, prefill_mma_target_scratch_bytes

    attention = region.semantics
    assert isinstance(attention, Attention)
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
    if (
        tensor_core_prefill
        and not split
        and isinstance(query_length, int)
        and _prefill_mma_rejection(program, attention, query_length) is None
    ):
        scratch_bytes = max(
            scratch_bytes,
            prefill_mma_target_scratch_bytes(
                attention.grouping.head_dim,
                leaf_capacity_bytes,
            ),
        )
    if split:
        visible = min(kv_capacity, decode_window(attention) or kv_capacity)
        per_warp = (1 + attention.grouping.head_dim) * 4
        if attention.grouping.batch == 1 and attention.grouping.head_dim in {64, 128}:
            scratch_bytes = max(
                scratch_bytes,
                fast_short_scratch_bytes(DECODE_WIDEST_CTA // 32, attention.grouping.head_dim),
            )
        scratch_bytes = max(
            scratch_bytes,
            *(
                decode_scratch_bytes(attention.grouping, visible, cta_threads, workers, rates)
                - (
                    0
                    if decode_item_units(
                        attention.grouping.batch,
                        attention.grouping.kv_heads,
                        attention.grouping.group_size,
                        attention.grouping.head_dim,
                        cta_threads,
                        workers,
                        visible,
                        rates,
                    )
                    > 1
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
    out_axes = ("b", "h", "s", "d") if len(program.store.shape) == 4 else ("bh", "s", "d")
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
            semantics=attention,
        ),
        layouts=LayoutContract(layouts, {program.store.value_id: layouts[program.store.value_id]}),
        tiles=TileContract(
            worker_tile_shape=(1, 1, attention.grouping.head_dim),
            group_shape=(1, 1, 1),
            work_partition=(
                "one (row, key chunk) item per CTA" if split else "one query row per warp"
            ),
            accelerator_op_family=None,
            reduction_tile=(kv_capacity if split else row_tile(kv_capacity),),
        ),
        participants=ParticipantContract(
            participating_threads=threads,
            waiting_threads=0,
            participant_roles=warp_roles,
            private_state_per_thread=48,
        ),
        pipeline=PipelineContract(
            stage_count=3,
            barriers=(),
        ),
        scratch=ScratchContract(
            owner="cta",
            size_bytes=scratch_bytes,
            alignment_bytes=16,
            memory_space="smem",
        ),
        evidence=ResourceEvidence(
            measured=False,
            source="generated CuTe warp-MMA / online-row attention body (bodies/attention/)",
            revision="attention_v2",
            resources={
                "threads": threads,
                "shared_bytes": scratch_bytes,
                "registers_per_thread": 48,
            },
            measurements={
                **({"decode_rates": rates} if rates is not None else {}),
            },
        ),
    )


class AttentionProviderBase:
    """Parameterized CUDA softmax attention provider shared across sm80, sm90,
    and sm100 generations.

    Instantiated directly as
    ``AttentionProviderBase(provider_name=..., staged_rows=..., supported_architectures=...)``
    without per-generation boilerplate subclasses, or subclassed by
    ``FlashAttentionBodyProvider``.
    """

    provider_name: str = "attention"
    staged_rows: bool = True
    supported_architectures: frozenset[str] | None = None
    require_wgmma: bool = False
    require_warp_mma: bool = False

    def __init__(
        self,
        *,
        provider_name: str | None = None,
        staged_rows: bool | None = None,
        supported_architectures: frozenset[str] | Sequence[str] | None = None,
        require_wgmma: bool | None = None,
        require_warp_mma: bool | None = None,
    ) -> None:
        if provider_name is not None:
            self.provider_name = provider_name
        if staged_rows is not None:
            self.staged_rows = staged_rows
        if supported_architectures is not None:
            self.supported_architectures = frozenset(supported_architectures)
        if require_wgmma is not None:
            self.require_wgmma = require_wgmma
        if require_warp_mma is not None:
            self.require_warp_mma = require_warp_mma

    @property
    def supports_table_launch(self) -> bool:
        return False

    def table_gemm_adapter(self) -> TableGemmAdapter | None:
        return None

    def flash_adapter(self) -> FlashDecodeAdapter | None:
        return None

    def target_supported(self, target: TargetFacts) -> str | None:
        """Why ``target`` is not served, or None."""
        if (
            self.supported_architectures is not None
            and target.architecture not in self.supported_architectures
        ):
            archs = ", ".join(sorted(self.supported_architectures))
            return f"provider targets {archs} only"
        if target.threads_per_warp != 32:
            return "provider requires 32-thread warps"
        if self.require_wgmma and not target.supports_wgmma:
            return "provider requires WGMMA-capable sm90a target"
        if self.require_warp_mma and not target.supports_warp_mma:
            return "provider requires warp-level MMA (sm80+)"
        return None

    def decode_item_extra_s(self, config: BodyConfig, tree: Any) -> float:
        """Extra seconds per decode item beyond the device's attention rates."""
        return 0.0

    def describe_work(self, program: Any, config: BodyConfig, ctx: Any) -> Any:
        """Decode attention over a KV cache as split rows; other attention as generic work."""
        from ...planning.costmodel import attention_work, generic_phase_work
        from .decode import decode_row_split

        if not (
            program.family == "attention" and program.absorbed_scatters and program.bounded_reads
        ):
            return generic_phase_work(program, config, ctx)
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

    def plan_body(
        self,
        program: Any,
        config: BodyConfig,
        *,
        workers: int | None = None,
        allow_staging: bool | None = None,
        **options: Any,
    ) -> BodyPlan:
        return plan_attention_body(
            program,
            config,
            workers=workers,
            allow_staging=self.staged_rows if allow_staging is None else allow_staging,
        )

    def emit(
        self,
        program: Any,
        config: BodyConfig,
        *,
        workers: int | None = None,
        publish_heads: bool = False,
        turnstile_wait: bool = False,
        **options: Any,
    ) -> GeneratedAttentionBody:
        plan = self.plan_body(program, config, workers=workers)
        return emit_attention_body(
            program,
            config,
            workers=workers,
            publish_heads=publish_heads,
            allow_staging=self.staged_rows,
            turnstile_wait=turnstile_wait,
            body_plan=plan,
        )

    def widen(self, program: Any, config: BodyConfig, threads: int) -> BodyConfig:
        from .decode import fast_short_scratch_bytes

        head_dim = config.tiles.worker_tile_shape[-1]
        added_warps = (threads - config.participants.participating_threads) // 32
        split = config.tiles.work_partition.startswith("one (row, key chunk)")
        per_warp = 1 + head_dim if split else row_tile(config.tiles.reduction_tile[0]) + head_dim
        new_warps = threads // 32
        min_fast_bytes = (
            fast_short_scratch_bytes(new_warps, head_dim)
            if (split and head_dim in {64, 128})
            else 0
        )
        return replace(
            config,
            participants=widened_participants(config, threads),
            scratch=replace(
                config.scratch,
                size_bytes=max(
                    config.scratch.size_bytes + added_warps * per_warp * 4,
                    min_fast_bytes,
                ),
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
        if program.store.dtype not in HALF_DTYPES:
            return reject("attention output must be BF16 or FP16")
        allowed_outputs = {(program.store.value_id,)}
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
        loads.update(
            {load_id: prologue.operand for load_id, prologue in attention.prologues.items()}
        )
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
            or program.store.shape
            not in {
                (batch * query_heads, query_length, head_dim),
                (batch, query_heads, query_length, head_dim),
            }
        ):
            return reject("attention shapes do not match the captured access maps")

        vlen_bound = query_length == 1 and "attention:valid_length" in loads
        split = (
            policy.table_launch
            and split_decode_head_dim(head_dim)
            and vlen_bound
            and "attention:mask" not in loads
        )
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
            return reject("absorbed K/V scatters need the split-context decode body")
        if attention.prologues and not split:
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
                    if policy.device is not None
                    and hasattr(policy.device, "body")
                    and policy.device.body("attention_decode")
                    else None,
                    provider=self.provider_name,
                    tensor_core_prefill=policy.table_launch,
                    leaf_capacity_bytes=target.max_shared_memory_per_cta,
                ),
            ),
            (),
        )


__all__ = [
    "ATTENTION_STAGING_SYMBOL",
    "DECODE_MAX_CHUNKS",
    "DECODE_PACKED_FLOATS",
    "DECODE_PACKED_HEAD_DIM",
    "DECODE_SCORE_UNROLL",
    "DECODE_STAGED_KEYS",
    "DECODE_STAGED_MAX",
    "DECODE_STAGED_MIN",
    "DECODE_STAGED_MIN_KEYS",
    "DECODE_VALUE_VECTOR",
    "PREFILL_KV_TILE",
    "SM80_ATTENTION_ARCHITECTURES",
    "_ROUNDINGS",
    "_ROW_WARPS",
    "_VALUE_UNROLL",
    "AttentionBodyPlan",
    "AttentionProviderBase",
    "DecodeRates",
    "GeneratedAttentionBody",
    "UnsupportedAttentionBody",
    "_attention_access",
    "_attention_sequence_length",
    "_attention_shape_is_valid",
    "_bindings",
    "_mask_rounding",
    "_numerics_supported",
    "attention_bindings",
    "attention_input_value_ids",
    "attention_sync_contract",
    "decode_rates_of",
    "decode_split_seconds",
    "decode_window",
    "default_decode_rates",
    "emit_attention_body",
    "fast_short_max_keys",
    "is_fast_short_eligible",
    "mod_statements",
    "output_is_4d",
    "plan_attention_body",
    "planning_kv_length",
    "row_scratch_bytes",
    "row_tile",
    "split_decode_head_dim",
]
