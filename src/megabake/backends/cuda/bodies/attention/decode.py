"""Split-context CUDA decode attention planning and code emission.

Implements FlashDecoding over a static or dynamic KV cache:
- Split planning & scratch sizing (``decode_split_steps``, ``decode_packed_from``,
  ``decode_row_split``, ``decode_scratch_bytes``, ``decode_item_units``,
  ``plan_split_decode``)
- Short-context B=1 pre-turnstile SMEM-staged fast path (``_emit_fast_short_decode``)
  with symbolic ``_FastShortScratch`` layout and canonical vectorized RoPE/scatter
- General multi-chunk split-context emitter (``_split_decode_attention_body`` and
  ``_decode_variant``, supporting both staged ``mma.sync`` and direct-gmem paths).
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

from .....ops import Attention, HeadGrouping, Prologue
from ....interface import BodyConfig
from ...config import attention_staged_enabled
from ...runtime.primitives import format_jit_body
from ..expr_emit import HALF_DTYPES, cutlass_dtype
from ..vector_emit import (
    alignment_mask_init,
    emit_cp_async_16_copy,
    emit_warp_bfly_reduce,
    smem_vec_offset_tensor,
    smem_vec_tensor,
)
from .common import (
    _VALUE_UNROLL,
    ATTENTION_STAGING_SYMBOL,
    DECODE_MAX_CHUNKS,
    DECODE_PACKED_FLOATS,
    DECODE_PACKED_HEAD_DIM,
    DECODE_SCORE_UNROLL,
    DECODE_STAGED_KEYS,
    DECODE_STAGED_MAX,
    DECODE_STAGED_MIN,
    DECODE_STAGED_MIN_KEYS,
    DECODE_VALUE_VECTOR,
    DecodeRates,
    GeneratedAttentionBody,
    UnsupportedAttentionBody,
    attention_bindings,
    decode_rates_of,
    decode_split_seconds,
    decode_window,
    default_decode_rates,
    fast_short_max_keys,
    is_fast_short_eligible,
    mod_statements,
    output_is_4d,
    split_decode_head_dim,
)
from .prologues import prologue_staging
from .rope_prepass import emit_fast_short_rope_and_kv_scatter, extract_norm_rope_spec

_split_seconds = decode_split_seconds

DECODE_MAX_UNITS = 8
DECODE_UNIT_MIN_THREADS = 32
DECODE_WIDEST_CTA = 512
DECODE_UNIT_BARRIER = 8
DECODE_UNIT_SCRATCH_BYTES = 32 * 1024


@cache
def decode_split_steps(
    rows: int,
    workers: int,
    heads: int,
    head_dim: int,
    kv_length: int,
    rates: DecodeRates | None = None,
) -> tuple[tuple[int, int], ...]:
    """``(first visible key count, chunks in use)`` steps of the split cost model:
    never decreasing as keys grow, leaving no chunk empty (``(c - 1)**2 < K``)."""
    return _decode_split_steps(
        rows, workers, heads, head_dim, kv_length, rates or default_decode_rates()
    )


@cache
def _decode_split_steps(
    rows: int,
    workers: int,
    heads: int,
    head_dim: int,
    kv_length: int,
    rates: DecodeRates,
) -> tuple[tuple[int, int], ...]:
    limit = min(DECODE_MAX_CHUNKS, workers) if DECODE_MAX_CHUNKS else workers
    steps: list[tuple[int, int]] = []
    current = 1
    for keys in range(1, kv_length + 1):
        allowed = [
            chunks for chunks in range(1, limit + 1) if chunks == 1 or (chunks - 1) ** 2 < keys
        ]
        best = min(
            allowed,
            key=lambda chunks: (
                _split_seconds(rows, workers, heads, head_dim, keys, chunks, rates),
                chunks,
            ),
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
    """Visible key count from which a row packs the query heads of its KV group."""
    packed = decode_packed_heads(group_size, head_dim)
    if packed == 1:
        return kv_length + 1
    if (
        packed > 1
        and kv_length < DECODE_STAGED_MIN_KEYS
        and batch * kv_heads < workers
        and batch * kv_heads * group_size > workers
    ):
        return 1
    rates = rates or default_decode_rates()
    rows = batch * kv_heads * group_size
    one_steps = _decode_split_steps(rows, workers, 1, head_dim, kv_length, rates)
    packed_steps = _decode_split_steps(rows // packed, workers, packed, head_dim, kv_length, rates)
    first = kv_length + 1
    for keys in range(kv_length, 0, -1):
        one = _split_seconds(rows, workers, 1, head_dim, keys, _chunks_at(one_steps, keys), rates)
        grouped = _split_seconds(
            rows // packed,
            workers,
            packed,
            head_dim,
            keys,
            _chunks_at(packed_steps, keys),
            rates,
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
    ``workers`` CTAs (for cost modeling)."""
    attention = config.semantic.semantics
    grouping = attention.grouping
    rows = grouping.batch * grouping.query_heads
    if config.name != "attention_stateful_decode_rows" or not split_decode_head_dim(
        grouping.head_dim
    ):
        return RowSplit(rows, 1, 1, grouping.head_dim)
    visible = max(1, min(keys, decode_window(attention) or keys))
    packed = decode_packed_heads(grouping.group_size, grouping.head_dim)
    rates = decode_rates_of(config)
    packs = visible >= decode_packed_from(
        grouping.batch,
        grouping.kv_heads,
        grouping.group_size,
        grouping.head_dim,
        workers,
        visible,
        rates,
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
class _FastShortScratch:
    """Symbolic FP32 shared-scratch layout for ``_emit_fast_short_decode``.

    Replaces hardcoded raw offsets (``128``, ``400``, ``512``) with an
    exact, collision-free, 8-float (32-byte) aligned layout for any warp count.
    """

    warps: int
    head_dim: int
    max_keys: int

    @property
    def query(self) -> int:
        return 0

    @property
    def warp_max(self) -> int:
        return self.head_dim

    @property
    def scores(self) -> int:
        return self.warp_max + self.warps

    @property
    def warp_sum(self) -> int:
        return self.scores + self.max_keys

    @property
    def warp_out(self) -> int:
        raw = self.warp_sum + self.warps
        return (raw + 7) // 8 * 8

    @property
    def total_floats(self) -> int:
        return self.warp_out + self.warps * self.head_dim

    @property
    def total_bytes(self) -> int:
        return self.total_floats * 4


def fast_short_scratch_bytes(warps: int, head_dim: int) -> int:
    """Minimum shared scratch in bytes for ``_emit_fast_short_decode``."""
    return _FastShortScratch(warps, head_dim, fast_short_max_keys(head_dim)).total_bytes


@dataclass(frozen=True)
class _DecodeScratch:
    """Shared-scratch layout of the split-context decode body in FP32 elements."""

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
    """Query heads one item serves at long contexts: largest divisor of the KV
    group whose query rows fit in ``DECODE_PACKED_FLOATS``."""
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
        head_grouping.batch,
        head_grouping.kv_heads,
        head_grouping.group_size,
        head_grouping.head_dim,
        threads,
        workers,
        kv_length,
        rates,
    )
    if units == 1:
        return full
    return max(
        full,
        units
        * _unit_slice_bytes(
            head_grouping, kv_length, threads // units, workers * units, rates
        ),
    )


def _unit_slice_bytes(
    head_grouping: HeadGrouping,
    kv_length: int,
    threads: int,
    workers: int,
    rates: DecodeRates | None,
) -> int:
    return (
        -(
            -_decode_unit_scratch_bytes(
                head_grouping, kv_length, threads, workers, rates, scores=True
            )
            // 16
        )
        * 16
    )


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
    """How many independent items a CTA runs at once."""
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
            or candidate
            * _unit_slice_bytes(
                HeadGrouping(batch, kv_heads * group_size, kv_heads, head_dim),
                kv_length,
                unit_threads,
                workers * candidate,
                rates,
            )
            > DECODE_UNIT_SCRATCH_BYTES
        ):
            break
        units = candidate
        candidate *= 2
    return units


@dataclass(frozen=True)
class SplitDecodePlan:
    """Single source of truth for split-context decode geometry & fast paths."""

    threads: int
    units: int
    unit_threads: int
    unit_workers: int
    unit_scratch: int
    visible_limit: int
    packed_from: int
    reached: tuple[int, ...]
    fast_short_eligible: bool
    kv_group_units: bool
    single_warp_cta: bool
    tile_count: int
    scratch_bytes: int


def _fast_short_specs(
    program: Any,
    batch: int,
    kv_heads: int,
    group_size: int,
    head_dim: int,
    prologues: Mapping[str, Prologue] | None,
) -> tuple[Any, Any, Any, Any, Any] | None:
    """Validate all ``_emit_fast_short_decode`` preconditions once, shared by
    ``plan_split_decode`` and ``_emit_fast_short_decode``."""
    if not (prologues and "attention:q" in prologues and "attention:new_k" in prologues):
        return None
    q_spec = extract_norm_rope_spec(
        prologues["attention:q"], program, batch, kv_heads * group_size, head_dim
    )
    k_spec = extract_norm_rope_spec(
        prologues["attention:new_k"], program, batch, kv_heads, head_dim
    )
    if q_spec is None or q_spec.norm_info is not None or k_spec is None or k_spec.norm_info is not None:
        return None
    k_ld = next((load for load in program.loads if load.id == "attention:k"), None)
    v_ld = next((load for load in program.loads if load.id == "attention:v"), None)
    nv_ld = next((load for load in program.loads if load.id == "attention:new_v"), None)
    if k_ld is None or v_ld is None or nv_ld is None:
        return None
    kv_bhsd = len(k_ld.axes) == 4 and k_ld.axes[2] == "k"
    if not (
        kv_bhsd
        and k_ld.dtype == "torch.bfloat16"
        and v_ld.dtype == "torch.bfloat16"
        and nv_ld.dtype == "torch.bfloat16"
        and k_ld.strides
        and k_ld.strides[-1] == 1
        and v_ld.strides
        and v_ld.strides[-1] == 1
        and nv_ld.strides
        and nv_ld.strides[-1] == 1
    ):
        return None
    return q_spec, k_spec, k_ld, v_ld, nv_ld


def plan_split_decode(
    *,
    program: Any = None,
    loads: Mapping[str, int],
    batch: int,
    kv_heads: int,
    group_size: int,
    head_dim: int,
    kv_length: int,
    threads: int,
    workers: int,
    scratch_bytes: int,
    prologues: Mapping[str, Prologue] | None,
    window: int,
    attention: Attention | None,
    rates: DecodeRates | None,
    has_kv_write: bool,
    allow_staging: bool,
) -> SplitDecodePlan:
    """Compute canonical split-decode partitioning shared by ``plan_body`` and
    ``_split_decode_attention_body`` (honoring ``allow_staging``)."""
    packed = decode_packed_heads(group_size, head_dim)
    visible_limit = min(kv_length, window) if window else kv_length
    packed_from = decode_packed_from(
        batch, kv_heads, group_size, head_dim, workers, visible_limit, rates
    )
    reached = tuple(
        heads
        for heads, used in ((1, packed_from > 1), (packed, packed_from <= visible_limit))
        if used
    )
    units = decode_item_units(
        batch, kv_heads, group_size, head_dim, threads, workers, visible_limit, rates
    )
    while units > 1 and any(
        _DecodeScratch(threads // units // 32, heads, head_dim).bytes()
        > scratch_bytes // units // 16 * 16
        for heads in reached
    ):
        units //= 2
    unit_threads, unit_workers = threads // units, workers * units
    unit_scratch = scratch_bytes // units // 16 * 16
    warps_cta = threads // 32
    has_reduction_prologue = bool(
        prologues
        and any(stage.program.reduction_axes for p in prologues.values() for stage in p.stages)
    )
    fast_short_eligible = (
        has_kv_write
        and units == 1
        and threads in {256, 384, 512}
        and scratch_bytes >= fast_short_scratch_bytes(warps_cta, head_dim)
        and "attention:new_v" in loads
        and is_fast_short_eligible(
            batch=batch,
            head_dim=head_dim,
            has_rope_prologues=bool(
                prologues and "attention:q" in prologues and "attention:new_k" in prologues
            ),
            has_reduction_prologue=has_reduction_prologue,
            allow_staging=allow_staging,
            window=window,
            has_mods=bool(
                attention is not None
                and (attention.score_mod_expr is not None or attention.mask_mod_expr is not None)
            ),
        )
        and (
            program is None
            or _fast_short_specs(program, batch, kv_heads, group_size, head_dim, prologues)
            is not None
        )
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

    if kv_group_units:
        tile_count = batch * kv_heads
    else:
        tile_count = 1
        for heads_per_item in dict.fromkeys(reached):
            rows = batch * kv_heads * (group_size // heads_per_item)
            steps = decode_split_steps(
                rows, unit_workers, heads_per_item, head_dim, visible_limit, rates
            )
            chunks = steps[-1][1] if steps else 1
            tile_count = max(tile_count, rows * chunks)

    return SplitDecodePlan(
        threads=threads,
        units=units,
        unit_threads=unit_threads,
        unit_workers=unit_workers,
        unit_scratch=unit_scratch,
        visible_limit=visible_limit,
        packed_from=packed_from,
        reached=reached,
        fast_short_eligible=fast_short_eligible,
        kv_group_units=kv_group_units,
        single_warp_cta=single_warp_cta,
        tile_count=tile_count,
        scratch_bytes=scratch_bytes,
    )


@dataclass(frozen=True)
class _DecodeVariant:
    block: str
    tile_count: int
    phase_floats: int
    phase_counters: int
    staged: bool = False


def _emit_fast_short_decode(
    *,
    program: Any,
    loads: Mapping[str, int],
    output_index: int,
    batch: int,
    kv_heads: int,
    group_size: int,
    head_dim: int,
    scale: float,
    threads: int,
    prologues: Mapping[str, Prologue],
    attention: Attention | None,
    publish_heads: bool,
    round_scores: bool,
    round_probabilities: bool,
    turnstile_wait: bool,
) -> str:
    """Short-context B=1 pre-turnstile SMEM-staged RoPE+Attention fast path.

    Uses ``_FastShortScratch`` for symbolic scratch offsets and reuses
    ``emit_fast_short_rope_and_kv_scatter`` from ``rope_prepass.py``.
    """
    specs = _fast_short_specs(program, batch, kv_heads, group_size, head_dim, prologues)
    if specs is None:
        return ""
    q_spec_fs, k_spec_fs, k_ld, v_ld, nv_ld = specs

    warps_cta = threads // 32
    k_i = loads["attention:k"]
    v_i = loads["attention:v"]
    nv_i = loads["attention:new_v"]
    k_st = tuple(k_ld.strides)
    v_st = tuple(v_ld.strides)
    nv_st = tuple(nv_ld.strides)
    query_heads_f = kv_heads * group_size
    fast_max_keys = fast_short_max_keys(head_dim)
    fs_layout = _FastShortScratch(warps_cta, head_dim, fast_max_keys)
    fast_stage_bytes = 2 * fast_max_keys * head_dim * 2
    d_vecs = head_dim // 8
    rows_per_iter = threads // d_vecs
    r_per_warp = 32 // d_vecs
    dims_per_lane_out = head_dim // 32
    out_4d_f = output_is_4d(program, attention)
    out_el = (
        cutlass_dtype(program.store.dtype)
        if program.store.dtype in HALF_DTYPES
        else "cutlass.BFloat16"
    )
    sc_rnd = ".to(cutlass.BFloat16).to(cutlass.Float32)" if round_scores else ""
    pr_rnd = ".to(cutlass.BFloat16).to(cutlass.Float32)" if round_probabilities else ""
    align_slots = list(
        dict.fromkeys(
            [
                q_spec_fs.x_idx,
                q_spec_fs.cos_idx,
                q_spec_fs.sin_idx,
                k_spec_fs.x_idx,
                k_spec_fs.cos_idx,
                k_spec_fs.sin_idx,
                k_i,
                v_i,
                nv_i,
            ]
        )
    )
    align_ptrs = [f"tensor_bindings[{idx}].iterator.toint()" for idx in align_slots]
    align_init = alignment_mask_init(
        "_fast_misaligned", align_ptrs, indent="        ", to_int32=False
    )
    ts_wait_fast = (
        "            if ts_wait_epoch != cutlass.Int32(0):\n"
        "                if warp == 0:\n"
        "                    warp_wait_at_least(counters.iterator + ts_slot, ts_wait_epoch)\n"
        "                cute.arch.sync_threads()\n"
        if turnstile_wait
        else ""
    )
    rope_scatter_block = emit_fast_short_rope_and_kv_scatter(
        q_spec_fs,
        k_spec_fs,
        head_dim=head_dim,
        group_size=group_size,
        k_seq_stride=k_st[2],
        v_seq_stride=v_st[2],
        nv_idx=nv_i,
        nv_head_stride=nv_st[1],
        indent="            ",
    )
    score_bfly = "".join(
        f"{line}\n"
        for line in emit_warp_bfly_reduce(
            "_dot", "add", (8, 4, 2, 1) if d_vecs == 16 else (4, 2, 1), indent="                "
        )
    )
    v_bfly = "".join(
        f"{line}\n"
        for line in emit_warp_bfly_reduce(
            "_vt", "add", (16,) if r_per_warp == 2 else (16, 8), indent="                "
        )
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
    k_smem_load = smem_vec_tensor(
        "cutlass.BFloat16", f"_sk_base + _kr_clamped * {head_dim * 2} + _d_vec * 16", 8
    )
    v_smem_load = smem_vec_tensor(
        "cutlass.BFloat16", f"_sv_base + _kr * {head_dim * 2} + _d_vec * 16", 8
    )
    warp_out_store = smem_vec_offset_tensor(
        "cutlass.Float32",
        "scratch.iterator",
        f"{fs_layout.warp_out} + warp * {head_dim} + lane * 8",
        8,
    )
    return (
        f"    _fast_ok = cutlass.const_expr({ATTENTION_STAGING_SYMBOL} >= {fast_stage_bytes})\n"
        "    _fast_short = False\n"
        "    if cutlass.const_expr(_fast_ok):\n"
        f"{align_init}"
        f"        _fast_short = visible <= cutlass.Int32({fast_max_keys}) and write_pos >= cutlass.Int32(0) and write_pos < keys and _fast_misaligned == cutlass.Int64(0)\n"
        "    if _fast_short:\n"
        f"        for _head in cutlass.range(block, cutlass.Int32({query_heads_f}), workers, unroll=1):\n"
        f"            _kv_head = _head // cutlass.Int32({group_size})\n"
        f"            _k_hist_base = (tensor_bindings[{k_i}].iterator + cutlass.Int64(_kv_head) * {k_st[1]}).toint()\n"
        f"            _v_hist_base = (tensor_bindings[{v_i}].iterator + cutlass.Int64(_kv_head) * {v_st[1]}).toint()\n"
        "            _sk_base = staging_memory.toint()\n"
        f"            _sv_base = _sk_base + cutlass.Int32({fast_max_keys * head_dim * 2})\n"
        f"            _d_vec = thread % {d_vecs}\n"
        f"            _r_slot = thread // {d_vecs}\n"
        f"            for _kr in cutlass.range(_r_slot, write_pos, {rows_per_iter}, unroll=1):\n"
        f"{emit_cp_async_16_copy(f'_sk_base + _kr * {head_dim * 2} + _d_vec * 16', f'_k_hist_base + cutlass.Int64(_kr) * {k_st[2] * 2} + cutlass.Int64(_d_vec * 16)', 'cutlass.Boolean(True)', 'cutlass.BFloat16', indent='                ')}\n"
        f"{emit_cp_async_16_copy(f'_sv_base + _kr * {head_dim * 2} + _d_vec * 16', f'_v_hist_base + cutlass.Int64(_kr) * {v_st[2] * 2} + cutlass.Int64(_d_vec * 16)', 'cutlass.Boolean(True)', 'cutlass.BFloat16', indent='                ')}\n"
        "            if write_pos + cutlass.Int32(1) < keys:\n"
        f"                for _kr in cutlass.range(write_pos + cutlass.Int32(1) + _r_slot, keys, {rows_per_iter}, unroll=1):\n"
        f"{emit_cp_async_16_copy(f'_sk_base + _kr * {head_dim * 2} + _d_vec * 16', f'_k_hist_base + cutlass.Int64(_kr) * {k_st[2] * 2} + cutlass.Int64(_d_vec * 16)', 'cutlass.Boolean(True)', 'cutlass.BFloat16', indent='                    ')}\n"
        f"{emit_cp_async_16_copy(f'_sv_base + _kr * {head_dim * 2} + _d_vec * 16', f'_v_hist_base + cutlass.Int64(_kr) * {v_st[2] * 2} + cutlass.Int64(_d_vec * 16)', 'cutlass.Boolean(True)', 'cutlass.BFloat16', indent='                    ')}\n"
        "            cute.arch.cp_async_commit_group()\n"
        f"{ts_wait_fast}"
        f"{rope_scatter_block}"
        "            cute.arch.cp_async_wait_group(0)\n"
        "            cute.arch.sync_threads()\n"
        f"            _q_vec = cute.make_tensor(scratch.iterator + {fs_layout.query} + _d_vec * 8, cute.make_layout(8)).load()\n"
        "            _my_max = cutlass.Float32(-1.0e30)\n"
        f"            for _kb in cutlass.range(0, keys, {rows_per_iter}, unroll=1):\n"
        "                _kr = _kb + _r_slot\n"
        "                _kr_clamped = _kr\n"
        "                if _kr_clamped >= keys:\n"
        "                    _kr_clamped = keys - cutlass.Int32(1)\n"
        f"                _k_vec = {k_smem_load}.load().to(cutlass.Float32)\n"
        "                _dot = cutlass.Float32((_q_vec * _k_vec).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0))\n"
        f"{score_bfly}"
        "                if _d_vec == 0 and _kr < keys:\n"
        f"                    _sc = _dot{sc_rnd} * cutlass.Float32({scale!r})\n"
        f"                    scratch[{fs_layout.scores} + _kr] = _sc\n"
        "                    _my_max = cute.arch.fmax(_my_max, _sc, nan=True)\n"
        "            _w_max = cute.arch.warp_reduction_max(_my_max)\n"
        "            if lane == 0:\n"
        f"                scratch[{fs_layout.warp_max} + warp] = _w_max\n"
        "            cute.arch.sync_threads()\n"
        f"            _row_max = scratch[{fs_layout.warp_max}]\n"
        f"            for _mw in cutlass.range_constexpr(1, {warps_cta}):\n"
        f"                _row_max = cute.arch.fmax(_row_max, scratch[{fs_layout.warp_max} + _mw], nan=True)\n"
        "            _p_val = cutlass.Float32(0.0)\n"
        "            if thread < keys:\n"
        f"                _p_val = cute.math.exp2((scratch[{fs_layout.scores} + thread] - _row_max) * cutlass.Float32(1.4426950408889634), fastmath=True)\n"
        f"                scratch[{fs_layout.scores} + thread] = _p_val\n"
        "            _w_sum = cute.arch.warp_reduction_sum(_p_val)\n"
        "            if lane == 0:\n"
        f"                scratch[{fs_layout.warp_sum} + warp] = _w_sum\n"
        "            cute.arch.sync_threads()\n"
        f"            _row_sum = scratch[{fs_layout.warp_sum}]\n"
        f"            for _sw in cutlass.range_constexpr(1, {warps_cta}):\n"
        f"                _row_sum = _row_sum + scratch[{fs_layout.warp_sum} + _sw]\n"
        "            _inv_sum = cutlass.Float32(1.0) / _row_sum\n"
        "            _acc = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)\n"
        "            _acc.fill(0.0)\n"
        f"            for _kr in cutlass.range(_r_slot, keys, {rows_per_iter}, unroll=1):\n"
        f"                _prob = (scratch[{fs_layout.scores} + _kr] * _inv_sum){pr_rnd}\n"
        f"                _v_vec = {v_smem_load}.load().to(cutlass.Float32)\n"
        "                for _j in cutlass.range_constexpr(8):\n"
        "                    _acc[_j] = _acc[_j] + _prob * _v_vec[_j]\n"
        "            for _j in cutlass.range_constexpr(8):\n"
        "                _vt = _acc[_j]\n"
        f"{v_bfly}"
        "                _acc[_j] = _vt\n"
        f"            if lane < {d_vecs}:\n"
        f"                {warp_out_store}.store(_acc.load())\n"
        "            cute.arch.sync_threads()\n"
        "            if warp == 0:\n"
        f"                for _di in cutlass.range_constexpr({dims_per_lane_out}):\n"
        "                    _d_out = lane + _di * 32\n"
        f"                    _o_val = scratch[{fs_layout.warp_out} + _d_out]\n"
        f"                    for _ow in cutlass.range_constexpr(1, {warps_cta}):\n"
        f"                        _o_val = _o_val + scratch[{fs_layout.warp_out} + _ow * {head_dim} + _d_out]\n"
        f"{out_store_stmt}"
        "                cute.arch.sync_warp()\n"
        f"{pub_stmt}"
        f"            if _head + workers < cutlass.Int32({query_heads_f}):\n"
        "                cute.arch.sync_threads()\n"
        '        cute.arch.fence_proxy("async.shared", space="cta")\n'
    )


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
    plan: SplitDecodePlan | None = None,
) -> GeneratedAttentionBody:
    """One-token decode with each row's visible keys split into chunks across
    CTAs (flash decoding), preserving captured rounding points."""
    length_index = loads["attention:valid_length"]
    _, output_index = attention_bindings(program)
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1))
    if plan is None:
        plan = plan_split_decode(
            program=program,
            loads=loads,
            batch=batch,
            kv_heads=kv_heads,
            group_size=group_size,
            head_dim=head_dim,
            kv_length=kv_length,
            threads=threads,
            workers=workers,
            scratch_bytes=scratch_bytes,
            prologues=prologues,
            window=window,
            attention=attention,
            rates=rates,
            has_kv_write=kv_write is not None,
            allow_staging=allow_staging,
        )
    units = plan.units
    unit_threads = plan.unit_threads
    unit_workers = plan.unit_workers
    unit_scratch = plan.unit_scratch
    packed_from = plan.packed_from
    reached = plan.reached
    fast_short_eligible = plan.fast_short_eligible
    kv_group_units = plan.kv_group_units
    single_warp_cta = plan.single_warp_cta

    fallback_allow_staging = (
        allow_staging
        and attention_staged_enabled()
        and units == 1
        and not kv_group_units
        and not single_warp_cta
    )
    if units > 1:
        variant_sync_stmt = (
            "cute.arch.sync_warp()"
            if unit_threads == 32
            else f"cute.arch.barrier(barrier_id=unit_barrier, number_of_threads={unit_threads})"
        )
        variant_scratch_prefix = "unit_scratch_base + "
    elif kv_group_units:
        variant_sync_stmt = "cute.arch.sync_warp()"
        variant_scratch_prefix = "unit_scratch_base + "
    elif single_warp_cta:
        variant_sync_stmt = "cute.arch.sync_warp()"
        variant_scratch_prefix = ""
    else:
        variant_sync_stmt = "cute.arch.sync_threads()"
        variant_scratch_prefix = ""
    variants = [
        _decode_variant(
            program,
            loads,
            batch,
            kv_heads,
            group_size,
            head_dim,
            kv_length,
            scale,
            unit_threads,
            unit_workers,
            unit_scratch,
            prologues or {},
            heads,
            window,
            attention,
            rates,
            publish_heads,
            fallback_allow_staging,
            round_scores=round_scores,
            round_probabilities=round_probabilities,
            kv_write=kv_write is not None,
            sync_stmt=variant_sync_stmt,
            scratch_prefix=variant_scratch_prefix,
        )
        for heads in dict.fromkeys(reached)
    ]
    staged = any(variant.staged for variant in variants)
    if kv_group_units:
        variants = [
            replace(
                variant,
                tile_count=batch * kv_heads,
                block=f"    if unit < cutlass.Int32({group_size}):\n"
                + textwrap.indent(variant.block, "    "),
            )
            for variant in variants
        ]
    elif single_warp_cta:
        variants = [
            replace(
                variant,
                block="    if warp == 0:\n" + textwrap.indent(variant.block, "    "),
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
    staged_bytes = DECODE_STAGED_KEYS * head_dim * 2
    staged_when = (
        f"cutlass.const_expr({ATTENTION_STAGING_SYMBOL} // {staged_bytes} >= {DECODE_STAGED_MIN})"
    )
    staging_lines = (
        f"    staged_stages = min({DECODE_STAGED_MAX}, {ATTENTION_STAGING_SYMBOL} // {staged_bytes})\n"
        "    staging = cutlass.Int32(0)\n"
        f"    if {staged_when}:\n"
        "        staging = staging_memory.toint()\n"
        '        cute.arch.fence_proxy("async.shared", space="cta")\n'
        if staged
        else ""
    )
    staging_done = (
        f"    if {staged_when}:\n"
        '        cute.arch.fence_proxy("async.shared", space="cta")\n'
        if staged
        else ""
    )
    kv_group_preamble = (
        "    unit = thread // 32\n"
        "    thread = thread % 32\n"
        f"    block = block * cutlass.Int32({group_size}) + unit\n"
        f"    workers = workers * cutlass.Int32({group_size})\n"
        f"    unit_scratch_base = unit * {unit_scratch // 4}\n"
        if kv_group_units
        else ""
    )
    fast_short_code = (
        _emit_fast_short_decode(
            program=program,
            loads=loads,
            output_index=output_index,
            batch=batch,
            kv_heads=kv_heads,
            group_size=group_size,
            head_dim=head_dim,
            scale=scale,
            threads=threads,
            prologues=prologues or {},
            attention=attention,
            publish_heads=publish_heads,
            round_scores=round_scores,
            round_probabilities=round_probabilities,
            turnstile_wait=turnstile_wait,
        )
        if fast_short_eligible and not kv_group_units and not single_warp_cta
        else ""
    )
    need_staging = staged or bool(fast_short_code)
    fallback_tiles = max(variant.tile_count for variant in variants)
    ts_wait_fallback = (
        "    if ts_wait_epoch != cutlass.Int32(0):\n"
        "        if warp == 0:\n"
        "            warp_wait_at_least(counters.iterator + ts_slot, ts_wait_epoch)\n"
        "        cute.arch.sync_threads()\n"
        if turnstile_wait
        else ""
    )
    if fast_short_code:
        body_core = (
            f"{fast_short_code}"
            "    else:\n"
            + textwrap.indent(
                f"{ts_wait_fallback}{staging_lines}{blocks}{staging_done}", "    "
            )
        )
    else:
        body_core = f"{ts_wait_fallback}{staging_lines}{blocks}{staging_done}"
    ts_epilogue_unpack = ", ts_slot, ts_wait_epoch" if turnstile_wait else ""
    source = format_jit_body(
        f"    floats, counters, float_base, counter_base{', publish_base' if publish_heads else ''}"
        f"{', staging_memory' if need_staging else ''}{ts_epilogue_unpack} = epilogue\n"
        f"{_split_length_preamble(program, length_index, kv_length, valid_length_offset)}\n"
        f"{_write_position_preamble(program, loads, kv_write, kv_length) if kv_write is not None else ''}"
        "    first = cutlass.Int32(0)\n"
        f"{window_lines}    visible = keys - first\n"
        f"{_unit_preamble(units, unit_threads, unit_scratch) if units > 1 else kv_group_preamble}"
        "    warp = thread // 32\n"
        "    lane = thread % 32\n"
        f"{body_core}",
        binding_type=binding_type,
    )
    return GeneratedAttentionBody(
        source=source,
        threads_per_worker=threads,
        tile_count=fallback_tiles,
        phase_floats=max(variant.phase_floats for variant in variants),
        phase_counters=max(variant.phase_counters for variant in variants),
        staging=need_staging,
        internal_turnstile=turnstile_wait,
    )


def _write_position_preamble(
    program: Any, loads: Mapping[str, int], kv_write: tuple[str, int], kv_length: int
) -> str:
    """``write_pos``: the slot of an absorbed scatter, trapping out of bounds."""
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
    return (
        f"    keys = tensor_bindings[{length_index}][{zeros}].to(cutlass.Int32) + cutlass.Int32({valid_length_offset})\n"
        "    if keys < cutlass.Int32(1):\n"
        "        keys = cutlass.Int32(1)\n"
        f"    if keys > cutlass.Int32({kv_length}):\n"
        f"        keys = cutlass.Int32({kv_length})\n"
        "    current_length = keys"
    )


def _unit_preamble(units: int, unit_threads: int, unit_scratch_bytes: int) -> str:
    """Split each CTA into ``units`` independent units of ``unit_threads``."""
    barrier_line = (
        f"    unit_barrier = {DECODE_UNIT_BARRIER} + unit\n" if unit_threads > 32 else ""
    )
    return (
        f"    unit = thread // {unit_threads}\n"
        f"    thread = thread % {unit_threads}\n"
        "    block = unit * workers + block\n"
        f"    workers = workers * {units}\n"
        f"    unit_scratch_base = unit * {unit_scratch_bytes // 4}\n"
        f"{barrier_line}"
    )


@dataclass(frozen=True)
class _DecodeVariantContext:
    """Derived geometry, buffer indices, and codegen helpers for one decode variant."""

    program: Any
    batch: int
    kv_heads: int
    group_size: int
    head_dim: int
    scale: float
    threads: int
    warps: int
    groups: int
    tiles: int
    query_heads: int
    rows: int
    chunks: int
    capacity: int
    layout: _DecodeScratch
    scores_in_shared: bool
    q_index: int
    k_index: int
    v_index: int
    new_k_index: int
    new_v_index: int
    output_index: int
    q_bhsd: bool
    kv_bhsd: bool
    out_4d: bool
    kv_element: str
    out_element: str
    prologues: Mapping[str, Prologue]
    attention: Attention | None
    publish_heads: bool
    kv_write: bool
    sync_stmt: str
    scratch_prefix: str
    score_round: str
    probability_round: str
    dims_per_lane: int
    dim_tail: int
    head_tile: int
    unroll: int
    vector_values: bool
    key_vectors: int
    key_lanes: int
    vector_keys: bool
    key_slots: int
    score_unroll: int
    weight: str
    row_bytes: int
    row_chunks: int
    staged_tile: int
    staged_bytes: int
    staged_keys: int
    staged_copies: int
    value_tiles_m: int
    value_parts: int
    staged: bool
    staged_when: str
    staged_element: str

    def kv_row_slice(self, idx: int, batch_expr: str, key_expr: str, head_expr: str) -> str:
        if self.kv_bhsd:
            return f"tensor_bindings[{idx}][({batch_expr}, {head_expr}, {key_expr}, None)]"
        return f"tensor_bindings[{idx}][({batch_expr}, {key_expr}, {head_expr}, None)]"

    def kv_elem(
        self, idx: int, batch_expr: str, key_expr: str, head_expr: str, dim_expr: str
    ) -> str:
        if self.kv_bhsd:
            return f"tensor_bindings[{idx}][{batch_expr}, {head_expr}, {key_expr}, {dim_expr}]"
        return f"tensor_bindings[{idx}][{batch_expr}, {key_expr}, {head_expr}, {dim_expr}]"

    def out_elem(self, batch_expr: str, head_expr: str, dim_expr: str) -> str:
        if self.out_4d:
            return (
                f"tensor_bindings[{self.output_index}][{batch_expr}, {head_expr}, 0, {dim_expr}]"
            )
        return (
            f"tensor_bindings[{self.output_index}]"
            f"[{batch_expr} * {self.query_heads} + {head_expr}, 0, {dim_expr}]"
        )

    def lines(self, template: str, indent: str, *, store: bool = False, **values: object) -> str:
        out = []
        for j in range(self.dims_per_lane):
            partial = self.dim_tail and j == self.dims_per_lane - 1
            d = (
                f"(lane + {32 * j}) % {self.head_dim}"
                if partial and not store
                else f"lane + {32 * j}"
            )
            if self.vector_values:
                d = f"lane * {self.dims_per_lane} + {j}"
            line = indent + template.format(j=j, d=d, **values)
            if partial and store:
                line = f"{indent}if lane < {self.dim_tail}:\n    {line}"
            out.append(line)
        return "\n".join(out)

    def score_load(self, g: int, key: str) -> str:
        if self.scores_in_shared:
            return (
                f"scratch[{self.scratch_prefix}{self.layout.scores + g * self.capacity} "
                f"+ {key} - start]"
            )
        return (
            f"cute.arch.load(floats.iterator + scores + {g * self.capacity} + {key} - start, "
            'cutlass.Float32, cop="cg")'
        )

    def score_store(self, g: int, key: str, value: str) -> str:
        if self.scores_in_shared:
            return (
                f"scratch[{self.scratch_prefix}{self.layout.scores + g * self.capacity} "
                f"+ {key} - start] = {value}"
            )
        return (
            f"cute.arch.store(floats.iterator + scores + {g * self.capacity} + {key} - start, "
            f'{value}, cop="cg")'
        )

    def score_store_dynamic(self, head: str, key: str, value: str) -> str:
        return (
            f"scratch[{self.scratch_prefix}{self.layout.scores} "
            f"+ {head} * {self.capacity} + {key} - start] = {value}"
        )

    def shared_row(self, offset: int) -> str:
        return (
            f"cute.make_tensor(scratch.iterator + {self.scratch_prefix}{offset}, "
            f"cute.make_layout({self.head_dim})).load()"
        )

    def per_head(self, template: str, indent: str) -> str:
        return "\n".join(indent + template.format(g=g) for g in range(self.groups))

    def modded(self, indent: str, head: str, key: str) -> str:
        if self.attention is None:
            return ""
        coordinates = {
            "bh": f"(b * {self.query_heads} + ({head}))",
            "b": "b",
            "h": f"({head})",
            "s": "0",
            "k": f"({key})",
        }
        return mod_statements(self.attention, self.program, coordinates, indent)

    def warp_statistics(self, name: str, combine: str) -> str:
        return (
            self.per_head(
                f"{name}_{{g}} = cute.arch.warp_reduction_{combine}({name}_{{g}})", "            "
            )
            + f"\n            {self.sync_stmt}\n            if lane == 0:\n"
            + self.per_head(
                f"scratch[{self.scratch_prefix}{self.layout.values} + warp * {self.groups} + {{g}}] = {name}_{{g}}",
                "                ",
            )
            + f"\n            {self.sync_stmt}\n"
        )


def _emit_decode_query_and_kv_write(ctx: _DecodeVariantContext) -> tuple[str, str]:
    """Emit query/key shared-scratch staging and the optional absorbed KV scatter pass."""
    staging = "".join(f"            head_{g} = head_base + {g}\n" for g in range(ctx.groups))
    targets = []
    for g in range(ctx.groups):
        if "attention:q" in ctx.prologues:
            targets.append(
                (
                    f"query_{g}",
                    ctx.prologues["attention:q"],
                    f"head_{g}",
                    str(ctx.layout.query_rows + g * ctx.head_dim),
                    ctx.query_heads,
                )
            )
        else:
            q_elem = (
                f"tensor_bindings[{ctx.q_index}][b, head_{g}, 0, d]"
                if ctx.q_bhsd
                else f"tensor_bindings[{ctx.q_index}][b, 0, head_{g}, d]"
            )
            staging += (
                f"            for d in cutlass.range(thread, {ctx.head_dim}, {ctx.threads}):\n"
                f"                scratch[{ctx.scratch_prefix}{ctx.layout.query_rows + g * ctx.head_dim} + d] = "
                f"{q_elem}.to(cutlass.Float32)\n"
            )
    key_target = (
        ("key", ctx.prologues["attention:new_k"], "kv_head", str(ctx.layout.key_row), ctx.kv_heads)
        if "attention:new_k" in ctx.prologues
        else None
    )
    if key_target is not None and not ctx.kv_write:
        targets.append(key_target)
    if targets:
        staging += prologue_staging(
            targets,
            ctx.program,
            ctx.batch,
            ctx.head_dim,
            ctx.threads,
            ctx.warps,
            ctx.layout.values,
            sync_stmt=ctx.sync_stmt,
            scratch_prefix=ctx.scratch_prefix,
        )
    if not ctx.kv_write:
        return staging, ""

    key_staging = (
        prologue_staging(
            [key_target],
            ctx.program,
            ctx.batch,
            ctx.head_dim,
            ctx.threads,
            ctx.warps,
            ctx.layout.values,
            sync_stmt=ctx.sync_stmt,
            scratch_prefix=ctx.scratch_prefix,
        )
        if key_target is not None
        else ""
    )
    written_key = (
        f"scratch[{ctx.scratch_prefix}{ctx.layout.key_row} + d].to({ctx.kv_element})"
        if key_target is not None
        else ctx.kv_elem(ctx.new_k_index, "b", "0", "kv_head", "d")
    )
    write_pass = (
        "    # Write pass (kv_write): scatter new K/V rows into write_pos.\n"
        f"    for item in cutlass.range(block, cutlass.Int32({ctx.rows}) * in_use, workers):\n"
        "        row = item // in_use\n"
        "        chunk = item % in_use\n"
        f"        b = row // {ctx.kv_heads * ctx.tiles}\n"
        f"        kv_head = row // {ctx.tiles} % {ctx.kv_heads}\n"
        "        start = first + chunk * chunk_keys\n"
        "        stop = start + chunk_keys\n"
        "        if stop > keys:\n"
        "            stop = keys\n"
        "        writes = cutlass.Int32(0)\n"
        "        if write_pos >= start and write_pos < stop:\n"
        "            writes = cutlass.Int32(1)\n"
        f"        if chunk == 0 and row % {ctx.tiles} == 0:\n"
        "            if write_pos < first or write_pos >= keys:\n"
        "                writes = cutlass.Int32(1)\n"
        "        if writes == cutlass.Int32(1):\n"
        f"{key_staging}"
        f"            {ctx.sync_stmt}\n"
        "            if warp == 0:\n"
        f"                for d in cutlass.range(lane, {ctx.head_dim}, 32):\n"
        f"                    {ctx.kv_elem(ctx.k_index, 'b', 'write_pos', 'kv_head', 'd')} = {written_key}\n"
        f"                    {ctx.kv_elem(ctx.v_index, 'b', 'write_pos', 'kv_head', 'd')} = {ctx.kv_elem(ctx.new_v_index, 'b', '0', 'kv_head', 'd')}\n"
        f"            {ctx.sync_stmt}\n"
    )
    return staging, write_pass


def _emit_decode_score_setup(ctx: _DecodeVariantContext, indent: str) -> str:
    if ctx.key_lanes == ctx.key_vectors:
        clamp = f"{indent}score_vector = score_lane\n"
    else:
        clamp = (
            f"{indent}score_vector = score_lane\n"
            f"{indent}score_weight = cutlass.Float32(1.0)\n"
            f"{indent}if score_lane >= {ctx.key_vectors}:\n"
            f"{indent}    score_vector = cutlass.Int32({ctx.key_vectors - 1})\n"
            f"{indent}    score_weight = cutlass.Float32(0.0)\n"
        )
    return (
        f"{indent}score_lane = thread % {ctx.key_lanes}\n"
        f"{indent}score_slot = thread // {ctx.key_lanes}\n"
        + clamp
        + "".join(
            f"{indent}query_part_{g} = cute.make_tensor("
            f"scratch.iterator + {ctx.scratch_prefix}{ctx.layout.query_rows + g * ctx.head_dim} "
            f"+ score_vector * 8, cute.make_layout(8)).load()\n"
            for g in range(ctx.groups)
        )
    )


def _emit_decode_staged_advance(name: str, indent: str, step: int = 1) -> str:
    return (
        f"{indent}{name} = {name} + cutlass.Int32({step})\n"
        f"{indent}if {name} >= cutlass.Int32(staged_stages):\n"
        f"{indent}    {name} = {name} - cutlass.Int32(staged_stages)\n"
    )


def _emit_decode_staged_issue(
    ctx: _DecodeVariantContext,
    indent: str,
    tile: str,
    stage: str,
    index: int,
    item: tuple[str, str, str, str] = ("start", "cached_stop", "b", "kv_head"),
) -> str:
    item_start, item_stop, item_batch, item_head = item
    out = ""
    for i in range(ctx.staged_copies):
        out += (
            f"{indent}issue_key = {item_start} + ({tile}) * {ctx.staged_tile} + copy_row_{i}\n"
            f"{indent}issue_bytes = cutlass.Int32(16)\n"
            f"{indent}if issue_key >= {item_stop}:\n"
            f"{indent}    issue_key = cutlass.Int32(0)\n"
            f"{indent}    issue_bytes = cutlass.Int32(0)\n"
            + emit_cp_async_16_copy(
                f"staging + ({stage}) * {ctx.staged_bytes} + copy_offset_{i}",
                f"({ctx.kv_row_slice(index, item_batch, 'issue_key', item_head)}.iterator + copy_chunk_{i} * 8).toint()",
                "issue_bytes != cutlass.Int32(0)",
                ctx.staged_element,
                indent=indent,
            )
            + "\n"
        )
    return out + f"{indent}cute.arch.cp_async_commit_group()\n"


def _emit_decode_staged_setup(ctx: _DecodeVariantContext, indent: str) -> str:
    out = (
        f"{indent}mma_g = lane // 4\n"
        f"{indent}mma_t = lane % 4\n"
        f"{indent}mma_j = lane // 8\n"
        f"{indent}mma_r = lane % 8\n"
    )
    for i in range(ctx.staged_copies):
        out += (
            f"{indent}copy_row_{i} = (thread + {i * ctx.threads}) // {ctx.row_chunks}\n"
            f"{indent}copy_chunk_{i} = (thread + {i * ctx.threads}) % {ctx.row_chunks}\n"
            f"{indent}copy_offset_{i} = copy_row_{i} * {ctx.row_bytes} + ((copy_chunk_{i} ^ (copy_row_{i} & 7)) * 16)\n"
        )
    return out


def _emit_decode_staged_pipeline(
    ctx: _DecodeVariantContext, indent: str, index: int, consume: str, prologue: bool = True
) -> str:
    body = indent + "    "
    return (
        (
            f"{indent}if next_ready == cutlass.Int32(0):\n"
            f"{body}for prologue_tile in cutlass.range_constexpr(staged_stages - 2):\n"
            + _emit_decode_staged_issue(
                ctx, body + "    ", "prologue_tile", "prologue_tile", index
            )
            if prologue
            else ""
        )
        + f"{indent}issue_stage = cutlass.Int32(staged_stages - 2)\n"
        f"{indent}read_stage = cutlass.Int32(0)\n"
        f"{indent}for staged_iteration in cutlass.range(0, staged_iterations, 1, unroll=1):\n"
        f"{body}cute.arch.cp_async_wait_group(staged_stages - 4)\n"
        f"{body}{ctx.sync_stmt}\n"
        + "".join(
            _emit_decode_staged_issue(
                ctx,
                body,
                f"staged_iteration * 2 + staged_stages - {2 - u}",
                "issue_stage",
                index,
            )
            + _emit_decode_staged_advance("issue_stage", body)
            for u in range(2)
        )
        + consume
        + _emit_decode_staged_advance("read_stage", body, 2)
        + f"{indent}cute.arch.cp_async_wait_group(0)\n"
    )


def _emit_decode_staged_scores(ctx: _DecodeVariantContext, indent: str) -> str:
    """Tensor-core (``mma.sync.m16n8k16``) score pass over SMEM-staged key rows."""
    body = indent + "    "
    ksteps = ctx.head_dim // 16
    query = (
        "".join(
            f"{indent}query_frag_{ks} = b_fragment({ctx.staged_element})\n"
            f"{indent}query_frag_{ks}.fill(0.0)\n"
            for ks in range(ksteps)
        )
        + f"{indent}if mma_g < {ctx.groups}:\n"
        + "".join(
            f"{indent}    query_frag_{ks}[{e}] = "
            f"scratch[{ctx.scratch_prefix}{ctx.layout.query_rows} + mma_g * {ctx.head_dim} "
            f"+ {16 * ks + offset} + mma_t * 2].to({ctx.staged_element})\n"
            for ks in range(ksteps)
            for e, offset in enumerate((0, 1, 8, 9))
        )
    )
    consume = (
        f"{body}tile_stage = read_stage + warp // 4\n"
        f"{body}if tile_stage >= cutlass.Int32(staged_stages):\n"
        f"{body}    tile_stage = tile_stage - cutlass.Int32(staged_stages)\n"
        f"{body}score_row = (warp % 4) * 16 + mma_r + (mma_j % 2) * 8\n"
        f"{body}score_tile = staging + tile_stage * {ctx.staged_bytes} + score_row * {ctx.row_bytes}\n"
        f"{body}score_acc = accumulator_fragment()\n"
        f"{body}key_frag = a_fragment({ctx.staged_element})\n"
        + "".join(
            f"{body}ldmatrix_x4(key_frag, score_tile + ((({2 * ks} + mma_j // 2) ^ (score_row & 7)) * 16), False, {ctx.staged_element})\n"
            f"{body}mma_16816(score_acc, key_frag, query_frag_{ks}, {ctx.staged_element})\n"
            for ks in range(ksteps)
        )
        + f"{body}score_key0 = start + staged_iteration * {ctx.staged_keys} + warp * 16 + mma_g\n"
        + "".join(
            f"{body}score_key = score_key0 + {8 * (i // 2)}\n"
            f"{body}score_head = mma_t * 2 + {i % 2}\n"
            f"{body}if score_key < cached_stop and score_head < {ctx.groups}:\n"
            f"{body}    score = score_acc[{i}]{ctx.score_round}\n"
            f"{body}    score = score * cutlass.Float32({ctx.scale!r})\n"
            + ctx.modded(f"{body}    ", "head_base + score_head", "score_key")
            + f"{body}    {ctx.score_store_dynamic('score_head', 'score_key', 'score')}\n"
            f"{body}    score_max_{i % 2} = cute.arch.fmax(score_max_{i % 2}, score, nan=True)\n"
            for i in range(4)
        )
    )
    return (
        query
        + f"{indent}score_max_0 = cutlass.Float32(-1.0e30)\n"
        f"{indent}score_max_1 = cutlass.Float32(-1.0e30)\n"
        + _emit_decode_staged_pipeline(ctx, indent, ctx.k_index, consume)
        + "".join(
            f"{indent}if mma_t == {g // 2}:\n"
            f"{indent}    maximum_{g} = score_max_{g % 2}\n"
            for g in range(ctx.groups)
        )
        + _emit_decode_score_setup(ctx, indent)
    )


def _emit_decode_direct_scores(ctx: _DecodeVariantContext) -> str:
    """Coalesced 16-byte-vector or scalar direct-gmem score pass."""
    if ctx.vector_keys:
        indent = "            "
        shuffles = []
        offset = ctx.key_lanes // 2
        while offset:
            shuffles.append(offset)
            offset //= 2
        body = indent + "    "
        head_lines = "".join(
            (f"{body}key_value_{u} = key_part_{u}.to(cutlass.Float32)\n" if g == 0 else "")
            + f"{body}score_key = score_key_{u}\n"
            f"{body}score_valid = score_key < cached_stop and score_lane == 0\n"
            f"{body}partial = cutlass.Float32((query_part_{g} * key_value_{u}).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)){ctx.weight}\n"
            + "".join(
                f"{line}\n"
                for line in emit_warp_bfly_reduce("partial", "add", shuffles, indent=body)
            )
            + f"{body}if score_valid:\n"
            f"{body}    score = partial{ctx.score_round}\n"
            f"{body}    score = score * cutlass.Float32({ctx.scale!r})\n"
            + ctx.modded(f"{body}    ", f"head_{g}", "score_key")
            + f"{body}    {ctx.score_store(g, 'score_key', 'score')}\n"
            f"{body}    maximum_{g} = cute.arch.fmax(maximum_{g}, score, nan=True)\n"
            for u in range(ctx.score_unroll)
            for g in range(ctx.groups)
        )
        return (
            _emit_decode_score_setup(ctx, indent)
            + f"{indent}for score_base in cutlass.range(start, cached_stop, {ctx.key_slots * ctx.score_unroll}):\n"
            + "".join(
                f"{body}score_key_{u} = score_base + {u * ctx.key_slots} + score_slot\n"
                f"{body}score_row = score_key_{u}\n"
                f"{body}if score_row >= cached_stop:\n"
                f"{body}    score_row = cached_stop - cutlass.Int32(1)\n"
                f"{body}key_view = {ctx.kv_row_slice(ctx.k_index, 'b', 'score_row', 'kv_head')}\n"
                f"{body}key_part_{u} = cute.make_tensor(cute.make_ptr({ctx.kv_element}, (key_view.iterator + score_vector * 8).toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
                for u in range(ctx.score_unroll)
            )
            + head_lines
        )

    hoisted_query = (
        f"            query_0 = {ctx.shared_row(ctx.layout.query_rows)}\n"
        if ctx.groups == 1
        else ""
    )

    def query(g: int) -> str:
        return (
            "query_0"
            if ctx.groups == 1
            else ctx.shared_row(ctx.layout.query_rows + g * ctx.head_dim)
        )

    scores_for_row = "\n".join(
        f"                score = cutlass.Float32(({query(g)} * key_row)"
        ".reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0))\n"
        f"                score = score{ctx.score_round}\n"
        f"                score = score * cutlass.Float32({ctx.scale!r})\n"
        + ctx.modded("                ", f"head_{g}", "key")
        + f"                {ctx.score_store(g, 'key', 'score')}\n"
        f"                maximum_{g} = cute.arch.fmax(maximum_{g}, score, nan=True)"
        for g in range(ctx.groups)
    )
    return (
        f"{hoisted_query}            for key in cutlass.range(start + thread, cached_stop, {ctx.threads}):\n"
        f"                key_row = {ctx.kv_row_slice(ctx.k_index, 'b', 'key', 'kv_head')}.load().to(cutlass.Float32)\n"
        f"{scores_for_row}\n"
    )


def _emit_decode_staged_values(ctx: _DecodeVariantContext) -> str:
    """Tensor-core (``mma.sync.m16n8k16``) value accumulation over SMEM-staged V rows."""
    body = "                "
    part_keys = ctx.staged_keys // ctx.value_parts
    consume = (
        f"{body}value_part_base = (warp // {ctx.value_tiles_m}) * {part_keys}\n"
        + "".join(
            f"{body}value_local = value_part_base + {16 * ks}\n"
            f"{body}value_stage = read_stage + value_local // {ctx.staged_tile}\n"
            f"{body}if value_stage >= cutlass.Int32(staged_stages):\n"
            f"{body}    value_stage = value_stage - cutlass.Int32(staged_stages)\n"
            f"{body}value_row = value_local % {ctx.staged_tile} + mma_r + (mma_j // 2) * 8\n"
            f"{body}ldmatrix_x4(value_frag, staging + value_stage * {ctx.staged_bytes} + value_row * {ctx.row_bytes} + "
            f"(((((warp % {ctx.value_tiles_m}) * 2) + mma_j % 2) ^ (value_row & 7)) * 16), True, {ctx.staged_element})\n"
            f"{body}value_key = staged_iteration * {ctx.staged_keys} + value_local + mma_t * 2\n"
            + "".join(
                f"{body}probability_{h} = cutlass.Float32(0.0)\n"
                f"{body}if mma_g < {ctx.groups} and start + value_key + {h} < cached_stop:\n"
                f"{body}    probability_{h} = scratch[{ctx.scratch_prefix}{ctx.layout.scores} + mma_g * {ctx.capacity} + value_key + {h}]\n"
                for h in (0, 1, 8, 9)
            )
            + "".join(
                f"{body}probability_frag[{e}] = probability_{h}.to({ctx.staged_element})\n"
                for e, h in enumerate((0, 1, 8, 9))
            )
            + f"{body}mma_16816(value_acc, value_frag, probability_frag, {ctx.staged_element})\n"
            for ks in range(part_keys // 16)
        )
    )
    sums = ctx.groups * ctx.head_dim
    next_names = ("next_start", "next_cached_stop", "next_b", "next_kv_head")
    next_prefetch = (
        "            next_ready = cutlass.Int32(0)\n"
        "            next_item = item + workers\n"
        f"            if next_item < cutlass.Int32({ctx.rows}) * in_use:\n"
        "                next_row = next_item // in_use\n"
        f"                next_b = next_row // {ctx.kv_heads * ctx.tiles}\n"
        f"                next_kv_head = next_row // {ctx.tiles} % {ctx.kv_heads}\n"
        "                next_start = first + (next_item % in_use) * chunk_keys\n"
        "                next_cached_stop = next_start + chunk_keys\n"
        "                if next_cached_stop > current_length:\n"
        "                    next_cached_stop = current_length\n"
        "                for prologue_tile in cutlass.range_constexpr(staged_stages - 2):\n"
        + _emit_decode_staged_issue(
            ctx, "                    ", "prologue_tile", "prologue_tile", ctx.k_index, next_names
        )
        + "                next_ready = cutlass.Int32(1)\n"
    )
    return (
        "            value_acc = accumulator_fragment()\n"
        f"            value_frag = a_fragment({ctx.staged_element})\n"
        f"            probability_frag = b_fragment({ctx.staged_element})\n"
        + _emit_decode_staged_pipeline(ctx, "            ", ctx.v_index, consume, prologue=False)
        + "".join(
            f"            value_head = mma_t * 2 + {i % 2}\n"
            f"            if value_head < {ctx.groups}:\n"
            f"                scratch[{ctx.scratch_prefix}{ctx.layout.values} + (warp // {ctx.value_tiles_m}) * {sums} + value_head * {ctx.head_dim} + "
            f"(warp % {ctx.value_tiles_m}) * 16 + mma_g + {8 * (i // 2)}] = value_acc[{i}]\n"
            for i in range(4)
        )
        + f"            {ctx.sync_stmt}\n"
        + next_prefetch
        + f"            for index in cutlass.range(thread, {sums}, {ctx.threads}):\n"
        f"                value_head = index // {ctx.head_dim}\n"
        f"                value_dim = index % {ctx.head_dim}\n"
        f"                value = scratch[{ctx.scratch_prefix}{ctx.layout.values} + index]\n"
        + "".join(
            f"                value = value + scratch[{ctx.scratch_prefix}{ctx.layout.values} + {part * sums} + index]\n"
            for part in range(1, ctx.value_parts)
        )
        + "                if in_use == cutlass.Int32(1):\n"
        f"                    {ctx.out_elem('b', 'head_base + value_head', 'value_dim')} = value.to({ctx.out_element})\n"
        "                else:\n"
        "                    cute.arch.store(\n"
        f'                        floats.iterator + partials + chunk * {sums} + index, value, cop="cg"\n'
        "                    )\n"
        f"            {ctx.sync_stmt}\n"
    )


def _emit_decode_direct_value_pass(ctx: _DecodeVariantContext, tile: range) -> str:
    """Vectorized or scalar direct-gmem value accumulation and warp/CTA reduction."""
    if ctx.vector_values:
        loads_ = "\n".join(
            f"                key_{u} = base + {u * ctx.warps}\n"
            f"                weight_{u} = cutlass.Float32(1.0)\n"
            f"                if key_{u} >= cached_stop:\n"
            f"                    key_{u} = cached_stop - cutlass.Int32(1)\n"
            f"                    weight_{u} = cutlass.Float32(0.0)\n"
            f"                vrow_{u} = cute.make_tensor(cute.make_ptr({ctx.kv_element}, "
            f"({ctx.kv_row_slice(ctx.v_index, 'b', f'key_{u}', 'kv_head')}.iterator + lane * {ctx.dims_per_lane}).toint(), "
            f"cute.AddressSpace.gmem, assumed_align={2 * ctx.dims_per_lane}), cute.make_layout({ctx.dims_per_lane})).load()"
            for u in range(ctx.unroll)
        )
        sums = "\n".join(
            "\n".join(
                f"                row_{u}_{j} = vrow_{u}[{j}].to(cutlass.Float32)"
                for j in range(ctx.dims_per_lane)
            )
            + "\n"
            + "\n".join(
                f"                probability_{u}_{g} = {ctx.score_load(g, f'key_{u}')} * weight_{u}\n"
                + ctx.lines(
                    "value_{g}_{j} = value_{g}_{j} + probability_{u}_{g} * row_{u}_{j}",
                    "                ",
                    u=u,
                    g=g,
                )
                for g in tile
            )
            for u in range(ctx.unroll)
        )
    else:
        loads_ = "\n".join(
            f"                key_{u} = base + {u * ctx.warps}\n"
            + "\n".join(
                f"                probability_{u}_{g} = cutlass.Float32(0.0)" for g in tile
            )
            + f"\n                if key_{u} < cached_stop:\n"
            + "\n".join(
                f"                    probability_{u}_{g} = {ctx.score_load(g, f'key_{u}')}"
                for g in tile
            )
            + f"\n                else:\n                    key_{u} = cached_stop - cutlass.Int32(1)\n"
            + ctx.lines(
                "row_{u}_{j} = "
                + ctx.kv_elem(ctx.v_index, "b", "key_{u}", "kv_head", "{d}")
                + ".to(cutlass.Float32)",
                "                ",
                u=u,
            )
            for u in range(ctx.unroll)
        )
        sums = "\n".join(
            ctx.lines(
                "value_{g}_{j} = value_{g}_{j} + probability_{u}_{g} * row_{u}_{j}",
                "                ",
                u=u,
                g=g,
            )
            for u in range(ctx.unroll)
            for g in tile
        )
    if ctx.warps == 1:
        if ctx.chunks == 1:
            reduce_heads = "".join(
                ctx.lines(
                    ctx.out_elem("b", f"head_{g}", "{d}")
                    + " = value_{g}_{j}.to("
                    + ctx.out_element
                    + ")",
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
                + ctx.lines(
                    ctx.out_elem("b", f"head_{g}", "{d}")
                    + " = value_{g}_{j}.to("
                    + ctx.out_element
                    + ")",
                    "                ",
                    store=True,
                    g=g,
                )
                + "\n            else:\n"
                + ctx.lines(
                    'cute.arch.store(floats.iterator + partials + (chunk * '
                    + str(ctx.groups)
                    + f" + {g}) * {ctx.head_dim} + {{d}}, value_{{g}}_{{j}}, cop=\"cg\")",
                    "                ",
                    store=True,
                    g=g,
                )
                + "\n"
                for g in tile
            )
    else:
        reduce_heads = "".join(
            ctx.lines(
                f"scratch[{ctx.scratch_prefix}{ctx.layout.values} + warp * {ctx.head_dim} + {{d}}] = value_{{g}}_{{j}}",
                "            ",
                store=True,
                g=g,
            )
            + f"\n            {ctx.sync_stmt}\n"
            f"            for d in cutlass.range(thread, {ctx.head_dim}, {ctx.threads}):\n"
            f"                value = scratch[{ctx.scratch_prefix}{ctx.layout.values} + d]\n"
            f"                for other in cutlass.range_constexpr(1, {ctx.warps}):\n"
            f"                    value = value + scratch[{ctx.scratch_prefix}{ctx.layout.values} + other * {ctx.head_dim} + d]\n"
            "                if in_use == cutlass.Int32(1):\n"
            f"                    {ctx.out_elem('b', f'head_{g}', 'd')} = value.to({ctx.out_element})\n"
            "                else:\n"
            "                    cute.arch.store(\n"
            f'                        floats.iterator + partials + (chunk * {ctx.groups} + {g}) * {ctx.head_dim} + d, value, cop="cg"\n'
            "                    )\n"
            f"            {ctx.sync_stmt}\n"
            for g in tile
        )
    return (
        "\n".join(
            ctx.lines("value_{g}_{j} = cutlass.Float32(0.0)", "            ", g=g) for g in tile
        )
        + f"\n            for base in cutlass.range(start + warp, cached_stop, {ctx.unroll * ctx.warps}):\n"
        + loads_
        + "\n"
        + sums
        + "\n"
        + reduce_heads
    )


def _emit_decode_softmax_blocks(
    ctx: _DecodeVariantContext, value_prefetch: str
) -> tuple[str, str, str, str]:
    """Emit max reduction, exponentials, sum reduction, and normalized probabilities."""
    exponentials = "\n".join(
        f"                _exp_{g} = cute.exp({ctx.score_load(g, 'key')} - "
        + (
            f"maximum_{g}"
            if ctx.warps == 1
            else f"scratch[{ctx.scratch_prefix}{ctx.layout.row_stats + 2 * g}]"
        )
        + ")\n"
        f"                {ctx.score_store(g, 'key', f'_exp_{g}')}\n"
        f"                total_{g} = total_{g} + _exp_{g}"
        for g in range(ctx.groups)
    )
    probabilities = "\n".join(
        (
            f"                denominator = total_{g}\n"
            if ctx.warps == 1
            else f"                denominator = scratch[{ctx.scratch_prefix}{ctx.layout.row_stats + 2 * g + 1}]\n"
        )
        + "                if denominator <= cutlass.Float32(0.0):\n"
        + "                    denominator = cutlass.Float32(1.0)\n"
        + f"                probability = ({ctx.score_load(g, 'key')} / denominator)"
        + f"{ctx.probability_round}\n"
        + f"                {ctx.score_store(g, 'key', 'probability')}"
        for g in range(ctx.groups)
    )
    max_reduce_block = (
        ctx.per_head("maximum_{g} = cute.arch.warp_reduction_max(maximum_{g})", "            ")
        + "\n            cute.arch.sync_warp()\n"
        if ctx.warps == 1
        else (
            f"{ctx.warp_statistics('maximum', 'max')}{value_prefetch}            if thread < {ctx.groups}:\n"
            f"                chunk_maximum = scratch[{ctx.scratch_prefix}{ctx.layout.values} + thread]\n"
            f"                for other in cutlass.range_constexpr(1, {ctx.warps}):\n"
            f"                    chunk_maximum = cute.arch.fmax(chunk_maximum, scratch[{ctx.scratch_prefix}{ctx.layout.values} + other * {ctx.groups} + thread], nan=True)\n"
            f"                scratch[{ctx.scratch_prefix}{ctx.layout.row_stats} + thread * 2] = chunk_maximum\n"
            f"            {ctx.sync_stmt}\n"
        )
    )
    sum_reduce_block = (
        ctx.per_head("total_{g} = cute.arch.warp_reduction_sum(total_{g})", "            ")
        + "\n"
        + (
            "            if in_use > cutlass.Int32(1) and lane == 0:\n"
            + "".join(
                f"                cute.arch.store(floats.iterator + stats + (chunk * {ctx.groups} + {g}) * 2, maximum_{g}, cop=\"cg\")\n"
                f"                cute.arch.store(floats.iterator + stats + (chunk * {ctx.groups} + {g}) * 2 + 1, total_{g}, cop=\"cg\")\n"
                for g in range(ctx.groups)
            )
            if ctx.chunks > 1
            else ""
        )
        if ctx.warps == 1
        else (
            f"{ctx.warp_statistics('total', 'sum')}            if thread < {ctx.groups}:\n"
            f"                chunk_total = scratch[{ctx.scratch_prefix}{ctx.layout.values} + thread]\n"
            f"                for other in cutlass.range_constexpr(1, {ctx.warps}):\n"
            f"                    chunk_total = chunk_total + scratch[{ctx.scratch_prefix}{ctx.layout.values} + other * {ctx.groups} + thread]\n"
            f"                scratch[{ctx.scratch_prefix}{ctx.layout.row_stats} + thread * 2 + 1] = chunk_total\n"
            + (
                "                if in_use > cutlass.Int32(1):\n"
                f"                    cute.arch.store(floats.iterator + stats + (chunk * {ctx.groups} + thread) * 2, scratch[{ctx.scratch_prefix}{ctx.layout.row_stats} + thread * 2], cop=\"cg\")\n"
                f"                    cute.arch.store(floats.iterator + stats + (chunk * {ctx.groups} + thread) * 2 + 1, chunk_total, cop=\"cg\")\n"
                if ctx.chunks > 1
                else ""
            )
            + f"            {ctx.sync_stmt}\n"
        )
    )
    return max_reduce_block, exponentials, sum_reduce_block, probabilities


def _emit_decode_split_merge_and_publish(ctx: _DecodeVariantContext) -> tuple[str, str]:
    """Emit multi-chunk online merge (last chunk rescales and writes output) and head publish."""
    pad = "                    "
    stats_merge = (
        "".join(
            f"{pad}stat_max_{o} = cute.arch.load(floats.iterator + stats + ({o} * {ctx.groups} + thread) * 2, cutlass.Float32, cop=\"cg\")\n"
            f"{pad}stat_sum_{o} = cute.arch.load(floats.iterator + stats + ({o} * {ctx.groups} + thread) * 2 + 1, cutlass.Float32, cop=\"cg\")\n"
            for o in range(ctx.chunks)
        )
        + f"{pad}row_maximum = stat_max_0\n"
        + "".join(
            f"{pad}if in_use > cutlass.Int32({o}):\n"
            f"{pad}    row_maximum = cute.arch.fmax(row_maximum, stat_max_{o}, nan=True)\n"
            for o in range(1, ctx.chunks)
        )
        + f"{pad}row_total = cutlass.Float32(0.0)\n"
        + "".join(
            f"{pad}if in_use > cutlass.Int32({o}):\n"
            f"{pad}    row_total = row_total + stat_sum_{o} * cute.exp(stat_max_{o} - row_maximum)\n"
            for o in range(ctx.chunks)
        )
    )
    chunk_weights = (
        f"{pad}if row_total <= cutlass.Float32(0.0):\n"
        f"{pad}    row_total = cutlass.Float32(1.0)\n"
        + "".join(
            f"{pad}weight_{o} = cutlass.Float32(0.0)\n"
            f"{pad}if in_use > cutlass.Int32({o}):\n"
            f"{pad}    weight_{o} = stat_sum_{o} * cute.exp(stat_max_{o} - row_maximum) / row_total\n"
            f"{pad}scratch[{ctx.scratch_prefix}{ctx.layout.values} + {o * ctx.groups} + thread] = weight_{o}\n"
            for o in range(ctx.chunks)
        )
    )
    vpad = "                        "
    value_merge = (
        "".join(
            f"{vpad}part_{o} = cute.arch.load(floats.iterator + partials + {o * ctx.groups * ctx.head_dim} + index, cutlass.Float32, cop=\"cg\")\n"
            for o in range(ctx.chunks)
        )
        + f"{vpad}value = cutlass.Float32(0.0)\n"
        + "".join(
            f"{vpad}if in_use > cutlass.Int32({o}):\n"
            f"{vpad}    value = value + part_{o} * scratch[{ctx.scratch_prefix}{ctx.layout.values} + {o * ctx.groups} + merge_head]\n"
            for o in range(ctx.chunks)
        )
    )
    merge_block = (
        f"""            _is_last_chunk = cutlass.Boolean(True)
            if in_use > cutlass.Int32(1):
                _is_last_chunk = split_arrive_is_last(
                    counters,
                    counter_base + row,
                    in_use,
                    scratch,
                    cutlass.Int32({ctx.scratch_prefix}0),
                    use_warp_sync={ctx.warps == 1},
                )
                if _is_last_chunk:
                    if thread < {ctx.groups}:
{textwrap.indent(stats_merge + chunk_weights, "    ")}                    {ctx.sync_stmt}
                    for index in cutlass.range(thread, {ctx.groups * ctx.head_dim}, {ctx.threads}):
                        merge_head = index // {ctx.head_dim}
{value_merge}                        {ctx.out_elem("b", f"head_base + index // {ctx.head_dim}", f"index % {ctx.head_dim}")} = value.to({ctx.out_element})
                    split_reset_counter(counters, counter_base + row)
                {ctx.sync_stmt}
"""
        if ctx.chunks > 1
        else ""
    )
    publish = (
        ("            cute.arch.sync_warp()\n" if ctx.warps == 1 else "")
        + "            if publish_base != cutlass.Int32(0):\n"
        "                if thread == 0:\n"
        "                    final = cutlass.Int32(1)\n"
        + (
            "                    if in_use > cutlass.Int32(1):\n"
            "                        if not _is_last_chunk:\n"
            "                            final = cutlass.Int32(0)\n"
            if ctx.chunks > 1
            else ""
        )
        + "                    if final == cutlass.Int32(1):\n"
        f"                        for g in cutlass.range_constexpr({ctx.groups}):\n"
        "                            cute.arch.red(\n"
        f"                                counters.iterator + publish_base + b * {ctx.query_heads} + head_base + g,\n"
        "                                cutlass.Int32(1),\n"
        '                                op="add",\n'
        '                                dtype="s32",\n'
        '                                sem="release",\n'
        '                                scope="gpu",\n'
        "                            )\n"
        if ctx.publish_heads
        else ""
    )
    return merge_block, publish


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
    sync_stmt: str = "cute.arch.sync_threads()",
    scratch_prefix: str = "",
) -> _DecodeVariant:
    """Emit the item loop of split-context decode with ``heads_per_item`` query
    heads of one KV group per row."""
    k_dtype = next(load for load in program.loads if load.id == "attention:k").dtype
    kv_element = cutlass_dtype(k_dtype) if k_dtype in HALF_DTYPES else "cutlass.BFloat16"
    out_element = (
        cutlass_dtype(program.store.dtype)
        if program.store.dtype in HALF_DTYPES
        else "cutlass.BFloat16"
    )
    warps = threads // 32
    groups = heads_per_item
    tiles = group_size // groups
    query_heads = kv_heads * group_size
    rows = batch * kv_heads * tiles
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
    _, output_index = attention_bindings(program)
    q_load_desc = next(load for load in program.loads if load.id == "attention:q")
    k_load_desc = next(load for load in program.loads if load.id == "attention:k")
    q_bhsd = len(q_load_desc.axes) == 4 and q_load_desc.axes[2] == "s"
    kv_bhsd = len(k_load_desc.axes) == 4 and k_load_desc.axes[2] == "k"
    out_4d = output_is_4d(program, attention)

    score_floats = 0 if scores_in_shared else rows * chunks * groups * capacity
    stats_base = score_floats
    partial_base = stats_base + rows * chunks * groups * 2
    floats = partial_base + rows * chunks * groups * head_dim
    dims_per_lane = -(-head_dim // 32)
    dim_tail = head_dim % 32
    head_tile = max(
        t for t in range(1, groups + 1) if groups % t == 0 and t * dims_per_lane <= 64
    )
    unroll = max(1, min(_VALUE_UNROLL, 72 // dims_per_lane - head_tile))

    value_load = next(load for load in program.loads if load.id == "attention:v")
    value_strides = (
        dict(zip(value_load.axes, value_load.strides, strict=True)) if value_load.strides else {}
    )
    vector_values = (
        DECODE_VALUE_VECTOR
        and chunks == 1
        and not dim_tail
        and (2 * dims_per_lane) in {2, 4, 8, 16}
        and value_load.strides is not None
        and value_strides.get("d") == 1
        and all(
            stride % dims_per_lane == 0 for axis, stride in value_strides.items() if axis != "d"
        )
    )
    if vector_values:
        unroll = max(1, min(_VALUE_UNROLL, 64))
    if warps == 1:
        unroll = min(unroll, 4)

    key_load = next(load for load in program.loads if load.id == "attention:k")
    key_strides = (
        dict(zip(key_load.axes, key_load.strides, strict=True)) if key_load.strides else {}
    )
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
    staged_when = (
        f"cutlass.const_expr({ATTENTION_STAGING_SYMBOL} // {staged_bytes} >= {DECODE_STAGED_MIN})"
    )
    staged_element = {"torch.bfloat16": "cutlass.BFloat16", "torch.float16": "cutlass.Float16"}.get(
        key_load.dtype, "cutlass.BFloat16"
    )

    ctx = _DecodeVariantContext(
        program=program,
        batch=batch,
        kv_heads=kv_heads,
        group_size=group_size,
        head_dim=head_dim,
        scale=scale,
        threads=threads,
        warps=warps,
        groups=groups,
        tiles=tiles,
        query_heads=query_heads,
        rows=rows,
        chunks=chunks,
        capacity=capacity,
        layout=layout,
        scores_in_shared=scores_in_shared,
        q_index=q_index,
        k_index=k_index,
        v_index=v_index,
        new_k_index=new_k_index,
        new_v_index=new_v_index,
        output_index=output_index,
        q_bhsd=q_bhsd,
        kv_bhsd=kv_bhsd,
        out_4d=out_4d,
        kv_element=kv_element,
        out_element=out_element,
        prologues=prologues,
        attention=attention,
        publish_heads=publish_heads,
        kv_write=kv_write,
        sync_stmt=sync_stmt,
        scratch_prefix=scratch_prefix,
        score_round=f".to({kv_element}).to(cutlass.Float32)" if round_scores else "",
        probability_round=f".to({kv_element}).to(cutlass.Float32)" if round_probabilities else "",
        dims_per_lane=dims_per_lane,
        dim_tail=dim_tail,
        head_tile=head_tile,
        unroll=unroll,
        vector_values=vector_values,
        key_vectors=key_vectors,
        key_lanes=key_lanes,
        vector_keys=vector_keys,
        key_slots=key_slots,
        score_unroll=score_unroll,
        weight=weight,
        row_bytes=row_bytes,
        row_chunks=row_chunks,
        staged_tile=staged_tile,
        staged_bytes=staged_bytes,
        staged_keys=staged_keys,
        staged_copies=staged_copies,
        value_tiles_m=value_tiles_m,
        value_parts=value_parts,
        staged=staged,
        staged_when=staged_when,
        staged_element=staged_element,
    )

    staging, write_pass = _emit_decode_query_and_kv_write(ctx)
    cached_scores = _emit_decode_direct_scores(ctx)
    if staged:
        cached_scores = (
            "            _used_staged_scores = cutlass.Int32(0)\n"
            f"            if {staged_when}:\n"
            "                if staged_chunks:\n"
            + _emit_decode_staged_scores(ctx, "                    ")
            + "                    _used_staged_scores = cutlass.Int32(1)\n"
            + "            if _used_staged_scores == cutlass.Int32(0):\n"
            + textwrap.indent(cached_scores, "    ")
        )
    value_prefetch = (
        f"            if {staged_when}:\n"
        "                if staged_chunks:\n"
        "                    for prologue_tile in cutlass.range_constexpr(staged_stages - 2):\n"
        + _emit_decode_staged_issue(
            ctx, "                        ", "prologue_tile", "prologue_tile", v_index
        )
        if staged
        else ""
    )
    max_reduce_block, exponentials, sum_reduce_block, probabilities = _emit_decode_softmax_blocks(
        ctx, value_prefetch
    )
    value_passes = "".join(
        _emit_decode_direct_value_pass(ctx, range(first, first + head_tile))
        for first in range(0, groups, head_tile)
    )
    if staged:
        value_passes = (
            "            _used_staged_values = cutlass.Int32(0)\n"
            f"            if {staged_when}:\n"
            "                if staged_chunks:\n"
            + textwrap.indent(_emit_decode_staged_values(ctx), "        ")
            + "                    _used_staged_values = cutlass.Int32(1)\n"
            + "            if _used_staged_values == cutlass.Int32(0):\n"
            + textwrap.indent(value_passes, "    ")
        )
    merge_block, publish = _emit_decode_split_merge_and_publish(ctx)
    next_ready_init = (
        "    next_ready = cutlass.Int32(0)\n"
        f"    staged_chunks = chunk_keys >= cutlass.Int32({DECODE_STAGED_MIN_KEYS})\n"
        + _emit_decode_staged_setup(ctx, "    ")
        if staged
        else ""
    )
    staged_iter_line = (
        f"            staged_iterations = (cached_stop - start + {staged_keys - 1}) // {staged_keys}\n"
        if staged
        else ""
    )
    block = f"""{choose_in_use}    chunk_keys = (visible + in_use - cutlass.Int32(1)) // in_use
{write_pass}{next_ready_init}    for item in cutlass.range(block, cutlass.Int32({rows}) * in_use, workers):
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
            cached_stop = stop
            if cached_stop > current_length:
                cached_stop = current_length
{staged_iter_line}            scores = float_base + (row * {chunks} + chunk) * {groups * capacity}
            stats = float_base + {stats_base} + row * {chunks * groups * 2}
            partials = float_base + {partial_base} + row * {chunks * groups * head_dim}
{staging}            {sync_stmt}
{ctx.per_head("maximum_{g} = cutlass.Float32(-1.0e30)", "            ")}
{cached_scores}{max_reduce_block}{ctx.per_head("total_{g} = cutlass.Float32(0.0)", "            ")}
            for key in cutlass.range(start + thread, stop, {threads}):
{exponentials}
{sum_reduce_block}            for key in cutlass.range(start + thread, stop, {threads}):
{probabilities}
            {sync_stmt}
{value_passes}{merge_block}{publish}            {sync_stmt}

"""
    return _DecodeVariant(block, rows * chunks, floats, rows, staged)


__all__ = [
    "DECODE_MAX_UNITS",
    "DECODE_UNIT_BARRIER",
    "DECODE_UNIT_MIN_THREADS",
    "DECODE_UNIT_SCRATCH_BYTES",
    "DECODE_WIDEST_CTA",
    "RowSplit",
    "SplitDecodePlan",
    "_DecodeScratch",
    "_DecodeVariant",
    "_FastShortScratch",
    "_chunks_at",
    "_decode_split_steps",
    "_decode_unit_scratch_bytes",
    "_decode_variant",
    "_emit_fast_short_decode",
    "_modeled_capacity",
    "_split_decode_attention_body",
    "_split_length_preamble",
    "_split_seconds",
    "_unit_preamble",
    "_unit_slice_bytes",
    "_write_position_preamble",
    "decode_item_units",
    "decode_packed_from",
    "decode_packed_heads",
    "decode_row_split",
    "decode_scratch_bytes",
    "decode_split_steps",
    "fast_short_scratch_bytes",
    "plan_split_decode",
]
