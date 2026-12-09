"""Hopper decode attention on FlashAttention's CuTe-DSL kernel.

``FlashDecodeBodyProvider`` serves one-token decode over a static KV cache
in the table launch with ``flash_decode.FlashDecodeSm90``: FlashAttention's
Hopper forward (upstream ``flash_attn.cute`` package: WGMMA Q K^T and P V, TMA K/V
stages, online softmax, PackGQA) run inside the megakernel's attention phase.
The body around it is MegaBake's:

1. a pre-pass over the phase's (batch, KV head) items, each CTA taking the
   items FlashAttention's scheduler will give it: the item's query rows (the
   RoPE prologue evaluated, rounded as its producer stores them) go to a
   global BF16 query buffer in phase scratch, and with an absorbed StaticCache
   scatter warp 0 writes the new key and value rows to slot ``write_pos``;
2. a proxy fence and CTA barrier, so the TMA (async proxy) and cp.async reads
   of those rows by the same CTA see them;
3. ``FlashDecodeSm90.phase``: K/V stages in the shared memory the table
   launch lends attention (the producer ring's B slots and epilogue stages),
   Q/O tiles and pipeline barriers in the phase's shared scratch, the output
   stored straight to the attention output.

Numerics are FlashAttention's: FP32 scores and softmax, the unnormalized
``exp(s - max)`` rounded to BF16 as the P V operand, normalization last. It
serves the captured policies in ``FLASH_NUMERICS`` only (SDPA's and
flex_attention's, see there); others (HF eager's BF16 scores) stay on the
``attention`` provider, as do windows, flex mods and bound masks.

MEGABAKE_FLASH_DECODE=0 (read when candidates are listed) turns it off.
"""

from __future__ import annotations

import hashlib
import os
import textwrap
from dataclasses import replace
from math import ceil
from typing import Any

from ....graph import Region
from ....ops.attention import (
    FLEX_NUMERICS,
    SDPA_NUMERICS,
    Attention,
    NumericalPolicy,
    absorbed_kv_scatters,
)
from ...interface import (
    BodyConfig,
    CandidateSet,
    ParticipantContract,
    ProviderRejection,
    ScratchContract,
    SelectionPolicy,
    SyncContract,
    TargetFacts,
)
from ..attention_common import (
    ATTENTION_STAGING_SYMBOL,
    AttentionProviderBase,
    GeneratedAttentionBody,
    UnsupportedAttentionBody,
    _attention_sequence_length,
    _bindings,
    _DecodeScratch,
    _prologue_staging,
    _split_length_preamble,
    _write_position_preamble,
    decode_window,
)

FLASH_THREADS = 256
FLASH_BODY_NAME = "attention_flash_decode"
# Head dims FlashDecodeSm90 is built and checked for.
FLASH_HEAD_DIMS = (64, 128)
# K/V tile keys at most (two stages each of K and V must fit the lent memory).
FLASH_MAX_TILE_N = 224
FLASH_MIN_TILE_N = 64


# The captured numerics policies FlashDecodeSm90 may serve. It keeps Q K^T,
# the softmax statistics and the P V accumulator in FP32, and rounds only the
# P V operand, the unnormalized exp(s - max), to BF16; normalization is last.
# - SDPA_NUMERICS: PyTorch's fused SDPA kernels round exactly so.
# - FLEX_NUMERICS: the same FP32 scores, statistics and accumulator; only the
#   P V operand differs. flex's uncompiled reference rounds the normalized
#   probability to BF16, while compiled flex (Inductor's flex_attention and
#   flex_decoding templates: ``tl.dot(p.to(MATMUL_PRECISION), v)`` then
#   ``acc / l_i``) rounds the unnormalized exp(s - max) as FlashAttention does.
#   One BF16 rounding of a value in [0, 1] either way, so the error is the same
#   size; decode is checked against an FP32 truth (backend_compare.py).
# A policy outside this set is refused even where FlashAttention would be at
# least as precise (HF eager's BF16 scores): admitting one means adding it here
# with its reason, not loosening the comparison.
FLASH_NUMERICS: frozenset[NumericalPolicy] = frozenset({SDPA_NUMERICS, FLEX_NUMERICS})


def flash_numerics_rejection(numerics: NumericalPolicy) -> str | None:
    """Why FlashDecodeSm90's rounding cannot stand in for ``numerics``, or None."""
    if numerics in FLASH_NUMERICS:
        return None
    return (
        "FlashAttention decode serves PyTorch SDPA's and flex_attention's numerics only "
        f"(captured: scores {numerics.score_dtype}, statistics {numerics.statistics_dtype}, "
        f"probabilities {numerics.probability_dtype}, accumulator {numerics.accumulator_dtype})"
    )


def flash_decode_enabled() -> bool:
    return os.environ.get("MEGABAKE_FLASH_DECODE", "1") == "1"


def flash_decode_split_plan(
    batch: int,
    query_heads: int,
    kv_heads: int,
    capacity: int,
    head_dim: int,
    workers: int,
    tree: Any | None = None,
) -> tuple[int, int]:
    """Choose ``(max_splits, min_split_keys)`` for split-KV decode from shapes
    and ``DeviceTree`` bandwidth/synchronization costs."""
    if os.environ.get("MEGABAKE_FLASH_SPLIT_KV", "1") != "1":
        return 1, 0
    forced = os.environ.get("MEGABAKE_FLASH_SPLITS")
    if forced is not None:
        splits = max(1, int(forced))
        min_keys = int(os.environ.get("MEGABAKE_FLASH_MIN_SPLIT_KEYS", "0"))
        return splits, (min_keys if splits > 1 else 0)
    rows = batch * kv_heads
    if rows < 1 or workers <= rows or capacity <= 192:
        return 1, 0
    wave_cap = min(16, max(workers // rows, ceil((4 * workers) / rows)))
    if wave_cap <= 1:
        return 1, 0
    if tree is None:
        return wave_cap, 256

    group = max(1, query_heads // kv_heads)
    tile_n = FLASH_MIN_TILE_N
    fixed = tree.body("attention_decode").get("item_fixed_s", 0.0)
    latency = tree.mechanism().latency_s
    exchange_base = tree.sync.counter_round_trip_s
    flops_peak = tree.flops_per_s("bfloat16")

    def seconds(keys: int, splits: int) -> float:
        n_blocks = max(1, ceil(keys / tile_n))
        used = min(splits, n_blocks)
        per = ceil(n_blocks / used)
        split_keys = min(keys, per * tile_n)
        total_items = rows * used
        full_w = total_items // workers
        rem = total_items % workers
        compute = 4 * group * head_dim * split_keys / flops_peak
        fill = per * latency
        total_s = exchange_base if used > 1 else 0.0
        if full_w:
            share_full = tree.read_bandwidth(workers) / workers
            stream_full = split_keys * head_dim * 4 / share_full
            total_s += full_w * (max(stream_full, compute) + fixed + fill)
        if rem:
            share_tail = tree.read_bandwidth(rem) / rem
            stream_tail = split_keys * head_dim * 4 / share_tail
            total_s += max(stream_tail, compute) + fixed + fill
        return total_s

    from ....search import MARGIN

    best_splits = 1
    best_time = seconds(capacity, 1)
    for cand in range(2, wave_cap + 1):
        t = seconds(capacity, cand)
        if t < best_time:
            best_time = t
            best_splits = cand
    if best_splits <= 1 or best_time >= seconds(capacity, 1) * (1.0 - MARGIN):
        return 1, 0
    min_keys = capacity
    for k in range(128, capacity + 1, 64):
        s = min(best_splits, ceil(k / tile_n))
        if s > 1 and seconds(k, s) <= seconds(k, 1) * (1.0 - MARGIN):
            min_keys = k
            break
    forced_min = os.environ.get("MEGABAKE_FLASH_MIN_SPLIT_KEYS")
    if forced_min is not None:
        min_keys = int(forced_min)
    return best_splits, min_keys


def flash_decode_tail_plan(
    batch: int,
    query_heads: int,
    kv_heads: int,
    capacity: int,
    head_dim: int,
    workers: int,
    tree: Any | None = None,
) -> tuple[int, int, int]:
    """Return ``(max_splits, min_split_keys, full_rows)`` for decode attention.

    When ``rows <= workers``, uses uniform split-KV (``full_rows = 0``).
    When ``rows > workers`` with a small wave-tail remainder ``0 < rem <= workers // 2``,
    keeps the first ``full_rows = rows - rem`` full waves unsplit (zero partial/combine
    overhead) and splits only the ``rem`` tail rows ``tail_splits`` ways across the
    grid so the tail fits in one balanced wave.
    """
    rows = batch * kv_heads
    if rows <= workers or os.environ.get("MEGABAKE_FLASH_SPLITS") is not None:
        max_splits, min_keys = flash_decode_split_plan(
            batch, query_heads, kv_heads, capacity, head_dim, workers, tree=tree
        )
        return max_splits, min_keys, 0
    if (
        os.environ.get("MEGABAKE_FLASH_SPLIT_KV", "1") != "1"
        or os.environ.get("MEGABAKE_FLASH_TAIL_SPLIT", "0") != "1"
        or workers < 2
        or capacity < 256
    ):
        return 1, 0, 0
    rem = rows % workers
    if rem <= 0 or rem > workers // 2:
        return 1, 0, 0
    tail_splits = min(4, workers // rem)
    if tail_splits <= 1:
        return 1, 0, 0
    full_rows = rows - rem
    min_keys = int(os.environ.get("MEGABAKE_FLASH_MIN_SPLIT_KEYS", "256"))
    return tail_splits, min_keys, full_rows


def flash_tile_n(lent_bytes: int, head_dim: int) -> int:
    """Keys per K/V stage: the most (a multiple of 16) whose two K and two V
    stages fit ``lent_bytes``; 0 when not even FLASH_MIN_TILE_N do."""
    tile = min(FLASH_MAX_TILE_N, lent_bytes // (4 * head_dim * 2)) // 16 * 16
    forced = int(os.environ.get("MEGABAKE_FLASH_TILE_N", "0"))  # A/B knob
    if forced:
        tile = min(tile, forced)
    return tile if tile >= FLASH_MIN_TILE_N else 0


FLASH_STAGE_COUNTS = (2, 3, 4)


def stage_depth_seconds(tree: Any, num_stages: int) -> float:
    """Extra per-item cost of running a flash-decode pipeline deeper than the
    two-stage default (its K/V stages compete for shared memory and issue)."""
    return max(0, num_stages - 2) * tree.body("flash_decode").get("stage_s", 0.0)


def forced_flash_stages() -> int | None:
    """MEGABAKE_FLASH_STAGES fixes the K/V pipeline depth (an A/B knob)."""
    value = os.environ.get("MEGABAKE_FLASH_STAGES")
    return int(value) if value else None


def flash_decode_knobs(
    lent_bytes: int, spec: dict, workers: int, tree: Any | None = None
) -> tuple[int, int]:
    """The ``(tile_n, num_stages)`` FlashDecodeSm90 should run.

    Every legal K/V stage depth and every tile that fits the lent shared
    memory is a candidate. On a calibrated ``DeviceTree`` they are scored
    with the same wave and bandwidth model as the rest of the planner; the
    default (two stages at the widest tile) wins unless another candidate
    beats it by ``search.MARGIN``. Without a tree the formula is unchanged.
    """
    head_dim = int(spec["head_dim"])
    default = flash_tile_n(lent_bytes, head_dim)
    if os.environ.get("MEGABAKE_FLASH_TILE_N"):
        return default, 2
    forced_stages = forced_flash_stages()
    if forced_stages is not None:
        tile = min(FLASH_MAX_TILE_N, lent_bytes // (2 * forced_stages * head_dim * 2)) // 16 * 16
        return (tile if tile >= FLASH_MIN_TILE_N else default), forced_stages
    if default < FLASH_MIN_TILE_N or tree is None or workers < 1:
        return default, 2

    batch = int(spec["batch"])
    kv_heads = int(spec["kv_heads"])
    query_heads = int(spec["query_heads"])
    keys = int(spec["capacity"])
    rows = batch * kv_heads
    group = max(1, query_heads // kv_heads)
    if rows < 1 or keys < 1:
        return default, 2

    def widest(stages: int) -> int:
        tile = min(FLASH_MAX_TILE_N, lent_bytes // (2 * stages * head_dim * 2)) // 16 * 16
        return tile if tile >= FLASH_MIN_TILE_N else 0

    active_base = max(1, min(workers, rows))
    max_splits = int(spec.get("max_splits", 1))
    fixed = tree.body("attention_decode").get("item_fixed_s", 0.0)
    latency = tree.mechanism().latency_s
    barrier = tree.barrier_s(workers)
    exchange_s = tree.sync.counter_round_trip_s if max_splits > 1 else 0.0
    flops_peak = tree.flops_per_s("bfloat16")

    def seconds(tile: int, stages: int) -> float:
        n_blocks = max(1, ceil(keys / tile))
        splits = min(max_splits, n_blocks) if max_splits > 1 else 1
        blocks_per = ceil(n_blocks / splits)
        split_keys = min(keys, blocks_per * tile)
        active = max(1, min(workers, rows * splits))
        waves = ceil((rows * splits) / workers)
        share = tree.read_bandwidth(active) / active
        stream = split_keys * head_dim * 2 * 2 / share
        compute = 4 * group * head_dim * split_keys / flops_peak
        fill = blocks_per * latency
        depth = stage_depth_seconds(tree, stages)
        exchange = exchange_s if splits > 1 else 0.0
        return waves * (max(stream, compute) + fixed + fill + depth) + exchange + barrier

    full_rows = int(spec.get("full_rows", 0))
    if max_splits == 1 and rows > workers and head_dim == 64 and group <= 8 and widest(2) >= FLASH_MIN_TILE_N:
        # Multi-wave batched GQA decode: widest 2-stage K/V tile (e.g. 224)
        # minimizes online-softmax rescalings and block count without spilling.
        return widest(2), 2
    if max_splits > 1 and full_rows > 0:
        # Tail-split-KV batched decode: 2 K/V stages at the widest tile that
        # fits lent SMEM (avoids 3-stage register spills while minimizing
        # softmax loop count and tail padding).
        tile = widest(2)
        if tile >= FLASH_MIN_TILE_N:
            return tile, 2
    if max_splits > 1 and widest(2) >= FLASH_MIN_TILE_N:
        # Power-of-2 64-key tiles balance split-KV work cleanly across CTAs
        # and avoid non-power-of-2 TMA tile widths (e.g. 80) when splitting.
        return FLASH_MIN_TILE_N, 2

    from ....search import Candidate, ShapeClass, join

    options: list[tuple[int, int]] = [(default, 2)]
    seen = set(options)
    for stages in FLASH_STAGE_COUNTS:
        widest_tile = widest(stages)
        tile = widest_tile
        while tile >= FLASH_MIN_TILE_N:
            if (tile & (tile - 1)) == 0:
                option = (tile, stages)
                if option not in seen:
                    seen.add(option)
                    options.append(option)
            tile -= 16
    joined = join(
        (
            ShapeClass(
                "flash_decode",
                1,
                tuple(Candidate(option, seconds(*option)) for option in options),
            ),
        )
    )
    return joined.choices["flash_decode"] if joined is not None else (default, 2)


def _flash_rejection(program: Any, attention: Attention, policy: SelectionPolicy) -> str | None:
    """Why FlashDecodeSm90 cannot run this attention region, or None."""
    grouping = attention.grouping
    loads = {load.id: load for load in program.loads}
    # A prologued Q (RoPE, q-norm) reads through its stage's operand; the raw
    # access map is the producer's value, not the BF16 the prologue stores.
    loads.update(
        {load_id: prologue.operand for load_id, prologue in attention.prologues.items()}
    )
    if not policy.table_launch:
        return "FlashAttention decode runs in the table launch only"
    numerics = flash_numerics_rejection(attention.numerics)
    if numerics is not None:
        return numerics
    if program.store.dtype != "torch.bfloat16" or any(
        loads[load_id].dtype != "torch.bfloat16" for load_id in ("attention:q", "attention:k", "attention:v")
    ):
        return "FlashAttention decode is built for BF16"
    if _attention_sequence_length(attention.q) != 1 or "attention:valid_length" not in loads:
        return "FlashAttention decode serves one-token decode over a valid length"
    if attention.mask.kind not in {"none", "stateful_causal"}:
        return "FlashAttention decode masks by the valid length only"
    if decode_window(attention):
        return "FlashAttention decode has no sliding window"
    if attention.score_mod_expr is not None or attention.mask_mod_expr is not None:
        return "FlashAttention decode applies no flex score_mod or mask_mod"
    if attention.outputs != (program.store.value_id,):
        return "FlashAttention decode stores the attention output only"
    if grouping.head_dim not in FLASH_HEAD_DIMS:
        return f"FlashAttention decode is built for head_dim {FLASH_HEAD_DIMS}"
    if 64 % grouping.group_size:
        return "PackGQA needs a KV head's query heads in one 64-row tile"
    if not isinstance(attention.scale, (int, float)):
        return "attention scale must be static"
    kv_length = _attention_sequence_length(loads["attention:k"])
    for load_id in ("attention:k", "attention:v"):
        load = loads[load_id]
        if not _kv_contiguous(load, grouping.kv_heads, kv_length, grouping.head_dim):
            return "FlashAttention decode reads a contiguous (batch, kv_heads, keys, head_dim) cache"
    if not _output_row_major(program, attention):
        return "FlashAttention decode stores (batch, query_heads, head_dim) row-major output"
    scatters = absorbed_kv_scatters(program)
    if scatters:
        if not {"attention:new_k", "attention:new_v"} <= set(scatters):
            return "absorbed K/V scatters lack their new rows"
        k, v = scatters["attention:new_k"], scatters["attention:new_v"]
        if (k.index_load_id, k.index_offset) != (v.index_load_id, v.index_offset):
            return "absorbed K and V scatters write different slots"
    return None


def _kv_contiguous(load: Any, kv_heads: int, kv_length: int | None, head_dim: int) -> bool:
    if kv_length is None or len(load.axes) != 4 or load.axes[2] != "k" or load.strides is None:
        return False
    return tuple(load.strides) == (kv_heads * kv_length * head_dim, kv_length * head_dim, head_dim, 1)


def _output_row_major(program: Any, attention: Attention) -> bool:
    """Whether the output is (batch, query_heads, head_dim) row-major, the
    one query position aside: FlashAttention's (batch, 1, heads, dim) O. The
    store is (batch, heads, 1, dim) or (batch * heads, 1, dim)."""
    grouping = attention.grouping
    shape, strides = tuple(program.store.shape), tuple(program.store.strides or ())
    if len(shape) == 4 and len(strides) == 4:
        return (strides[0], strides[1], strides[3]) == (grouping.query_heads * grouping.head_dim, grouping.head_dim, 1)
    if len(shape) == 3 and len(strides) == 3:
        return (strides[0], strides[2]) == (grouping.head_dim, 1)
    return False


def flash_scratch_bytes(group_size: int, head_dim: int) -> int:
    """Shared scratch of the flash decode body: the pre-pass's query rows,
    new-key row and prologue statistics (``_DecodeScratch`` for eight warps),
    then FlashDecodeSm90's Q and O tiles and pipeline barriers."""
    from .flash_decode import FlashDecodeSm90

    staging = -(-_DecodeScratch(FLASH_THREADS // 32, group_size, head_dim).bytes() // 16) * 16
    flash = FlashDecodeSm90.shared_bytes_for(head_dim, max(FLASH_STAGE_COUNTS))
    return staging + flash


def _flash_sync_contract(program: Any, attention: Attention) -> SyncContract:
    """Publish one counter per query head on contiguous decode outputs
    so counted contractions (o_proj) can overlap in the same interval, and
    accept counted Q/K/V head blocks (``qkv``) when enabled."""
    qkv_wait = (
        os.environ.get("MEGABAKE_FLASH_QKV_COUNTED", "0") == "1"
        and attention.grouping.head_dim == 64
        and attention.grouping.batch > 1
    )
    if attention.grouping.batch == 1:
        if os.environ.get("MEGABAKE_FLASH_PUBLISH_HEADS", "0") != "1":
            return SyncContract()
        store = program.store
        shape = tuple(store.shape)
        strides = tuple(store.strides or ())
        contiguous = (
            len(shape) == 3
            and len(strides) == 3
            and strides[0] == shape[1] * shape[2]
            and strides[2] == 1
            and (shape[1] == 1 or strides[1] == shape[2])
        )
        if contiguous:
            return SyncContract(publish_block_elements=attention.grouping.head_dim)
        return SyncContract()
    if os.environ.get("MEGABAKE_FLASH_BATCH_PUBLISH_HEADS", "1") != "1":
        return (
            SyncContract(
                supports_counted_wait=True,
                required_wait_block=attention.grouping.head_dim,
                wait_mechanism="qkv",
                supports_dual_count=True,
            )
            if qkv_wait
            else SyncContract()
        )
    if _output_row_major(program, attention):
        return SyncContract(
            publish_block_elements=attention.grouping.head_dim,
            supports_counted_wait=qkv_wait,
            required_wait_block=attention.grouping.head_dim if qkv_wait else 0,
            wait_mechanism="qkv" if qkv_wait else "self",
            supports_dual_count=qkv_wait,
        )
    return SyncContract()


class FlashDecodeBodyProvider(AttentionProviderBase):
    """One-token decode attention on FlashAttention's Hopper kernel."""

    provider_name = "flash_decode"

    staged_rows = True

    def decode_item_extra_s(self, config: BodyConfig, tree: Any) -> float:
        return stage_depth_seconds(tree, forced_flash_stages() or 2)

    def target_supported(self, target: TargetFacts) -> str | None:
        if target.architecture != "sm90a" or not target.supports_wgmma:
            return "provider targets WGMMA-capable sm90a only"
        return None

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        def reject(reason: str) -> CandidateSet:
            return CandidateSet((), (ProviderRejection(self.provider_name, reason),))

        if not flash_decode_enabled():
            return reject("MEGABAKE_FLASH_DECODE=0")
        # The attention provider's checks (shapes, cache policy, prologues).
        base = super().get_candidates(region, target, policy)
        if not base.configurations:
            return base
        program = region.tensor_programs[0]
        attention = region.semantics
        reason = _flash_rejection(program, attention, policy)
        if reason is not None:
            return reject(reason)
        config = base.configurations[0]
        grouping = attention.grouping
        scratch_bytes = flash_scratch_bytes(grouping.group_size, grouping.head_dim)
        return CandidateSet(
            (
                replace(
                    config,
                    name=FLASH_BODY_NAME,
                    sync=_flash_sync_contract(program, attention),
                    tiles=replace(
                        config.tiles,
                        work_partition="one (batch, KV head, split) item per CTA",
                        mma_family="wgmma",
                    ),
                    participants=ParticipantContract(
                        participating_threads=FLASH_THREADS,
                        waiting_threads=0,
                        warp_roles=("FlashAttention producer warpgroup: Q cp.async, K/V TMA",) * 4
                        + ("FlashAttention MMA warpgroup: WGMMA, online softmax, O store",) * 4,
                        registers_per_thread=config.participants.registers_per_thread,
                    ),
                    scratch=ScratchContract(owner="cta", size_bytes=scratch_bytes, alignment_bytes=16),
                    evidence=replace(
                        config.evidence,
                        measured=False,
                        source="FlashAttention CuTe-DSL Hopper forward (flash_attn/cute/flash_fwd_sm90.py)",
                        revision="vllm@12a114c0028b878e9386fc234c53e6109b853d16 vllm_flash_attn/cute",
                        resources={
                            **config.evidence.resources,
                            "threads": FLASH_THREADS,
                            "shared_bytes": scratch_bytes,
                        },
                    ),
                    # Ahead of the attention provider's bodies wherever it applies.
                    selection_priority=-1,
                ),
            ),
            (),
        )

    def widen(self, program: Any, config: BodyConfig, threads: int) -> BodyConfig:
        # Exactly two warpgroups (emit refuses others).
        return config

    def emit(
        self,
        program: Any,
        config: BodyConfig,
        *,
        workers: int | None = None,
        publish_heads: bool = False,
        wait_qkv: bool = False,
        tree: Any | None = None,
    ) -> GeneratedAttentionBody:
        if workers is None:
            raise UnsupportedAttentionBody("the flash decode body runs in the table launch only")
        return emit_flash_decode_body(
            program, config, workers, publish_heads=publish_heads, wait_qkv=wait_qkv, tree=tree
        )


def _qkv_wait_lines(group: int, indent: str) -> str:
    """Warp-0 ballot wait on Q, K, and V per-head counters for ``kv_head``."""
    total = group + 2
    return _reindent(
        f"""
        if q_wait_base >= cutlass.Int32(0):
            if warp == 0:
                _w_idx = cutlass.Int32(0)
                _w_ready = cutlass.Int32(1)
                if lane < cutlass.Int32({total}):
                    if lane == cutlass.Int32(0):
                        _w_idx = k_wait_base + kv_head
                    elif lane == cutlass.Int32(1):
                        _w_idx = v_wait_base + kv_head
                    else:
                        _w_idx = q_wait_base + kv_head * cutlass.Int32({group}) + (lane - cutlass.Int32(2))
                    _w_ready = cute.arch.load(
                        counters.iterator + _w_idx, cutlass.Int32, sem="acquire", scope="gpu"
                    )
                while cute.arch.vote_any_sync((lane < cutlass.Int32({total})) & (_w_ready < cutlass.Int32(1))):
                    nanosleep(cutlass.Int32(64))
                    if lane < cutlass.Int32({total}):
                        _w_ready = cute.arch.load(
                            counters.iterator + _w_idx, cutlass.Int32, sem="acquire", scope="gpu"
                        )
            cute.arch.barrier(barrier_id=8, number_of_threads=256)
            cute.arch.fence_proxy("async.global")
        """,
        len(indent),
    )


def _reindent(text: str, indent: int) -> str:
    """Generated lines (staging helpers emit at a fixed indent) at ``indent``."""
    return textwrap.indent(textwrap.dedent(text), " " * indent) if text else ""


def _flat_value(prologue: Any, program: Any, name: str, head: str, indent: str) -> tuple[str, str] | None:
    """Lines evaluating an elementwise prologue (RoPE) at operand element
    (b, head, d), and the expression of its value rounded as its producer
    stores it; None for a prologue with a row reduction (its statistic needs
    the whole CTA, _prologue_staging)."""
    from ..attention_common import _PrologueEmitter

    if any(stage.program.reduction_axes for stage in prologue.stages):
        return None
    emitter = _PrologueEmitter(prologue, program, name)
    lines: list[str] = []
    last = len(prologue.stages) - 1
    stage = prologue.stages[last].program
    coordinates = emitter.operand("b", head, "d", lines, indent)
    value = emitter.evaluate(last, stage.combine, coordinates, None, lines, indent, stage.store.dtype)
    return "".join(lines), value


def flash_symbol(spec: dict[str, Any]) -> str:
    digest = hashlib.sha1(repr(sorted(spec.items())).encode()).hexdigest()[:10]
    return f"_flash_decode_{digest}"


def emit_flash_decode_body(
    program: Any,
    config: BodyConfig,
    workers: int,
    *,
    publish_heads: bool = False,
    wait_qkv: bool = False,
    tree: Any | None = None,
) -> GeneratedAttentionBody:
    attention = config.semantic.semantics
    grouping = attention.grouping
    batch, query_heads, kv_heads = grouping.batch, grouping.query_heads, grouping.kv_heads
    group, head_dim = grouping.group_size, grouping.head_dim
    loads, output_index = _bindings(program)
    k_index, v_index = loads["attention:k"], loads["attention:v"]
    kv_length = _attention_sequence_length(next(load for load in program.loads if load.id == "attention:k"))
    threads = config.participants.participating_threads
    if threads != FLASH_THREADS:
        # FlashDecodeSm90 splits the body threads into its producer and MMA
        # warpgroups, and syncs them all (barrier 0, the kernel's CTA sync).
        raise UnsupportedAttentionBody("the flash decode body runs on exactly two warpgroups")
    warps = FLASH_THREADS // 32
    layout = _DecodeScratch(warps, group, head_dim)
    staging_floats = -(-layout.bytes() // 16) * 4
    max_splits, min_split_keys, full_rows = flash_decode_tail_plan(
        batch, query_heads, kv_heads, kv_length, head_dim, workers, tree=tree
    )
    tail_rows = (batch * kv_heads - full_rows) if full_rows > 0 else 0
    tail_b0 = (full_rows // kv_heads) if full_rows > 0 else 0
    virtual_batches = (
        batch + (batch - tail_b0) * max_splits
        if full_rows > 0 and max_splits > 1
        else batch * max_splits
    )
    head_major = publish_heads and max_splits == 1 and batch > 1
    spec = {
        "batch": batch,
        "query_heads": query_heads,
        "kv_heads": kv_heads,
        "capacity": kv_length,
        "head_dim": head_dim,
        "softmax_scale": float(attention.scale),
    }
    if max_splits > 1:
        spec["max_splits"] = max_splits
    if full_rows > 0 and max_splits > 1:
        spec["full_rows"] = full_rows
    if head_major:
        spec["head_major"] = True
    symbol = flash_symbol(spec)

    # Pre-pass: query rows to the global query buffer; new K/V rows to the cache.
    prologues = attention.prologues
    q_index = loads["attention:q"]
    q_load = next(load for load in program.loads if load.id == "attention:q")
    q_bhsd = len(q_load.axes) == 4 and q_load.axes[2] == "s"
    staging = "".join(f"            head_{g} = head_base + {g}\n" for g in range(group))
    targets = []
    for g in range(group):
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
                f"            for d in cutlass.range(thread, {head_dim}, {FLASH_THREADS}):\n"
                f"                scratch[{layout.query_rows + g * head_dim} + d] = {q_elem}.to(cutlass.Float32)\n"
            )
    scatters = absorbed_kv_scatters(program)
    kv_write = None
    write_rows = ""
    new_k_index = new_v_index = None
    if scatters:
        write = scatters["attention:new_k"]
        kv_write = (write.index_load_id, write.index_offset)
        new_k_index = loads.get("attention:new_k", k_index)
        new_v_index = loads.get("attention:new_v", v_index)
        if "attention:new_k" in prologues:
            targets.append(("key", prologues["attention:new_k"], "kv_head", str(layout.key_row), kv_heads))
            written_key = f"scratch[{layout.key_row} + d].to(cutlass.BFloat16)"
        else:
            written_key = f"tensor_bindings[{new_k_index}][b, kv_head, 0, d]"
        write_rows = (
            "            if warp == 0:\n"
            f"                for d in cutlass.range(lane, {head_dim}, 32):\n"
            f"                    tensor_bindings[{k_index}][b, kv_head, write_pos, d] = {written_key}\n"
            f"                    tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
            f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
        )
    if targets:
        staging += _prologue_staging(targets, program, batch, head_dim, FLASH_THREADS, warps, layout.values)

    # This CTA's items are block, block + workers, ...: FlashDecodeSm90's
    # scheduler gives it the same ones, so it reads only rows it wrote.
    flat_q = (
        _flat_value(prologues["attention:q"], program, "query", "head", "                ")
        if "attention:q" in prologues
        else ("", f"tensor_bindings[{q_index}][" + ("b, head, 0, d]" if q_bhsd else "b, 0, head, d]"))
    )
    flat_k = None
    if scatters:
        flat_k = (
            _flat_value(prologues["attention:new_k"], program, "key", "kv_head", "                ")
            if "attention:new_k" in prologues
            else ("", f"tensor_bindings[{new_k_index}][b, kv_head, 0, d]")
        )
    if flat_q is not None and (not scatters or flat_k is not None):
        # One pass over this CTA's items: decode item geometry once per item,
        # evaluate Q prologue across all 256 threads, and scatter K/V in parallel.
        new_v_load = (
            next((load for load in program.loads if load.id == "attention:new_v"), None)
            if scatters
            else None
        )
        vec_v_scatter = (
            scatters
            and head_dim % 8 == 0
            and new_v_load is not None
            and new_v_load.strides is not None
            and len(new_v_load.strides) == 4
            and new_v_load.strides[3] == 1
            and new_v_load.strides[0] % 8 == 0
            and new_v_load.strides[1] % 8 == 0
        )
        if full_rows > 0 and max_splits > 1:
            item_decode = (
                "            row = item\n"
                "            split_idx = cutlass.Int32(0)\n"
                "            is_tail = cutlass.Int32(0)\n"
                f"            if active_splits > cutlass.Int32(1):\n"
                f"                if item >= cutlass.Int32({full_rows}):\n"
                f"                    _t = item - cutlass.Int32({full_rows})\n"
                "                    _tr = _t // active_splits\n"
                "                    split_idx = _t - _tr * active_splits\n"
                f"                    row = cutlass.Int32({full_rows}) + _tr\n"
                "                    is_tail = cutlass.Int32(1)\n"
                f"            b = row // {kv_heads}\n"
                f"            kv_head = row - b * {kv_heads}\n"
                f"            virtual_batch = b if is_tail == cutlass.Int32(0) else (cutlass.Int32({batch}) + (b - cutlass.Int32({tail_b0})) * active_splits + split_idx)\n"
            )
            scatter_cond = "(is_tail == cutlass.Int32(0)) | (split_idx == write_split)"
        elif max_splits > 1:
            item_decode = (
                "            row = item // active_splits\n"
                "            split_idx = item - row * active_splits\n"
                f"            b = row // {kv_heads}\n"
                f"            kv_head = row - b * {kv_heads}\n"
                "            virtual_batch = b * active_splits + split_idx\n"
            )
            scatter_cond = "split_idx == write_split"
        elif head_major:
            item_decode = (
                f"            kv_head = item // {batch}\n"
                f"            b = item - kv_head * {batch}\n"
                "            virtual_batch = b\n"
            )
            scatter_cond = "True"
        else:
            item_decode = (
                f"            b = item // {kv_heads}\n"
                f"            kv_head = item - b * {kv_heads}\n"
                "            virtual_batch = b\n"
            )
            scatter_cond = "True"
        if group * head_dim == FLASH_THREADS:
            q_prepass_body = (
                f"            head = kv_head * {group} + thread // {head_dim}\n"
                f"            d = thread % {head_dim}\n"
                + _reindent(flat_q[0], 12)
                + f"            query_rows[virtual_batch, head, d] = ({flat_q[1]}).to(cutlass.BFloat16)\n"
            )
        else:
            q_prepass_body = (
                f"            for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}, unroll=1):\n"
                f"                head = kv_head * {group} + e // {head_dim}\n"
                f"                d = e % {head_dim}\n"
                + _reindent(flat_q[0], 16)
                + f"                query_rows[virtual_batch, head, d] = ({flat_q[1]}).to(cutlass.BFloat16)\n"
            )
        kv_prepass_body = ""
        if scatters:
            if vec_v_scatter and head_dim <= FLASH_THREADS // 2:
                v_vecs = head_dim // 8
                kv_b_stride = kv_heads * kv_length * head_dim
                kv_h_stride = kv_length * head_dim
                nv_b_stride = new_v_load.strides[0]
                nv_h_stride = new_v_load.strides[1]
                kv_inner = (
                    f"                if thread < {head_dim}:\n"
                    "                    d = thread\n"
                    + _reindent(flat_k[0], 20)
                    + f"                    tensor_bindings[{k_index}][b, kv_head, write_pos, d] = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                    f"                elif thread < {head_dim + v_vecs}:\n"
                    f"                    _vd = (thread - {head_dim}) * 8\n"
                    f"                    _nv_off = cutlass.Int64(b) * {nv_b_stride} + cutlass.Int64(kv_head) * {nv_h_stride} + cutlass.Int64(_vd)\n"
                    f"                    _v_dst_off = (cutlass.Int64(b) * {kv_b_stride} + cutlass.Int64(kv_head) * {kv_h_stride} + cutlass.Int64(write_pos) * {head_dim} + cutlass.Int64(_vd))\n"
                    "                    _v_vec = cute.make_tensor(\n"
                    f"                        cute.make_ptr(cutlass.BFloat16, tensor_bindings[{new_v_index}].iterator.toint() + _nv_off * 2, cute.AddressSpace.gmem, assumed_align=16),\n"
                    "                        cute.make_layout(8),\n"
                    "                    ).load()\n"
                    "                    cute.make_tensor(\n"
                    f"                        cute.make_ptr(cutlass.BFloat16, tensor_bindings[{v_index}].iterator.toint() + _v_dst_off * 2, cute.AddressSpace.gmem, assumed_align=16),\n"
                    "                        cute.make_layout(8),\n"
                    "                    ).store(_v_vec)\n"
                )
            else:
                kv_inner = (
                    f"                if thread < {head_dim}:\n"
                    "                    d = thread\n"
                    + _reindent(flat_k[0], 20)
                    + f"                    tensor_bindings[{k_index}][b, kv_head, write_pos, d] = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                    f"                    tensor_bindings[{v_index}][b, kv_head, write_pos, d] = tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
                )
            if scatter_cond == "True":
                kv_prepass_body = _reindent(kv_inner, 12)
            else:
                kv_prepass_body = f"            if {scatter_cond}:\n" + kv_inner
        qkv_wait_prepass = _qkv_wait_lines(group, "            ") if wait_qkv else ""
        prepass = (
            "        for item in cutlass.range(block, active_total, workers, unroll=1):\n"
            + item_decode
            + qkv_wait_prepass
            + q_prepass_body
            + kv_prepass_body
        )
    else:
        # A prologue with a row statistic: each item's rows staged by the
        # whole CTA (_prologue_staging), then stored.
        if full_rows > 0 and max_splits > 1:
            row_item_decode = (
                "            row = item\n"
                "            split_idx = cutlass.Int32(0)\n"
                "            is_tail = cutlass.Int32(0)\n"
                "            if active_splits > cutlass.Int32(1):\n"
                f"                if item >= cutlass.Int32({full_rows}):\n"
                f"                    _t = item - cutlass.Int32({full_rows})\n"
                "                    _tr = _t // active_splits\n"
                "                    split_idx = _t - _tr * active_splits\n"
                f"                    row = cutlass.Int32({full_rows}) + _tr\n"
                "                    is_tail = cutlass.Int32(1)\n"
                f"            b = row // {kv_heads}\n"
                f"            kv_head = row - b * {kv_heads}\n"
                f"            virtual_batch = b if is_tail == cutlass.Int32(0) else (cutlass.Int32({batch}) + (b - cutlass.Int32({tail_b0})) * active_splits + split_idx)\n"
            )
            write_block = (
                "            if (is_tail == cutlass.Int32(0)) | (split_idx == write_split):\n"
                + _reindent(write_rows, 16)
                if scatters
                else ""
            )
        elif head_major:
            row_item_decode = (
                f"            kv_head = item // {batch}\n"
                f"            b = item - kv_head * {batch}\n"
                "            split_idx = cutlass.Int32(0)\n"
                "            virtual_batch = b\n"
            )
        else:
            row_item_decode = (
                "            row = item // active_splits\n"
                "            split_idx = item - row * active_splits\n"
                f"            b = row // {kv_heads}\n"
                f"            kv_head = row - b * {kv_heads}\n"
                "            virtual_batch = b * active_splits + split_idx\n"
            )
            write_block = (
                "            if split_idx == write_split:\n" + _reindent(write_rows, 16)
                if scatters
                else ""
            )
        qkv_wait_row = _qkv_wait_lines(group, "            ") if wait_qkv else ""
        prepass = (
            "        for item in cutlass.range(block, active_total, workers, unroll=1):\n"
            + row_item_decode
            + qkv_wait_row
            + f"            head_base = kv_head * {group}\n"
            + _reindent(staging, 12)
            + "            cute.arch.sync_threads()\n"
            f"            for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}):\n"
            f"                query_rows[virtual_batch, head_base + e // {head_dim}, e % {head_dim}] = "
            f"scratch[{layout.query_rows} + e].to(cutlass.BFloat16)\n"
            + write_block
            + "            cute.arch.sync_threads()\n"
        )
    q_bytes = ((virtual_batches * query_heads * head_dim * 2 + 127) // 128) * 128
    o_partial_bytes = q_bytes if max_splits > 1 else 0
    lse_bytes = ((virtual_batches * query_heads * 4 + 127) // 128) * 128 if max_splits > 1 else 0
    phase_floats = (128 + q_bytes + o_partial_bytes + lse_bytes) // 4
    phase_counters = (tail_rows if full_rows > 0 else batch * kv_heads) if max_splits > 1 else 0
    _, output_index = _bindings(program)
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1))
    epilogue_fields = ["floats", "counters", "float_base", "counter_base"]
    if publish_heads:
        epilogue_fields.append("publish_base")
    epilogue_fields.extend(["staging_memory", "flash_prepared", "flash_desc_address"])
    if wait_qkv:
        epilogue_fields.extend(["q_wait_base", "k_wait_base", "v_wait_base"])
    epilogue_unpack = ", ".join(epilogue_fields) + " = epilogue"
    split_args = (
        "            active_splits=active_splits,\n"
        "            lse_address=lse_address,\n"
    )
    publish_args = (
        "            publish_counters=counters,\n"
        "            publish_base=publish_base,\n"
        if publish_heads
        else ""
    )
    combine_publish = ""
    if publish_heads:
        combine_publish = (
            "                        cute.arch.fence_proxy(\"async.global\")\n"
            "                        cute.arch.sync_threads()\n"
            "                        if thread == 0:\n"
            f"                            head_base = kv_head * {group}\n"
            f"                            for g in cutlass.range_constexpr({group}):\n"
            "                                cute.arch.red(\n"
            f"                                    counters.iterator + publish_base + head_base + g,\n"
            "                                    cutlass.Int32(1),\n"
            "                                    op=\"add\",\n"
            "                                    dtype=\"s32\",\n"
            "                                    sem=\"release\",\n"
            "                                    scope=\"gpu\",\n"
            "                                )\n"
        )
    unsplit_publish = ""
    if full_rows > 0 and max_splits > 1:
        combine_source = (
            f"        if cutlass.const_expr({max_splits} > 1):\n"
            "            if active_splits > cutlass.Int32(1):\n"
            "                smem_last = cute.make_tensor(\n"
            "                    cute.recast_ptr(scratch.iterator, dtype=cutlass.Int32), cute.make_layout(1)\n"
            "                )\n"
            "                smem_weights = cute.make_tensor(\n"
            f"                    scratch.iterator + 4, cute.make_layout({group * max_splits})\n"
            "                )\n"
            "                _fenced = cutlass.Int32(0)\n"
            "                for item in cutlass.range(block, active_total, workers, unroll=1):\n"
            f"                    if item < cutlass.Int32({full_rows}):\n"
            f"                        b = item // {kv_heads}\n"
            f"                        kv_head = item - b * {kv_heads}\n"
            f"                        if cutlass.const_expr({1 if head_dim % 8 == 0 else 0}):\n"
            f"                            for v_idx in cutlass.range(thread, {group * (head_dim // 8)}, {FLASH_THREADS}, unroll=1):\n"
            f"                                g = v_idx // {head_dim // 8}\n"
            f"                                d = (v_idx - g * {head_dim // 8}) * 8\n"
            f"                                h = kv_head * {group} + g\n"
            f"                                out_off = (b * {query_heads} + h) * {head_dim} + d\n"
            "                                p_vec = cute.make_tensor(\n"
            "                                    cute.make_ptr(cutlass.BFloat16, o_partial_address + cutlass.Int64(out_off) * 2, cute.AddressSpace.gmem, assumed_align=16),\n"
            "                                    cute.make_layout(8),\n"
            "                                ).load()\n"
            "                                cute.make_tensor(\n"
            "                                    cute.make_ptr(cutlass.BFloat16, o_out_address + cutlass.Int64(out_off) * 2, cute.AddressSpace.gmem, assumed_align=16),\n"
            "                                    cute.make_layout(8),\n"
            "                                ).store(p_vec)\n"
            "                        else:\n"
            f"                            for idx in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}, unroll=1):\n"
            f"                                g = idx // {head_dim}\n"
            f"                                d = idx - g * {head_dim}\n"
            f"                                h = kv_head * {group} + g\n"
            f"                                out_off = (b * {query_heads} + h) * {head_dim} + d\n"
            "                                cute.make_tensor(\n"
            "                                    cute.make_ptr(cutlass.BFloat16, o_out_address + cutlass.Int64(out_off) * 2, cute.AddressSpace.gmem, assumed_align=2),\n"
            "                                    cute.make_layout(1),\n"
            "                                )[0] = cute.make_tensor(\n"
            "                                    cute.make_ptr(cutlass.BFloat16, o_partial_address + cutlass.Int64(out_off) * 2, cute.AddressSpace.gmem, assumed_align=2),\n"
            "                                    cute.make_layout(1),\n"
            "                                )[0]\n"
            "                    else:\n"
            "                        if _fenced == cutlass.Int32(0):\n"
            "                            cute.arch.fence_acq_rel_gpu()\n"
            "                            _fenced = cutlass.Int32(1)\n"
            f"                        _t = item - cutlass.Int32({full_rows})\n"
            "                        counter_slot = _t // active_splits\n"
            f"                        row = cutlass.Int32({full_rows}) + counter_slot\n"
            f"                        b = row // {kv_heads}\n"
            f"                        kv_head = row - b * {kv_heads}\n"
            f"                        vb_base = cutlass.Int32({batch}) + (b - cutlass.Int32({tail_b0})) * active_splits\n"
            "                        if thread == 0:\n"
            "                            arrived = cute.arch.atomic_add(\n"
            "                                counters.iterator + counter_base + counter_slot,\n"
            "                                cutlass.Int32(1),\n"
            "                                sem=\"acq_rel\",\n"
            "                                scope=\"gpu\",\n"
            "                            )\n"
            "                            smem_last[0] = cutlass.Int32(1) if arrived == active_splits - cutlass.Int32(1) else cutlass.Int32(0)\n"
            "                        cute.arch.sync_threads()\n"
            "                        if smem_last[0] != cutlass.Int32(0):\n"
            f"                            if thread < {group}:\n"
            "                                g = thread\n"
            "                                max_lse = cutlass.Float32(-1.0e30)\n"
            "                                for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                    lse_off = (vb_base + s) * {query_heads} + kv_head * {group} + g\n"
            "                                    lse_val = cute.make_tensor(\n"
            "                                        cute.make_ptr(cutlass.Float32, lse_address + cutlass.Int64(lse_off) * 4, cute.AddressSpace.gmem, assumed_align=4),\n"
            "                                        cute.make_layout(1),\n"
            "                                    )[0]\n"
            f"                                    smem_weights[g * {max_splits} + s] = lse_val\n"
            "                                    max_lse = cute.arch.fmax(max_lse, lse_val, nan=False)\n"
            "                                sum_exp = cutlass.Float32(0.0)\n"
            "                                for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                    lse_val = smem_weights[g * {max_splits} + s]\n"
            "                                    w = cutlass.Float32(0.0)\n"
            "                                    if lse_val > cutlass.Float32(-1.0e29):\n"
            "                                        w = cute.exp(lse_val - max_lse)\n"
            f"                                    smem_weights[g * {max_splits} + s] = w\n"
            "                                    sum_exp = sum_exp + w\n"
            "                                inv_sum = cutlass.Float32(0.0) if sum_exp <= cutlass.Float32(0.0) else cutlass.Float32(1.0) / sum_exp\n"
            "                                for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                    smem_weights[g * {max_splits} + s] = smem_weights[g * {max_splits} + s] * inv_sum\n"
            "                            cute.arch.sync_threads()\n"
            f"                            if cutlass.const_expr({1 if head_dim % 8 == 0 else 0}):\n"
            f"                                for v_idx in cutlass.range(thread, {group * (head_dim // 8)}, {FLASH_THREADS}, unroll=1):\n"
            f"                                    g = v_idx // {head_dim // 8}\n"
            f"                                    d = (v_idx - g * {head_dim // 8}) * 8\n"
            f"                                    h = kv_head * {group} + g\n"
            "                                    acc_vec = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)\n"
            "                                    acc_vec.fill(cutlass.Float32(0.0))\n"
            "                                    for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                        w_s = smem_weights[g * {max_splits} + s]\n"
            f"                                        part_off = ((vb_base + s) * {query_heads} + h) * {head_dim} + d\n"
            "                                        p_vec = cute.make_tensor(\n"
            "                                            cute.make_ptr(cutlass.BFloat16, o_partial_address + cutlass.Int64(part_off) * 2, cute.AddressSpace.gmem, assumed_align=16),\n"
            "                                            cute.make_layout(8),\n"
            "                                        ).load()\n"
            "                                        for _k in cutlass.range_constexpr(8):\n"
            "                                            acc_vec[_k] = acc_vec[_k] + w_s * p_vec[_k].to(cutlass.Float32)\n"
            "                                    out_vec = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)\n"
            "                                    for _k in cutlass.range_constexpr(8):\n"
            "                                        out_vec[_k] = acc_vec[_k].to(cutlass.BFloat16)\n"
            f"                                    out_off = (b * {query_heads} + h) * {head_dim} + d\n"
            "                                    cute.make_tensor(\n"
            "                                        cute.make_ptr(cutlass.BFloat16, o_out_address + cutlass.Int64(out_off) * 2, cute.AddressSpace.gmem, assumed_align=16),\n"
            "                                        cute.make_layout(8),\n"
            "                                    ).store(out_vec.load())\n"
            "                            else:\n"
            f"                                for idx in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}, unroll=1):\n"
            f"                                    g = idx // {head_dim}\n"
            f"                                    d = idx - g * {head_dim}\n"
            f"                                    h = kv_head * {group} + g\n"
            "                                    acc = cutlass.Float32(0.0)\n"
            "                                    for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                        part_off = ((vb_base + s) * {query_heads} + h) * {head_dim} + d\n"
            "                                        pval = cute.make_tensor(\n"
            "                                            cute.make_ptr(cutlass.BFloat16, o_partial_address + cutlass.Int64(part_off) * 2, cute.AddressSpace.gmem, assumed_align=2),\n"
            "                                            cute.make_layout(1),\n"
            "                                        )[0].to(cutlass.Float32)\n"
            f"                                        acc = acc + smem_weights[g * {max_splits} + s] * pval\n"
            f"                                    out_off = (b * {query_heads} + h) * {head_dim} + d\n"
            "                                    cute.make_tensor(\n"
            "                                        cute.make_ptr(cutlass.BFloat16, o_out_address + cutlass.Int64(out_off) * 2, cute.AddressSpace.gmem, assumed_align=2),\n"
            "                                        cute.make_layout(1),\n"
            "                                    )[0] = acc.to(cutlass.BFloat16)\n"
            "                            if thread == 0:\n"
            "                                cute.arch.atomic_exch(\n"
            "                                    counters.iterator + counter_base + counter_slot,\n"
            "                                    cutlass.Int32(0),\n"
            "                                    sem=\"relaxed\",\n"
            "                                    scope=\"gpu\",\n"
            "                                )\n"
        )
    else:
        combine_source = (
            f"        if cutlass.const_expr({max_splits} > 1):\n"
            "            if active_splits > cutlass.Int32(1):\n"
            "                cute.arch.fence_acq_rel_gpu()\n"
            "                smem_last = cute.make_tensor(\n"
            "                    cute.recast_ptr(scratch.iterator, dtype=cutlass.Int32), cute.make_layout(1)\n"
            "                )\n"
            "                smem_weights = cute.make_tensor(\n"
            f"                    scratch.iterator + 4, cute.make_layout({group * max_splits})\n"
            "                )\n"
            "                for item in cutlass.range(block, active_total, workers, unroll=1):\n"
            "                    row = item // active_splits\n"
            f"                    b = row // {kv_heads}\n"
            f"                    kv_head = row - b * {kv_heads}\n"
            "                    if thread == 0:\n"
            "                        arrived = cute.arch.atomic_add(\n"
            "                            counters.iterator + counter_base + row,\n"
            "                            cutlass.Int32(1),\n"
            "                            sem=\"acq_rel\",\n"
            "                            scope=\"gpu\",\n"
            "                        )\n"
            "                        smem_last[0] = cutlass.Int32(1) if arrived == active_splits - cutlass.Int32(1) else cutlass.Int32(0)\n"
            "                    cute.arch.sync_threads()\n"
            "                    if smem_last[0] != cutlass.Int32(0):\n"
            f"                        if thread < {group}:\n"
            "                            g = thread\n"
            "                            max_lse = cutlass.Float32(-1.0e30)\n"
            "                            for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                lse_off = (b * active_splits + s) * {query_heads} + kv_head * {group} + g\n"
            "                                lse_val = cute.make_tensor(\n"
            "                                    cute.make_ptr(cutlass.Float32, lse_address + cutlass.Int64(lse_off) * 4, cute.AddressSpace.gmem, assumed_align=4),\n"
            "                                    cute.make_layout(1),\n"
            "                                )[0]\n"
            f"                                smem_weights[g * {max_splits} + s] = lse_val\n"
            "                                max_lse = cute.arch.fmax(max_lse, lse_val, nan=False)\n"
            "                            sum_exp = cutlass.Float32(0.0)\n"
            "                            for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                lse_val = smem_weights[g * {max_splits} + s]\n"
            "                                w = cutlass.Float32(0.0)\n"
            "                                if lse_val > cutlass.Float32(-1.0e29):\n"
            "                                    w = cute.exp(lse_val - max_lse)\n"
            f"                                smem_weights[g * {max_splits} + s] = w\n"
            "                                sum_exp = sum_exp + w\n"
            "                            inv_sum = cutlass.Float32(0.0) if sum_exp <= cutlass.Float32(0.0) else cutlass.Float32(1.0) / sum_exp\n"
            "                            for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                smem_weights[g * {max_splits} + s] = smem_weights[g * {max_splits} + s] * inv_sum\n"
            "                        cute.arch.sync_threads()\n"
            f"                        if cutlass.const_expr({1 if head_dim % 8 == 0 else 0}):\n"
            f"                            for v_idx in cutlass.range(thread, {group * (head_dim // 8)}, {FLASH_THREADS}, unroll=1):\n"
            f"                                g = v_idx // {head_dim // 8}\n"
            f"                                d = (v_idx - g * {head_dim // 8}) * 8\n"
            f"                                h = kv_head * {group} + g\n"
            "                                acc_vec = cute.make_rmem_tensor(cute.make_layout(8), cutlass.Float32)\n"
            "                                acc_vec.fill(cutlass.Float32(0.0))\n"
            "                                for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                    w_s = smem_weights[g * {max_splits} + s]\n"
            f"                                    part_off = ((b * active_splits + s) * {query_heads} + h) * {head_dim} + d\n"
            "                                    p_vec = cute.make_tensor(\n"
            "                                        cute.make_ptr(cutlass.BFloat16, o_partial_address + cutlass.Int64(part_off) * 2, cute.AddressSpace.gmem, assumed_align=16),\n"
            "                                        cute.make_layout(8),\n"
            "                                    ).load()\n"
            "                                    for _k in cutlass.range_constexpr(8):\n"
            "                                        acc_vec[_k] = acc_vec[_k] + w_s * p_vec[_k].to(cutlass.Float32)\n"
            "                                out_vec = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)\n"
            "                                for _k in cutlass.range_constexpr(8):\n"
            "                                    out_vec[_k] = acc_vec[_k].to(cutlass.BFloat16)\n"
            f"                                out_off = (b * {query_heads} + h) * {head_dim} + d\n"
            "                                cute.make_tensor(\n"
            "                                    cute.make_ptr(cutlass.BFloat16, o_out_address + cutlass.Int64(out_off) * 2, cute.AddressSpace.gmem, assumed_align=16),\n"
            "                                    cute.make_layout(8),\n"
            "                                ).store(out_vec.load())\n"
            "                        else:\n"
            f"                            for idx in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}, unroll=1):\n"
            f"                                g = idx // {head_dim}\n"
            f"                                d = idx - g * {head_dim}\n"
            f"                                h = kv_head * {group} + g\n"
            "                                acc = cutlass.Float32(0.0)\n"
            "                                for s in cutlass.range(active_splits, unroll=1):\n"
            f"                                    part_off = ((b * active_splits + s) * {query_heads} + h) * {head_dim} + d\n"
            "                                    pval = cute.make_tensor(\n"
            "                                        cute.make_ptr(cutlass.BFloat16, o_partial_address + cutlass.Int64(part_off) * 2, cute.AddressSpace.gmem, assumed_align=2),\n"
            "                                        cute.make_layout(1),\n"
            "                                    )[0].to(cutlass.Float32)\n"
            f"                                    acc = acc + smem_weights[g * {max_splits} + s] * pval\n"
            f"                                out_off = (b * {query_heads} + h) * {head_dim} + d\n"
            "                                cute.make_tensor(\n"
            "                                    cute.make_ptr(cutlass.BFloat16, o_out_address + cutlass.Int64(out_off) * 2, cute.AddressSpace.gmem, assumed_align=2),\n"
            "                                    cute.make_layout(1),\n"
            "                                )[0] = acc.to(cutlass.BFloat16)\n"
            "                        if thread == 0:\n"
            "                            cute.arch.atomic_exch(\n"
            "                                counters.iterator + counter_base + row,\n"
            "                                cutlass.Int32(0),\n"
            "                                sem=\"relaxed\",\n"
            "                                scope=\"gpu\",\n"
            "                            )\n"
            + combine_publish
        )
    key_vectors = head_dim // 8
    key_lanes = 1 << max(0, (key_vectors - 1).bit_length())
    key_slots = FLASH_THREADS // key_lanes
    slots_per_warp = 32 // key_lanes
    short_smem_bytes = (group * head_dim + group * 192 + group + warps * group * head_dim) * 4
    short_fast_ok = (
        batch * kv_heads <= workers
        and flat_q is not None
        and (not scatters or flat_k is not None)
        and head_dim % 8 == 0
        and key_lanes == key_vectors
        and key_lanes <= 32
        and FLASH_THREADS % key_lanes == 0
        and group <= warps
        and short_smem_bytes <= flash_scratch_bytes(group, head_dim)
    )
    short_fast_source = ""
    if short_fast_ok:
        q_off = 0
        s_off = group * head_dim
        inv_off = s_off + group * 192
        acc_off = inv_off + group
        scatter_lines = ""
        if scatters:
            scatter_lines = (
                f"            if thread < {head_dim}:\n"
                "                d = thread\n"
                + _reindent(flat_k[0], 16)
                + f"                tensor_bindings[{k_index}][b, kv_head, write_pos, d] = ({flat_k[1]}).to(cutlass.BFloat16)\n"
                + f"                tensor_bindings[{v_index}][b, kv_head, write_pos, d] = tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
            )
        short_publish = ""
        if publish_heads:
            short_publish = (
                "            cute.arch.fence_proxy(\"async.global\")\n"
                "            cute.arch.sync_threads()\n"
                "            if thread == 0:\n"
                f"                head_base = kv_head * {group}\n"
                f"                for g in cutlass.range_constexpr({group}):\n"
                "                    cute.arch.red(\n"
                f"                        counters.iterator + publish_base + head_base + g,\n"
                "                        cutlass.Int32(1),\n"
                "                        op=\"add\",\n"
                "                        dtype=\"s32\",\n"
                "                        sem=\"release\",\n"
                "                        scope=\"gpu\",\n"
                "                    )\n"
            )
        kv_base_stride = kv_heads * kv_length * head_dim
        kv_head_stride = kv_length * head_dim
        bfly_k = "".join(
            f"                    dot = dot + cute.arch.shuffle_sync_bfly(dot, offset={off})\n"
            for off in (4, 2, 1)
            if off < key_lanes
        )
        bfly_v_offsets = []
        _boff = 16
        while _boff >= key_lanes:
            bfly_v_offsets.append(_boff)
            _boff //= 2
        bfly_v = "".join(
            f"                    val = val + cute.arch.shuffle_sync_bfly(val, offset={off})\n"
            for off in bfly_v_offsets
        )
        qkv_wait_short = _qkv_wait_lines(group, "            ") if wait_qkv else ""
        short_fast_source = (
            f"        if block < cutlass.Int32({batch * kv_heads}):\n"
            f"            b = block // cutlass.Int32({kv_heads})\n"
            f"            kv_head = block - b * cutlass.Int32({kv_heads})\n"
            + qkv_wait_short
            + f"            smem_q = cute.make_tensor(scratch.iterator, cute.make_layout(({group}, {head_dim}), stride=({head_dim}, 1)))\n"
            f"            smem_s = cute.make_tensor(scratch.iterator + {s_off}, cute.make_layout(({group}, 192), stride=(192, 1)))\n"
            f"            smem_inv = cute.make_tensor(scratch.iterator + {inv_off}, cute.make_layout({group}))\n"
            f"            smem_acc = cute.make_tensor(scratch.iterator + {acc_off}, cute.make_layout(({warps}, {group}, {head_dim}), stride=({group * head_dim}, {head_dim}, 1)))\n"
            f"            for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}, unroll=1):\n"
            f"                g_q = e // {head_dim}\n"
            f"                d = e - g_q * {head_dim}\n"
            f"                head = kv_head * {group} + g_q\n"
            + _reindent(flat_q[0], 16)
            + f"                smem_q[g_q, d] = ({flat_q[1]}).to(cutlass.BFloat16).to(cutlass.Float32)\n"
            + scatter_lines
            + "            cute.arch.sync_threads()\n"
            + f"            k_slot = thread // {key_lanes}\n"
            + f"            k_lane = thread % {key_lanes}\n"
            + "            d_base = k_lane * 8\n"
            + f"            q_vec = cute.make_rmem_tensor(cute.make_layout(({group}, 8), stride=(8, 1)), cutlass.Float32)\n"
            + f"            acc_v = cute.make_rmem_tensor(cute.make_layout(({group}, 8), stride=(8, 1)), cutlass.Float32)\n"
            + f"            for g_i in cutlass.range_constexpr({group}):\n"
            + "                for _v in cutlass.range_constexpr(8):\n"
            + "                    q_vec[g_i, _v] = smem_q[g_i, d_base + _v]\n"
            + "                    acc_v[g_i, _v] = cutlass.Float32(0.0)\n"
            + f"            k_base_addr = tensor_bindings[{k_index}].iterator.toint() + (cutlass.Int64(b) * {kv_base_stride} + cutlass.Int64(kv_head) * {kv_head_stride}) * 2\n"
            + f"            v_base_addr = tensor_bindings[{v_index}].iterator.toint() + (cutlass.Int64(b) * {kv_base_stride} + cutlass.Int64(kv_head) * {kv_head_stride}) * 2\n"
            + f"            for k_base in cutlass.range(0, keys, {key_slots}, unroll=1):\n"
            + "                k_idx = k_base + k_slot\n"
            + "                valid_k = k_idx < keys\n"
            + "                k_safe = k_idx if valid_k else cutlass.Int32(0)\n"
            + f"                k_ptr = k_base_addr + (cutlass.Int64(k_safe) * {head_dim} + d_base) * 2\n"
            + "                k_vec = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, k_ptr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
            + f"                for g_i in cutlass.range_constexpr({group}):\n"
            + "                    dot = cutlass.Float32(0.0)\n"
            + "                    for _v in cutlass.range_constexpr(8):\n"
            + "                        dot = dot + q_vec[g_i, _v] * k_vec[_v].to(cutlass.Float32)\n"
            + bfly_k
            + "                    if k_lane == 0:\n"
            + "                        if valid_k:\n"
            + f"                            smem_s[g_i, k_idx] = dot * cutlass.Float32({float(attention.scale)})\n"
            + "            cute.arch.sync_threads()\n"
            + f"            if warp < {group}:\n"
            + "                m_loc = cutlass.Float32(-1.0e30)\n"
            + "                for k_idx in cutlass.range(lane, keys, 32, unroll=1):\n"
            + "                    m_loc = cute.arch.fmax(m_loc, smem_s[warp, k_idx], nan=False)\n"
            + "                m_max = cute.arch.warp_reduction(m_loc, lambda left, right: cute.arch.fmax(left, right, nan=True))\n"
            + "                l_loc = cutlass.Float32(0.0)\n"
            + "                for k_idx in cutlass.range(lane, keys, 32, unroll=1):\n"
            + "                    p = cute.exp(smem_s[warp, k_idx] - m_max).to(cutlass.BFloat16).to(cutlass.Float32)\n"
            + "                    smem_s[warp, k_idx] = p\n"
            + "                    l_loc = l_loc + p\n"
            + "                l_tot = cute.arch.warp_reduction_sum(l_loc)\n"
            + "                if lane == 0:\n"
            + "                    smem_inv[warp] = cutlass.Float32(0.0) if l_tot <= cutlass.Float32(0.0) else cutlass.Float32(1.0) / l_tot\n"
            + "            cute.arch.sync_threads()\n"
            + f"            for k_base in cutlass.range(0, keys, {key_slots}, unroll=1):\n"
            + "                k_idx = k_base + k_slot\n"
            + "                if k_idx < keys:\n"
            + f"                    v_ptr = v_base_addr + (cutlass.Int64(k_idx) * {head_dim} + d_base) * 2\n"
            + "                    v_vec = cute.make_tensor(cute.make_ptr(cutlass.BFloat16, v_ptr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()\n"
            + f"                    for g_i in cutlass.range_constexpr({group}):\n"
            + "                        p_g = smem_s[g_i, k_idx]\n"
            + "                        for _v in cutlass.range_constexpr(8):\n"
            + "                            acc_v[g_i, _v] = acc_v[g_i, _v] + p_g * v_vec[_v].to(cutlass.Float32)\n"
            + f"            for g_i in cutlass.range_constexpr({group}):\n"
            + "                for _v in cutlass.range_constexpr(8):\n"
            + "                    val = acc_v[g_i, _v]\n"
            + bfly_v
            + f"                    if k_slot % {slots_per_warp} == 0:\n"
            + "                        smem_acc[warp, g_i, d_base + _v] = val\n"
            + "            cute.arch.sync_threads()\n"
            + f"            o_out_address = tensor_bindings[{output_index}].iterator.toint()\n"
            + f"            for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}, unroll=1):\n"
            + f"                g_o = e // {head_dim}\n"
            + f"                d_o = e - g_o * {head_dim}\n"
            + "                tot = cutlass.Float32(0.0)\n"
            + f"                for w_i in cutlass.range_constexpr({warps}):\n"
            + "                    tot = tot + smem_acc[w_i, g_o, d_o]\n"
            + f"                out_off = (b * {query_heads} + kv_head * {group} + g_o) * {head_dim} + d_o\n"
            + "                cute.make_tensor(\n"
            + "                    cute.make_ptr(cutlass.BFloat16, o_out_address + cutlass.Int64(out_off) * 2, cute.AddressSpace.gmem, assumed_align=2),\n"
            + "                    cute.make_layout(1),\n"
            + "                )[0] = (tot * smem_inv[g_o]).to(cutlass.BFloat16)\n"
            + short_publish
        )

    active_total_expr = (
        f"cutlass.Int32({full_rows}) + cutlass.Int32({tail_rows}) * active_splits"
        if full_rows > 0 and max_splits > 1
        else f"cutlass.Int32({batch * kv_heads}) * active_splits"
    )
    prepass_shared_fence = '        cute.arch.fence_proxy("async.shared", space="cta")\n'
    flash_path_block = f"""    tile_n = cutlass.Int32({symbol}.tile_n)
    n_blocks = (keys + tile_n - cutlass.Int32(1)) // tile_n
    active_splits = cutlass.Int32(1)
    if cutlass.const_expr({max_splits} > 1):
        if keys >= cutlass.Int32({min_split_keys}):
            if n_blocks > cutlass.Int32(1):
                active_splits = n_blocks if n_blocks < cutlass.Int32({max_splits}) else cutlass.Int32({max_splits})
    active_total = {active_total_expr}
    if block < active_total:
        write_split = cutlass.Int32(0)
        if cutlass.const_expr({1 if scatters else 0}):
            if active_splits > cutlass.Int32(1):
                if write_pos >= cutlass.Int32(0):
                    if write_pos < keys:
                        target_block = write_pos // tile_n
                        split_base = n_blocks // active_splits
                        split_rem = n_blocks - split_base * active_splits
                        boundary = split_rem * (split_base + cutlass.Int32(1))
                        if target_block < boundary:
                            write_split = target_block // (split_base + cutlass.Int32(1))
                        else:
                            write_split = split_rem + (target_block - boundary) // split_base
        # Phase scratch: query buffer and optional split-KV buffers; K/V TMA
        # descriptors live once in prologue-built persistent phase_floats.
        query_address = (
            (floats.iterator + float_base).toint() + cutlass.Int64(127)
        ) // cutlass.Int64(128) * cutlass.Int64(128)
        query_rows = cute.make_tensor(
            cute.make_ptr(cutlass.BFloat16, query_address, cute.AddressSpace.gmem, assumed_align=128),
            cute.make_layout(({virtual_batches}, {query_heads}, {head_dim}), stride=({query_heads * head_dim}, {head_dim}, 1)),
        )
        o_partial_address = query_address + cutlass.Int64({q_bytes})
        lse_address = o_partial_address + cutlass.Int64({o_partial_bytes})
{prepass}        # The rows' generic stores come before this CTA's TMA (async proxy)
        # reads of them; FlashDecodeSm90.phase's INIT_BARRIER syncs both prepass
        # and mbarrier init in a single CTA barrier.
        cute.arch.fence_proxy("async.global")
{prepass_shared_fence}        o_out_address = tensor_bindings[{output_index}].iterator.toint()
        o_target_address = o_partial_address if active_splits > cutlass.Int32(1) else o_out_address
        {symbol}.phase(
            flash_prepared,
            query_address,
            o_target_address,
            tensor_bindings[{k_index}].iterator.toint(),
            tensor_bindings[{v_index}].iterator.toint(),
            keys,
            flash_desc_address,
            scratch.iterator + {staging_floats},
            staging_memory,
            block,
            workers,
            descriptors_ready=True,
{split_args}{publish_args}            shared_descriptors=True,
        )
{combine_source}        # The next GEMM phase's TMA loads reuse the lent memory.
        cute.arch.fence_proxy("async.shared", space="cta")
"""
    dispatched_body = (
        f"    if keys <= cutlass.Int32(192):\n{short_fast_source}    else:\n{textwrap.indent(flash_path_block, '    ')}"
        if short_fast_ok
        else flash_path_block
    )
    runtime_imports = "nanosleep, trap_if" if wait_qkv else "trap_if"
    source = f"""import cutlass
import cutlass.cute as cute
from megabake.bodies.cuda.runtime_ops import {runtime_imports}

# Shared memory the enclosing kernel lends for K/V stages (none standalone).
{ATTENTION_STAGING_SYMBOL} = 0
# FlashDecodeSm90({spec!r}) of the enclosing kernel; its prepared TMA
# templates are the epilogue argument's last element.
{symbol} = None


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
    {epilogue_unpack}
{_split_length_preamble(program, loads["attention:valid_length"], kv_length, attention.mask.valid_length_offset)}
{_write_position_preamble(program, loads, kv_write, kv_length) if kv_write is not None else ""}    warp = thread // 32
    lane = thread % 32
{dispatched_body}"""
    return GeneratedAttentionBody(
        source=source,
        threads_per_cta=threads,
        tile_count=(
            full_rows + tail_rows * max_splits
            if full_rows > 0 and max_splits > 1
            else batch * kv_heads * max_splits
        ),
        work_iterator_encoding="one (batch, KV head, split) item per CTA tile",
        phase_floats=phase_floats,
        phase_counters=phase_counters,
        staging=True,
        flash=(symbol, spec, k_index, v_index),
    )
