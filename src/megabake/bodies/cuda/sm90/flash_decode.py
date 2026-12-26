"""FlashAttention's CuTe-DSL Hopper forward kernel as a MegaBake decode body.

The upstream kernel (``flash_attn/cute/flash_fwd_sm90.py``,
vendored unmodified but for import paths) is a whole kernel: it allocates its
shared memory, launches one CTA per work tile, splits registers between a
producer and MMA warpgroups with ``setmaxnreg``, and syncs the whole thread
block to start its pipelines. Inside the persistent megakernel none of that
holds: a phase body runs on the two body warpgroups (256 threads) of a CTA
that also holds the GEMM producer warpgroup, borrows shared memory, gets its
work as ``block, block + workers, ...``, and reads a different KV cache per
layer.

``FlashDecodeSm90`` keeps FlashAttention's mainloop, online softmax, PackGQA
Q load and O store as they are (``mma``, ``epilogue``, ``PackGQA``,
``Softmax``) and replaces only the kernel shell:

- ``prepare`` (host, inside ``launch``): ``__call__``'s setup for one decode
  configuration, and K/V TMA descriptor templates. Q and O take
  FlashAttention's non-TMA paths, so they need no descriptors.
- ``run`` (device, per phase): ``kernel`` without ``setmaxnreg`` and without
  the thread-block sync; shared memory from caller pointers; the layer's K and
  V descriptors written by one warp into a CTA-private global slot
  (``update_tma_descriptor``); work from ``MegakernelItemScheduler``.
- ``load``: upstream ``load`` cut to the non-paged TMA K/V, cp.async Q path,
  with each K/V copy naming the layer's descriptor (``tma_desc_ptr``).

Everything here is pure CuTe DSL; no inline PTX.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, pipeline
from cutlass.cute.nvgpu import cpasync
from cutlass.utils import LayoutEnum, TensorMapManager, TensorMapUpdateMode

from flash_attn.cute import pipeline as pipeline_custom
from flash_attn.cute import utils as fa_utils
from flash_attn.cute.block_info import BlockInfo
from flash_attn.cute.flash_fwd_sm90 import FlashAttentionForwardSm90
from flash_attn.cute.mask import AttentionMask
from flash_attn.cute.named_barrier import NamedBarrierFwd
from flash_attn.cute.pack_gqa import PackGQA, pack_gqa_layout
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from flash_attn.cute.softmax import Softmax
from flash_attn.cute.tile_scheduler import (
    StaticPersistentTileScheduler,
    WorkTileInfo,
)
from quack import copy_utils, layout_utils, sm90_utils
from quack.cute_dsl_utils import ParamsBase
from quack.pipeline import PipelineStateWAdvance

from flash_attn.cute.config import Sm90Registers

# Header capacity of QuackSharedStorage (mbar[112] + flag[32] = 1024 B).
_QUACK_MAX_MBARRIERS = 112
_QUACK_MAX_FLAGS = 32

# The K and V descriptors of one CTA: two 128-byte tensormaps.
DESCRIPTOR_BYTES = 2 * 128
_TENSORMAPS = TensorMapManager(TensorMapUpdateMode.GMEM, 128)
# Named barrier for the 256 body threads to meet after pipeline init; the
# megakernel uses 0 (CTA sync), 7 (producer start) and FlashAttention 1-6.
INIT_BARRIER = 8
# Named barrier for the 128 producer threads to wait on a split item's pre-pass permit.
PERMIT_BARRIER = 9


def split_decode_plan(
    batch: int,
    kv_heads: int,
    capacity: int,
    workers: int,
    *,
    publish_heads: bool = False,
    flash_choice: Any = None,
) -> dict[str, int]:
    """Resolve Split-KV / Hybrid DP+Tail-Split-KV geometry.

    Explicit env knobs (``MEGABAKE_FLASH_SPLIT_KV``, ``MEGABAKE_FLASH_TILE_N``)
    take precedence; next is a declarative ``FlashDecodeChoice`` chosen by the
    compiler planner/autotuner; otherwise falls back to the unsplit/uniform
    baseline.
    """
    import os
    from ..attention_common import DECODE_STAGED_MIN_KEYS

    items = batch * kv_heads
    unsplit = {
        "mode": 0,
        "items": items,
        "num_tasks": items,
        "dp_items": items,
        "num_merges": 0,
        "partial_slots": 0,
        "q_lo": 1,
        "q_hi": 1,
        "c_lo": 0,
        "c_hi": 0,
    }
    split_env = os.environ.get("MEGABAKE_FLASH_SPLIT_KV")
    if split_env == "0" or os.environ.get("MEGABAKE_FLASH_TILE_N"):
        return unsplit
    if flash_choice is not None and split_env is None:
        mode = int(flash_choice.split_mode)
        if mode == 0:
            return unsplit
        if mode == 1:
            s_u = max(2, int(flash_choice.q_lo))
            if items * s_u <= workers:
                return {
                    "mode": 1,
                    "items": items,
                    "num_tasks": items * s_u,
                    "dp_items": 0,
                    "num_merges": items,
                    "partial_slots": items * s_u,
                    "q_lo": s_u,
                    "q_hi": s_u,
                    "c_lo": items,
                    "c_hi": 0,
                }
            return unsplit
        if mode == 2 and items > workers and items % workers != 0:
            dp_items = (items // workers) * workers
            tail_items = items - dp_items
            q_lo = int(flash_choice.q_lo)
            q_hi = int(flash_choice.q_hi)
            c_lo = int(flash_choice.c_lo)
            c_hi = int(flash_choice.c_hi)
            tail_tasks = c_lo * q_lo + c_hi * q_hi
            if (
                c_lo >= 0
                and c_hi >= 0
                and c_lo + c_hi == tail_items
                and q_lo >= 2
                and q_hi >= q_lo
                and tail_tasks <= workers
            ):
                return {
                    "mode": 2,
                    "items": items,
                    "num_tasks": dp_items + tail_tasks,
                    "dp_items": dp_items,
                    "num_merges": tail_items,
                    "partial_slots": tail_tasks,
                    "q_lo": q_lo,
                    "q_hi": q_hi,
                    "c_lo": c_lo,
                    "c_hi": c_hi,
                }
            return unsplit
    if items < 1 or workers < 2:
        return unsplit
    if items < workers and capacity >= DECODE_STAGED_MIN_KEYS:
        min_blocks_per_split = 3 if publish_heads else 2
        max_by_keys = max(1, capacity // (64 * min_blocks_per_split))
        s_uniform = min(workers // items, max_by_keys)
        if s_uniform > 1:
            return {
                "mode": 1,
                "items": items,
                "num_tasks": items * s_uniform,
                "dp_items": 0,
                "num_merges": items,
                "partial_slots": items * s_uniform,
                "q_lo": s_uniform,
                "q_hi": s_uniform,
                "c_lo": items,
                "c_hi": 0,
            }
    if items > workers and items % workers != 0 and capacity >= 2 * DECODE_STAGED_MIN_KEYS:
        dp_items = (items // workers) * workers
        tail_items = items - dp_items
        if split_env == "1" or (split_env is None and tail_items * 4 < workers):
            max_by_keys = max(1, capacity // (64 * 2))
            q_lo = min(max_by_keys, max(2, workers // tail_items))
            q_hi = min(max_by_keys, max(q_lo, min(6, q_lo * 2)))
            c_hi = (
                min(tail_items, (workers - tail_items * q_lo) // (q_hi - q_lo))
                if q_hi > q_lo
                else 0
            )
            c_lo = tail_items - c_hi
            tail_tasks = c_lo * q_lo + c_hi * q_hi
            if tail_tasks <= workers and q_lo >= 2:
                return {
                    "mode": 2,
                    "items": items,
                    "num_tasks": dp_items + tail_tasks,
                    "dp_items": dp_items,
                    "num_merges": tail_items,
                    "partial_slots": tail_tasks,
                    "q_lo": q_lo,
                    "q_hi": q_hi,
                    "c_lo": c_lo,
                    "c_hi": c_hi,
                }
    return unsplit


def enumerate_flash_decode_choices(
    batch: int,
    kv_heads: int,
    head_dim: int,
    capacity: int,
    lent_bytes: int,
    workers: int,
    *,
    valid_keys: int | None = None,
    allow_non_flash: bool = True,
    query_heads: int = 0,
) -> tuple[Any, ...]:
    """Enumerate all legal ``FlashDecodeChoice`` realizations purely from
    hardware SMEM capacity, block counts, and grid width—no magic cutoffs."""
    from math import ceil

    from .flash_attention import FLASH_MAX_TILE_N, FLASH_MIN_TILE_N, FLASH_STAGE_COUNTS
    from .gemm import FlashDecodeChoice

    keys = max(1, int(valid_keys if valid_keys is not None else capacity))
    items = batch * kv_heads
    choices: list[FlashDecodeChoice] = []
    seen: set[FlashDecodeChoice] = set()

    def add(choice: FlashDecodeChoice) -> None:
        if choice not in seen:
            seen.add(choice)
            choices.append(choice)

    def widest(stages: int) -> int:
        tile = min(FLASH_MAX_TILE_N, lent_bytes // (2 * stages * head_dim * 2)) // 16 * 16
        return tile if tile >= FLASH_MIN_TILE_N else 0

    if allow_non_flash and keys <= FLASH_MIN_TILE_N:
        add(FlashDecodeChoice(use_flash=False))

    w2 = widest(2)
    if w2 < FLASH_MIN_TILE_N:
        return tuple(choices) or (FlashDecodeChoice(use_flash=False),)

    # Unsplit DP (mode 0): widest legal tile plus 128/64 options at each legal stage depth.
    for stages in FLASH_STAGE_COUNTS:
        wt = widest(stages)
        if wt >= FLASH_MIN_TILE_N:
            add(FlashDecodeChoice(True, wt, stages, 0, 1, 1, 0, 0))
        for tile_n in (128, 64):
            if wt >= tile_n:
                add(FlashDecodeChoice(True, tile_n, stages, 0, 1, 1, 0, 0))

    # Small-GQA swap_qk mode (K @ Q^T via warp-MMA m16n8k16 + fused 1-barrier
    # K/V TMA pipeline + in-register write_pos tail): eliminates 93.75% M-tile
    # padding and drops register pressure from ~200 to ~124 regs/thread.
    group = query_heads // kv_heads if (query_heads > 0 and kv_heads > 0 and query_heads % kv_heads == 0) else 0
    if 0 < group <= 8 and head_dim in (64, 128):
        for stages in (4, 3):
            wt = widest(stages)
            for tile_n in (128, 64):
                if wt >= tile_n:
                    add(FlashDecodeChoice(True, tile_n, stages, 0, 1, 1, 0, 0, swap_qk=True))
        if items < workers and items >= 1 and keys >= 256:
            sq_stages = 4 if widest(4) >= 128 else 3
            wt_sq = widest(sq_stages)
            for tile_n in (128, 64):
                if wt_sq < tile_n:
                    continue
                max_blocks = max(1, ceil(keys / tile_n))
                max_s = min(workers // items, max_blocks)
                s_cands = [s for s in (2, 4, 5, 8, 12, 16) if 2 <= s <= max_s]
                if max_s >= 2 and max_s not in s_cands:
                    s_cands.append(max_s)
                for s in s_cands:
                    add(FlashDecodeChoice(True, tile_n, sq_stages, 1, s, s, items, 0, swap_qk=True))

    if items < workers and items >= 1:
        for tile_n in (128, 64):
            if tile_n > w2:
                continue
            max_blocks = max(1, ceil(keys / tile_n))
            max_s = min(workers // items, max_blocks)
            for s in range(2, max_s + 1):
                add(FlashDecodeChoice(True, tile_n, 2, 1, s, s, items, 0))
    elif items > workers and items % workers != 0 and keys >= 128:
        dp_items = (items // workers) * workers
        tail_items = items - dp_items
        q_base = workers // tail_items
        if q_base >= 2:
            for tile_n in (128, 96, 64):
                if tile_n > w2:
                    continue
                n_blocks = max(1, ceil(keys / tile_n))
                max_split = n_blocks // 2
                if max_split < 2:
                    continue
                # Uniform tail split: every tail item gets q_u splits.
                q_u = min(max_split, q_base)
                if q_u >= 2 and tail_items * q_u <= workers:
                    add(FlashDecodeChoice(True, tile_n, 2, 2, q_u, q_u, tail_items, 0))
                # Maximal grid-filling tail split: q_lo / q_hi to pack workers.
                q_lo = min(max_split, q_base)
                q_hi = min(max_split, q_base + 1)
                if q_hi > q_lo:
                    c_hi = min(tail_items, (workers - tail_items * q_lo) // (q_hi - q_lo))
                    c_lo = tail_items - c_hi
                    if c_hi > 0 and c_lo * q_lo + c_hi * q_hi <= workers:
                        add(FlashDecodeChoice(True, tile_n, 2, 2, q_lo, q_hi, c_lo, c_hi))
    return tuple(choices)


def flash_decode_interval_seconds(
    choice: Any,
    batch: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    valid_keys: int,
    tree: Any,
    *,
    co_consumer_bytes: float = 0.0,
    co_consumer_free_fits: bool = False,
) -> float:
    """Analytical DeviceTree time estimate for a ``FlashDecodeChoice``."""
    from math import ceil

    workers = tree.workers
    items = batch * kv_heads
    kv_bytes_per_key = head_dim * 2 * 2
    attn_rates = tree.body("attention_decode")
    fixed_s = attn_rates.get("item_fixed_s", 1.2e-6)
    exchange_s = attn_rates.get("exchange_s", 2.2e-6)
    latency_s = tree.mechanism().latency_s
    group = max(1, query_heads // kv_heads)

    if not choice.use_flash:
        from ....costmodel import attention_item_seconds

        active = max(1, min(workers, items))
        waves = ceil(items / workers)
        item_s = attention_item_seconds(
            tree, keys=valid_keys, chunks=1, heads=group, head_dim=head_dim
        )
        t_attn = waves * item_s + attn_rates.get("pass_s", 0.0)
        if co_consumer_bytes > 0:
            free = max(1, workers - items)
            t_cons = co_consumer_bytes / tree.read_bandwidth(free if co_consumer_free_fits else workers)
            return max(t_attn, t_cons) if co_consumer_free_fits else t_attn + t_cons
        return t_attn

    tile_n = max(64, choice.tile_n or 128)
    is_swap_qk = bool(getattr(choice, "swap_qk", False))
    stage_s = 0.0 if is_swap_qk else max(0, choice.num_stages - 2) * tree.body("flash_decode").get("stage_s", 0.0)
    eff_fixed = fixed_s * (0.5 if is_swap_qk else 1.0)
    eff_keys = max(1, valid_keys - 1) if (is_swap_qk and valid_keys > 1) else valid_keys
    iter_s = (0.15 if is_swap_qk else 0.25) * latency_s
    if choice.split_mode == 0:
        waves = ceil(items / workers)
        full_waves = items // workers
        rem = items % workers
        kv_bytes = eff_keys * kv_bytes_per_key
        iters = ceil(eff_keys / tile_n) * iter_s
        t_full = full_waves * (
            kv_bytes / tree.read_share(workers) + latency_s + eff_fixed + stage_s + iters
        )
        t_rem = (
            (kv_bytes / tree.read_share(rem) + latency_s + eff_fixed + stage_s + iters)
            if rem > 0
            else 0.0
        )
        t_attn = t_full + t_rem
    elif choice.split_mode == 1:
        s_u = max(1, choice.q_lo)
        active = min(workers, items * s_u)
        split_keys = ceil(eff_keys / s_u)
        kv_bytes = split_keys * kv_bytes_per_key
        iters = ceil(split_keys / tile_n) * iter_s
        t_attn = (
            kv_bytes / tree.read_share(active)
            + latency_s
            + eff_fixed
            + stage_s
            + iters
            + (tree.sync.counter_round_trip_s if s_u > 1 else 0.0)
        )
    else:
        dp_items = (items // workers) * workers
        dp_waves = dp_items // workers
        tail_tasks = choice.c_lo * choice.q_lo + choice.c_hi * choice.q_hi
        full_kv = valid_keys * kv_bytes_per_key
        dp_iters = ceil(valid_keys / tile_n) * iter_s
        t_dp = dp_waves * (
            full_kv / tree.read_share(workers) + latency_s + fixed_s + stage_s + dp_iters
        )
        n_blocks = max(1, ceil(valid_keys / tile_n))
        slow_blocks = ceil(n_blocks / max(1, choice.q_lo))
        tail_keys = min(valid_keys, slow_blocks * tile_n)
        t_tail = (
            (tail_keys * kv_bytes_per_key) / tree.read_share(max(1, tail_tasks))
            + latency_s
            + fixed_s
            + stage_s
            + slow_blocks * iter_s
            + tree.sync.counter_round_trip_s
        )
        t_attn = t_dp + t_tail

    if co_consumer_bytes > 0:
        if co_consumer_free_fits and (
            (choice.split_mode == 1 and items * choice.q_lo < workers)
            or (choice.split_mode == 0 and items < workers)
        ):
            s_u = max(1, choice.q_lo) if choice.split_mode == 1 else 1
            active = items * s_u
            free = workers - active
            share_bw = tree.read_share(workers)
            split_keys = ceil(eff_keys / s_u)
            iters = ceil(split_keys / tile_n) * iter_s
            t_attn_c = (
                (items * eff_keys * kv_bytes_per_key) / max(1.0, active * share_bw)
                + latency_s
                + eff_fixed
                + stage_s
                + iters
                + (tree.sync.counter_round_trip_s if s_u > 1 else 0.0)
            )
            t_cons_c = co_consumer_bytes / max(1.0, free * share_bw) + tree.sync.counter_round_trip_s
            return max(t_attn_c, t_cons_c)
        return t_attn + co_consumer_bytes / tree.read_bandwidth(workers)
    return t_attn


@cute.jit
def _decode_split_task(
    task: Int32,
    keys: Int32,
    tile_n: cutlass.Constexpr,
    kv_heads: cutlass.Constexpr,
    dp_items: cutlass.Constexpr,
    c_lo: cutlass.Constexpr,
    q_lo: cutlass.Constexpr,
    c_hi: cutlass.Constexpr,
    q_hi: cutlass.Constexpr,
):
    """Map task index -> (real_b, head_idx, n_min, n_max, split_idx, actual_s,
    merge_idx, part_slot, first_part_slot, is_split_item)."""
    n_blocks = (keys + Int32(tile_n) - Int32(1)) // Int32(tile_n)
    item = task
    split_idx = Int32(0)
    s_max = Int32(1)
    merge_idx = Int32(0)
    part_base = Int32(0)
    is_split = Int32(0)
    tail_idx = Int32(0)
    if task >= Int32(dp_items):
        is_split = Int32(1)
        tail_t = task - Int32(dp_items)
        lo_total = c_lo * q_lo
        if const_expr(c_hi > 0):
            if tail_t < Int32(lo_total):
                tail_idx = tail_t // Int32(q_lo)
                split_idx = tail_t - tail_idx * Int32(q_lo)
                s_max = Int32(q_lo)
                part_base = tail_idx * Int32(q_lo)
            else:
                hi_t = tail_t - Int32(lo_total)
                hi_idx = hi_t // Int32(q_hi)
                tail_idx = Int32(c_lo) + hi_idx
                split_idx = hi_t - hi_idx * Int32(q_hi)
                s_max = Int32(q_hi)
                part_base = Int32(lo_total) + hi_idx * Int32(q_hi)
        else:
            tail_idx = tail_t // Int32(q_lo)
            split_idx = tail_t - tail_idx * Int32(q_lo)
            s_max = Int32(q_lo)
            part_base = tail_idx * Int32(q_lo)
        item = Int32(dp_items) + tail_idx
        merge_idx = tail_idx
    real_b = item // Int32(kv_heads)
    head_idx = item - real_b * Int32(kv_heads)
    actual_s = cutlass.min(s_max, cutlass.max(Int32(1), n_blocks))
    n_min = Int32(0)
    n_max = Int32(0)
    if split_idx < actual_s:
        base_b = n_blocks // actual_s
        rem_b = n_blocks - base_b * actual_s
        n_min = split_idx * base_b + cutlass.min(split_idx, rem_b)
        n_max = n_min + base_b + (Int32(1) if split_idx < rem_b else Int32(0))
    return (
        real_b,
        head_idx,
        n_min,
        n_max,
        split_idx,
        actual_s,
        merge_idx,
        part_base + split_idx,
        part_base,
        is_split,
    )


@cute.jit
def _write_descriptor(atom: cute.CopyAtom, tensor: cute.Tensor, pointer: cute.Pointer):
    """Copy ``atom``'s template descriptor to ``pointer`` (global) and point
    it at ``tensor``. Warp-collective: one full warp calls it."""
    with cute.arch.elect_one():
        cpasync.copy_tensormap(atom, pointer)
    cute.arch.sync_warp()
    cpasync.update_tma_descriptor(atom, tensor, pointer)
    cute.arch.sync_warp()


class MegakernelItemScheduler(StaticPersistentTileScheduler):
    """FlashAttention's static persistent scheduler over the megakernel's
    work split: a CTA takes items ``first, first + stride, ...`` (its rotated
    block and the worker count) instead of ``blockIdx.x + k * gridDim.x``.
    An item is one (batch, KV head) pair: with PackGQA one M block holds all
    of a KV head's query heads for a one-token decode."""

    @dataclass
    class Params(ParamsBase):
        num_head: Int32
        total: Int32
        first: Int32
        stride: Int32

    @staticmethod
    def create(params, ctx=None, *, loc=None, ip=None):
        return MegakernelItemScheduler(params, params.first, loc=loc, ip=ip)

    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        batch_idx = self._tile_idx // self.params.num_head
        head_idx = self._tile_idx - batch_idx * self.params.num_head
        return WorkTileInfo(
            (Int32(0), Int32(head_idx), Int32(batch_idx), Int32(0)),
            self._tile_idx < self.params.total,
        )

    def advance_to_next_work(self, *, loc=None, ip=None):
        self._tile_idx += self.params.stride
        return self.get_current_work()

    def __new_from_mlir_values__(self, values):
        obj_list = []
        for obj, n_items in zip([self.params, self._tile_idx], self._values_pos):
            obj_list.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return MegakernelItemScheduler(*obj_list, loc=self._loc)


class FlashDecodeSm90(FlashAttentionForwardSm90):
    """One-token GQA decode over a static KV cache (batch, kv_heads, capacity,
    head_dim), BF16, head_dim 64 or 128: tile_m 64 (one MMA warpgroup, the
    PackGQA rows of one KV head), ``tile_n`` keys per K/V stage."""

    def __init__(
        self,
        *,
        batch: int,
        query_heads: int,
        kv_heads: int,
        capacity: int,
        head_dim: int,
        tile_n: int = 128,
        num_stages: int = 2,
        softmax_scale: float | None = None,
        swap_qk: bool = False,
        mbar_offset: int = -1,
        flag_offset: int = -1,
    ):
        assert query_heads % kv_heads == 0
        group = query_heads // kv_heads
        assert 64 % group == 0, "PackGQA needs the query heads of a KV head in one M tile"
        super().__init__(
            BFloat16,
            head_dim,
            head_dim,
            group,
            is_causal=False,
            is_local=False,
            pack_gqa=True,
            tile_m=64,
            tile_n=tile_n,
            num_stages=num_stages,
            num_threads=256,
            Q_in_regs=False,
            intra_wg_overlap=True,
            mma_pv_is_rs=True,
            registers=Sm90Registers(mma=256, producer=56),
        )
        self.batch = batch
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.capacity = capacity
        self.head_dim = head_dim
        self.softmax_scale = head_dim**-0.5 if softmax_scale is None else softmax_scale
        self.swap_qk = bool(swap_qk)
        self.mbar_offset = int(mbar_offset)
        self.flag_offset = int(flag_offset)

    # Shared memory the caller lends (each 1024-aligned): Q, O, and the K and
    # V stages. Upstream aliases sO onto sQ, which is safe only with one tile
    # per CTA: ``mma`` releases Q before its epilogue, so under a persistent
    # schedule the next tile's Q load would overwrite O mid-store.
    @property
    def q_bytes(self) -> int:
        return self.tile_m * self.tile_hdim * 2

    @property
    def o_bytes(self) -> int:
        return self.tile_m * self.tile_hdimv * 2

    @property
    def kv_bytes(self) -> int:
        return 2 * self.num_stages * self.tile_n * self.tile_hdim * 2

    # Pipeline mbarriers: Q (full, empty), then K and V stages (full, empty).
    @property
    def mbarrier_count(self) -> int:
        return 2 + 4 * self.num_stages

    # Global scratch a phase needs: Q in, O out, as (batch, 1, heads, dim) BF16.
    @property
    def activation_elements(self) -> int:
        return self.batch * self.query_heads * self.head_dim

    def _q_layout(self):
        h, d = self.query_heads, self.head_dim
        return cute.make_layout((self.batch, 1, h, d), stride=(h * d, h * d, d, 1))

    def _kv_layout(self):
        # FlashAttention's (batch, seqlen, kv_heads, dim) view of the cache.
        c, h, d = self.capacity, self.kv_heads, self.head_dim
        return cute.make_layout((self.batch, c, h, d), stride=(h * c * d, d, c * d, 1))

    def _kv(self, address):
        """The cache at ``address`` in FlashAttention's mode order
        (seqlen, dim, kv_heads, batch), as its TMA atoms see it."""
        return layout_utils.select(self._bf16(address, self._kv_layout()), [1, 3, 2, 0])

    def _bf16(self, address, layout):
        return cute.make_tensor(
            cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem, assumed_align=16), layout
        )

    def _configure(self):
        """``__call__``'s configuration for this decode shape. Its layouts and
        tiled copies are IR values, so ``prepare`` (host) and ``run`` (device)
        each build their own."""
        self.q_dtype = BFloat16
        self.o_dtype = BFloat16
        self.varlen_q = False
        self._mDynamicCausal = None
        tiled_mma_qk, _ = self._get_tiled_mma()
        self.num_mma_threads = tiled_mma_qk.size
        self.num_threads_per_warp_group = 128
        self.num_wg_mma = self.num_mma_threads // self.num_threads_per_warp_group
        assert self.num_wg_mma == 1
        self.num_threads = 256
        self.num_producer_threads = 32
        self.num_Q_load_threads = self.num_threads_per_warp_group
        self.num_epilogue_threads = self.num_mma_threads
        self.use_block_sparsity = False
        self.use_scheduler_barrier = False
        self.use_tma_Q = False
        self.use_tma_O = False
        self.rescale_O_before_gemm = self.tile_hdimv > 128 and self.intra_wg_overlap
        self._setup_attributes()
        self.sQ_layout, self.sK_layout, self.sV_layout, self.sO_layout = [
            sm90_utils.make_smem_layout(BFloat16, LayoutEnum.ROW_MAJOR, shape, stage)
            for shape, stage in [
                ((self.tile_m, self.tile_hdim), None),
                ((self.tile_n, self.tile_hdim), self.num_stages),
                ((self.tile_n, self.tile_hdimv), self.num_stages),
                ((self.tile_m, self.tile_hdimv), None),
            ]
        ]
        self.sP_layout = None
        self.sStage_layout = None
        self.tma_copy_bytes = {
            "K": cute.size_in_bytes(BFloat16, cute.select(self.sK_layout, mode=[0, 1])),
            "V": cute.size_in_bytes(BFloat16, cute.select(self.sV_layout, mode=[0, 1])),
        }

    @cute.jit
    def prepare(self, template_address: Int64):
        """``__call__``'s configuration (no launch) and the K/V TMA
        templates, encoded against ``template_address``; ``run`` rewrites the
        address per layer."""
        self._configure()
        mK = self._kv(template_address)
        mV = self._kv(template_address)
        tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mK,
            cute.select(self.sK_layout, mode=[0, 1]),
            (self.tile_n, self.tile_hdim),
            1,
        )
        tma_atom_V, tma_tensor_V = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mV,
            cute.select(self.sV_layout, mode=[0, 1]),
            (self.tile_n, self.tile_hdimv),
            1,
        )
        return tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V

    @property
    def shared_bytes(self) -> int:
        """Shared memory ``phase`` takes besides the lent K/V stages, at any
        alignment: Q and O tiles (1024-aligned) and the pipeline mbarriers."""
        return self.shared_bytes_for(self.head_dim, self.num_stages)

    @staticmethod
    def shared_bytes_for(head_dim: int, num_stages: int = 2) -> int:
        tile = 64 * head_dim * 2
        return 1023 + 2 * tile + 8 * (2 + 4 * num_stages)

    def descriptor_bytes(self, workers: int) -> int:
        """Global scratch ``phase`` takes for every CTA's K/V descriptors, at
        any 16-byte alignment."""
        return 128 + workers * DESCRIPTOR_BYTES

    @cute.jit
    def init_persistent_mbar(self, storage):
        """Initialise this swap_qk variant's persistent fused K+V TMA pipeline
        mbarriers and saved producer/consumer state once in the kernel prologue."""
        self._configure()
        if const_expr(
            self.swap_qk
            and self.mbar_offset >= 0
            and self.flag_offset >= 0
            and self.mbar_offset + 2 * self.num_stages <= _QUACK_MAX_MBARRIERS
            and self.flag_offset + 4 <= _QUACK_MAX_FLAGS
        ):
            tx_bytes = self.tma_copy_bytes["K"] + self.tma_copy_bytes["V"]
            pipeline.PipelineTmaAsync.create(
                num_stages=self.num_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
                tx_count=tx_bytes,
                barrier_storage=storage.mbar.data_ptr() + self.mbar_offset,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
                defer_sync=True,
            )
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == Int32(0):
                flag_t = storage.flag.get_tensor(cute.make_layout(_QUACK_MAX_FLAGS))
                flag_t[self.flag_offset + 0] = Int32(0)
                flag_t[self.flag_offset + 1] = Int32(1)
                flag_t[self.flag_offset + 2] = Int32(0)
                flag_t[self.flag_offset + 3] = Int32(0)

    def _attach_swap_qk_pipeline(self, storage, tidx):
        """Attach to the pre-initialised persistent K+V TMA pipeline without
        calling ``mbarrier_init``."""
        base = (storage.mbar.data_ptr() + self.mbar_offset).align(min_align=8)
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
        tx_bytes = self.tma_copy_bytes["K"] + self.tma_copy_bytes["V"]

        def _attach_array(ptr, op_type, cg, arrive_count, tx_count):
            arr = object.__new__(pipeline.MbarrierArray)
            arr.barrier_storage = ptr
            arr.tx_count = tx_count
            arr.num_stages = self.num_stages
            arr.op_type = op_type
            arr.cg = cg
            arr.arrive_count = arrive_count
            arr.mbarrier_layout = pipeline.MbarrierLayout.V0
            arr.name = ""
            arr.mbarrier_base = ptr
            return arr

        sync_full = _attach_array(base, pipeline.PipelineOp.TmaLoad, producer_group, 1, tx_bytes)
        sync_empty = _attach_array(
            base + self.num_stages, pipeline.PipelineOp.AsyncThread, consumer_group, 4, 0
        )
        _, is_sig = pipeline.PipelineTmaAsync.init_empty_barrier_arrive_signal(
            cute.make_layout((1, 1, 1, 1)), tidx, (1, 1)
        )
        return pipeline.PipelineTmaAsync(
            sync_full, sync_empty, self.num_stages, None, None, is_sig
        )

    @cute.jit
    def produce_swap_qk(
        self,
        prepared,
        k_address: Int64,
        v_address: Int64,
        keys: Int32,
        write_pos: Int32,
        descriptors: Int64,
        mbar_storage,
        lent: cute.Pointer,
        first: Int32,
        stride: Int32,
        shared_descriptors: cutlass.Constexpr = True,
    ):
        """WG1 warp 4 producer half of ``swap_qk`` on persistent mbarriers:
        starts streaming cold-HBM K/V stages at t=0 concurrently while WG0
        runs the RoPE + KV-scatter pre-pass."""
        tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V = prepared
        self._configure()
        tidx, _, _ = cute.arch.thread_idx()
        own = (
            (descriptors + 127) // 128 * 128
            if const_expr(shared_descriptors)
            else self._own_descriptors(descriptors, first)
        )
        desc_ptrs = cute.make_ptr(Int64, own, cute.AddressSpace.gmem, assumed_align=128)
        desc_K = _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.generic)
        desc_V = _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.generic)
        pipe = self._attach_swap_qk_pipeline(mbar_storage, tidx)
        flag_t = mbar_storage.flag.get_tensor(cute.make_layout(_QUACK_MAX_FLAGS))
        ps = PipelineStateWAdvance(
            self.num_stages,
            Int32(0),
            flag_t[self.flag_offset + 0],
            flag_t[self.flag_offset + 1],
        )
        smem_kv = cute.recast_ptr(lent, dtype=BFloat16)
        sK = cute.make_tensor(
            cute.recast_ptr(smem_kv, self.sK_layout.inner, dtype=BFloat16), self.sK_layout.outer
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                smem_kv + cute.cosize(self.sK_layout), self.sV_layout.inner, dtype=BFloat16
            ),
            self.sV_layout.outer,
        )
        hd = self.head_dim
        items = self.batch * self.kv_heads
        has_tail = Int32(1) if (write_pos >= Int32(0) and write_pos == keys - Int32(1)) else Int32(0)
        tma_keys = keys - has_tail
        n_blocks = (tma_keys + Int32(self.tile_n) - Int32(1)) // Int32(self.tile_n)

        cpasync.fence_tma_desc_acquire(desc_K)
        cpasync.fence_tma_desc_acquire(desc_V)
        item = first
        while item < Int32(items):
            b_i = item // Int32(self.kv_heads)
            h_i = item - b_i * Int32(self.kv_heads)
            gK = cute.local_tile(
                tma_tensor_K[None, None, h_i, b_i], (self.tile_n, hd), (None, 0)
            )
            gV = cute.local_tile(
                tma_tensor_V[None, None, h_i, b_i], (self.tile_n, hd), (None, 0)
            )
            cK = copy_utils.tma_get_block_copy_fn(
                tma_atom_K, src_tensor=gK, dst_tensor=sK, tma_desc_ptr=desc_K
            )
            cV = copy_utils.tma_get_block_copy_fn(
                tma_atom_V, src_tensor=gV, dst_tensor=sV, tma_desc_ptr=desc_V
            )
            for nb in cutlass.range(0, n_blocks, unroll=1):
                pipe.producer_acquire(ps)
                bar = pipe.producer_get_barrier(ps)
                cK(nb, ps.index, tma_bar_ptr=bar)
                cV(nb, ps.index, tma_bar_ptr=bar)
                pipe.producer_commit(ps)
                ps.advance()
            item += stride
        if (tidx % Int32(32)) == Int32(0):
            flag_t[self.flag_offset + 0] = ps.index
            flag_t[self.flag_offset + 1] = ps.phase
        pipe.producer_tail(ps)

    @cute.jit
    def consume_swap_qk(
        self,
        prepared,
        q_address: Int64,
        o_address: Int64,
        k_address: Int64,
        v_address: Int64,
        keys: Int32,
        write_pos: Int32,
        mbar_storage,
        shared: cute.Pointer,
        lent: cute.Pointer,
        first: Int32,
        stride: Int32,
        q_in_smem: Int32 = Int32(0),
    ):
        """WG0 (warps 0..3) consumer half of ``swap_qk`` on persistent mbarriers,
        entered immediately after WG0's RoPE + KV-scatter pre-pass."""
        del prepared
        self._configure()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % Int32(32)
        smem_base = (shared.toint() + 1023) // 1024 * 1024
        smem_kv = cute.recast_ptr(lent, dtype=BFloat16)
        pipe = self._attach_swap_qk_pipeline(mbar_storage, tidx)
        flag_t = mbar_storage.flag.get_tensor(cute.make_layout(_QUACK_MAX_FLAGS))
        cs = PipelineStateWAdvance(
            self.num_stages,
            Int32(0),
            flag_t[self.flag_offset + 2],
            flag_t[self.flag_offset + 3],
        )
        sK = cute.make_tensor(
            cute.recast_ptr(smem_kv, self.sK_layout.inner, dtype=BFloat16), self.sK_layout.outer
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                smem_kv + cute.cosize(self.sK_layout), self.sV_layout.inner, dtype=BFloat16
            ),
            self.sV_layout.outer,
        )
        hd = self.head_dim
        g_q = self.qhead_per_kvhead
        items = self.batch * self.kv_heads
        sub_steps = self.tile_n // 64
        m_tiles = hd // 16
        vecs_per_head = hd // 8

        ptr_q = cute.make_ptr(BFloat16, smem_base, cute.AddressSpace.smem, assumed_align=1024)
        ptr_m = cute.make_ptr(Float32, smem_base + 2048, cute.AddressSpace.smem, assumed_align=128)
        ptr_l = cute.make_ptr(Float32, smem_base + 2176, cute.AddressSpace.smem, assumed_align=128)
        ptr_tk = cute.make_ptr(BFloat16, smem_base + 2304, cute.AddressSpace.smem, assumed_align=128)
        ptr_tv = cute.make_ptr(BFloat16, smem_base + 2560, cute.AddressSpace.smem, assumed_align=128)
        ptr_ts = cute.make_ptr(Float32, smem_base + 2816, cute.AddressSpace.smem, assumed_align=128)
        ptr_o = cute.make_ptr(Float32, smem_base + 3072, cute.AddressSpace.smem, assumed_align=128)
        ptr_p = cute.make_ptr(
            BFloat16, smem_base + 3072 + 4 * 8 * hd * 4, cute.AddressSpace.smem, assumed_align=128
        )

        sQ = cute.make_tensor(ptr_q, cute.make_layout((8, hd), stride=(hd, 1)))
        sM = cute.make_tensor(ptr_m, cute.make_layout((4, 8), stride=(8, 1)))
        sL = cute.make_tensor(ptr_l, cute.make_layout((4, 8), stride=(8, 1)))
        sTailK = cute.make_tensor(ptr_tk, cute.make_layout(hd))
        sTailV = cute.make_tensor(ptr_tv, cute.make_layout(hd))
        sTailS = cute.make_tensor(ptr_ts, cute.make_layout(8))
        sO = cute.make_tensor(ptr_o, cute.make_layout((4, 8, hd), stride=(8 * hd, hd, 1)))

        has_tail = Int32(1) if (write_pos >= Int32(0) and write_pos == keys - Int32(1)) else Int32(0)
        tma_keys = keys - has_tail
        n_blocks = (tma_keys + Int32(self.tile_n) - Int32(1)) // Int32(self.tile_n)
        scale_log2 = Float32(self.softmax_scale * 1.4426950408889634)

        mma_op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma_qk = cute.make_tiled_mma(mma_op, cute.make_layout((4, 1, 1)))
        thr_qk = tiled_mma_qk.get_slice(tidx)
        ld_k_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
        s2r_k = cute.make_tiled_copy_A(ld_k_atom, tiled_mma_qk).get_slice(tidx)

        tQsQ = thr_qk.partition_B(sQ)
        tQrQ = tiled_mma_qk.make_fragment_B(tQsQ)

        mma_pv = cute.make_tiled_mma(mma_op, cute.make_layout((1, 1, 1)))
        thr_pv = mma_pv.get_slice(lane)
        sVt = layout_utils.transpose_view(sV)
        ld_v_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), BFloat16)
        s2r_v = cute.make_tiled_copy_A(ld_v_atom, mma_pv).get_slice(lane)

        sP = cute.make_tensor(ptr_p, cute.make_layout((8, 16, 4), stride=(16, 1, 128)))
        ld_p_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), BFloat16)
        s2r_p = cute.make_tiled_copy_B(ld_p_atom, mma_pv).get_slice(lane)
        tPsP = thr_pv.partition_B(sP[None, None, warp_idx])
        tPrP = mma_pv.make_fragment_B(tPsP)
        tXsP = s2r_p.partition_S(sP[None, None, warp_idx])
        tXrP = s2r_p.retile(tPrP)

        mQ_ptr = cute.make_ptr(BFloat16, q_address, cute.AddressSpace.gmem, assumed_align=16)
        mO_ptr = cute.make_ptr(BFloat16, o_address, cute.AddressSpace.gmem, assumed_align=16)
        mK_ptr = cute.make_ptr(BFloat16, k_address, cute.AddressSpace.gmem, assumed_align=16)
        mV_ptr = cute.make_ptr(BFloat16, v_address, cute.AddressSpace.gmem, assumed_align=16)

        g_l = lane // Int32(4)
        t_l = lane % Int32(4)

        # Zero-pad unused Q rows (g_q..7) once per phase instead of every item.
        if const_expr(g_q < 8):
            for vi in cutlass.range(tidx, (8 - g_q) * vecs_per_head, 128, unroll=1):
                r_z = Int32(g_q) + vi // Int32(vecs_per_head)
                c0_z = (vi - (r_z - Int32(g_q)) * Int32(vecs_per_head)) * Int32(8)
                zv = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                zv.fill(BFloat16(0.0))
                cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        (ptr_q + r_z * Int32(hd) + c0_z).toint(),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout(8),
                ).store(zv.load())

        item = first
        while item < Int32(items):
            b_i = item // Int32(self.kv_heads)
            h_i = item - b_i * Int32(self.kv_heads)
            if q_in_smem == Int32(0):
                for vi in cutlass.range(tidx, g_q * vecs_per_head, 128, unroll=1):
                    r = vi // Int32(vecs_per_head)
                    c0 = (vi - r * Int32(vecs_per_head)) * Int32(8)
                    qv = cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            (
                                mQ_ptr
                                + Int64(b_i) * Int64(self.query_heads * hd)
                                + Int64(h_i * Int32(g_q) + r) * Int64(hd)
                                + Int64(c0)
                            ).toint(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout(8),
                    ).load()
                    cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            (ptr_q + r * Int32(hd) + c0).toint(),
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        cute.make_layout(8),
                    ).store(qv)
            cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128)
            cute.autovec_copy(tQsQ, tQrQ)

            m0 = Float32(-1.0e30)
            m1 = Float32(-1.0e30)
            l0 = Float32(0.0)
            l1 = Float32(0.0)
            acc_O = cute.make_rmem_tensor(mma_pv.partition_shape_C((hd, 8)), Float32)
            acc_O.fill(Float32(0.0))
            acc_S = cute.make_rmem_tensor(tiled_mma_qk.partition_shape_C((64, 8)), Float32)

            for nb in cutlass.range(0, n_blocks, unroll=1):
                pipe.consumer_wait(cs)
                st_idx = cs.index
                for ss in cutlass.range_constexpr(sub_steps):
                    sK_sub = cute.local_tile(sK[None, None, st_idx], (64, hd), (ss, 0))
                    tKsK = thr_qk.partition_A(sK_sub)
                    tKrK = tiled_mma_qk.make_fragment_A(tKsK)
                    tXsK = s2r_k.partition_S(sK_sub)
                    tXrK = s2r_k.retile(tKrK)

                    acc_S.fill(Float32(0.0))
                    for kd in cutlass.range_constexpr(cute.size(tKrK, mode=[2])):
                        cute.copy(s2r_k, tXsK[None, None, kd], tXrK[None, None, kd])
                        cute.gemm(
                            tiled_mma_qk, acc_S, tKrK[None, None, kd], tQrQ[None, None, kd], acc_S
                        )

                    k_base = nb * Int32(self.tile_n) + Int32(ss * 64) + warp_idx * Int32(16)
                    s00 = acc_S[0] * scale_log2
                    s01 = acc_S[1] * scale_log2
                    s10 = acc_S[2] * scale_log2
                    s11 = acc_S[3] * scale_log2
                    if k_base + Int32(15) >= tma_keys:
                        if k_base + g_l >= tma_keys:
                            s00 = Float32(-1.0e30)
                            s01 = Float32(-1.0e30)
                        if k_base + g_l + Int32(8) >= tma_keys:
                            s10 = Float32(-1.0e30)
                            s11 = Float32(-1.0e30)

                    bm0 = cute.arch.fmax(s00, s10)
                    bm1 = cute.arch.fmax(s01, s11)
                    bm0 = cute.arch.fmax(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=4))
                    bm0 = cute.arch.fmax(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=8))
                    bm0 = cute.arch.fmax(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=16))
                    bm1 = cute.arch.fmax(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=4))
                    bm1 = cute.arch.fmax(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=8))
                    bm1 = cute.arch.fmax(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=16))

                    m0_new = cute.arch.fmax(m0, bm0)
                    m1_new = cute.arch.fmax(m1, bm1)
                    sc0 = cute.math.exp2(m0 - m0_new, fastmath=True)
                    sc1 = cute.math.exp2(m1 - m1_new, fastmath=True)
                    p00 = cute.math.exp2(s00 - m0_new, fastmath=True)
                    p10 = cute.math.exp2(s10 - m0_new, fastmath=True)
                    p01 = cute.math.exp2(s01 - m1_new, fastmath=True)
                    p11 = cute.math.exp2(s11 - m1_new, fastmath=True)

                    bs0 = p00 + p10
                    bs1 = p01 + p11
                    bs0 = bs0 + cute.arch.shuffle_sync_bfly(bs0, offset=4)
                    bs0 = bs0 + cute.arch.shuffle_sync_bfly(bs0, offset=8)
                    bs0 = bs0 + cute.arch.shuffle_sync_bfly(bs0, offset=16)
                    bs1 = bs1 + cute.arch.shuffle_sync_bfly(bs1, offset=4)
                    bs1 = bs1 + cute.arch.shuffle_sync_bfly(bs1, offset=8)
                    bs1 = bs1 + cute.arch.shuffle_sync_bfly(bs1, offset=16)

                    l0 = l0 * sc0 + bs0
                    l1 = l1 * sc1 + bs1
                    m0 = m0_new
                    m1 = m1_new

                    for oi in cutlass.range_constexpr(cute.size(acc_O)):
                        if (oi % 2) == 0:
                            acc_O[oi] = acc_O[oi] * sc0
                        else:
                            acc_O[oi] = acc_O[oi] * sc1

                    sP[Int32(2) * t_l, g_l, warp_idx] = p00.to(BFloat16)
                    sP[Int32(2) * t_l + Int32(1), g_l, warp_idx] = p01.to(BFloat16)
                    sP[Int32(2) * t_l, g_l + Int32(8), warp_idx] = p10.to(BFloat16)
                    sP[Int32(2) * t_l + Int32(1), g_l + Int32(8), warp_idx] = p11.to(BFloat16)
                    cute.arch.sync_warp()
                    cute.copy(s2r_p, tXsP[None, None, 0], tXrP[None, None, 0])

                    sVt_w = cute.local_tile(
                        sVt[None, None, st_idx], (hd, 16), (0, Int32(ss * 4) + warp_idx)
                    )
                    tVsV = thr_pv.partition_A(sVt_w)
                    tVrV = mma_pv.make_fragment_A(tVsV)
                    tXsV = s2r_v.partition_S(sVt_w)
                    tXrV = s2r_v.retile(tVrV)
                    cute.copy(s2r_v, tXsV[None, None, 0], tXrV[None, None, 0])
                    cute.gemm(mma_pv, acc_O, tVrV, tPrP, acc_O)
                pipe.consumer_release(cs)
                cs.advance()

            if g_l == Int32(0):
                sM[warp_idx, Int32(2) * t_l] = m0
                sM[warp_idx, Int32(2) * t_l + Int32(1)] = m1
                sL[warp_idx, Int32(2) * t_l] = l0
                sL[warp_idx, Int32(2) * t_l + Int32(1)] = l1
            for mt in cutlass.range_constexpr(m_tiles):
                d0 = Int32(mt * 16) + g_l
                d1 = d0 + Int32(8)
                sO[warp_idx, Int32(2) * t_l, d0] = acc_O[mt * 4 + 0]
                sO[warp_idx, Int32(2) * t_l + Int32(1), d0] = acc_O[mt * 4 + 1]
                sO[warp_idx, Int32(2) * t_l, d1] = acc_O[mt * 4 + 2]
                sO[warp_idx, Int32(2) * t_l + Int32(1), d1] = acc_O[mt * 4 + 3]
            if has_tail != Int32(0):
                if warp_idx == Int32(0):
                    if q_in_smem == Int32(0):
                        kv_tail_off = (
                            (Int64(b_i) * Int64(self.kv_heads) + Int64(h_i)) * Int64(self.capacity)
                            + Int64(write_pos)
                        ) * Int64(hd)
                        if lane < Int32(vecs_per_head):
                            d0_t = lane * Int32(8)
                            kv_k = cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    (mK_ptr + kv_tail_off + Int64(d0_t)).toint(),
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout(8),
                            ).load()
                            kv_v = cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    (mV_ptr + kv_tail_off + Int64(d0_t)).toint(),
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout(8),
                            ).load()
                            cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    (ptr_tk + d0_t).toint(),
                                    cute.AddressSpace.smem,
                                    assumed_align=16,
                                ),
                                cute.make_layout(8),
                            ).store(kv_k)
                            cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    (ptr_tv + d0_t).toint(),
                                    cute.AddressSpace.smem,
                                    assumed_align=16,
                                ),
                                cute.make_layout(8),
                            ).store(kv_v)
                        cute.arch.sync_warp()
                    for gh in cutlass.range_constexpr(g_q):
                        dot = Float32(0.0)
                        for d_i in cutlass.range(lane, hd, 32, unroll=1):
                            dot = dot + sQ[gh, d_i].to(Float32) * sTailK[d_i].to(Float32)
                        dot = cute.arch.warp_reduction_sum(dot)
                        if lane == Int32(0):
                            sTailS[gh] = dot * scale_log2
            cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128)
            for vi in cutlass.range(tidx, g_q * vecs_per_head, 128, unroll=1):
                gh = vi // Int32(vecs_per_head)
                d0 = (vi - gh * Int32(vecs_per_head)) * Int32(8)
                mg = cute.arch.fmax(
                    cute.arch.fmax(sM[0, gh], sM[1, gh]),
                    cute.arch.fmax(sM[2, gh], sM[3, gh]),
                )
                if has_tail != Int32(0):
                    mg = cute.arch.fmax(mg, sTailS[gh])
                w0 = cute.math.exp2(sM[0, gh] - mg, fastmath=True)
                w1 = cute.math.exp2(sM[1, gh] - mg, fastmath=True)
                w2 = cute.math.exp2(sM[2, gh] - mg, fastmath=True)
                w3 = cute.math.exp2(sM[3, gh] - mg, fastmath=True)
                ltot = sL[0, gh] * w0 + sL[1, gh] * w1 + sL[2, gh] * w2 + sL[3, gh] * w3
                w_tail = Float32(0.0)
                if has_tail != Int32(0):
                    w_tail = cute.math.exp2(sTailS[gh] - mg, fastmath=True)
                    ltot = ltot + w_tail
                inv_l = cute.arch.rcp_approx(ltot)
                ov = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                for j in cutlass.range_constexpr(8):
                    val = (
                        sO[0, gh, d0 + Int32(j)] * w0
                        + sO[1, gh, d0 + Int32(j)] * w1
                        + sO[2, gh, d0 + Int32(j)] * w2
                        + sO[3, gh, d0 + Int32(j)] * w3
                    )
                    if has_tail != Int32(0):
                        val = val + sTailV[d0 + Int32(j)].to(Float32) * w_tail
                    ov[j] = (val * inv_l).to(BFloat16)
                cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        (
                            mO_ptr
                            + Int64(b_i) * Int64(self.query_heads * hd)
                            + Int64(h_i * Int32(g_q) + gh) * Int64(hd)
                            + Int64(d0)
                        ).toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout(8),
                ).store(ov.load())
            cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128)
            item += stride
        if tidx == Int32(0):
            flag_t[self.flag_offset + 2] = cs.index
            flag_t[self.flag_offset + 3] = cs.phase

    @cute.jit
    def produce_swap_qk_split(
        self,
        prepared,
        k_address: Int64,
        v_address: Int64,
        keys: Int32,
        write_pos: Int32,
        descriptors: Int64,
        mbar_storage,
        lent: cute.Pointer,
        first: Int32,
        stride: Int32,
        s_uniform: cutlass.Constexpr,
        shared_descriptors: cutlass.Constexpr = False,
    ):
        """WG1 warp 4 producer half of uniform Split-KV ``swap_qk`` on
        persistent mbarriers: each task ``(item, split_idx)`` streams only its
        disjoint K/V tile range ``[nb_start, nb_end)``."""
        del k_address, v_address
        tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V = prepared
        self._configure()
        tidx, _, _ = cute.arch.thread_idx()
        own = (
            (descriptors + 127) // 128 * 128
            if const_expr(shared_descriptors)
            else self._own_descriptors(descriptors, first)
        )
        desc_ptrs = cute.make_ptr(Int64, own, cute.AddressSpace.gmem, assumed_align=128)
        desc_K = _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.generic)
        desc_V = _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.generic)
        pipe = self._attach_swap_qk_pipeline(mbar_storage, tidx)
        flag_t = mbar_storage.flag.get_tensor(cute.make_layout(_QUACK_MAX_FLAGS))
        ps = PipelineStateWAdvance(
            self.num_stages,
            Int32(0),
            flag_t[self.flag_offset + 0],
            flag_t[self.flag_offset + 1],
        )
        smem_kv = cute.recast_ptr(lent, dtype=BFloat16)
        sK = cute.make_tensor(
            cute.recast_ptr(smem_kv, self.sK_layout.inner, dtype=BFloat16), self.sK_layout.outer
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                smem_kv + cute.cosize(self.sK_layout), self.sV_layout.inner, dtype=BFloat16
            ),
            self.sV_layout.outer,
        )
        hd = self.head_dim
        num_tasks = self.batch * self.kv_heads * s_uniform
        has_tail = Int32(1) if (write_pos >= Int32(0) and write_pos == keys - Int32(1)) else Int32(0)
        tma_keys = keys - has_tail
        n_blocks = (tma_keys + Int32(self.tile_n) - Int32(1)) // Int32(self.tile_n)
        actual_s = cutlass.min(Int32(s_uniform), cutlass.max(Int32(1), n_blocks))
        bb = n_blocks // actual_s
        rb = n_blocks - bb * actual_s

        cpasync.fence_tma_desc_acquire(desc_K)
        cpasync.fence_tma_desc_acquire(desc_V)
        task = first
        while task < Int32(num_tasks):
            item = task // Int32(s_uniform)
            split_idx = task - item * Int32(s_uniform)
            if split_idx < actual_s:
                nb_start = split_idx * bb + cutlass.min(split_idx, rb)
                nb_end = nb_start + bb + (Int32(1) if split_idx < rb else Int32(0))
                if nb_start < nb_end:
                    b_i = item // Int32(self.kv_heads)
                    h_i = item - b_i * Int32(self.kv_heads)
                    gK = cute.local_tile(
                        tma_tensor_K[None, None, h_i, b_i], (self.tile_n, hd), (None, 0)
                    )
                    gV = cute.local_tile(
                        tma_tensor_V[None, None, h_i, b_i], (self.tile_n, hd), (None, 0)
                    )
                    cK = copy_utils.tma_get_block_copy_fn(
                        tma_atom_K, src_tensor=gK, dst_tensor=sK, tma_desc_ptr=desc_K
                    )
                    cV = copy_utils.tma_get_block_copy_fn(
                        tma_atom_V, src_tensor=gV, dst_tensor=sV, tma_desc_ptr=desc_V
                    )
                    for nb in cutlass.range(nb_start, nb_end, unroll=1):
                        pipe.producer_acquire(ps)
                        bar = pipe.producer_get_barrier(ps)
                        cK(nb, ps.index, tma_bar_ptr=bar)
                        cV(nb, ps.index, tma_bar_ptr=bar)
                        pipe.producer_commit(ps)
                        ps.advance()
            task += stride
        if (tidx % Int32(32)) == Int32(0):
            flag_t[self.flag_offset + 0] = ps.index
            flag_t[self.flag_offset + 1] = ps.phase
        pipe.producer_tail(ps)

    @cute.jit
    def consume_swap_qk_split(
        self,
        prepared,
        q_address: Int64,
        o_address: Int64,
        part_o_address: Int64,
        part_lse_address: Int64,
        k_address: Int64,
        v_address: Int64,
        keys: Int32,
        write_pos: Int32,
        merge_counters: cute.Tensor,
        merge_base: Int32,
        mbar_storage,
        shared: cute.Pointer,
        lent: cute.Pointer,
        first: Int32,
        stride: Int32,
        s_uniform: cutlass.Constexpr,
        publish_base: Int32 = Int32(0),
        q_in_smem: Int32 = Int32(0),
        q_per_task: cutlass.Constexpr = True,
    ):
        """WG0 (warps 0..3) consumer half of uniform Split-KV ``swap_qk`` on
        persistent mbarriers with FP32 partial O/LSE and deterministic last-
        arriver merge + optional head publishing."""
        del prepared
        self._configure()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % Int32(32)
        smem_base = (shared.toint() + 1023) // 1024 * 1024
        smem_kv = cute.recast_ptr(lent, dtype=BFloat16)
        pipe = self._attach_swap_qk_pipeline(mbar_storage, tidx)
        flag_t = mbar_storage.flag.get_tensor(cute.make_layout(_QUACK_MAX_FLAGS))
        cs = PipelineStateWAdvance(
            self.num_stages,
            Int32(0),
            flag_t[self.flag_offset + 2],
            flag_t[self.flag_offset + 3],
        )
        sK = cute.make_tensor(
            cute.recast_ptr(smem_kv, self.sK_layout.inner, dtype=BFloat16), self.sK_layout.outer
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                smem_kv + cute.cosize(self.sK_layout), self.sV_layout.inner, dtype=BFloat16
            ),
            self.sV_layout.outer,
        )
        hd = self.head_dim
        g_q = self.qhead_per_kvhead
        num_tasks = self.batch * self.kv_heads * s_uniform
        sub_steps = self.tile_n // 64
        m_tiles = hd // 16
        vecs_per_head = hd // 8

        ptr_q = cute.make_ptr(BFloat16, smem_base, cute.AddressSpace.smem, assumed_align=1024)
        ptr_m = cute.make_ptr(Float32, smem_base + 2048, cute.AddressSpace.smem, assumed_align=128)
        ptr_l = cute.make_ptr(Float32, smem_base + 2176, cute.AddressSpace.smem, assumed_align=128)
        ptr_tk = cute.make_ptr(BFloat16, smem_base + 2304, cute.AddressSpace.smem, assumed_align=128)
        ptr_tv = cute.make_ptr(BFloat16, smem_base + 2560, cute.AddressSpace.smem, assumed_align=128)
        ptr_ts = cute.make_ptr(Float32, smem_base + 2816, cute.AddressSpace.smem, assumed_align=128)
        ptr_flag = cute.make_ptr(Int32, smem_base + 2848, cute.AddressSpace.smem, assumed_align=16)
        ptr_o = cute.make_ptr(Float32, smem_base + 3072, cute.AddressSpace.smem, assumed_align=128)
        ptr_p = cute.make_ptr(
            BFloat16, smem_base + 3072 + 4 * 8 * hd * 4, cute.AddressSpace.smem, assumed_align=128
        )

        sQ = cute.make_tensor(ptr_q, cute.make_layout((8, hd), stride=(hd, 1)))
        sM = cute.make_tensor(ptr_m, cute.make_layout((4, 8), stride=(8, 1)))
        sL = cute.make_tensor(ptr_l, cute.make_layout((4, 8), stride=(8, 1)))
        sTailK = cute.make_tensor(ptr_tk, cute.make_layout(hd))
        sTailV = cute.make_tensor(ptr_tv, cute.make_layout(hd))
        sTailS = cute.make_tensor(ptr_ts, cute.make_layout(8))
        flag_smem = cute.make_tensor(ptr_flag, cute.make_layout(1))
        sO = cute.make_tensor(ptr_o, cute.make_layout((4, 8, hd), stride=(8 * hd, hd, 1)))

        has_tail = Int32(1) if (write_pos >= Int32(0) and write_pos == keys - Int32(1)) else Int32(0)
        tma_keys = keys - has_tail
        n_blocks = (tma_keys + Int32(self.tile_n) - Int32(1)) // Int32(self.tile_n)
        actual_s = cutlass.min(Int32(s_uniform), cutlass.max(Int32(1), n_blocks))
        bb = n_blocks // actual_s
        rb = n_blocks - bb * actual_s
        scale_log2 = Float32(self.softmax_scale * 1.4426950408889634)

        mma_op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma_qk = cute.make_tiled_mma(mma_op, cute.make_layout((4, 1, 1)))
        thr_qk = tiled_mma_qk.get_slice(tidx)
        ld_k_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
        s2r_k = cute.make_tiled_copy_A(ld_k_atom, tiled_mma_qk).get_slice(tidx)

        tQsQ = thr_qk.partition_B(sQ)
        tQrQ = tiled_mma_qk.make_fragment_B(tQsQ)

        mma_pv = cute.make_tiled_mma(mma_op, cute.make_layout((1, 1, 1)))
        thr_pv = mma_pv.get_slice(lane)
        sVt = layout_utils.transpose_view(sV)
        ld_v_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), BFloat16)
        s2r_v = cute.make_tiled_copy_A(ld_v_atom, mma_pv).get_slice(lane)

        sP = cute.make_tensor(ptr_p, cute.make_layout((8, 16, 4), stride=(16, 1, 128)))
        ld_p_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), BFloat16)
        s2r_p = cute.make_tiled_copy_B(ld_p_atom, mma_pv).get_slice(lane)
        tPsP = thr_pv.partition_B(sP[None, None, warp_idx])
        tPrP = mma_pv.make_fragment_B(tPsP)
        tXsP = s2r_p.partition_S(sP[None, None, warp_idx])
        tXrP = s2r_p.retile(tPrP)

        mQ_ptr = cute.make_ptr(BFloat16, q_address, cute.AddressSpace.gmem, assumed_align=16)
        mO_ptr = cute.make_ptr(BFloat16, o_address, cute.AddressSpace.gmem, assumed_align=16)
        mK_ptr = cute.make_ptr(BFloat16, k_address, cute.AddressSpace.gmem, assumed_align=16)
        mV_ptr = cute.make_ptr(BFloat16, v_address, cute.AddressSpace.gmem, assumed_align=16)
        lp_flat = cute.make_tensor(
            cute.make_ptr(Float32, part_lse_address, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((num_tasks, g_q), stride=(g_q, 1)),
        )

        g_l = lane // Int32(4)
        t_l = lane % Int32(4)

        if const_expr(g_q < 8):
            for vi in cutlass.range(tidx, (8 - g_q) * vecs_per_head, 128, unroll=1):
                r_z = Int32(g_q) + vi // Int32(vecs_per_head)
                c0_z = (vi - (r_z - Int32(g_q)) * Int32(vecs_per_head)) * Int32(8)
                zv = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                zv.fill(BFloat16(0.0))
                cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        (ptr_q + r_z * Int32(hd) + c0_z).toint(),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout(8),
                ).store(zv.load())

        task = first
        while task < Int32(num_tasks):
            item = task // Int32(s_uniform)
            split_idx = task - item * Int32(s_uniform)
            if split_idx < actual_s:
                b_i = item // Int32(self.kv_heads)
                h_i = item - b_i * Int32(self.kv_heads)
                nb_start = split_idx * bb + cutlass.min(split_idx, rb)
                nb_end = nb_start + bb + (Int32(1) if split_idx < rb else Int32(0))
                my_tail = has_tail if split_idx == Int32(0) else Int32(0)

                if q_in_smem == Int32(0):
                    for vi in cutlass.range(tidx, g_q * vecs_per_head, 128, unroll=1):
                        r = vi // Int32(vecs_per_head)
                        c0 = (vi - r * Int32(vecs_per_head)) * Int32(8)
                        q_off = (
                            Int64(task) * Int64(g_q * hd) + Int64(r) * Int64(hd) + Int64(c0)
                            if const_expr(q_per_task)
                            else Int64(b_i) * Int64(self.query_heads * hd)
                            + Int64(h_i * Int32(g_q) + r) * Int64(hd)
                            + Int64(c0)
                        )
                        qv = cute.make_tensor(
                            cute.make_ptr(
                                BFloat16,
                                (mQ_ptr + q_off).toint(),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout(8),
                        ).load()
                        cute.make_tensor(
                            cute.make_ptr(
                                BFloat16,
                                (ptr_q + r * Int32(hd) + c0).toint(),
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout(8),
                        ).store(qv)
                cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128)
                cute.autovec_copy(tQsQ, tQrQ)

                m0 = Float32(-1.0e30)
                m1 = Float32(-1.0e30)
                l0 = Float32(0.0)
                l1 = Float32(0.0)
                acc_O = cute.make_rmem_tensor(mma_pv.partition_shape_C((hd, 8)), Float32)
                acc_O.fill(Float32(0.0))
                acc_S = cute.make_rmem_tensor(tiled_mma_qk.partition_shape_C((64, 8)), Float32)

                for nb in cutlass.range(nb_start, nb_end, unroll=1):
                    pipe.consumer_wait(cs)
                    st_idx = cs.index
                    for ss in cutlass.range_constexpr(sub_steps):
                        sK_sub = cute.local_tile(sK[None, None, st_idx], (64, hd), (ss, 0))
                        tKsK = thr_qk.partition_A(sK_sub)
                        tKrK = tiled_mma_qk.make_fragment_A(tKsK)
                        tXsK = s2r_k.partition_S(sK_sub)
                        tXrK = s2r_k.retile(tKrK)

                        acc_S.fill(Float32(0.0))
                        for kd in cutlass.range_constexpr(cute.size(tKrK, mode=[2])):
                            cute.copy(s2r_k, tXsK[None, None, kd], tXrK[None, None, kd])
                            cute.gemm(
                                tiled_mma_qk, acc_S, tKrK[None, None, kd], tQrQ[None, None, kd], acc_S
                            )

                        k_base = nb * Int32(self.tile_n) + Int32(ss * 64) + warp_idx * Int32(16)
                        s00 = acc_S[0] * scale_log2
                        s01 = acc_S[1] * scale_log2
                        s10 = acc_S[2] * scale_log2
                        s11 = acc_S[3] * scale_log2
                        if k_base + Int32(15) >= tma_keys:
                            if k_base + g_l >= tma_keys:
                                s00 = Float32(-1.0e30)
                                s01 = Float32(-1.0e30)
                            if k_base + g_l + Int32(8) >= tma_keys:
                                s10 = Float32(-1.0e30)
                                s11 = Float32(-1.0e30)

                        bm0 = cute.arch.fmax(s00, s10)
                        bm1 = cute.arch.fmax(s01, s11)
                        bm0 = cute.arch.fmax(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=4))
                        bm0 = cute.arch.fmax(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=8))
                        bm0 = cute.arch.fmax(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=16))
                        bm1 = cute.arch.fmax(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=4))
                        bm1 = cute.arch.fmax(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=8))
                        bm1 = cute.arch.fmax(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=16))

                        m0_new = cute.arch.fmax(m0, bm0)
                        m1_new = cute.arch.fmax(m1, bm1)
                        sc0 = cute.math.exp2(m0 - m0_new, fastmath=True)
                        sc1 = cute.math.exp2(m1 - m1_new, fastmath=True)
                        p00 = cute.math.exp2(s00 - m0_new, fastmath=True)
                        p10 = cute.math.exp2(s10 - m0_new, fastmath=True)
                        p01 = cute.math.exp2(s01 - m1_new, fastmath=True)
                        p11 = cute.math.exp2(s11 - m1_new, fastmath=True)

                        bs0 = p00 + p10
                        bs1 = p01 + p11
                        bs0 = bs0 + cute.arch.shuffle_sync_bfly(bs0, offset=4)
                        bs0 = bs0 + cute.arch.shuffle_sync_bfly(bs0, offset=8)
                        bs0 = bs0 + cute.arch.shuffle_sync_bfly(bs0, offset=16)
                        bs1 = bs1 + cute.arch.shuffle_sync_bfly(bs1, offset=4)
                        bs1 = bs1 + cute.arch.shuffle_sync_bfly(bs1, offset=8)
                        bs1 = bs1 + cute.arch.shuffle_sync_bfly(bs1, offset=16)

                        l0 = l0 * sc0 + bs0
                        l1 = l1 * sc1 + bs1
                        m0 = m0_new
                        m1 = m1_new

                        for oi in cutlass.range_constexpr(cute.size(acc_O)):
                            if (oi % 2) == 0:
                                acc_O[oi] = acc_O[oi] * sc0
                            else:
                                acc_O[oi] = acc_O[oi] * sc1

                        sP[Int32(2) * t_l, g_l, warp_idx] = p00.to(BFloat16)
                        sP[Int32(2) * t_l + Int32(1), g_l, warp_idx] = p01.to(BFloat16)
                        sP[Int32(2) * t_l, g_l + Int32(8), warp_idx] = p10.to(BFloat16)
                        sP[Int32(2) * t_l + Int32(1), g_l + Int32(8), warp_idx] = p11.to(BFloat16)
                        cute.arch.sync_warp()
                        cute.copy(s2r_p, tXsP[None, None, 0], tXrP[None, None, 0])

                        sVt_w = cute.local_tile(
                            sVt[None, None, st_idx], (hd, 16), (0, Int32(ss * 4) + warp_idx)
                        )
                        tVsV = thr_pv.partition_A(sVt_w)
                        tVrV = mma_pv.make_fragment_A(tVsV)
                        tXsV = s2r_v.partition_S(sVt_w)
                        tXrV = s2r_v.retile(tVrV)
                        cute.copy(s2r_v, tXsV[None, None, 0], tXrV[None, None, 0])
                        cute.gemm(mma_pv, acc_O, tVrV, tPrP, acc_O)
                    pipe.consumer_release(cs)
                    cs.advance()

                if g_l == Int32(0):
                    sM[warp_idx, Int32(2) * t_l] = m0
                    sM[warp_idx, Int32(2) * t_l + Int32(1)] = m1
                    sL[warp_idx, Int32(2) * t_l] = l0
                    sL[warp_idx, Int32(2) * t_l + Int32(1)] = l1
                for mt in cutlass.range_constexpr(m_tiles):
                    d0 = Int32(mt * 16) + g_l
                    d1 = d0 + Int32(8)
                    sO[warp_idx, Int32(2) * t_l, d0] = acc_O[mt * 4 + 0]
                    sO[warp_idx, Int32(2) * t_l + Int32(1), d0] = acc_O[mt * 4 + 1]
                    sO[warp_idx, Int32(2) * t_l, d1] = acc_O[mt * 4 + 2]
                    sO[warp_idx, Int32(2) * t_l + Int32(1), d1] = acc_O[mt * 4 + 3]
                if my_tail != Int32(0):
                    if warp_idx == Int32(0):
                        if q_in_smem == Int32(0):
                            kv_tail_off = (
                                (Int64(b_i) * Int64(self.kv_heads) + Int64(h_i)) * Int64(self.capacity)
                                + Int64(write_pos)
                            ) * Int64(hd)
                            if lane < Int32(vecs_per_head):
                                d0_t = lane * Int32(8)
                                kv_k = cute.make_tensor(
                                    cute.make_ptr(
                                        BFloat16,
                                        (mK_ptr + kv_tail_off + Int64(d0_t)).toint(),
                                        cute.AddressSpace.gmem,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(8),
                                ).load()
                                kv_v = cute.make_tensor(
                                    cute.make_ptr(
                                        BFloat16,
                                        (mV_ptr + kv_tail_off + Int64(d0_t)).toint(),
                                        cute.AddressSpace.gmem,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(8),
                                ).load()
                                cute.make_tensor(
                                    cute.make_ptr(
                                        BFloat16,
                                        (ptr_tk + d0_t).toint(),
                                        cute.AddressSpace.smem,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(8),
                                ).store(kv_k)
                                cute.make_tensor(
                                    cute.make_ptr(
                                        BFloat16,
                                        (ptr_tv + d0_t).toint(),
                                        cute.AddressSpace.smem,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(8),
                                ).store(kv_v)
                            cute.arch.sync_warp()
                        for gh in cutlass.range_constexpr(g_q):
                            dot = Float32(0.0)
                            for d_i in cutlass.range(lane, hd, 32, unroll=1):
                                dot = dot + sQ[gh, d_i].to(Float32) * sTailK[d_i].to(Float32)
                            dot = cute.arch.warp_reduction_sum(dot)
                            if lane == Int32(0):
                                sTailS[gh] = dot * scale_log2
                cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128)
                if actual_s == Int32(1):
                    for vi in cutlass.range(tidx, g_q * vecs_per_head, 128, unroll=1):
                        gh = vi // Int32(vecs_per_head)
                        d0 = (vi - gh * Int32(vecs_per_head)) * Int32(8)
                        mg = cute.arch.fmax(
                            cute.arch.fmax(sM[0, gh], sM[1, gh]),
                            cute.arch.fmax(sM[2, gh], sM[3, gh]),
                        )
                        if my_tail != Int32(0):
                            mg = cute.arch.fmax(mg, sTailS[gh])
                        w0 = cute.math.exp2(sM[0, gh] - mg, fastmath=True)
                        w1 = cute.math.exp2(sM[1, gh] - mg, fastmath=True)
                        w2 = cute.math.exp2(sM[2, gh] - mg, fastmath=True)
                        w3 = cute.math.exp2(sM[3, gh] - mg, fastmath=True)
                        ltot = sL[0, gh] * w0 + sL[1, gh] * w1 + sL[2, gh] * w2 + sL[3, gh] * w3
                        w_tail = Float32(0.0)
                        if my_tail != Int32(0):
                            w_tail = cute.math.exp2(sTailS[gh] - mg, fastmath=True)
                            ltot = ltot + w_tail
                        inv_l = cute.arch.rcp_approx(ltot)
                        ov = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                        for j in cutlass.range_constexpr(8):
                            val = (
                                sO[0, gh, d0 + Int32(j)] * w0
                                + sO[1, gh, d0 + Int32(j)] * w1
                                + sO[2, gh, d0 + Int32(j)] * w2
                                + sO[3, gh, d0 + Int32(j)] * w3
                            )
                            if my_tail != Int32(0):
                                val = val + sTailV[d0 + Int32(j)].to(Float32) * w_tail
                            ov[j] = (val * inv_l).to(BFloat16)
                        cute.make_tensor(
                            cute.make_ptr(
                                BFloat16,
                                (
                                    mO_ptr
                                    + Int64(b_i) * Int64(self.query_heads * hd)
                                    + Int64(h_i * Int32(g_q) + gh) * Int64(hd)
                                    + Int64(d0)
                                ).toint(),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout(8),
                        ).store(ov.load())
                    if publish_base > Int32(0):
                        cute.arch.barrier(
                            barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128
                        )
                        if tidx == Int32(0):
                            for g_idx in cutlass.range_constexpr(g_q):
                                cute.arch.red(
                                    merge_counters.iterator
                                    + publish_base
                                    + b_i * Int32(self.query_heads)
                                    + h_i * Int32(g_q)
                                    + Int32(g_idx),
                                    Int32(1),
                                    op="add",
                                    dtype="s32",
                                    sem="release",
                                    scope="gpu",
                                )
                else:
                    for vi in cutlass.range(tidx, g_q * vecs_per_head, 128, unroll=1):
                        gh = vi // Int32(vecs_per_head)
                        d0 = (vi - gh * Int32(vecs_per_head)) * Int32(8)
                        mg = cute.arch.fmax(
                            cute.arch.fmax(sM[0, gh], sM[1, gh]),
                            cute.arch.fmax(sM[2, gh], sM[3, gh]),
                        )
                        if my_tail != Int32(0):
                            mg = cute.arch.fmax(mg, sTailS[gh])
                        w0 = cute.math.exp2(sM[0, gh] - mg, fastmath=True)
                        w1 = cute.math.exp2(sM[1, gh] - mg, fastmath=True)
                        w2 = cute.math.exp2(sM[2, gh] - mg, fastmath=True)
                        w3 = cute.math.exp2(sM[3, gh] - mg, fastmath=True)
                        ltot = sL[0, gh] * w0 + sL[1, gh] * w1 + sL[2, gh] * w2 + sL[3, gh] * w3
                        w_tail = Float32(0.0)
                        if my_tail != Int32(0):
                            w_tail = cute.math.exp2(sTailS[gh] - mg, fastmath=True)
                            ltot = ltot + w_tail
                        inv_l = cute.arch.rcp_approx(ltot) if ltot > Float32(0.0) else Float32(0.0)
                        if d0 == Int32(0):
                            lp_flat[task, gh] = (
                                mg + cute.math.log2(ltot, fastmath=True)
                                if ltot > Float32(0.0)
                                else Float32(-1.0e30)
                            )
                        ov_f = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        for j in cutlass.range_constexpr(8):
                            val = (
                                sO[0, gh, d0 + Int32(j)] * w0
                                + sO[1, gh, d0 + Int32(j)] * w1
                                + sO[2, gh, d0 + Int32(j)] * w2
                                + sO[3, gh, d0 + Int32(j)] * w3
                            )
                            if my_tail != Int32(0):
                                val = val + sTailV[d0 + Int32(j)].to(Float32) * w_tail
                            ov_f[j] = val * inv_l
                        po_off = (
                            Int64(task) * Int64(g_q * hd)
                            + Int64(gh) * Int64(hd)
                            + Int64(d0)
                        ) * Int64(4)
                        cute.make_tensor(
                            cute.make_ptr(
                                Float32,
                                part_o_address + po_off,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout(8),
                        ).store(ov_f.load())
                    cute.arch.barrier(
                        barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128
                    )
                    if tidx == Int32(0):
                        cnt_ptr = merge_counters.iterator + merge_base + item
                        prev = cute.arch.atomic_add(
                            cnt_ptr, Int32(1), sem="acq_rel", scope="gpu"
                        )
                        is_last = Int32(0)
                        if prev == actual_s - Int32(1):
                            is_last = Int32(1)
                            cute.arch.atomic_exch(cnt_ptr, Int32(0), sem="relaxed", scope="gpu")
                        flag_smem[0] = is_last
                    cute.arch.barrier(
                        barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128
                    )
                    if flag_smem[0] == Int32(1):
                        base_task = item * Int32(s_uniform)
                        for vi in cutlass.range(tidx, g_q * vecs_per_head, 128, unroll=1):
                            gh = vi // Int32(vecs_per_head)
                            d0 = (vi - gh * Int32(vecs_per_head)) * Int32(8)
                            max_lse = Float32(-1.0e30)
                            for s_i in cutlass.range(0, actual_s, unroll=1):
                                max_lse = cute.arch.fmax(max_lse, lp_flat[base_task + s_i, gh])
                            sum_exp = Float32(0.0)
                            acc_v = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                            acc_v.fill(Float32(0.0))
                            for s_i in cutlass.range(0, actual_s, unroll=1):
                                sb = base_task + s_i
                                w_s = cute.math.exp2(lp_flat[sb, gh] - max_lse, fastmath=True)
                                sum_exp = sum_exp + w_s
                                po_off = (
                                    Int64(sb) * Int64(g_q * hd)
                                    + Int64(gh) * Int64(hd)
                                    + Int64(d0)
                                ) * Int64(4)
                                pv = cute.make_tensor(
                                    cute.make_ptr(
                                        Float32,
                                        part_o_address + po_off,
                                        cute.AddressSpace.gmem,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(8),
                                ).load()
                                acc_v.store(acc_v.load() + pv * w_s)
                            inv_s = cute.arch.rcp_approx(sum_exp)
                            cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    (
                                        mO_ptr
                                        + Int64(b_i) * Int64(self.query_heads * hd)
                                        + Int64(h_i * Int32(g_q) + gh) * Int64(hd)
                                        + Int64(d0)
                                    ).toint(),
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout(8),
                            ).store((acc_v.load() * inv_s).to(BFloat16))
                        if publish_base > Int32(0):
                            cute.arch.barrier(
                                barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128
                            )
                            if tidx == Int32(0):
                                for g_idx in cutlass.range_constexpr(g_q):
                                    cute.arch.red(
                                        merge_counters.iterator
                                        + publish_base
                                        + b_i * Int32(self.query_heads)
                                        + h_i * Int32(g_q)
                                        + Int32(g_idx),
                                        Int32(1),
                                        op="add",
                                        dtype="s32",
                                        sem="release",
                                        scope="gpu",
                                    )
                cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128)
            task += stride
        if tidx == Int32(0):
            flag_t[self.flag_offset + 2] = cs.index
            flag_t[self.flag_offset + 3] = cs.phase

    @cute.jit
    def phase(
        self,
        prepared,
        q_address: Int64,
        o_address: Int64,
        k_address: Int64,
        v_address: Int64,
        keys: Int32,
        descriptors: Int64,
        shared: cute.Pointer,
        lent: cute.Pointer,
        block: Int32,
        workers: Int32,
        descriptors_ready: cutlass.Constexpr = False,
        shared_descriptors: cutlass.Constexpr = False,
        write_pos: Int32 = Int32(-1),
    ):
        """``run`` on caller memory: ``shared`` holds ``shared_bytes`` of the
        CTA's shared memory, ``lent`` (1024-aligned) ``kv_bytes``, and
        ``descriptors`` ``descriptor_bytes(workers)`` of global memory (or one
        shared 256-byte pair when ``shared_descriptors=True``)."""
        base = (shared.toint() + 1023) // 1024 * 1024
        smem_q = cute.make_ptr(BFloat16, base, cute.AddressSpace.smem, assumed_align=1024)
        smem_o = cute.make_ptr(
            BFloat16, base + self.q_bytes, cute.AddressSpace.smem, assumed_align=1024
        )
        smem_mbar = cute.make_ptr(
            Int64, base + self.q_bytes + self.o_bytes, cute.AddressSpace.smem, assumed_align=8
        )
        own = (
            (descriptors + 127) // 128 * 128
            if const_expr(shared_descriptors)
            else self._own_descriptors(descriptors, block)
        )
        if const_expr(self.swap_qk):
            self.run_swap_qk(
                prepared,
                q_address,
                o_address,
                k_address,
                v_address,
                keys,
                write_pos,
                own,
                smem_mbar,
                base,
                cute.recast_ptr(lent, dtype=BFloat16),
                block,
                workers,
                descriptors_ready,
            )
        else:
            self.run(
                prepared,
                q_address,
                o_address,
                k_address,
                v_address,
                keys,
                own,
                smem_mbar,
                smem_q,
                smem_o,
                cute.recast_ptr(lent, dtype=BFloat16),
                block,
                workers,
                descriptors_ready,
            )

    @cute.jit
    def run_swap_qk(
        self,
        prepared,
        q_address: Int64,
        o_address: Int64,
        k_address: Int64,
        v_address: Int64,
        keys: Int32,
        write_pos: Int32,
        descriptor_address: Int64,
        smem_mbar: cute.Pointer,
        smem_base: Int32,
        smem_kv: cute.Pointer,
        first: Int32,
        stride: Int32,
        descriptors_ready: cutlass.Constexpr = False,
    ):
        """Small-GQA (group <= 8) transposed warp-MMA decode path:
        WG1 warp 4 streams K/V blocks through a single fused TMA pipeline,
        WG0 warps 0..3 hold Q permanently in registers and compute
        ``S^T = K @ Q^T`` and ``O^T = V^T @ P^T`` via ``m16n8k16`` with zero
        inter-warp sync inside the KV loop. When ``write_pos == keys - 1``,
        TMA reads only ``0 .. keys - 2`` and the epilogue folds the newly
        written ``write_pos`` key directly from L1 in FP32."""
        tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V = prepared
        self._configure()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % Int32(32)

        desc_ptrs = cute.make_ptr(
            Int64, descriptor_address, cute.AddressSpace.gmem, assumed_align=128
        )
        desc_K = _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.generic)
        desc_V = _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.generic)
        if warp_idx == 4 and not descriptors_ready:
            _write_descriptor(
                tma_atom_K,
                self._kv(k_address),
                _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.gmem),
            )
            _write_descriptor(
                tma_atom_V,
                self._kv(v_address),
                _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.gmem),
            )
            cpasync.fence_tma_desc_release()

        tx_bytes = self.tma_copy_bytes["K"] + self.tma_copy_bytes["V"]
        pipe = pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
            tx_count=tx_bytes,
            barrier_storage=smem_mbar,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=INIT_BARRIER, number_of_threads=self.num_threads)

        sK = cute.make_tensor(
            cute.recast_ptr(smem_kv, self.sK_layout.inner, dtype=BFloat16), self.sK_layout.outer
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                smem_kv + cute.cosize(self.sK_layout), self.sV_layout.inner, dtype=BFloat16
            ),
            self.sV_layout.outer,
        )
        # Scratch inside the 2*q_bytes region (16 KiB for HD=64, 32 KiB for HD=128).
        hd = self.head_dim
        g_q = self.qhead_per_kvhead
        items = self.batch * self.kv_heads
        sub_steps = self.tile_n // 64
        m_tiles = hd // 16
        vecs_per_head = hd // 8

        ptr_q = cute.make_ptr(BFloat16, smem_base, cute.AddressSpace.smem, assumed_align=1024)
        ptr_m = cute.make_ptr(Float32, smem_base + 2048, cute.AddressSpace.smem, assumed_align=128)
        ptr_l = cute.make_ptr(Float32, smem_base + 2176, cute.AddressSpace.smem, assumed_align=128)
        ptr_tk = cute.make_ptr(BFloat16, smem_base + 2304, cute.AddressSpace.smem, assumed_align=128)
        ptr_tv = cute.make_ptr(BFloat16, smem_base + 2560, cute.AddressSpace.smem, assumed_align=128)
        ptr_ts = cute.make_ptr(Float32, smem_base + 2816, cute.AddressSpace.smem, assumed_align=128)
        ptr_o = cute.make_ptr(Float32, smem_base + 3072, cute.AddressSpace.smem, assumed_align=128)
        # Non-overlapping sP (1024 B) placed right after sO (8192 B for HD=64,
        # 16384 B for HD=128) — fits inside 2*q_bytes and avoids a pre-merge barrier!
        ptr_p = cute.make_ptr(
            BFloat16, smem_base + 3072 + 4 * 8 * hd * 4, cute.AddressSpace.smem, assumed_align=128
        )

        sQ = cute.make_tensor(ptr_q, cute.make_layout((8, hd), stride=(hd, 1)))
        sM = cute.make_tensor(ptr_m, cute.make_layout((4, 8), stride=(8, 1)))
        sL = cute.make_tensor(ptr_l, cute.make_layout((4, 8), stride=(8, 1)))
        sTailK = cute.make_tensor(ptr_tk, cute.make_layout(hd))
        sTailV = cute.make_tensor(ptr_tv, cute.make_layout(hd))
        sTailS = cute.make_tensor(ptr_ts, cute.make_layout(8))
        sO = cute.make_tensor(ptr_o, cute.make_layout((4, 8, hd), stride=(8 * hd, hd, 1)))

        has_tail = Int32(1) if (write_pos >= Int32(0) and write_pos == keys - Int32(1)) else Int32(0)
        tma_keys = keys - has_tail
        n_blocks = (tma_keys + Int32(self.tile_n) - Int32(1)) // Int32(self.tile_n)
        scale_log2 = Float32(self.softmax_scale * 1.4426950408889634)

        if warp_idx == Int32(4):
            cpasync.fence_tma_desc_acquire(desc_K)
            cpasync.fence_tma_desc_acquire(desc_V)
            ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
            item = first
            while item < Int32(items):
                b_i = item // Int32(self.kv_heads)
                h_i = item - b_i * Int32(self.kv_heads)
                gK = cute.local_tile(
                    tma_tensor_K[None, None, h_i, b_i], (self.tile_n, hd), (None, 0)
                )
                gV = cute.local_tile(
                    tma_tensor_V[None, None, h_i, b_i], (self.tile_n, hd), (None, 0)
                )
                cK = copy_utils.tma_get_block_copy_fn(
                    tma_atom_K, src_tensor=gK, dst_tensor=sK, tma_desc_ptr=desc_K
                )
                cV = copy_utils.tma_get_block_copy_fn(
                    tma_atom_V, src_tensor=gV, dst_tensor=sV, tma_desc_ptr=desc_V
                )
                for nb in cutlass.range(0, n_blocks, unroll=1):
                    pipe.producer_acquire(ps)
                    bar = pipe.producer_get_barrier(ps)
                    cK(nb, ps.index, tma_bar_ptr=bar)
                    cV(nb, ps.index, tma_bar_ptr=bar)
                    pipe.producer_commit(ps)
                    ps.advance()
                item += stride
            pipe.producer_tail(ps)

        if warp_idx < Int32(4):
            mma_op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
            tiled_mma_qk = cute.make_tiled_mma(mma_op, cute.make_layout((4, 1, 1)))
            thr_qk = tiled_mma_qk.get_slice(tidx)
            ld_k_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
            s2r_k = cute.make_tiled_copy_A(ld_k_atom, tiled_mma_qk).get_slice(tidx)

            tQsQ = thr_qk.partition_B(sQ)
            tQrQ = tiled_mma_qk.make_fragment_B(tQsQ)

            mma_pv = cute.make_tiled_mma(mma_op, cute.make_layout((1, 1, 1)))
            thr_pv = mma_pv.get_slice(lane)
            sVt = layout_utils.transpose_view(sV)
            ld_v_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), BFloat16)
            s2r_v = cute.make_tiled_copy_A(ld_v_atom, mma_pv).get_slice(lane)

            sP = cute.make_tensor(
                ptr_p,
                cute.make_layout((8, 16, 4), stride=(16, 1, 128)),
            )
            ld_p_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), BFloat16)
            s2r_p = cute.make_tiled_copy_B(ld_p_atom, mma_pv).get_slice(lane)
            tPsP = thr_pv.partition_B(sP[None, None, warp_idx])
            tPrP = mma_pv.make_fragment_B(tPsP)
            tXsP = s2r_p.partition_S(sP[None, None, warp_idx])
            tXrP = s2r_p.retile(tPrP)

            mQ_ptr = cute.make_ptr(BFloat16, q_address, cute.AddressSpace.gmem, assumed_align=16)
            mO_ptr = cute.make_ptr(BFloat16, o_address, cute.AddressSpace.gmem, assumed_align=16)
            mK_ptr = cute.make_ptr(BFloat16, k_address, cute.AddressSpace.gmem, assumed_align=16)
            mV_ptr = cute.make_ptr(BFloat16, v_address, cute.AddressSpace.gmem, assumed_align=16)

            cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
            g_l = lane // Int32(4)
            t_l = lane % Int32(4)

            item = first
            while item < Int32(items):
                b_i = item // Int32(self.kv_heads)
                h_i = item - b_i * Int32(self.kv_heads)
                for vi in cutlass.range(tidx, 8 * vecs_per_head, 128, unroll=1):
                    r = vi // Int32(vecs_per_head)
                    c0 = (vi - r * Int32(vecs_per_head)) * Int32(8)
                    if r < Int32(g_q):
                        qv = cute.make_tensor(
                            cute.make_ptr(
                                BFloat16,
                                (
                                    mQ_ptr
                                    + Int64(b_i) * Int64(self.query_heads * hd)
                                    + Int64(h_i * Int32(g_q) + r) * Int64(hd)
                                    + Int64(c0)
                                ).toint(),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout(8),
                        ).load()
                        cute.make_tensor(
                            cute.make_ptr(
                                BFloat16,
                                (ptr_q + r * Int32(hd) + c0).toint(),
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout(8),
                        ).store(qv)
                    else:
                        zv = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                        zv.fill(BFloat16(0.0))
                        cute.make_tensor(
                            cute.make_ptr(
                                BFloat16,
                                (ptr_q + r * Int32(hd) + c0).toint(),
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            cute.make_layout(8),
                        ).store(zv.load())
                cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128)
                cute.autovec_copy(tQsQ, tQrQ)

                m0 = Float32(-1.0e30)
                m1 = Float32(-1.0e30)
                l0 = Float32(0.0)
                l1 = Float32(0.0)
                acc_O = cute.make_rmem_tensor(mma_pv.partition_shape_C((hd, 8)), Float32)
                acc_O.fill(Float32(0.0))
                acc_S = cute.make_rmem_tensor(tiled_mma_qk.partition_shape_C((64, 8)), Float32)

                for nb in cutlass.range(0, n_blocks, unroll=1):
                    pipe.consumer_wait(cs)
                    st_idx = cs.index
                    for ss in cutlass.range_constexpr(sub_steps):
                        sK_sub = cute.local_tile(sK[None, None, st_idx], (64, hd), (ss, 0))
                        tKsK = thr_qk.partition_A(sK_sub)
                        tKrK = tiled_mma_qk.make_fragment_A(tKsK)
                        tXsK = s2r_k.partition_S(sK_sub)
                        tXrK = s2r_k.retile(tKrK)

                        acc_S.fill(Float32(0.0))
                        for kd in cutlass.range_constexpr(cute.size(tKrK, mode=[2])):
                            cute.copy(s2r_k, tXsK[None, None, kd], tXrK[None, None, kd])
                            cute.gemm(
                                tiled_mma_qk, acc_S, tKrK[None, None, kd], tQrQ[None, None, kd], acc_S
                            )

                        k_base = nb * Int32(self.tile_n) + Int32(ss * 64) + warp_idx * Int32(16)
                        s00 = acc_S[0] * scale_log2
                        s01 = acc_S[1] * scale_log2
                        s10 = acc_S[2] * scale_log2
                        s11 = acc_S[3] * scale_log2
                        if k_base + Int32(15) >= tma_keys:
                            if k_base + g_l >= tma_keys:
                                s00 = Float32(-1.0e30)
                                s01 = Float32(-1.0e30)
                            if k_base + g_l + Int32(8) >= tma_keys:
                                s10 = Float32(-1.0e30)
                                s11 = Float32(-1.0e30)

                        bm0 = cute.arch.fmax(s00, s10)
                        bm1 = cute.arch.fmax(s01, s11)
                        bm0 = cute.arch.fmax(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=4))
                        bm0 = cute.arch.fmax(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=8))
                        bm0 = cute.arch.fmax(bm0, cute.arch.shuffle_sync_bfly(bm0, offset=16))
                        bm1 = cute.arch.fmax(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=4))
                        bm1 = cute.arch.fmax(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=8))
                        bm1 = cute.arch.fmax(bm1, cute.arch.shuffle_sync_bfly(bm1, offset=16))

                        m0_new = cute.arch.fmax(m0, bm0)
                        m1_new = cute.arch.fmax(m1, bm1)
                        sc0 = cute.math.exp2(m0 - m0_new, fastmath=True)
                        sc1 = cute.math.exp2(m1 - m1_new, fastmath=True)
                        p00 = cute.math.exp2(s00 - m0_new, fastmath=True)
                        p10 = cute.math.exp2(s10 - m0_new, fastmath=True)
                        p01 = cute.math.exp2(s01 - m1_new, fastmath=True)
                        p11 = cute.math.exp2(s11 - m1_new, fastmath=True)

                        bs0 = p00 + p10
                        bs1 = p01 + p11
                        bs0 = bs0 + cute.arch.shuffle_sync_bfly(bs0, offset=4)
                        bs0 = bs0 + cute.arch.shuffle_sync_bfly(bs0, offset=8)
                        bs0 = bs0 + cute.arch.shuffle_sync_bfly(bs0, offset=16)
                        bs1 = bs1 + cute.arch.shuffle_sync_bfly(bs1, offset=4)
                        bs1 = bs1 + cute.arch.shuffle_sync_bfly(bs1, offset=8)
                        bs1 = bs1 + cute.arch.shuffle_sync_bfly(bs1, offset=16)

                        l0 = l0 * sc0 + bs0
                        l1 = l1 * sc1 + bs1
                        m0 = m0_new
                        m1 = m1_new

                        for oi in cutlass.range_constexpr(cute.size(acc_O)):
                            if (oi % 2) == 0:
                                acc_O[oi] = acc_O[oi] * sc0
                            else:
                                acc_O[oi] = acc_O[oi] * sc1

                        sP[Int32(2) * t_l, g_l, warp_idx] = p00.to(BFloat16)
                        sP[Int32(2) * t_l + Int32(1), g_l, warp_idx] = p01.to(BFloat16)
                        sP[Int32(2) * t_l, g_l + Int32(8), warp_idx] = p10.to(BFloat16)
                        sP[Int32(2) * t_l + Int32(1), g_l + Int32(8), warp_idx] = p11.to(BFloat16)
                        cute.arch.sync_warp()
                        cute.copy(s2r_p, tXsP[None, None, 0], tXrP[None, None, 0])

                        sVt_w = cute.local_tile(
                            sVt[None, None, st_idx], (hd, 16), (0, Int32(ss * 4) + warp_idx)
                        )
                        tVsV = thr_pv.partition_A(sVt_w)
                        tVrV = mma_pv.make_fragment_A(tVsV)
                        tXsV = s2r_v.partition_S(sVt_w)
                        tXrV = s2r_v.retile(tVrV)
                        cute.copy(s2r_v, tXsV[None, None, 0], tXrV[None, None, 0])
                        cute.gemm(mma_pv, acc_O, tVrV, tPrP, acc_O)
                    pipe.consumer_release(cs)
                    cs.advance()

                if g_l == Int32(0):
                    sM[warp_idx, Int32(2) * t_l] = m0
                    sM[warp_idx, Int32(2) * t_l + Int32(1)] = m1
                    sL[warp_idx, Int32(2) * t_l] = l0
                    sL[warp_idx, Int32(2) * t_l + Int32(1)] = l1
                for mt in cutlass.range_constexpr(m_tiles):
                    d0 = Int32(mt * 16) + g_l
                    d1 = d0 + Int32(8)
                    sO[warp_idx, Int32(2) * t_l, d0] = acc_O[mt * 4 + 0]
                    sO[warp_idx, Int32(2) * t_l + Int32(1), d0] = acc_O[mt * 4 + 1]
                    sO[warp_idx, Int32(2) * t_l, d1] = acc_O[mt * 4 + 2]
                    sO[warp_idx, Int32(2) * t_l + Int32(1), d1] = acc_O[mt * 4 + 3]
                if has_tail != Int32(0):
                    if warp_idx == Int32(0):
                        kv_tail_off = (
                            (Int64(b_i) * Int64(self.kv_heads) + Int64(h_i)) * Int64(self.capacity)
                            + Int64(write_pos)
                        ) * Int64(hd)
                        if lane < Int32(vecs_per_head):
                            d0_t = lane * Int32(8)
                            kv_k = cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    (mK_ptr + kv_tail_off + Int64(d0_t)).toint(),
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout(8),
                            ).load()
                            kv_v = cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    (mV_ptr + kv_tail_off + Int64(d0_t)).toint(),
                                    cute.AddressSpace.gmem,
                                    assumed_align=16,
                                ),
                                cute.make_layout(8),
                            ).load()
                            cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    (ptr_tk + d0_t).toint(),
                                    cute.AddressSpace.smem,
                                    assumed_align=16,
                                ),
                                cute.make_layout(8),
                            ).store(kv_k)
                            cute.make_tensor(
                                cute.make_ptr(
                                    BFloat16,
                                    (ptr_tv + d0_t).toint(),
                                    cute.AddressSpace.smem,
                                    assumed_align=16,
                                ),
                                cute.make_layout(8),
                            ).store(kv_v)
                        cute.arch.sync_warp()
                        for gh in cutlass.range_constexpr(g_q):
                            dot = Float32(0.0)
                            for d_i in cutlass.range(lane, hd, 32, unroll=1):
                                dot = dot + sQ[gh, d_i].to(Float32) * sTailK[d_i].to(Float32)
                            dot = cute.arch.warp_reduction_sum(dot)
                            if lane == Int32(0):
                                sTailS[gh] = dot * scale_log2
                cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128)
                for vi in cutlass.range(tidx, g_q * vecs_per_head, 128, unroll=1):
                    gh = vi // Int32(vecs_per_head)
                    d0 = (vi - gh * Int32(vecs_per_head)) * Int32(8)
                    mg = cute.arch.fmax(
                        cute.arch.fmax(sM[0, gh], sM[1, gh]),
                        cute.arch.fmax(sM[2, gh], sM[3, gh]),
                    )
                    if has_tail != Int32(0):
                        mg = cute.arch.fmax(mg, sTailS[gh])
                    w0 = cute.math.exp2(sM[0, gh] - mg, fastmath=True)
                    w1 = cute.math.exp2(sM[1, gh] - mg, fastmath=True)
                    w2 = cute.math.exp2(sM[2, gh] - mg, fastmath=True)
                    w3 = cute.math.exp2(sM[3, gh] - mg, fastmath=True)
                    ltot = sL[0, gh] * w0 + sL[1, gh] * w1 + sL[2, gh] * w2 + sL[3, gh] * w3
                    w_tail = Float32(0.0)
                    if has_tail != Int32(0):
                        w_tail = cute.math.exp2(sTailS[gh] - mg, fastmath=True)
                        ltot = ltot + w_tail
                    inv_l = cute.arch.rcp_approx(ltot)
                    ov = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                    for j in cutlass.range_constexpr(8):
                        val = (
                            sO[0, gh, d0 + Int32(j)] * w0
                            + sO[1, gh, d0 + Int32(j)] * w1
                            + sO[2, gh, d0 + Int32(j)] * w2
                            + sO[3, gh, d0 + Int32(j)] * w3
                        )
                        if has_tail != Int32(0):
                            val = val + sTailV[d0 + Int32(j)].to(Float32) * w_tail
                        ov[j] = (val * inv_l).to(BFloat16)
                    cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            (
                                mO_ptr
                                + Int64(b_i) * Int64(self.query_heads * hd)
                                + Int64(h_i * Int32(g_q) + gh) * Int64(hd)
                                + Int64(d0)
                            ).toint(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout(8),
                    ).store(ov.load())
                cute.arch.barrier(barrier_id=int(NamedBarrierFwd.Epilogue), number_of_threads=128)
                item += stride

    def _own_descriptors(self, descriptors, block):
        return (descriptors + 127) // 128 * 128 + Int64(block) * DESCRIPTOR_BYTES

    @cute.jit
    def phase_descriptors(
        self, prepared, k_address: Int64, v_address: Int64, descriptors: Int64, block: Int32
    ):
        """Write this CTA's K/V descriptors for ``phase(...,
        descriptors_ready=True)`` ahead of it (warp 0; any warp may call), so
        the writes and their release fence overlap the caller's work."""
        tma_atom_K, _, tma_atom_V, _ = prepared
        self._configure()
        desc_ptrs = cute.make_ptr(
            Int64, self._own_descriptors(descriptors, block), cute.AddressSpace.gmem, assumed_align=128
        )
        if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 0:
            _write_descriptor(
                tma_atom_K,
                self._kv(k_address),
                _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.gmem),
            )
            _write_descriptor(
                tma_atom_V,
                self._kv(v_address),
                _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.gmem),
            )
            cpasync.fence_tma_desc_release()

    @cute.jit
    def run(
        self,
        prepared,
        q_address: Int64,
        o_address: Int64,
        k_address: Int64,
        v_address: Int64,
        keys: Int32,
        descriptor_address: Int64,
        smem_mbar: cute.Pointer,
        smem_q: cute.Pointer,
        smem_o: cute.Pointer,
        smem_kv: cute.Pointer,
        first: Int32,
        stride: Int32,
        descriptors_ready: cutlass.Constexpr = False,
    ):
        """One phase of decode attention on the 256 body threads: warpgroup 0
        computes (MMA + softmax + epilogue, matching QuackGemmSm90's role
        contract), warpgroup 1 loads (TMA K/V + cp.async Q). ``q_address``/
        ``o_address`` hold Q and O as (batch, 1, query_heads, head_dim) BF16;
        every batch row sees its first ``keys`` cached keys;
        ``descriptor_address`` is this CTA's 128-aligned DESCRIPTOR_BYTES of
        global scratch."""
        tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V = prepared
        self._configure()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()

        # This layer's K and V descriptors, from the templates.
        desc_ptrs = cute.make_ptr(
            Int64, descriptor_address, cute.AddressSpace.gmem, assumed_align=128
        )
        # Descriptor writes take global pointers; TMA copies take generic ones.
        desc_K = _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.generic)
        desc_V = _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.generic)
        if warp_idx == 4 and not descriptors_ready:
            _write_descriptor(
                tma_atom_K,
                self._kv(k_address),
                _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.gmem),
            )
            _write_descriptor(
                tma_atom_V,
                self._kv(v_address),
                _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.gmem),
            )
            cpasync.fence_tma_desc_release()

        # Pipelines on the lent mbarriers (upstream ``kernel``).
        group = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
        mma_warps = group(self.num_mma_threads // cute.arch.WARP_SIZE)
        pipeline_q = pipeline_custom.PipelineCpAsync.create(
            barrier_storage=smem_mbar,
            num_stages=1,
            producer_group=group(self.num_threads_per_warp_group),
            consumer_group=mma_warps,
            defer_sync=True,
            elect_one_release=True,
            syncwarp_before_release=False,
        )
        pipeline_k = pipeline_custom.PipelineTmaAsync.create(
            barrier_storage=smem_mbar + 2,
            num_stages=self.num_stages,
            producer_group=group(1),
            consumer_group=mma_warps,
            tx_count=self.tma_copy_bytes["K"],
            defer_sync=True,
        )
        pipeline_v = pipeline_custom.PipelineTmaAsync.create(
            barrier_storage=smem_mbar + 2 + 2 * self.num_stages,
            num_stages=self.num_stages,
            producer_group=group(1),
            consumer_group=mma_warps,
            tx_count=self.tma_copy_bytes["V"],
            defer_sync=True,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=INIT_BARRIER, number_of_threads=self.num_threads)

        sQ = cute.make_tensor(
            cute.recast_ptr(smem_q, self.sQ_layout.inner, dtype=BFloat16), self.sQ_layout.outer
        )
        sO = cute.make_tensor(
            cute.recast_ptr(smem_o, self.sO_layout.inner, dtype=BFloat16), self.sO_layout.outer
        )
        sK = cute.make_tensor(
            cute.recast_ptr(smem_kv, self.sK_layout.inner, dtype=BFloat16), self.sK_layout.outer
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                smem_kv + cute.cosize(self.sK_layout), self.sV_layout.inner, dtype=BFloat16
            ),
            self.sV_layout.outer,
        )
        sVt = layout_utils.transpose_view(sV)

        q_transpose = [1, 3, 2, 0]
        mQ = pack_gqa_layout(
            layout_utils.select(self._bf16(q_address, self._q_layout()), q_transpose),
            self.qhead_per_kvhead,
            self.kv_heads,
            head_idx=2,
        )
        mO = pack_gqa_layout(
            layout_utils.select(self._bf16(o_address, self._q_layout()), q_transpose),
            self.qhead_per_kvhead,
            self.kv_heads,
            head_idx=2,
        )
        block_info = BlockInfo(
            self.tile_m,
            self.tile_n,
            False,
            False,
            False,
            None,
            None,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead,
        )
        SeqlenInfoCls = partial(
            SeqlenInfoQK.create,
            seqlen_q_static=mQ.shape[0][1],
            seqlen_k_static=keys,
            mCuSeqlensQ=None,
            mCuSeqlensK=None,
            mSeqUsedQ=None,
            mSeqUsedK=None,
        )
        AttentionMaskCls = partial(
            AttentionMask,
            self.tile_m,
            self.tile_n,
            window_size_left=None,
            window_size_right=None,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead,
        )
        params = MegakernelItemScheduler.Params(
            Int32(self.kv_heads), Int32(self.batch * self.kv_heads), first, stride
        )
        TileSchedulerCls = partial(MegakernelItemScheduler.create, params)
        softmax_scale_log2, softmax_scale = fa_utils.compute_softmax_scale_log2(
            Float32(self.softmax_scale), None
        )

        if warp_idx >= 4:
            if warp_idx == 4:
                cpasync.fence_tma_desc_acquire(desc_K)
                cpasync.fence_tma_desc_acquire(desc_V)
            self.load(
                mQ,
                tma_tensor_K,
                tma_tensor_V,
                sQ,
                sK,
                sV,
                tma_atom_K,
                tma_atom_V,
                desc_K,
                desc_V,
                pipeline_k,
                pipeline_v,
                pipeline_q,
                block_info,
                SeqlenInfoCls,
                TileSchedulerCls,
            )
        else:
            tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()
            self.mma(
                tiled_mma_qk,
                tiled_mma_pv,
                mO,
                None,
                sQ,
                sK,
                sVt,
                None,
                sO,
                None,
                pipeline_k,
                pipeline_v,
                pipeline_q,
                self.gmem_tiled_copy_O,
                None,
                tidx,
                softmax_scale_log2,
                softmax_scale,
                block_info,
                SeqlenInfoCls,
                AttentionMaskCls,
                TileSchedulerCls,
                None,
            )

    @cute.jit
    def load(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        tma_atom_K: cute.CopyAtom,
        tma_atom_V: cute.CopyAtom,
        desc_K,
        desc_V,
        pipeline_k,
        pipeline_v,
        pipeline_q,
        block_info: BlockInfo,
        SeqlenInfoCls,
        TileSchedulerCls,
    ):
        """Upstream ``FlashAttentionForwardSm90.load`` for non-paged TMA K/V
        with intra-warpgroup overlap and a cp.async PackGQA Q, the K/V copies
        naming this layer's descriptors. Runs on warpgroup 1 (warps 4-7); all
        four producer warps load Q, warp 4 alone issues K/V."""
        warp_idx_in_wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        tidx, _, _ = cute.arch.thread_idx()
        wg_tidx = tidx - self.num_threads_per_warp_group
        is_kv_load_warp = warp_idx_in_wg == 0
        q_producer_phase = Int32(1)
        kv_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_stages
        )
        pack_gqa = PackGQA(self.tile_m, self.tile_hdim, self.check_hdim_oob, self.qhead_per_kvhead)
        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx
            seqlen = SeqlenInfoCls(batch_idx)
            mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
            mK_cur = seqlen.offset_batch_K(mK, batch_idx, dim=3)[None, None, head_idx]
            mV_cur = seqlen.offset_batch_K(mV, batch_idx, dim=3)[None, None, head_idx]
            gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (None, 0))
            gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdimv), (None, 0))
            load_K, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_K, 0, cute.make_layout(1), gK, sK, tma_desc_ptr=desc_K
            )
            load_K = copy_utils.tma_producer_copy_fn(load_K, pipeline_k)
            load_V, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_V, 0, cute.make_layout(1), gV, sV, tma_desc_ptr=desc_V
            )
            load_V = copy_utils.tma_producer_copy_fn(load_V, pipeline_v)

            n_block_min, n_block_max = block_info.get_n_block_min_max(
                seqlen, m_block, split_idx, Int32(1)
            )
            n_block = n_block_max - 1
            if is_kv_load_warp:
                pipeline_k.producer_acquire(kv_producer_state)
                load_K(src_idx=n_block, producer_state=kv_producer_state)
                pipeline_k.producer_commit(kv_producer_state)
            pipeline_q.producer_acquire_w_index_phase(0, q_producer_phase)
            pack_gqa.load_Q(mQ_cur, sQ, self.gmem_tiled_copy_Q, wg_tidx, m_block, seqlen.seqlen_q)
            cute.arch.cp_async_commit_group()
            pipeline_q.producer_commit_w_index(0)
            q_producer_phase ^= 1
            if is_kv_load_warp:
                for i in cutlass.range(n_block_max - 1 - n_block_min, unroll=1):
                    n_block_prev = n_block_max - i - 1
                    n_block = n_block_prev - 1
                    kv_producer_state_prev = kv_producer_state.clone()
                    kv_producer_state.advance()
                    pipeline_k.producer_acquire(kv_producer_state)
                    load_K(src_idx=n_block, producer_state=kv_producer_state)
                    pipeline_k.producer_commit(kv_producer_state)
                    pipeline_v.producer_acquire(kv_producer_state_prev)
                    load_V(src_idx=n_block_prev, producer_state=kv_producer_state_prev)
                    pipeline_v.producer_commit(kv_producer_state_prev)
                pipeline_v.producer_acquire(kv_producer_state)
                load_V(src_idx=n_block_min, producer_state=kv_producer_state)
                pipeline_v.producer_commit(kv_producer_state)
                kv_producer_state.advance()
            tile_scheduler.prefetch_next_work()
            tile_scheduler.advance_to_next_work()
            work_tile = tile_scheduler.get_current_work()
        if is_kv_load_warp:
            pipeline_v.producer_tail(kv_producer_state)

    @cute.jit
    def phase_split(
        self,
        prepared,
        q_address: Int64,
        o_address: Int64,
        part_o_address: Int64,
        part_lse_address: Int64,
        keys: Int32,
        descriptors: Int64,
        shared: cute.Pointer,
        lent: cute.Pointer,
        merge_counters: cute.Tensor,
        merge_base: Int32,
        permit_counters: cute.Tensor,
        permit_base: Int32,
        first: Int32,
        stride: Int32,
        split_cfg: cutlass.Constexpr,
        publish_base: Int32 = Int32(0),
        q_per_task: cutlass.Constexpr = False,
        need_permit: cutlass.Constexpr = True,
        shared_descriptors: cutlass.Constexpr = True,
    ):
        """Prologue-hoisted dynamic-keys Split-KV / Hybrid DP+Tail-Split-KV
        phase using closed-form task decoding and self-cleaning atomic last-
        arriver LSE combine (bit-deterministic fixed loop s=0..actual_s-1)."""
        dp_items, num_tasks, c_lo, q_lo, c_hi, q_hi, partial_slots = split_cfg
        base = (shared.toint() + 1023) // 1024 * 1024
        smem_q = cute.make_ptr(BFloat16, base, cute.AddressSpace.smem, assumed_align=1024)
        smem_o = cute.make_ptr(
            BFloat16, base + self.q_bytes, cute.AddressSpace.smem, assumed_align=1024
        )
        smem_mbar = cute.make_ptr(
            Int64, base + self.q_bytes + self.o_bytes, cute.AddressSpace.smem, assumed_align=8
        )
        smem_kv = cute.recast_ptr(lent, dtype=BFloat16)

        tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V = prepared
        self._configure()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()

        own = (
            (descriptors + 127) // 128 * 128
            if const_expr(shared_descriptors)
            else self._own_descriptors(descriptors, first)
        )
        desc_ptrs = cute.make_ptr(Int64, own, cute.AddressSpace.gmem, assumed_align=128)
        desc_K = _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.generic)
        desc_V = _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.generic)

        group = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
        mma_warps = group(self.num_mma_threads // cute.arch.WARP_SIZE)
        pipeline_q = pipeline_custom.PipelineCpAsync.create(
            barrier_storage=smem_mbar,
            num_stages=1,
            producer_group=group(self.num_threads_per_warp_group),
            consumer_group=mma_warps,
            defer_sync=True,
            elect_one_release=True,
            syncwarp_before_release=False,
        )
        pipeline_k = pipeline_custom.PipelineTmaAsync.create(
            barrier_storage=smem_mbar + 2,
            num_stages=self.num_stages,
            producer_group=group(1),
            consumer_group=mma_warps,
            tx_count=self.tma_copy_bytes["K"],
            defer_sync=True,
        )
        pipeline_v = pipeline_custom.PipelineTmaAsync.create(
            barrier_storage=smem_mbar + 2 + 2 * self.num_stages,
            num_stages=self.num_stages,
            producer_group=group(1),
            consumer_group=mma_warps,
            tx_count=self.tma_copy_bytes["V"],
            defer_sync=True,
        )
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier(barrier_id=INIT_BARRIER, number_of_threads=self.num_threads)

        sQ = cute.make_tensor(
            cute.recast_ptr(smem_q, self.sQ_layout.inner, dtype=BFloat16), self.sQ_layout.outer
        )
        sO = cute.make_tensor(
            cute.recast_ptr(smem_o, self.sO_layout.inner, dtype=BFloat16), self.sO_layout.outer
        )
        sK = cute.make_tensor(
            cute.recast_ptr(smem_kv, self.sK_layout.inner, dtype=BFloat16), self.sK_layout.outer
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                smem_kv + cute.cosize(self.sK_layout), self.sV_layout.inner, dtype=BFloat16
            ),
            self.sV_layout.outer,
        )
        sVt = layout_utils.transpose_view(sV)

        g_q = self.qhead_per_kvhead
        q_transpose = [1, 3, 2, 0]
        if const_expr(q_per_task):
            q_task_layout = cute.make_layout(
                (num_tasks, 1, g_q, self.head_dim),
                stride=(g_q * self.head_dim, g_q * self.head_dim, self.head_dim, 1),
            )
            mQ = pack_gqa_layout(
                layout_utils.select(self._bf16(q_address, q_task_layout), q_transpose),
                g_q,
                1,
                head_idx=2,
            )
        else:
            mQ = pack_gqa_layout(
                layout_utils.select(self._bf16(q_address, self._q_layout()), q_transpose),
                g_q,
                self.kv_heads,
                head_idx=2,
            )
        mO = pack_gqa_layout(
            layout_utils.select(self._bf16(o_address, self._q_layout()), q_transpose),
            g_q,
            self.kv_heads,
            head_idx=2,
        )
        part_o_layout = cute.make_layout(
            (partial_slots, 1, g_q, self.head_dim),
            stride=(g_q * self.head_dim, g_q * self.head_dim, self.head_dim, 1),
        )
        mO_part = pack_gqa_layout(
            layout_utils.select(self._bf16(part_o_address, part_o_layout), q_transpose),
            g_q,
            1,
            head_idx=2,
        )
        mLSE_part = cute.make_tensor(
            cute.make_ptr(Float32, part_lse_address, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout(((g_q, 1), 1, partial_slots + 1), stride=((1, g_q), g_q, g_q)),
        )
        softmax_scale_log2, softmax_scale = fa_utils.compute_softmax_scale_log2(
            Float32(self.softmax_scale), None
        )

        if warp_idx >= 4:
            if warp_idx == 4:
                cpasync.fence_tma_desc_acquire(desc_K)
                cpasync.fence_tma_desc_acquire(desc_V)
            self._load_split(
                mQ,
                tma_tensor_K,
                tma_tensor_V,
                sQ,
                sK,
                sV,
                tma_atom_K,
                tma_atom_V,
                desc_K,
                desc_V,
                pipeline_k,
                pipeline_v,
                pipeline_q,
                keys,
                permit_counters,
                permit_base,
                first,
                stride,
                dp_items,
                num_tasks,
                c_lo,
                q_lo,
                c_hi,
                q_hi,
                q_per_task,
                need_permit,
            )
        else:
            tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()
            self._mma_split(
                tiled_mma_qk,
                tiled_mma_pv,
                mO,
                mO_part,
                mLSE_part,
                o_address,
                part_o_address,
                part_lse_address,
                sQ,
                sK,
                sVt,
                sO,
                pipeline_k,
                pipeline_v,
                pipeline_q,
                tidx,
                softmax_scale_log2,
                softmax_scale,
                keys,
                merge_counters,
                merge_base,
                permit_counters,
                permit_base,
                first,
                stride,
                dp_items,
                num_tasks,
                c_lo,
                q_lo,
                c_hi,
                q_hi,
                partial_slots,
                publish_base,
                need_permit,
            )

    @cute.jit
    def _load_split(
        self,
        mQ,
        mK,
        mV,
        sQ,
        sK,
        sV,
        tma_atom_K,
        tma_atom_V,
        desc_K,
        desc_V,
        pipeline_k,
        pipeline_v,
        pipeline_q,
        keys: Int32,
        permit_counters: cute.Tensor,
        permit_base: Int32,
        first: Int32,
        stride: Int32,
        dp_items: cutlass.Constexpr,
        num_tasks: cutlass.Constexpr,
        c_lo: cutlass.Constexpr,
        q_lo: cutlass.Constexpr,
        c_hi: cutlass.Constexpr,
        q_hi: cutlass.Constexpr,
        q_per_task: cutlass.Constexpr = False,
        need_permit: cutlass.Constexpr = True,
    ):
        warp_idx_in_wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        tidx, _, _ = cute.arch.thread_idx()
        wg_tidx = tidx - self.num_threads_per_warp_group
        is_kv_load_warp = warp_idx_in_wg == 0
        q_producer_phase = Int32(1)
        kv_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_stages
        )
        pack_gqa = PackGQA(self.tile_m, self.tile_hdim, self.check_hdim_oob, self.qhead_per_kvhead)
        task = first
        while task < Int32(num_tasks):
            (
                real_b,
                head_idx,
                n_min,
                n_max,
                _split_idx,
                _actual_s,
                merge_idx,
                _part_slot,
                _first_part_slot,
                is_split,
            ) = _decode_split_task(
                task, keys, self.tile_n, self.kv_heads, dp_items, c_lo, q_lo, c_hi, q_hi
            )
            if n_min < n_max:
                if const_expr(need_permit):
                    if is_split != Int32(0):
                        if wg_tidx == Int32(0):
                            p_ptr = permit_counters.iterator + permit_base + merge_idx
                            while (
                                cute.arch.load(p_ptr, Int32, sem="acquire", scope="gpu") <= Int32(0)
                            ):
                                pass
                        cute.arch.barrier(barrier_id=PERMIT_BARRIER, number_of_threads=128)
                        if is_kv_load_warp:
                            cute.arch.fence_proxy("async.global")
                mQ_cur = (
                    mQ[None, None, Int32(0), task]
                    if const_expr(q_per_task)
                    else mQ[None, None, head_idx, real_b]
                )
                mK_cur = mK[None, None, head_idx, real_b]
                mV_cur = mV[None, None, head_idx, real_b]
                gK = cute.local_tile(mK_cur, (self.tile_n, self.tile_hdim), (None, 0))
                gV = cute.local_tile(mV_cur, (self.tile_n, self.tile_hdimv), (None, 0))
                load_K, _, _ = copy_utils.tma_get_copy_fn(
                    tma_atom_K, 0, cute.make_layout(1), gK, sK, tma_desc_ptr=desc_K
                )
                load_K = copy_utils.tma_producer_copy_fn(load_K, pipeline_k)
                load_V, _, _ = copy_utils.tma_get_copy_fn(
                    tma_atom_V, 0, cute.make_layout(1), gV, sV, tma_desc_ptr=desc_V
                )
                load_V = copy_utils.tma_producer_copy_fn(load_V, pipeline_v)

                n_block = n_max - Int32(1)
                if is_kv_load_warp:
                    pipeline_k.producer_acquire(kv_producer_state)
                    load_K(src_idx=n_block, producer_state=kv_producer_state)
                    pipeline_k.producer_commit(kv_producer_state)
                pipeline_q.producer_acquire_w_index_phase(0, q_producer_phase)
                pack_gqa.load_Q(mQ_cur, sQ, self.gmem_tiled_copy_Q, wg_tidx, Int32(0), Int32(1))
                cute.arch.cp_async_commit_group()
                pipeline_q.producer_commit_w_index(0)
                q_producer_phase ^= Int32(1)
                if is_kv_load_warp:
                    for i in cutlass.range(n_max - Int32(1) - n_min, unroll=1):
                        n_prev = n_max - i - Int32(1)
                        n_cur = n_prev - Int32(1)
                        kv_prev = kv_producer_state.clone()
                        kv_producer_state.advance()
                        pipeline_k.producer_acquire(kv_producer_state)
                        load_K(src_idx=n_cur, producer_state=kv_producer_state)
                        pipeline_k.producer_commit(kv_producer_state)
                        pipeline_v.producer_acquire(kv_prev)
                        load_V(src_idx=n_prev, producer_state=kv_prev)
                        pipeline_v.producer_commit(kv_prev)
                    pipeline_v.producer_acquire(kv_producer_state)
                    load_V(src_idx=n_min, producer_state=kv_producer_state)
                    pipeline_v.producer_commit(kv_producer_state)
                    kv_producer_state.advance()
            task += stride
        if is_kv_load_warp:
            pipeline_v.producer_tail(kv_producer_state)

    @cute.jit
    def _mma_split(
        self,
        tiled_mma_qk,
        tiled_mma_pv,
        mO,
        mO_part,
        mLSE_part,
        o_address: Int64,
        part_o_address: Int64,
        part_lse_address: Int64,
        sQ,
        sK,
        sVt,
        sO,
        pipeline_k,
        pipeline_v,
        pipeline_q,
        tidx: Int32,
        softmax_scale_log2,
        softmax_scale,
        keys: Int32,
        merge_counters: cute.Tensor,
        merge_base: Int32,
        permit_counters: cute.Tensor,
        permit_base: Int32,
        first: Int32,
        stride: Int32,
        dp_items: cutlass.Constexpr,
        num_tasks: cutlass.Constexpr,
        c_lo: cutlass.Constexpr,
        q_lo: cutlass.Constexpr,
        c_hi: cutlass.Constexpr,
        q_hi: cutlass.Constexpr,
        partial_slots: cutlass.Constexpr,
        publish_base: Int32 = Int32(0),
        need_permit: cutlass.Constexpr = True,
    ):
        from types import SimpleNamespace

        thr_mma_qk = tiled_mma_qk.get_slice(tidx)
        wg_mma_qk = tiled_mma_qk.get_slice(0)
        wg_mma_pv = tiled_mma_pv.get_slice(0)
        _, tSrQ, tSrK = sm90_utils.partition_fragment_ABC(
            wg_mma_qk, (self.tile_m, self.tile_n, self.tile_hdim), sQ, sK
        )
        mma_qk_fn = partial(
            sm90_utils.gemm_zero_init, tiled_mma_qk, (self.tile_m, self.tile_n), tSrQ, tSrK
        )
        acc_O, tOrP, tOrVt = sm90_utils.partition_fragment_ABC(
            wg_mma_pv, (self.tile_m, self.tile_hdimv, self.tile_n), None, sVt
        )
        mma_pv_fn = partial(sm90_utils.gemm_w_idx, tiled_mma_pv, acc_O, tOrP, tOrVt)
        smem_copy_params = SimpleNamespace(smem_thr_copy_P=None, tPsP=None)
        self.mma_init()

        q_consumer_phase = Int32(0)
        kv_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_stages
        )
        softmax = Softmax.create(
            softmax_scale_log2,
            num_rows=acc_O.shape[0][0] * acc_O.shape[1],
            softmax_scale=softmax_scale,
        )
        AttentionMaskCls = partial(
            AttentionMask,
            self.tile_m,
            self.tile_n,
            window_size_left=None,
            window_size_right=None,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead,
        )
        lane = tidx % Int32(32)
        warp_in_mma = tidx // Int32(32)
        task = first
        while task < Int32(num_tasks):
            (
                real_b,
                head_idx,
                n_min,
                n_max,
                _split_idx,
                actual_s,
                merge_idx,
                part_slot,
                first_part_slot,
                is_split,
            ) = _decode_split_task(
                task, keys, self.tile_n, self.kv_heads, dp_items, c_lo, q_lo, c_hi, q_hi
            )
            if n_min < n_max:
                slice_end_keys = cutlass.min(keys, n_max * Int32(self.tile_n))
                seqlen = SeqlenInfoQK.create(
                    batch_idx=real_b,
                    seqlen_q_static=mO.shape[0][1],
                    seqlen_k_static=slice_end_keys,
                    mCuSeqlensQ=None,
                    mCuSeqlensK=None,
                    mSeqUsedQ=None,
                    mSeqUsedK=None,
                )
                mask = AttentionMaskCls(seqlen)
                mask_fn = partial(
                    mask.apply_mask,
                    batch_idx=real_b,
                    head_idx=head_idx,
                    m_block=Int32(0),
                    thr_mma=thr_mma_qk,
                    mask_causal=False,
                    mask_local=False,
                    aux_data=None,
                )
                pipeline_q.consumer_wait_w_index_phase(0, q_consumer_phase)
                q_consumer_phase ^= Int32(1)
                kv_consumer_state = self.first_half_block_overlap(
                    n_block=n_max - Int32(1),
                    mma_qk_fn=mma_qk_fn,
                    kv_consumer_state=kv_consumer_state,
                    pipeline_k=pipeline_k,
                    tOrP=tOrP,
                    smem_copy_params=smem_copy_params,
                    softmax=softmax,
                    seqlen=seqlen,
                    scores_scale=None,
                    acc_O=acc_O,
                    mask_fn=partial(mask_fn, mask_mod=None),
                    score_mod_fn=None,
                    is_first_block=True,
                )
                O_should_acc = False
                for n_tile in cutlass.range(n_max - Int32(1) - n_min, unroll=1):
                    kv_consumer_state = self.mma_one_n_block_intrawg_overlap(
                        kv_consumer_state,
                        n_block=n_max - Int32(2) - n_tile,
                        mma_qk_fn=mma_qk_fn,
                        mma_pv_fn=partial(mma_pv_fn, zero_init=not O_should_acc),
                        pipeline_k=pipeline_k,
                        pipeline_v=pipeline_v,
                        acc_O=acc_O,
                        tOrP=tOrP,
                        smem_copy_params=smem_copy_params,
                        softmax=softmax,
                        seqlen=seqlen,
                    )
                    O_should_acc = True
                pipeline_q.consumer_release_w_index(0)
                kv_consumer_state = self.last_half_block_overlap(
                    kv_consumer_state=kv_consumer_state,
                    pipeline_v=pipeline_v,
                    mma_pv_fn=mma_pv_fn,
                    zero_init=not O_should_acc,
                    scores_scale=None,
                    softmax=softmax,
                    acc_O=acc_O,
                )
                row_scale = softmax.finalize(sink_val=None)
                softmax.rescale_O(acc_O, row_scale)
                # Unified single-epilogue path: both DP tasks (actual_s==1 -> o_address)
                # and split tasks (actual_s>1 -> part_o_address) share the exact same
                # (slots, 1, g_q, head_dim) PackGQA layout, avoiding duplicate epilogue
                # codegen and register pressure.
                g_q = self.qhead_per_kvhead
                is_direct = Int32(1) if (const_expr(dp_items > 0) and actual_s == Int32(1)) else Int32(0)
                dst_o_addr = o_address if is_direct == Int32(1) else part_o_address
                dst_lse_addr = (
                    (part_lse_address + Int64(partial_slots * g_q * 4))
                    if is_direct == Int32(1)
                    else part_lse_address
                )
                dst_slot = (real_b * Int32(self.kv_heads) + head_idx) if is_direct == Int32(1) else part_slot
                dst_slots_cap = max(self.batch * self.kv_heads, partial_slots)
                dst_o_layout = cute.make_layout(
                    (dst_slots_cap, 1, g_q, self.head_dim),
                    stride=(g_q * self.head_dim, g_q * self.head_dim, self.head_dim, 1),
                )
                mO_dst = pack_gqa_layout(
                    layout_utils.select(self._bf16(dst_o_addr, dst_o_layout), [1, 3, 2, 0]),
                    g_q,
                    1,
                    head_idx=2,
                )
                mLSE_dst = cute.make_tensor(
                    cute.make_ptr(Float32, dst_lse_addr, cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout(((g_q, 1), 1, dst_slots_cap), stride=((1, g_q), g_q, g_q)),
                )
                dst_seqlen = SeqlenInfoQK.create(
                    batch_idx=dst_slot,
                    seqlen_q_static=mO_dst.shape[0][1],
                    seqlen_k_static=keys,
                    mCuSeqlensQ=None,
                    mCuSeqlensK=None,
                    mSeqUsedQ=None,
                    mSeqUsedK=None,
                )
                self.epilogue(
                    acc_O,
                    softmax.row_sum,
                    mO_dst,
                    mLSE_dst,
                    sO,
                    dst_seqlen,
                    self.gmem_tiled_copy_O,
                    None,
                    tiled_mma_pv,
                    tidx,
                    Int32(0),
                    Int32(0),
                    dst_slot,
                )
                if is_direct == Int32(1):
                    if const_expr(need_permit):
                        if is_split != Int32(0) and tidx == Int32(0):
                            cute.arch.atomic_exch(
                                permit_counters.iterator + permit_base + merge_idx,
                                Int32(0),
                                sem="relaxed",
                                scope="gpu",
                            )
                    if publish_base > Int32(0):
                        cute.arch.barrier(
                            barrier_id=int(NamedBarrierFwd.Epilogue),
                            number_of_threads=self.num_epilogue_threads,
                        )
                        if tidx == Int32(0):
                            for g_idx in cutlass.range_constexpr(self.qhead_per_kvhead):
                                cute.arch.red(
                                    merge_counters.iterator
                                    + publish_base
                                    + real_b * Int32(self.query_heads)
                                    + head_idx * Int32(self.qhead_per_kvhead)
                                    + Int32(g_idx),
                                    Int32(1),
                                    op="add",
                                    dtype="s32",
                                    sem="release",
                                    scope="gpu",
                                )
                else:
                    cute.arch.barrier(
                        barrier_id=int(NamedBarrierFwd.Epilogue),
                        number_of_threads=self.num_epilogue_threads,
                    )
                    is_last = Int32(0)
                    flag_smem = cute.make_tensor(
                        cute.recast_ptr(sO.iterator, dtype=Int32), cute.make_layout(1)
                    )
                    if tidx == Int32(0):
                        if actual_s == Int32(1):
                            is_last = Int32(1)
                        else:
                            cnt_ptr = merge_counters.iterator + merge_base + merge_idx
                            prev = cute.arch.atomic_add(
                                cnt_ptr, Int32(1), sem="acq_rel", scope="gpu"
                            )
                            if prev == actual_s - Int32(1):
                                is_last = Int32(1)
                                cute.arch.atomic_exch(cnt_ptr, Int32(0), sem="relaxed", scope="gpu")
                                if const_expr(need_permit):
                                    cute.arch.atomic_exch(
                                        permit_counters.iterator + permit_base + merge_idx,
                                        Int32(0),
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                        flag_smem[0] = is_last
                    cute.arch.barrier(
                        barrier_id=int(NamedBarrierFwd.Epilogue),
                        number_of_threads=self.num_epilogue_threads,
                    )
                    if flag_smem[0] == Int32(1):
                        g_q = self.qhead_per_kvhead
                        d0 = lane * Int32(8)
                        lp_flat = cute.make_tensor(
                            cute.make_ptr(
                                Float32,
                                part_lse_address,
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout((partial_slots, g_q), stride=(g_q, 1)),
                        )
                        if d0 < Int32(self.head_dim):
                            for g_idx in cutlass.range(
                                warp_in_mma, self.qhead_per_kvhead, 4, unroll=1
                            ):
                                qh = head_idx * Int32(self.qhead_per_kvhead) + g_idx
                                max_lse = Float32(-1.0e30)
                                for s in cutlass.range(0, actual_s, unroll=1):
                                    max_lse = cute.arch.fmax(
                                        max_lse, lp_flat[first_part_slot + s, g_idx]
                                    )
                                sum_exp = Float32(0.0)
                                acc_vec = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                acc_vec.fill(Float32(0.0))
                                for s in cutlass.range(0, actual_s, unroll=1):
                                    sb = first_part_slot + s
                                    w = cute.math.exp(
                                        lp_flat[sb, g_idx] - max_lse, fastmath=True
                                    )
                                    sum_exp += w
                                    op_off = (
                                        Int64(sb) * Int64(g_q * self.head_dim)
                                        + Int64(g_idx) * Int64(self.head_dim)
                                        + Int64(d0)
                                    ) * Int64(2)
                                    pv = cute.make_tensor(
                                        cute.make_ptr(
                                            BFloat16,
                                            part_o_address + op_off,
                                            cute.AddressSpace.gmem,
                                            assumed_align=16,
                                        ),
                                        cute.make_layout(8),
                                    ).load().to(Float32)
                                    acc_vec.store(acc_vec.load() + pv * w)
                                inv_s = Float32(1.0) / sum_exp
                                o_off = (
                                    Int64(real_b) * Int64(self.query_heads * self.head_dim)
                                    + Int64(qh) * Int64(self.head_dim)
                                    + Int64(d0)
                                ) * Int64(2)
                                cute.make_tensor(
                                    cute.make_ptr(
                                        BFloat16,
                                        o_address + o_off,
                                        cute.AddressSpace.gmem,
                                        assumed_align=16,
                                    ),
                                    cute.make_layout(8),
                                ).store((acc_vec.load() * inv_s).to(BFloat16))
                        if publish_base > Int32(0):
                            cute.arch.barrier(
                                barrier_id=int(NamedBarrierFwd.Epilogue),
                                number_of_threads=self.num_epilogue_threads,
                            )
                            if tidx == Int32(0):
                                for g_idx in cutlass.range_constexpr(self.qhead_per_kvhead):
                                    cute.arch.red(
                                        merge_counters.iterator
                                        + publish_base
                                        + real_b * Int32(self.query_heads)
                                        + head_idx * Int32(self.qhead_per_kvhead)
                                        + Int32(g_idx),
                                        Int32(1),
                                        op="add",
                                        dtype="s32",
                                        sem="release",
                                        scope="gpu",
                                    )
            task += stride
