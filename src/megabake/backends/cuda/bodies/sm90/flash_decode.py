"""FlashAttention's CuTe-DSL Hopper forward kernel as a MegaBake decode body.

Subclasses ``flash_attn.cute.flash_fwd_sm90.FlashAttentionForwardSm90`` (from
``flash-attn-4``) and replaces its whole-kernel shell so decode attention runs
as a cooperative megakernel phase with persistent mbarriers, cached TMA
descriptors, and an optional transposed warp-MMA ``swap_qk`` mainloop for
narrow GQA groups (``1 <= g_q <= 8``, ``head_dim in {64, 128, 256}``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import ceil
from types import SimpleNamespace
from typing import Any

import cutlass
from cutlass import BFloat16, Float32, Int32, Int64, const_expr, cute, pipeline
from cutlass.cute.nvgpu import cpasync
from cutlass.tensor_utils import LayoutEnum, TensorMapManager, TensorMapUpdateMode
from flash_attn.cute import pipeline as pipeline_custom
from flash_attn.cute import utils as fa_utils
from flash_attn.cute.block_info import BlockInfo
from flash_attn.cute.config import Sm90Registers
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

from ...runtime.primitives import (
    PERSISTENT_MAX_FLAGS as FLASH_MAX_FLAGS,
)
from ...runtime.primitives import (
    PERSISTENT_MAX_MBARRIERS as FLASH_MAX_MBARRIERS,
)
from ...runtime.primitives import (
    mbarrier_arrive_expect_tx,
    mbarrier_init_raw,
    mbarrier_wait_parity,
    pack_p_bfrag_i32x2,
    split_arrive_is_last,
    split_reset_counter,
    warp_wait_at_least,
)
from .flash_plan import FlashDecodeChoice, split_decode_plan, swap_qk_smem_layout

_ZERO_I32 = Int32(0)
_NEG1_I32 = Int32(-1)

# Two 128-byte tensormaps (K and V) per CTA.
DESCRIPTOR_BYTES = 2 * 128
_TENSORMAPS = TensorMapManager(TensorMapUpdateMode.GMEM, 128)
# Named barriers: 0 (CTA sync), 1-6 (FlashAttention), 7 (producer start),
# 8 (pipeline init), 9 (split-item pre-pass permit).
INIT_BARRIER = 8
PERMIT_BARRIER = 9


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
    choice_cls: type[Any] | None = None,
) -> tuple[Any, ...]:
    """Enumerate all legal ``FlashDecodeChoice`` realizations purely from
    hardware SMEM capacity, block counts, and grid width."""
    from .flash_attention import FLASH_MAX_TILE_N, FLASH_MIN_TILE_N, FLASH_STAGE_COUNTS

    if choice_cls is None:
        try:
            from .gemm import FlashDecodeChoice as _Choice
        except ImportError:
            _Choice = FlashDecodeChoice
        choice_cls = _Choice

    keys = max(1, int(valid_keys if valid_keys is not None else capacity))
    items = batch * kv_heads
    choices: list[Any] = []
    seen: set[Any] = set()

    def add(choice: Any) -> None:
        if choice not in seen:
            seen.add(choice)
            choices.append(choice)

    def widest(stages: int) -> int:
        tile = min(FLASH_MAX_TILE_N, lent_bytes // (2 * stages * head_dim * 2)) // 16 * 16
        return tile if tile >= FLASH_MIN_TILE_N else 0

    if allow_non_flash and keys <= FLASH_MIN_TILE_N:
        add(choice_cls(use_flash=False))

    w2 = widest(2)
    if w2 < FLASH_MIN_TILE_N:
        return tuple(choices) or (choice_cls(use_flash=False),)

    # Unsplit DP (mode 0).
    if head_dim in (64, 128):
        for stages in FLASH_STAGE_COUNTS:
            wt = widest(stages)
            if wt >= FLASH_MIN_TILE_N:
                add(choice_cls(True, wt, stages, 0, 1, 1, 0, 0))
            for tile_n in (128, 64):
                if wt >= tile_n:
                    add(choice_cls(True, tile_n, stages, 0, 1, 1, 0, 0))

    # Narrow-GQA swap_qk mode (1 <= g_q <= 8, head_dim in {64, 128, 256}).
    group = (
        query_heads // kv_heads
        if (query_heads > 0 and kv_heads > 0 and query_heads % kv_heads == 0)
        else 0
    )
    if 0 < group <= 8 and head_dim in (64, 128, 256):
        sq_tile_ns = (64,) if head_dim == 256 else (128, 64)
        for stages in (4, 3, 2):
            wt = widest(stages)
            for tile_n in sq_tile_ns:
                if wt >= tile_n:
                    add(choice_cls(True, tile_n, stages, 0, 1, 1, 0, 0, swap_qk=True))
        if items < workers and items >= 1 and keys >= 256:
            for tile_n in sq_tile_ns:
                sq_stages = next((st for st in (4, 3, 2) if widest(st) >= tile_n), 0)
                if sq_stages < 2:
                    continue
                max_blocks = max(1, ceil(keys / tile_n))
                max_s = min(workers // items, max_blocks)
                s_cands = [s for s in (2, 4, 5, 8, 12, 16) if 2 <= s <= max_s]
                if max_s >= 2 and max_s not in s_cands:
                    s_cands.append(max_s)
                for s in s_cands:
                    add(choice_cls(True, tile_n, sq_stages, 1, s, s, items, 0, swap_qk=True))

    if head_dim in (64, 128) and items < workers and items >= 1:
        for tile_n in (128, 64):
            if tile_n > w2:
                continue
            max_blocks = max(1, ceil(keys / tile_n))
            max_s = min(workers // items, max_blocks)
            for s in range(2, max_s + 1):
                add(choice_cls(True, tile_n, 2, 1, s, s, items, 0))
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
                q_u = min(max_split, q_base)
                if q_u >= 2 and tail_items * q_u <= workers:
                    add(choice_cls(True, tile_n, 2, 2, q_u, q_u, tail_items, 0))
                q_lo = min(max_split, q_base)
                q_hi = min(max_split, q_base + 1)
                if q_hi > q_lo:
                    c_hi = min(tail_items, (workers - tail_items * q_lo) // (q_hi - q_lo))
                    c_lo = tail_items - c_hi
                    if c_hi > 0 and c_lo * q_lo + c_hi * q_hi <= workers:
                        add(choice_cls(True, tile_n, 2, 2, q_lo, q_hi, c_lo, c_hi))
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
    """Analytical ``DeviceTree`` time estimate for a ``FlashDecodeChoice``."""
    workers = tree.workers
    items = batch * kv_heads
    kv_bytes_per_key = head_dim * 2 * 2
    attn_rates = tree.body("attention_decode")
    fixed_s = attn_rates.get("item_fixed_s", 1.2e-6)
    latency_s = tree.mechanism().latency_s
    group = max(1, query_heads // kv_heads)

    if not choice.use_flash:
        from ...planning.costmodel import attention_item_seconds

        waves = ceil(items / workers)
        item_s = attention_item_seconds(
            tree, keys=valid_keys, chunks=1, heads=group, head_dim=head_dim
        )
        t_attn = waves * item_s + attn_rates.get("pass_s", 0.0)
        if co_consumer_bytes > 0:
            free = max(1, workers - items)
            t_cons = co_consumer_bytes / tree.read_bandwidth(
                free if co_consumer_free_fits else workers
            )
            return max(t_attn, t_cons) if co_consumer_free_fits else t_attn + t_cons
        return t_attn

    tile_n = max(64, choice.tile_n or 128)
    is_swap_qk = bool(getattr(choice, "swap_qk", False))
    stage_s = (
        0.0
        if is_swap_qk
        else max(0, choice.num_stages - 2) * tree.body("flash_decode").get("stage_s", 0.0)
    )
    eff_fixed = fixed_s * (0.5 if is_swap_qk else 1.0)
    eff_keys = max(1, valid_keys - 1) if (is_swap_qk and valid_keys > 1) else valid_keys
    iter_s = (0.15 if is_swap_qk else 0.25) * latency_s
    if choice.split_mode == 0:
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
            t_cons_c = (
                co_consumer_bytes / max(1.0, free * share_bw) + tree.sync.counter_round_trip_s
            )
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
    """Map task index -> ``(real_b, head_idx, n_min, n_max, split_idx,
    actual_s, merge_idx, part_slot, first_part_slot, is_split_item)``."""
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
def _merge_swap_qk_warps(
    sM,
    sL,
    sTailS,
    ptr_o,
    ptr_tv,
    gh: Int32,
    d0: Int32,
    my_tail: Int32,
    n_cw: cutlass.Constexpr,
    g_q: cutlass.Constexpr,
    hd: cutlass.Constexpr,
):
    """Merge ``n_cw`` per-warp softmax statistics and 8-element SMEM ``sO``
    vectors (plus optional tail K/V row) for one ``(gh, d0..d0+7)`` slice."""
    mg = sM[0, gh]
    for w in cutlass.range_constexpr(1, n_cw):
        mg = cute.arch.fmax(mg, sM[w, gh])
    if my_tail != Int32(0):
        mg = cute.arch.fmax(mg, sTailS[gh])
    ltot = Float32(0.0)
    acc = cute.make_rmem_tensor(cute.make_layout(8), Float32)
    acc.fill(Float32(0.0))
    for w in cutlass.range_constexpr(n_cw):
        ww = cute.math.exp2(sM[w, gh] - mg, fastmath=True)
        ltot = ltot + sL[w, gh] * ww
        vo = cute.make_tensor(
            cute.make_ptr(
                Float32,
                (ptr_o + (Int32(w * g_q) + gh) * Int32(hd) + d0).toint(),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout(8),
        ).load()
        acc.store(acc.load() + vo * ww)
    if my_tail != Int32(0):
        wt = cute.math.exp2(sTailS[gh] - mg, fastmath=True)
        ltot = ltot + wt
        tv = (
            cute.make_tensor(
                cute.make_ptr(
                    BFloat16,
                    (ptr_tv + d0).toint(),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout(8),
            )
            .load()
            .to(Float32)
        )
        acc.store(acc.load() + tv * wt)
    return mg, ltot, acc


@cute.jit
def _bf16_vec8(address, space):
    return cute.make_tensor(
        cute.make_ptr(BFloat16, address, space, assumed_align=16), cute.make_layout(8)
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
    work split: a CTA takes items ``first, first + stride, ...``."""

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
        for obj, n_items in zip([self.params, self._tile_idx], self._values_pos, strict=True):
            obj_list.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return MegakernelItemScheduler(*obj_list, loc=self._loc)


class FlashDecodeSm90(FlashAttentionForwardSm90):
    """One-token GQA decode over a static KV cache ``(batch, kv_heads,
    capacity, head_dim)``, BF16, ``head_dim`` in ``{64, 128, 256}``."""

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
        if not (swap_qk and group <= 8):
            assert 64 % group == 0, "PackGQA needs the query heads of a KV head in one M tile"
        super().__init__(
            BFloat16,
            head_dim,
            head_dim,
            group,
            is_causal=False,
            is_local=False,
            pack_gqa=(64 % group == 0),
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

    @property
    def q_bytes(self) -> int:
        return self.tile_m * self.tile_hdim * 2

    @property
    def o_bytes(self) -> int:
        return self.tile_m * self.tile_hdimv * 2

    @property
    def kv_bytes(self) -> int:
        return 2 * self.num_stages * self.tile_n * self.tile_hdim * 2

    @property
    def mbarrier_count(self) -> int:
        return 2 + 4 * self.num_stages

    @property
    def activation_elements(self) -> int:
        return self.batch * self.query_heads * self.head_dim

    def _q_layout(self):
        h, d = self.query_heads, self.head_dim
        return cute.make_layout((self.batch, 1, h, d), stride=(h * d, h * d, d, 1))

    def _kv_layout(self):
        c, h, d = self.capacity, self.kv_heads, self.head_dim
        return cute.make_layout((self.batch, c, h, d), stride=(h * c * d, d, c * d, 1))

    def _kv(self, address):
        return layout_utils.select(self._bf16(address, self._kv_layout()), [1, 3, 2, 0])

    def _bf16(self, address, layout):
        return cute.make_tensor(
            cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem, assumed_align=16), layout
        )

    def _own_descriptors(self, descriptors, block):
        return (descriptors + 127) // 128 * 128 + Int64(block) * DESCRIPTOR_BYTES

    def _smem_pointers(self, shared: cute.Pointer):
        """1024B-aligned ``(smem_q, smem_o, smem_mbar)`` pointers for WGMMA paths."""
        base = (shared.toint() + 1023) // 1024 * 1024
        smem_q = cute.make_ptr(BFloat16, base, cute.AddressSpace.smem, assumed_align=1024)
        smem_o = cute.make_ptr(
            BFloat16, base + self.q_bytes, cute.AddressSpace.smem, assumed_align=1024
        )
        smem_mbar = cute.make_ptr(
            Int64, base + self.q_bytes + self.o_bytes, cute.AddressSpace.smem, assumed_align=8
        )
        return smem_q, smem_o, smem_mbar

    def _descriptor_ptrs(
        self, descriptors: Int64, block: Int32, shared_descriptors: cutlass.Constexpr
    ):
        """Aligned base pointer and generic K/V tensormap pointers."""
        own = (
            (descriptors + 127) // 128 * 128
            if const_expr(shared_descriptors)
            else self._own_descriptors(descriptors, block)
        )
        desc_ptrs = cute.make_ptr(Int64, own, cute.AddressSpace.gmem, assumed_align=128)
        desc_K = _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.generic)
        desc_V = _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.generic)
        return desc_ptrs, desc_K, desc_V

    @cute.jit
    def _write_kv_descriptors(self, tma_atom_K, tma_atom_V, k_address, v_address, desc_ptrs):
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
    def _kv_smem_tensors(self, lent: cute.Pointer):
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
        return sK, sV

    @cute.jit
    def _kv_tma_copy_fns(
        self, tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V, sK, sV, desc_K, desc_V, h_i, b_i
    ):
        gK = cute.local_tile(
            tma_tensor_K[None, None, h_i, b_i], (self.tile_n, self.head_dim), (None, 0)
        )
        gV = cute.local_tile(
            tma_tensor_V[None, None, h_i, b_i], (self.tile_n, self.head_dim), (None, 0)
        )
        cK = copy_utils.tma_get_block_copy_fn(
            tma_atom_K, src_tensor=gK, dst_tensor=sK, tma_desc_ptr=desc_K
        )
        cV = copy_utils.tma_get_block_copy_fn(
            tma_atom_V, src_tensor=gV, dst_tensor=sV, tma_desc_ptr=desc_V
        )
        return cK, cV

    @cute.jit
    def _prefetch_kv_stages(
        self, cK, cV, nb_start: Int32, nb_end: Int32, cs_idx: Int32, mbar_ptr, full_base: Int32, tx_bytes: int
    ):
        for pf in cutlass.range_constexpr(self.num_stages):
            if nb_start + Int32(pf) < nb_end:
                slot_pf = (cs_idx + Int32(pf)) % Int32(self.num_stages)
                bar = mbar_ptr + slot_pf
                with cute.arch.elect_one():
                    mbarrier_arrive_expect_tx(full_base + slot_pf * Int32(8), Int32(tx_bytes))
                cK(nb_start + Int32(pf), slot_pf, tma_bar_ptr=bar)
                cV(nb_start + Int32(pf), slot_pf, tma_bar_ptr=bar)

    @cute.jit
    def _publish_kv_head(self, merge_counters, publish_base: Int32, b_i: Int32, h_i: Int32):
        cute.arch.red(
            merge_counters.iterator + publish_base + b_i * Int32(self.kv_heads) + h_i,
            Int32(1),
            op="add",
            dtype="s32",
            sem="release",
            scope="gpu",
        )

    def _configure(self):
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
        """Build K/V TMA templates encoded against ``template_address``."""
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

    @staticmethod
    def swap_qk_smem_layout(
        head_dim: int, group_size: int, *, n_cw: int | None = None
    ) -> dict[str, int]:
        return swap_qk_smem_layout(head_dim, group_size, n_cw=n_cw)

    @property
    def shared_bytes(self) -> int:
        return self.shared_bytes_for(
            self.head_dim,
            self.num_stages,
            swap_qk=self.swap_qk,
            group_size=self.qhead_per_kvhead,
            n_cw=8 if (self.tile_n % 128 == 0 and self.head_dim < 256) else 4,
        )

    @staticmethod
    def shared_bytes_for(
        head_dim: int,
        num_stages: int = 2,
        *,
        swap_qk: bool = False,
        group_size: int = 8,
        n_cw: int | None = None,
    ) -> int:
        if swap_qk:
            lay = FlashDecodeSm90.swap_qk_smem_layout(head_dim, group_size, n_cw=n_cw)
            return 1023 + lay["total_bytes"]
        tile = 64 * head_dim * 2
        return 1023 + 2 * tile + 8 * (2 + 4 * num_stages)

    def descriptor_bytes(self, workers: int) -> int:
        return 128 + workers * DESCRIPTOR_BYTES

    @cute.jit
    def init_persistent_mbar(self, storage):
        """Initialize this ``swap_qk`` variant's persistent full-stage TMA
        mbarriers and saved consumer ``(index, phase)`` state once in the
        kernel prologue."""
        self._configure()
        if const_expr(
            self.swap_qk
            and self.mbar_offset >= 0
            and self.flag_offset >= 0
            and self.mbar_offset + self.num_stages <= FLASH_MAX_MBARRIERS
            and self.flag_offset + 2 <= FLASH_MAX_FLAGS
        ):
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == Int32(0):
                mbar_base = (
                    (storage.mbar.data_ptr() + self.mbar_offset)
                    .align(min_align=8)
                    .toint()
                    .to(Int32)
                )
                for s in cutlass.range_constexpr(self.num_stages):
                    mbarrier_init_raw(mbar_base + Int32(s * 8), Int32(1))
                flag_t = storage.flag.get_tensor(cute.make_layout(FLASH_MAX_FLAGS))
                flag_t[self.flag_offset + 0] = Int32(0)
                flag_t[self.flag_offset + 1] = Int32(0)

    @cute.jit
    def prefetch_swap_qk(
        self,
        prepared,
        keys: Int32,
        write_pos: Int32,
        descriptors: Int64,
        mbar_storage,
        lent: cute.Pointer,
        first: Int32,
        s_uniform: cutlass.Constexpr = 1,
        shared_descriptors: cutlass.Constexpr = True,
        acquire_desc: cutlass.Constexpr = False,
    ):
        """Warp-0 TMA pre-issue at t=0 for single-task CTAs (``first < num_tasks``):
        launches cold-HBM K/V TMA stages BEFORE waiting on QKV's turnstile or
        running QK-Norm/RoPE."""
        tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V = prepared
        self._configure()
        num_tasks = self.batch * self.kv_heads * s_uniform
        if first < Int32(num_tasks):
            has_tail = (
                Int32(1)
                if (write_pos >= Int32(0) and write_pos == keys - Int32(1))
                else Int32(0)
            )
            tma_keys = keys - has_tail
            n_blocks = (tma_keys + Int32(self.tile_n) - Int32(1)) // Int32(self.tile_n)
            item = first // Int32(s_uniform) if const_expr(s_uniform > 1) else first
            split_idx = (
                (first - item * Int32(s_uniform)) if const_expr(s_uniform > 1) else Int32(0)
            )
            actual_s = (
                cutlass.min(Int32(s_uniform), cutlass.max(Int32(1), n_blocks))
                if const_expr(s_uniform > 1)
                else Int32(1)
            )
            if split_idx < actual_s:
                if const_expr(s_uniform > 1):
                    bb = n_blocks // actual_s
                    rb = n_blocks - bb * actual_s
                    nb_start = split_idx * bb + cutlass.min(split_idx, rb)
                    nb_end = nb_start + bb + (Int32(1) if split_idx < rb else Int32(0))
                else:
                    nb_start = Int32(0)
                    nb_end = n_blocks
                if nb_start < nb_end:
                    _desc_ptrs, desc_K, desc_V = self._descriptor_ptrs(
                        descriptors, first, shared_descriptors
                    )
                    if const_expr(acquire_desc):
                        cpasync.fence_tma_desc_acquire(desc_K)
                        cpasync.fence_tma_desc_acquire(desc_V)
                    mbar_ptr = (mbar_storage.mbar.data_ptr() + self.mbar_offset).align(
                        min_align=8
                    )
                    full_base = mbar_ptr.toint().to(Int32)
                    flag_t = mbar_storage.flag.get_tensor(cute.make_layout(FLASH_MAX_FLAGS))
                    cs_idx = flag_t[self.flag_offset + 0]
                    tx_bytes = self.tma_copy_bytes["K"] + self.tma_copy_bytes["V"]
                    sK, sV = self._kv_smem_tensors(lent)
                    b_i = item // Int32(self.kv_heads)
                    h_i = item - b_i * Int32(self.kv_heads)
                    cK, cV = self._kv_tma_copy_fns(
                        tma_atom_K,
                        tma_tensor_K,
                        tma_atom_V,
                        tma_tensor_V,
                        sK,
                        sV,
                        desc_K,
                        desc_V,
                        h_i,
                        b_i,
                    )
                    self._prefetch_kv_stages(
                        cK, cV, nb_start, nb_end, cs_idx, mbar_ptr, full_base, tx_bytes
                    )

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
        write_pos: Int32 = _NEG1_I32,
    ):
        """Run decode attention on caller-provided SMEM and descriptor memory."""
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
                Int64(0),
                Int64(0),
                k_address,
                v_address,
                keys,
                write_pos,
                own,
                None,
                Int32(0),
                None,
                shared,
                lent,
                block,
                workers,
                s_uniform=1,
                publish_base=Int32(0),
                q_in_smem=Int32(0),
                prefetched=Int32(0),
                q_per_task=False,
                descriptors_ready=descriptors_ready,
                shared_descriptors=True,
                acquire_desc=True,
            )
        else:
            smem_q, smem_o, smem_mbar = self._smem_pointers(shared)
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
    def _swap_qk_load_q_and_tail(
        self,
        mQ_ptr,
        mK_ptr,
        mV_ptr,
        ptr_q,
        ptr_tk,
        ptr_tv,
        b_i: Int32,
        h_i: Int32,
        task: Int32,
        write_pos: Int32,
        my_tail: Int32,
        tidx: Int32,
        q_per_task: cutlass.Constexpr,
    ):
        hd = self.head_dim
        g_q = self.qhead_per_kvhead
        vecs_per_head = hd // 8
        for vi in cutlass.range(tidx, g_q * vecs_per_head, 256, unroll=1):
            r = vi // Int32(vecs_per_head)
            c0 = (vi - r * Int32(vecs_per_head)) * Int32(8)
            q_off = (
                Int64(task) * Int64(g_q * hd) + Int64(r) * Int64(hd) + Int64(c0)
                if const_expr(q_per_task)
                else Int64(b_i) * Int64(self.query_heads * hd)
                + Int64(h_i * Int32(g_q) + r) * Int64(hd)
                + Int64(c0)
            )
            qv = _bf16_vec8((mQ_ptr + q_off).toint(), cute.AddressSpace.gmem).load()
            _bf16_vec8((ptr_q + r * Int32(hd) + c0).toint(), cute.AddressSpace.smem).store(qv)
        if my_tail != Int32(0) and tidx < Int32(vecs_per_head):
            kv_tail_off = (
                (Int64(b_i) * Int64(self.kv_heads) + Int64(h_i)) * Int64(self.capacity)
                + Int64(write_pos)
            ) * Int64(hd)
            d0_t = tidx * Int32(8)
            kv_k = _bf16_vec8((mK_ptr + kv_tail_off + Int64(d0_t)).toint(), cute.AddressSpace.gmem).load()
            kv_v = _bf16_vec8((mV_ptr + kv_tail_off + Int64(d0_t)).toint(), cute.AddressSpace.gmem).load()
            _bf16_vec8((ptr_tk + d0_t).toint(), cute.AddressSpace.smem).store(kv_k)
            _bf16_vec8((ptr_tv + d0_t).toint(), cute.AddressSpace.smem).store(kv_v)

    @cute.jit
    def _swap_qk_epilogue_unsplit(
        self,
        sM,
        sL,
        sTailS,
        ptr_o,
        ptr_tv,
        mO_ptr,
        b_i: Int32,
        h_i: Int32,
        my_tail: Int32,
        tidx: Int32,
        n_cw: cutlass.Constexpr,
        merge_counters,
        publish_base: Int32,
    ):
        hd = self.head_dim
        g_q = self.qhead_per_kvhead
        vecs_per_head = hd // 8
        for vi_u in cutlass.range(tidx, g_q * vecs_per_head, 256, unroll=1):
            gh_u = vi_u // Int32(vecs_per_head)
            d0_u = (vi_u - gh_u * Int32(vecs_per_head)) * Int32(8)
            _mg_u, ltot_u, acc_u = _merge_swap_qk_warps(
                sM, sL, sTailS, ptr_o, ptr_tv, gh_u, d0_u, my_tail, n_cw, g_q, hd
            )
            inv_u = cute.arch.rcp_approx(ltot_u)
            o_addr = (
                mO_ptr
                + Int64(b_i) * Int64(self.query_heads * hd)
                + Int64(h_i * Int32(g_q) + gh_u) * Int64(hd)
                + Int64(d0_u)
            ).toint()
            _bf16_vec8(o_addr, cute.AddressSpace.gmem).store((acc_u.load() * inv_u).to(BFloat16))
        if const_expr(merge_counters is not None):
            if publish_base > Int32(0):
                cute.arch.sync_threads()
                if tidx == Int32(0):
                    self._publish_kv_head(merge_counters, publish_base, b_i, h_i)

    @cute.jit
    def _swap_qk_epilogue_split(
        self,
        sM,
        sL,
        sTailS,
        ptr_o,
        ptr_tv,
        mO_ptr,
        part_o_address: Int64,
        lp_flat,
        flag_smem,
        merge_counters,
        merge_base: Int32,
        publish_base: Int32,
        b_i: Int32,
        h_i: Int32,
        item: Int32,
        task: Int32,
        actual_s: Int32,
        my_tail: Int32,
        tidx: Int32,
        n_cw: cutlass.Constexpr,
        s_uniform: cutlass.Constexpr,
    ):
        hd = self.head_dim
        g_q = self.qhead_per_kvhead
        vecs_per_head = hd // 8
        for vi_p in cutlass.range(tidx, g_q * vecs_per_head, 256, unroll=1):
            gh_p = vi_p // Int32(vecs_per_head)
            d0_p = (vi_p - gh_p * Int32(vecs_per_head)) * Int32(8)
            mg_p, ltot_p, acc_p = _merge_swap_qk_warps(
                sM, sL, sTailS, ptr_o, ptr_tv, gh_p, d0_p, my_tail, n_cw, g_q, hd
            )
            inv_p = cute.arch.rcp_approx(ltot_p) if ltot_p > Float32(0.0) else Float32(0.0)
            if d0_p == Int32(0):
                lse_val = (
                    mg_p + cute.math.log2(ltot_p, fastmath=True)
                    if ltot_p > Float32(0.0)
                    else Float32(-1.0e30)
                )
                cute.arch.store(
                    lp_flat.iterator + Int64(task) * Int64(g_q) + Int64(gh_p), lse_val, cop="cg"
                )
            po_off_p = (
                Int64(task) * Int64(g_q * hd) + Int64(gh_p) * Int64(hd) + Int64(d0_p)
            ) * Int64(4)
            po_f32 = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            po_f32.store(acc_p.load() * inv_p)
            po_i128 = cute.recast_tensor(po_f32, cutlass.Int128)
            po_dst = cute.make_ptr(
                cutlass.Int128, part_o_address + po_off_p, cute.AddressSpace.gmem, assumed_align=16
            )
            cute.arch.store(po_dst, po_i128[0], cop="cg")
            cute.arch.store(po_dst + Int64(1), po_i128[1], cop="cg")
        if split_arrive_is_last(
            merge_counters, merge_base + item, actual_s, flag_smem, fence_gpu=True
        ):
            base_task = item * Int32(s_uniform)
            for vi_m in cutlass.range(tidx, g_q * vecs_per_head, 256, unroll=1):
                gh_m = vi_m // Int32(vecs_per_head)
                d0_m = (vi_m - gh_m * Int32(vecs_per_head)) * Int32(8)
                max_lse = Float32(-1.0e30)
                for s_i in cutlass.range(0, actual_s, unroll=1):
                    s_lse = cute.arch.load(
                        lp_flat.iterator + Int64(base_task + s_i) * Int64(g_q) + Int64(gh_m),
                        Float32,
                        cop="cg",
                    )
                    max_lse = cute.arch.fmax(max_lse, s_lse)
                sum_exp = Float32(0.0)
                acc_m = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                acc_m.fill(Float32(0.0))
                pv_i128 = cute.make_rmem_tensor(cute.make_layout(2), cutlass.Int128)
                for s_i in cutlass.range(0, actual_s, unroll=1):
                    sb = base_task + s_i
                    s_lse = cute.arch.load(
                        lp_flat.iterator + Int64(sb) * Int64(g_q) + Int64(gh_m), Float32, cop="cg"
                    )
                    w_s = cute.math.exp2(s_lse - max_lse, fastmath=True)
                    sum_exp = sum_exp + w_s
                    po_off_m = (
                        Int64(sb) * Int64(g_q * hd) + Int64(gh_m) * Int64(hd) + Int64(d0_m)
                    ) * Int64(4)
                    po_src = cute.make_ptr(
                        cutlass.Int128,
                        part_o_address + po_off_m,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    pv_i128[0] = cute.arch.load(po_src, cutlass.Int128, cop="cg")
                    pv_i128[1] = cute.arch.load(po_src + Int64(1), cutlass.Int128, cop="cg")
                    pv = cute.recast_tensor(pv_i128, Float32).load()
                    acc_m.store(acc_m.load() + pv * w_s)
                inv_s = cute.arch.rcp_approx(sum_exp)
                o_addr = (
                    mO_ptr
                    + Int64(b_i) * Int64(self.query_heads * hd)
                    + Int64(h_i * Int32(g_q) + gh_m) * Int64(hd)
                    + Int64(d0_m)
                ).toint()
                _bf16_vec8(o_addr, cute.AddressSpace.gmem).store((acc_m.load() * inv_s).to(BFloat16))
            cute.arch.sync_threads()
            split_reset_counter(merge_counters, merge_base + item)
            if tidx == Int32(0) and publish_base > Int32(0):
                self._publish_kv_head(merge_counters, publish_base, b_i, h_i)

    @cute.jit
    def run_swap_qk(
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
        descriptors: Int64,
        merge_counters,
        merge_base: Int32,
        mbar_storage,
        shared: cute.Pointer,
        lent: cute.Pointer,
        first: Int32,
        stride: Int32,
        s_uniform: cutlass.Constexpr = 1,
        publish_base: Int32 = _ZERO_I32,
        q_in_smem: Int32 = _ZERO_I32,
        prefetched: Int32 = _ZERO_I32,
        q_per_task: cutlass.Constexpr = False,
        descriptors_ready: cutlass.Constexpr = True,
        shared_descriptors: cutlass.Constexpr = True,
        acquire_desc: cutlass.Constexpr = False,
    ):
        """Unified 8-warp (or 8-warp D-split for ``head_dim=256`` / 4-warp for
        ``tile_n=64, hd=64``) transposed warp-MMA decode body supporting both
        unsplit (``s_uniform=1``) and Split-KV (``s_uniform>1``) for any
        ``1 <= g_q <= 8`` (including non-power-of-2 ratios like ``g_q=3``).
        """
        tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V = prepared
        self._configure()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % Int32(32)
        g_l = lane // Int32(4)
        t_l = lane % Int32(4)

        hd = self.head_dim
        g_q = self.qhead_per_kvhead
        n_cw = 8 if (self.tile_n % 128 == 0 and hd < 256) else 4
        split_d = n_cw == 4 and hd >= 128
        hd_per_warp = hd // 2 if split_d else hd
        if const_expr(self.tile_n % (n_cw * 16) != 0):
            raise ValueError(
                f"FlashDecodeSm90.run_swap_qk requires tile_n divisible by {n_cw * 16}, got {self.tile_n}"
            )
        sub_steps = self.tile_n // (n_cw * 16)
        m_tiles_w = hd_per_warp // 16
        k_warp = warp_idx % Int32(4) if const_expr(split_d) else warp_idx
        d_half = warp_idx // Int32(4) if const_expr(split_d) else Int32(0)
        vecs_per_head = hd // 8
        num_tasks = self.batch * self.kv_heads * s_uniform
        tx_bytes = self.tma_copy_bytes["K"] + self.tma_copy_bytes["V"]

        smem_base = (shared.toint() + 1023) // 1024 * 1024
        lay = FlashDecodeSm90.swap_qk_smem_layout(hd, g_q, n_cw=n_cw)
        ptr_q = cute.make_ptr(BFloat16, smem_base, cute.AddressSpace.smem, assumed_align=1024)
        ptr_m = cute.make_ptr(
            Float32, smem_base + lay["m_off"], cute.AddressSpace.smem, assumed_align=128
        )
        ptr_l = cute.make_ptr(
            Float32, smem_base + lay["l_off"], cute.AddressSpace.smem, assumed_align=128
        )
        ptr_tk = cute.make_ptr(
            BFloat16, smem_base + lay["tk_off"], cute.AddressSpace.smem, assumed_align=128
        )
        ptr_tv = cute.make_ptr(
            BFloat16, smem_base + lay["tv_off"], cute.AddressSpace.smem, assumed_align=128
        )
        ptr_ts = cute.make_ptr(
            Float32, smem_base + lay["ts_off"], cute.AddressSpace.smem, assumed_align=128
        )
        ptr_flag = cute.make_ptr(
            Int32, smem_base + lay["flag_off"], cute.AddressSpace.smem, assumed_align=16
        )
        ptr_o = cute.make_ptr(
            Float32, smem_base + lay["o_off"], cute.AddressSpace.smem, assumed_align=128
        )

        sQ = cute.make_tensor(ptr_q, cute.make_layout((8, hd), stride=(hd, 1)))
        sM = cute.make_tensor(ptr_m, cute.make_layout((8, 8), stride=(8, 1)))
        sL = cute.make_tensor(ptr_l, cute.make_layout((8, 8), stride=(8, 1)))
        sTailK = cute.make_tensor(ptr_tk, cute.make_layout(hd))
        sTailS = cute.make_tensor(ptr_ts, cute.make_layout(8))
        flag_smem = cute.make_tensor(ptr_flag, cute.make_layout(1))
        sO = cute.make_tensor(
            ptr_o, cute.make_layout((n_cw, g_q, hd), stride=(g_q * hd, hd, 1))
        )

        sK, sV = self._kv_smem_tensors(lent)
        sVt = layout_utils.transpose_view(sV)

        desc_ptrs, desc_K, desc_V = self._descriptor_ptrs(descriptors, first, shared_descriptors)
        if const_expr(not descriptors_ready):
            if warp_idx == Int32(0):
                self._write_kv_descriptors(tma_atom_K, tma_atom_V, k_address, v_address, desc_ptrs)
            cute.arch.sync_threads()
        if const_expr(acquire_desc or not descriptors_ready):
            if warp_idx == Int32(0):
                cpasync.fence_tma_desc_acquire(desc_K)
                cpasync.fence_tma_desc_acquire(desc_V)

        has_persist = (
            mbar_storage is not None and self.mbar_offset >= 0 and self.flag_offset >= 0
        )
        if const_expr(has_persist):
            mbar_ptr = (mbar_storage.mbar.data_ptr() + self.mbar_offset).align(min_align=8)
            flag_t = mbar_storage.flag.get_tensor(cute.make_layout(FLASH_MAX_FLAGS))
            cs_idx = flag_t[self.flag_offset + 0]
            cs_phase = flag_t[self.flag_offset + 1]
        else:
            mbar_ptr = cute.make_ptr(
                Int64, smem_base + lay["mbar_off"], cute.AddressSpace.smem, assumed_align=8
            )
            if tidx == Int32(0):
                mbar_init_base = mbar_ptr.toint().to(Int32)
                for s in cutlass.range_constexpr(self.num_stages):
                    mbarrier_init_raw(mbar_init_base + Int32(s * 8), Int32(1))
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            cs_idx = Int32(0)
            cs_phase = Int32(0)
        full_base = mbar_ptr.toint().to(Int32)

        has_tail = (
            Int32(1) if (write_pos >= Int32(0) and write_pos == keys - Int32(1)) else Int32(0)
        )
        tma_keys = keys - has_tail
        n_blocks = (tma_keys + Int32(self.tile_n) - Int32(1)) // Int32(self.tile_n)
        actual_s = (
            cutlass.min(Int32(s_uniform), cutlass.max(Int32(1), n_blocks))
            if const_expr(s_uniform > 1)
            else Int32(1)
        )
        bb = n_blocks // actual_s if const_expr(s_uniform > 1) else n_blocks
        rb = (n_blocks - bb * actual_s) if const_expr(s_uniform > 1) else Int32(0)
        scale_log2 = Float32(self.softmax_scale * 1.4426950408889634)

        mma_op = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        mma_1 = cute.make_tiled_mma(mma_op, cute.make_layout((1, 1, 1)))
        thr_1 = mma_1.get_slice(lane)
        ld_k_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), BFloat16)
        s2r_k = cute.make_tiled_copy_A(ld_k_atom, mma_1).get_slice(lane)
        tQsQ = thr_1.partition_B(sQ)
        tQrQ = mma_1.make_fragment_B(tQsQ)

        ld_v_atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), BFloat16)
        s2r_v = cute.make_tiled_copy_A(ld_v_atom, mma_1).get_slice(lane)
        tPrP = cute.make_rmem_tensor(cute.make_layout(((2, 2), 1, 1)), BFloat16)

        mQ_ptr = cute.make_ptr(BFloat16, q_address, cute.AddressSpace.gmem, assumed_align=16)
        mO_ptr = cute.make_ptr(BFloat16, o_address, cute.AddressSpace.gmem, assumed_align=16)
        mK_ptr = cute.make_ptr(BFloat16, k_address, cute.AddressSpace.gmem, assumed_align=16)
        mV_ptr = cute.make_ptr(BFloat16, v_address, cute.AddressSpace.gmem, assumed_align=16)
        if const_expr(s_uniform > 1):
            # Scalar Float32 LSE accesses: use 4-byte alignment so non-power-of-2
            # g_q (e.g. g_q=3 on SmolLM-135M) never assumes 16B alignment on odd strides.
            lp_flat = cute.make_tensor(
                cute.make_ptr(Float32, part_lse_address, cute.AddressSpace.gmem, assumed_align=4),
                cute.make_layout((num_tasks, g_q), stride=(g_q, 1)),
            )

        # Zero-pad unused Q rows (g_q..7) once per phase.
        if const_expr(g_q < 8):
            for vi in cutlass.range(tidx, (8 - g_q) * vecs_per_head, 256, unroll=1):
                r_z = Int32(g_q) + vi // Int32(vecs_per_head)
                c0_z = (vi - (r_z - Int32(g_q)) * Int32(vecs_per_head)) * Int32(8)
                zv = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                zv.fill(BFloat16(0.0))
                _bf16_vec8((ptr_q + r_z * Int32(hd) + c0_z).toint(), cute.AddressSpace.smem).store(
                    zv.load()
                )

        task = first
        is_first_iter = Int32(1)
        while task < Int32(num_tasks):
            item = task // Int32(s_uniform) if const_expr(s_uniform > 1) else task
            split_idx = (
                (task - item * Int32(s_uniform)) if const_expr(s_uniform > 1) else Int32(0)
            )
            if split_idx < actual_s:
                b_i = item // Int32(self.kv_heads)
                h_i = item - b_i * Int32(self.kv_heads)
                if const_expr(s_uniform > 1):
                    nb_start = split_idx * bb + cutlass.min(split_idx, rb)
                    nb_end = nb_start + bb + (Int32(1) if split_idx < rb else Int32(0))
                    my_tail = has_tail if split_idx == Int32(0) else Int32(0)
                else:
                    nb_start = Int32(0)
                    nb_end = n_blocks
                    my_tail = has_tail

                cK, cV = self._kv_tma_copy_fns(
                    tma_atom_K,
                    tma_tensor_K,
                    tma_atom_V,
                    tma_tensor_V,
                    sK,
                    sV,
                    desc_K,
                    desc_V,
                    h_i,
                    b_i,
                )

                need_issue = (
                    Int32(1) if (prefetched == Int32(0) or is_first_iter == Int32(0)) else Int32(0)
                )
                if need_issue != Int32(0) and warp_idx == Int32(0) and nb_start < nb_end:
                    self._prefetch_kv_stages(
                        cK, cV, nb_start, nb_end, cs_idx, mbar_ptr, full_base, tx_bytes
                    )

                if q_in_smem == Int32(0):
                    self._swap_qk_load_q_and_tail(
                        mQ_ptr,
                        mK_ptr,
                        mV_ptr,
                        ptr_q,
                        ptr_tk,
                        ptr_tv,
                        b_i,
                        h_i,
                        task,
                        write_pos,
                        my_tail,
                        tidx,
                        q_per_task,
                    )
                cute.arch.sync_threads()

                # Compute the tail key dot-product across g_q warps before waiting on TMA.
                if my_tail != Int32(0):
                    if warp_idx < Int32(g_q):
                        dot = Float32(0.0)
                        for d_i in cutlass.range(lane, hd, 32, unroll=1):
                            dot = dot + sQ[warp_idx, d_i].to(Float32) * sTailK[d_i].to(Float32)
                        dot = cute.arch.warp_reduction_sum(dot)
                        if lane == Int32(0):
                            sTailS[warp_idx] = dot * scale_log2

                m0 = Float32(-1.0e30)
                m1 = Float32(-1.0e30)
                l0 = Float32(0.0)
                l1 = Float32(0.0)
                acc_O = cute.make_rmem_tensor(mma_1.partition_shape_C((hd_per_warp, 8)), Float32)
                acc_O.fill(Float32(0.0))
                acc_S = cute.make_rmem_tensor(mma_1.partition_shape_C((16, 8)), Float32)
                if const_expr(n_cw == 8 or split_d) or warp_idx < Int32(n_cw):
                    cute.autovec_copy(tQsQ, tQrQ)

                for nb in cutlass.range(nb_start, nb_end, unroll=1):
                    if const_expr(n_cw == 8 or split_d) or warp_idx < Int32(n_cw):
                        mbarrier_wait_parity(full_base + cs_idx * Int32(8), cs_phase)
                        for ss in cutlass.range_constexpr(sub_steps):
                            k_tile_idx = Int32(ss * n_cw) + k_warp
                            k_base = nb * Int32(self.tile_n) + k_tile_idx * Int32(16)
                            if k_base < tma_keys:
                                sK_w = cute.local_tile(
                                    sK[None, None, cs_idx], (16, hd), (k_tile_idx, 0)
                                )
                                tKsK = thr_1.partition_A(sK_w)
                                tKrK = mma_1.make_fragment_A(tKsK)
                                tXsK = s2r_k.partition_S(sK_w)
                                tXrK = s2r_k.retile(tKrK)

                                acc_S.fill(Float32(0.0))
                                for kd in cutlass.range_constexpr(cute.size(tKrK, mode=[2])):
                                    cute.copy(s2r_k, tXsK[None, None, kd], tXrK[None, None, kd])
                                    cute.gemm(
                                        mma_1,
                                        acc_S,
                                        tKrK[None, None, kd],
                                        tQrQ[None, None, kd],
                                        acc_S,
                                    )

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
                                bm0 = cute.arch.fmax(
                                    bm0, cute.arch.shuffle_sync_bfly(bm0, offset=4)
                                )
                                bm0 = cute.arch.fmax(
                                    bm0, cute.arch.shuffle_sync_bfly(bm0, offset=8)
                                )
                                bm0 = cute.arch.fmax(
                                    bm0, cute.arch.shuffle_sync_bfly(bm0, offset=16)
                                )
                                bm1 = cute.arch.fmax(
                                    bm1, cute.arch.shuffle_sync_bfly(bm1, offset=4)
                                )
                                bm1 = cute.arch.fmax(
                                    bm1, cute.arch.shuffle_sync_bfly(bm1, offset=8)
                                )
                                bm1 = cute.arch.fmax(
                                    bm1, cute.arch.shuffle_sync_bfly(bm1, offset=16)
                                )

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

                                b0, b1 = pack_p_bfrag_i32x2(p00, p01, p10, p11, lane)
                                p_i32 = cute.recast_tensor(tPrP, Int32)
                                p_i32[0] = b0
                                p_i32[1] = b1

                                sVt_w = cute.local_tile(
                                    sVt[None, None, cs_idx], (hd_per_warp, 16), (d_half, k_tile_idx)
                                )
                                tVsV = thr_1.partition_A(sVt_w)
                                tVrV = mma_1.make_fragment_A(tVsV)
                                tXsV = s2r_v.partition_S(sVt_w)
                                tXrV = s2r_v.retile(tVrV)
                                cute.copy(s2r_v, tXsV[None, None, 0], tXrV[None, None, 0])
                                cute.gemm(mma_1, acc_O, tVrV, tPrP, acc_O)

                    if nb + Int32(self.num_stages) < nb_end:
                        cute.arch.sync_threads()
                        if warp_idx == Int32(0):
                            bar = mbar_ptr + cs_idx
                            with cute.arch.elect_one():
                                mbarrier_arrive_expect_tx(
                                    full_base + cs_idx * Int32(8), Int32(tx_bytes)
                                )
                            cK(nb + Int32(self.num_stages), cs_idx, tma_bar_ptr=bar)
                            cV(nb + Int32(self.num_stages), cs_idx, tma_bar_ptr=bar)
                    cs_idx += Int32(1)
                    if cs_idx == Int32(self.num_stages):
                        cs_idx = Int32(0)
                        cs_phase ^= Int32(1)

                if const_expr(has_persist):
                    if tidx == Int32(0):
                        flag_t[self.flag_offset + 0] = cs_idx
                        flag_t[self.flag_offset + 1] = cs_phase

                if const_expr(n_cw == 8 or split_d) or warp_idx < Int32(n_cw):
                    if g_l == Int32(0) and (const_expr(not split_d) or d_half == Int32(0)):
                        sM[k_warp, Int32(2) * t_l] = m0
                        sM[k_warp, Int32(2) * t_l + Int32(1)] = m1
                        sL[k_warp, Int32(2) * t_l] = l0
                        sL[k_warp, Int32(2) * t_l + Int32(1)] = l1
                    for mt in cutlass.range_constexpr(m_tiles_w):
                        d0_s = d_half * Int32(hd_per_warp) + Int32(mt * 16) + g_l
                        d1_s = d0_s + Int32(8)
                        if Int32(2) * t_l < Int32(g_q):
                            sO[k_warp, Int32(2) * t_l, d0_s] = acc_O[mt * 4 + 0]
                            sO[k_warp, Int32(2) * t_l, d1_s] = acc_O[mt * 4 + 2]
                        if Int32(2) * t_l + Int32(1) < Int32(g_q):
                            sO[k_warp, Int32(2) * t_l + Int32(1), d0_s] = acc_O[mt * 4 + 1]
                            sO[k_warp, Int32(2) * t_l + Int32(1), d1_s] = acc_O[mt * 4 + 3]

                cute.arch.sync_threads()

                if const_expr(s_uniform == 1) or actual_s == Int32(1):
                    self._swap_qk_epilogue_unsplit(
                        sM,
                        sL,
                        sTailS,
                        ptr_o,
                        ptr_tv,
                        mO_ptr,
                        b_i,
                        h_i,
                        my_tail,
                        tidx,
                        n_cw,
                        merge_counters,
                        publish_base,
                    )
                else:
                    if const_expr(s_uniform > 1 and merge_counters is not None):
                        self._swap_qk_epilogue_split(
                            sM,
                            sL,
                            sTailS,
                            ptr_o,
                            ptr_tv,
                            mO_ptr,
                            part_o_address,
                            lp_flat,
                            flag_smem,
                            merge_counters,
                            merge_base,
                            publish_base,
                            b_i,
                            h_i,
                            item,
                            task,
                            actual_s,
                            my_tail,
                            tidx,
                            n_cw,
                            s_uniform,
                        )
                if task + stride < Int32(num_tasks):
                    cute.arch.sync_threads()
            is_first_iter = Int32(0)
            task += stride

    @cute.jit
    def acquire_descriptors(self, descriptors: Int64):
        """Invalidate this SM's tensormap cache for one shared K/V descriptor pair."""
        _desc_ptrs, desc_K, desc_V = self._descriptor_ptrs(descriptors, Int32(0), True)
        cpasync.fence_tma_desc_acquire(desc_K)
        cpasync.fence_tma_desc_acquire(desc_V)

    @cute.jit
    def phase_descriptors(
        self, prepared, k_address: Int64, v_address: Int64, descriptors: Int64, block: Int32
    ):
        """Write this CTA's K/V descriptors ahead of ``phase(..., descriptors_ready=True)``."""
        tma_atom_K, _, tma_atom_V, _ = prepared
        self._configure()
        desc_ptrs, _, _ = self._descriptor_ptrs(descriptors, block, False)
        if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == 0:
            self._write_kv_descriptors(tma_atom_K, tma_atom_V, k_address, v_address, desc_ptrs)

    @cute.jit
    def _create_pipelines_and_smem(
        self,
        smem_mbar: cute.Pointer,
        smem_q: cute.Pointer,
        smem_o: cute.Pointer,
        smem_kv: cute.Pointer,
    ):
        """Initialize cp.async Q and TMA K/V pipelines and recast SMEM tensors."""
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
        return pipeline_q, pipeline_k, pipeline_v, sQ, sO, sK, sV, sVt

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
        """Unsplit WGMMA PackGQA decode phase (warpgroup 0 MMA/epilogue,
        warpgroup 1 TMA K/V + cp.async Q)."""
        tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V = prepared
        self._configure()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()

        desc_ptrs = cute.make_ptr(
            Int64, descriptor_address, cute.AddressSpace.gmem, assumed_align=128
        )
        desc_K = _TENSORMAPS.get_tensormap_ptr(desc_ptrs, cute.AddressSpace.generic)
        desc_V = _TENSORMAPS.get_tensormap_ptr(desc_ptrs + 16, cute.AddressSpace.generic)
        if warp_idx == 4 and not descriptors_ready:
            self._write_kv_descriptors(tma_atom_K, tma_atom_V, k_address, v_address, desc_ptrs)

        pipeline_q, pipeline_k, pipeline_v, sQ, sO, sK, sV, sVt = self._create_pipelines_and_smem(
            smem_mbar, smem_q, smem_o, smem_kv
        )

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
    def _load_tile_qkv(
        self,
        mQ_cur,
        mK_cur,
        mV_cur,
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
        pack_gqa,
        wg_tidx: Int32,
        is_kv_load_warp,
        m_block: Int32,
        seqlen_q: Int32,
        n_block_min: Int32,
        n_block_max: Int32,
        q_producer_phase: Int32,
        kv_producer_state,
    ):
        """Overlapped K/V TMA producer loop + cp.async PackGQA Q load shared by
        both unsplit ``load`` and split-KV ``_load_split``."""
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

        n_block = n_block_max - Int32(1)
        if is_kv_load_warp:
            pipeline_k.producer_acquire(kv_producer_state)
            load_K(src_idx=n_block, producer_state=kv_producer_state)
            pipeline_k.producer_commit(kv_producer_state)
        pipeline_q.producer_acquire_w_index_phase(0, q_producer_phase)
        pack_gqa.load_Q(mQ_cur, sQ, self.gmem_tiled_copy_Q, wg_tidx, m_block, seqlen_q)
        cute.arch.cp_async_commit_group()
        pipeline_q.producer_commit_w_index(0)
        q_producer_phase ^= Int32(1)
        if is_kv_load_warp:
            for i in cutlass.range(n_block_max - Int32(1) - n_block_min, unroll=1):
                n_block_prev = n_block_max - i - Int32(1)
                n_block = n_block_prev - Int32(1)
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
        return q_producer_phase, kv_producer_state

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
        warp_idx_in_wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        tidx, _, _ = cute.arch.thread_idx()
        wg_tidx = tidx - self.num_threads_per_warp_group
        is_kv_load_warp = warp_idx_in_wg == 0
        q_producer_phase = Int32(1)
        kv_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_stages
        )
        pack_gqa = PackGQA(
            self.tile_m, self.tile_hdim, self.check_hdim_oob, self.qhead_per_kvhead
        )
        tile_scheduler = TileSchedulerCls()
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            m_block, head_idx, batch_idx, split_idx = work_tile.tile_idx
            seqlen = SeqlenInfoCls(batch_idx)
            mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
            mK_cur = seqlen.offset_batch_K(mK, batch_idx, dim=3)[None, None, head_idx]
            mV_cur = seqlen.offset_batch_K(mV, batch_idx, dim=3)[None, None, head_idx]
            n_block_min, n_block_max = block_info.get_n_block_min_max(
                seqlen, m_block, split_idx, Int32(1)
            )
            q_producer_phase, kv_producer_state = self._load_tile_qkv(
                mQ_cur,
                mK_cur,
                mV_cur,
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
                pack_gqa,
                wg_tidx,
                is_kv_load_warp,
                m_block,
                seqlen.seqlen_q,
                n_block_min,
                n_block_max,
                q_producer_phase,
                kv_producer_state,
            )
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
        publish_base: Int32 = _ZERO_I32,
        q_per_task: cutlass.Constexpr = False,
        need_permit: cutlass.Constexpr = True,
        shared_descriptors: cutlass.Constexpr = True,
    ):
        """WGMMA PackGQA Split-KV / Hybrid DP+Tail-Split-KV phase with
        closed-form task decoding and atomic last-arriver LSE combine."""
        dp_items, num_tasks, c_lo, q_lo, c_hi, q_hi, partial_slots = split_cfg
        smem_q, smem_o, smem_mbar = self._smem_pointers(shared)
        smem_kv = cute.recast_ptr(lent, dtype=BFloat16)

        tma_atom_K, tma_tensor_K, tma_atom_V, tma_tensor_V = prepared
        self._configure()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()

        _desc_ptrs, desc_K, desc_V = self._descriptor_ptrs(descriptors, first, shared_descriptors)

        pipeline_q, pipeline_k, pipeline_v, sQ, sO, sK, sV, sVt = self._create_pipelines_and_smem(
            smem_mbar, smem_q, smem_o, smem_kv
        )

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
            cute.make_ptr(Float32, part_lse_address, cute.AddressSpace.gmem, assumed_align=4),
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
        pack_gqa = PackGQA(
            self.tile_m, self.tile_hdim, self.check_hdim_oob, self.qhead_per_kvhead
        )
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
                        if is_kv_load_warp:
                            warp_wait_at_least(
                                permit_counters.iterator + permit_base + merge_idx, Int32(1)
                            )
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
                q_producer_phase, kv_producer_state = self._load_tile_qkv(
                    mQ_cur,
                    mK_cur,
                    mV_cur,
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
                    pack_gqa,
                    wg_tidx,
                    is_kv_load_warp,
                    Int32(0),
                    Int32(1),
                    n_min,
                    n_max,
                    q_producer_phase,
                    kv_producer_state,
                )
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
        publish_base: Int32 = _ZERO_I32,
        need_permit: cutlass.Constexpr = True,
    ):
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
                g_q = self.qhead_per_kvhead
                is_direct = (
                    Int32(1)
                    if (const_expr(dp_items > 0) and actual_s == Int32(1))
                    else Int32(0)
                )
                dst_o_addr = o_address if is_direct == Int32(1) else part_o_address
                dst_lse_addr = (
                    (part_lse_address + Int64(partial_slots * g_q * 4))
                    if is_direct == Int32(1)
                    else part_lse_address
                )
                dst_slot = (
                    (real_b * Int32(self.kv_heads) + head_idx)
                    if is_direct == Int32(1)
                    else part_slot
                )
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
                    cute.make_ptr(Float32, dst_lse_addr, cute.AddressSpace.gmem, assumed_align=4),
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
                        cute.arch.fence_acq_rel_gpu()
                        cute.arch.barrier(
                            barrier_id=int(NamedBarrierFwd.Epilogue),
                            number_of_threads=self.num_epilogue_threads,
                        )
                        if tidx == Int32(0):
                            self._publish_kv_head(merge_counters, publish_base, real_b, head_idx)
                else:
                    cute.arch.fence_acq_rel_gpu()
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
                        flag_smem[0] = is_last
                    cute.arch.barrier(
                        barrier_id=int(NamedBarrierFwd.Epilogue),
                        number_of_threads=self.num_epilogue_threads,
                    )
                    if flag_smem[0] == Int32(1):
                        cute.arch.fence_acq_rel_gpu()
                        g_q = self.qhead_per_kvhead
                        d0 = lane * Int32(8)
                        lp_ptr = cute.make_ptr(
                            Float32,
                            part_lse_address,
                            cute.AddressSpace.gmem,
                            assumed_align=4,
                        )
                        if d0 < Int32(self.head_dim):
                            pv_i128 = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Int128)
                            for g_idx in cutlass.range(
                                warp_in_mma, self.qhead_per_kvhead, 4, unroll=1
                            ):
                                qh = head_idx * Int32(self.qhead_per_kvhead) + g_idx
                                max_lse = Float32(-1.0e30)
                                for s in cutlass.range(0, actual_s, unroll=1):
                                    s_lse = cute.arch.load(
                                        lp_ptr
                                        + Int64(first_part_slot + s) * Int64(g_q)
                                        + Int64(g_idx),
                                        Float32,
                                        cop="cg",
                                    )
                                    max_lse = cute.arch.fmax(max_lse, s_lse)
                                sum_exp = Float32(0.0)
                                acc_vec = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                                acc_vec.fill(Float32(0.0))
                                for s in cutlass.range(0, actual_s, unroll=1):
                                    sb = first_part_slot + s
                                    s_lse = cute.arch.load(
                                        lp_ptr + Int64(sb) * Int64(g_q) + Int64(g_idx),
                                        Float32,
                                        cop="cg",
                                    )
                                    w = cute.math.exp2(
                                        (s_lse - max_lse) * Float32(1.4426950408889634),
                                        fastmath=True,
                                    )
                                    sum_exp += w
                                    op_off = (
                                        Int64(sb) * Int64(g_q * self.head_dim)
                                        + Int64(g_idx) * Int64(self.head_dim)
                                        + Int64(d0)
                                    ) * Int64(2)
                                    po_ptr = cute.make_ptr(
                                        cutlass.Int128,
                                        part_o_address + op_off,
                                        cute.AddressSpace.gmem,
                                        assumed_align=16,
                                    )
                                    pv_i128[0] = cute.arch.load(po_ptr, cutlass.Int128, cop="cg")
                                    pv_bf16 = cute.recast_tensor(pv_i128, BFloat16).load()
                                    acc_vec.store(acc_vec.load() + pv_bf16.to(Float32) * w)
                                inv_s = cute.arch.rcp_approx(sum_exp)
                                o_off = (
                                    Int64(real_b) * Int64(self.query_heads * self.head_dim)
                                    + Int64(qh) * Int64(self.head_dim)
                                    + Int64(d0)
                                ) * Int64(2)
                                _bf16_vec8(o_address + o_off, cute.AddressSpace.gmem).store(
                                    (acc_vec.load() * inv_s).to(BFloat16)
                                )
                        if publish_base > Int32(0):
                            cute.arch.fence_acq_rel_gpu()
                        cute.arch.barrier(
                            barrier_id=int(NamedBarrierFwd.Epilogue),
                            number_of_threads=self.num_epilogue_threads,
                        )
                        if tidx == Int32(0):
                            if actual_s > Int32(1):
                                cute.arch.atomic_exch(
                                    merge_counters.iterator + merge_base + merge_idx,
                                    Int32(0),
                                    sem="relaxed",
                                    scope="gpu",
                                )
                                if const_expr(need_permit):
                                    cute.arch.atomic_exch(
                                        permit_counters.iterator + permit_base + merge_idx,
                                        Int32(0),
                                        sem="relaxed",
                                        scope="gpu",
                                    )
                            if publish_base > Int32(0):
                                self._publish_kv_head(
                                    merge_counters, publish_base, real_b, head_idx
                                )
            task += stride


__all__ = [
    "DESCRIPTOR_BYTES",
    "FLASH_MAX_FLAGS",
    "FLASH_MAX_MBARRIERS",
    "INIT_BARRIER",
    "PERMIT_BARRIER",
    "FlashDecodeChoice",
    "FlashDecodeSm90",
    "MegakernelItemScheduler",
    "enumerate_flash_decode_choices",
    "flash_decode_interval_seconds",
    "split_decode_plan",
]
