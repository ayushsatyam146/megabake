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
from flash_attn.cute.pack_gqa import PackGQA, pack_gqa_layout
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from flash_attn.cute.tile_scheduler import (
    StaticPersistentTileScheduler,
    WorkTileInfo,
)
from quack import copy_utils, layout_utils, sm90_utils
from quack.cute_dsl_utils import ParamsBase

from flash_attn.cute.config import Sm90Registers

# The K and V descriptors of one CTA: two 128-byte tensormaps.
DESCRIPTOR_BYTES = 2 * 128
_TENSORMAPS = TensorMapManager(TensorMapUpdateMode.GMEM, 128)
# Named barrier for the 256 body threads to meet after pipeline init; the
# megakernel uses 0 (CTA sync), 7 (producer start) and FlashAttention 1-6.
INIT_BARRIER = 8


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
    ):
        """``run`` on caller memory: ``shared`` holds ``shared_bytes`` of the
        CTA's shared memory, ``lent`` (1024-aligned) ``kv_bytes``, and
        ``descriptors`` ``descriptor_bytes(workers)`` of global memory."""
        base = (shared.toint() + 1023) // 1024 * 1024
        smem_q = cute.make_ptr(BFloat16, base, cute.AddressSpace.smem, assumed_align=1024)
        smem_o = cute.make_ptr(
            BFloat16, base + self.q_bytes, cute.AddressSpace.smem, assumed_align=1024
        )
        smem_mbar = cute.make_ptr(
            Int64, base + self.q_bytes + self.o_bytes, cute.AddressSpace.smem, assumed_align=8
        )
        own = self._own_descriptors(descriptors, block)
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
        loads, warpgroup 1 computes. ``q_address``/``o_address`` hold Q and O
        as (batch, 1, query_heads, head_dim) BF16; every batch row sees its first
        ``keys`` cached keys; ``descriptor_address`` is this CTA's 128-aligned
        DESCRIPTOR_BYTES of global scratch."""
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
        if warp_idx == 0 and not descriptors_ready:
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

        if warp_idx < 4:
            if warp_idx == 0:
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
                tidx - self.num_threads_per_warp_group,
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
        naming this layer's descriptors. All four producer warps load Q;
        warp 0 alone issues K/V."""
        warp_idx_in_wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        tidx, _, _ = cute.arch.thread_idx()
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
            pack_gqa.load_Q(mQ_cur, sQ, self.gmem_tiled_copy_Q, tidx, m_block, seqlen.seqlen_q)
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
