# ruff: noqa
# fmt: off
"""MegaBake's SM100 persistent GEMM: CUTLASS 4.8.0's Blackwell persistent
dense GEMM, unmodified (``cutlass_upstream/dense_gemm_persistent.py``, its
SHA-256 checked by ``tools/vendor_cutlass.py --check`` and
``tests/unit/test_vendored_cutlass.py``), subclassed with one entry point.

``PersistentDenseGemmKernel.table_kernel`` adapts the upstream
producer/MMA/epilogue pipeline to MegaBake's cooperative table phase (the
phase's shared storage and scheduling, dynamic TMA descriptors, split-K and
fused epilogues); every upstream method, ``kernel`` included, is inherited
as is. ``Sm100CutlassForkGemm`` exposes it as a MegaBake table body.
"""

import cutlass
import cutlass.cute as cute
from cutlass import testing
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.utils.blackwell_helpers as sm100_utils

from .cutlass_upstream import dense_gemm_persistent as upstream
from .descriptors import table_descriptor

io_dtype = cutlass.BFloat16
acc_dtype = cutlass.Float32
ab_stages = 4


@cute.jit
def _finish_value(accumulator, output_coord, epilogues, epilogue_state):
    value = accumulator.to(io_dtype)
    if cutlass.const_expr(len(epilogues) > 0):
        kind, tensors = epilogue_state()
        for index in cutlass.range_constexpr(len(epilogues)):
            if kind == index + 1:
                value = epilogues[index](
                    accumulator,
                    cutlass.Float32(0.0),
                    output_coord[1],
                    output_coord[0],
                    tensors[index],
                )
    return value


@cute.struct
class SharedStorage:
    ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, ab_stages * 2]
    acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_holding_buf: cutlass.Int32
    split_arrival: cutlass.Int32
    sA: cute.struct.Align[cute.struct.MemRange[io_dtype, 128 * 64 * ab_stages], 128]
    sB: cute.struct.Align[cute.struct.MemRange[io_dtype, 8 * 64 * ab_stages], 128]


@cute.struct
class SharedStorageWide:
    ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, ab_stages * 2]
    acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
    tmem_holding_buf: cutlass.Int32
    split_arrival: cutlass.Int32
    sA: cute.struct.Align[cute.struct.MemRange[io_dtype, 128 * 64 * ab_stages], 128]
    sB: cute.struct.Align[cute.struct.MemRange[io_dtype, 32 * 64 * ab_stages], 128]


@cute.struct
class PersistentStorage:
    ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, ab_stages * 2]
    acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 4]
    tmem_holding_buf: cutlass.Int32
    split_arrival: cutlass.Int32
    sA: cute.struct.Align[cute.struct.MemRange[io_dtype, 128 * 64 * ab_stages], 128]
    sB: cute.struct.Align[cute.struct.MemRange[io_dtype, 8 * 64 * ab_stages], 128]


@cute.struct
class PersistentStorageWide:
    ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, ab_stages * 2]
    acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 4]
    tmem_holding_buf: cutlass.Int32
    split_arrival: cutlass.Int32
    sA: cute.struct.Align[cute.struct.MemRange[io_dtype, 128 * 64 * ab_stages], 128]
    sB: cute.struct.Align[cute.struct.MemRange[io_dtype, 32 * 64 * ab_stages], 128]


@cute.jit
def build_sm100_table_descriptors(
    prepared,
    descriptors: cute.Tensor,
    gemm: cutlass.Int32,
    a_address: cutlass.Int64,
    b_address: cutlass.Int64,
    c_address: cutlass.Int64,
    mnk: cutlass.Constexpr,
    c_m_major: cutlass.Constexpr = False,
    splits: cutlass.Constexpr = 1,
):
    """Create per-phase TMA maps for the weight and activation operands."""
    m, n, k = mnk
    tensor_bindings, _, _ = prepared
    atoms = (tensor_bindings[0], tensor_bindings[2])
    a = cute.make_tensor(
        cute.make_ptr(io_dtype, a_address, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((m, k), stride=(k, 1)),
    )
    b = cute.make_tensor(
        cute.make_ptr(io_dtype, b_address, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((n, k), stride=(k, 1)),
    )
    tensors = (a, b)
    for operand in cutlass.range_constexpr(2):
        pointer = table_descriptor(descriptors, gemm, operand, cute.AddressSpace.gmem)
        with cute.arch.elect_one():
            cpasync.copy_tensormap(atoms[operand], pointer)
        cute.arch.sync_warp()
        cpasync.update_tma_descriptor(atoms[operand], tensors[operand], pointer)
        cute.arch.sync_warp()


class Sm100TmaGemm:
    """Base setup for SM100 BF16 TMA/tcgen05 table bodies."""

    shared_storage = SharedStorage

    def __init__(self, feature_tile: int = 128, splits: int = 1, token_tile: int = 8, epilogues=()):
        if feature_tile not in (64, 128):
            raise ValueError("SM100 tcgen feature tile must be 64 or 128")
        if token_tile not in (8, 16, 32):
            raise ValueError("SM100 tcgen token tile must be 8, 16 or 32")
        self.feature_tile = feature_tile
        self.splits = splits
        self.token_tile = token_tile
        self.shared_storage = SharedStorage if token_tile == 8 else SharedStorageWide
        self.epilogues = epilogues

    @cute.jit
    def prepare(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, max_active_clusters):
        a2 = a[None, None, 0]
        b2 = b[None, None, 0]
        c2 = c[None, None, 0]
        mma_inst_shape_mnk = (self.feature_tile, self.token_tile, 16)
        mma_tiler_mnk = (self.feature_tile, self.token_tile, 64)
        op = tcgen05.MmaF16BF16Op(
            io_dtype,
            acc_dtype,
            mma_inst_shape_mnk,
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, mma_tiler_mnk, a2.element_type, ab_stages
        )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, mma_tiler_mnk, b2.element_type, ab_stages
        )
        a_stage = cute.select(a_layout, mode=[0, 1, 2])
        b_stage = cute.select(b_layout, mode=[0, 1, 2])
        copy_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        a_atom, a_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            copy_op, a2, a_stage, mma_tiler_mnk, tiled_mma
        )
        b_atom, b_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            copy_op, b2, b_stage, mma_tiler_mnk, tiled_mma
        )
        return (
            (a_atom, a_tensor, b_atom, b_tensor, tiled_mma, None, a_layout, b_layout),
            (None, c2, None),
            None,
        )


class PersistentDenseGemmKernel(upstream.PersistentDenseGemmKernel):
    """The upstream kernel plus MegaBake's table-phase entry point."""

    @cute.jit
    def table_kernel(
        self,
        tiled_mma,
        tma_atom_a,
        mA_mkl,
        tma_atom_b,
        mB_nkl,
        mC_mnl,
        a_smem_layout,
        b_smem_layout,
        storage,
        desc_a,
        desc_b,
        c_address,
        split_state,
        start_tile,
        workers,
        tiles,
        epilogue_state,
    ):
        """Upstream persistent mainloop adapted to a cooperative table phase.

        The table supplies shared storage and scheduling, uses dynamic TMA
        descriptors and a one-CTA cluster, and can split K.  Register stores
        replace the standalone epilogue for bounds and generated fusions.
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        mma_tiler = (self.feature_tile, self.token_tile, 64)
        feature_tiles = cute.ceil_div(cute.size(mC_mnl, mode=[0]), self.feature_tile)
        mC_mnl = cute.make_tensor(
            cute.make_ptr(io_dtype, c_address, cute.AddressSpace.gmem, assumed_align=16),
            mC_mnl.layout,
        )

        # MegaBake provides the phase's allocation rather than allocating a
        # second shared-memory region inside the upstream standalone kernel.
        sA = storage.sA.get_tensor(a_smem_layout.outer, swizzle=a_smem_layout.inner)
        sB = storage.sB.get_tensor(b_smem_layout.outer, swizzle=b_smem_layout.inner)
        num_tma_load_bytes = cute.size_in_bytes(
            io_dtype, cute.select(a_smem_layout, mode=[0, 1, 2])
        ) + cute.size_in_bytes(io_dtype, cute.select(b_smem_layout, mode=[0, 1, 2]))
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Warp)
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=ab_stages,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=num_tma_load_bytes,
            enable_multicast_signaling=True,
        ).make_participants()
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=160)
        tmem_dealloc_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=128)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr, barrier_for_retrieve=tmem_alloc_barrier
        )
        thr_mma = tiled_mma.get_slice(0)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        k_tile_cnt = cute.ceil_div(cute.size(mA_mkl, mode=[1]), 64) // self.splits

        # Specialized TMA load warp.  Retain upstream's reset/try-acquire
        # pipeline and replace its standalone tile scheduler with phase work.
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.fence_tma_desc_acquire(desc_a)
            cpasync.fence_tma_desc_acquire(desc_b)
            cute.arch.fence_proxy("async.global")
            for tile in cutlass.range(start_tile, tiles, workers):
                output_tile = tile // self.splits
                split_index = tile % self.splits
                coord = (output_tile % feature_tiles, output_tile // feature_tiles, None)
                gA = cute.local_tile(mA_mkl, mma_tiler, coord, proj=(1, None, 1))
                gB = cute.local_tile(mB_nkl, mma_tiler, coord, proj=(None, 1, 1))
                tCgA = thr_mma.partition_A(gA)
                tCgB = thr_mma.partition_B(gB)
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a, 0, cute.make_layout(1),
                    cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
                )
                tBsB, tBgB = cpasync.tma_partition(
                    tma_atom_b, 0, cute.make_layout(1),
                    cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3),
                )
                ab_producer.reset()
                peek_ab_empty_status = ab_producer.try_acquire()
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                    cute.copy(
                        tma_atom_a, tAgA[(None, split_index * k_tile_cnt + handle.count)],
                        tAsA[(None, handle.index)], tma_bar_ptr=handle.barrier,
                        tma_desc_ptr=desc_a,
                    )
                    cute.copy(
                        tma_atom_b, tBgB[(None, split_index * k_tile_cnt + handle.count)],
                        tBsB[(None, handle.index)], tma_bar_ptr=handle.barrier,
                        tma_desc_ptr=desc_b,
                    )
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek_ab_empty_status = ab_producer.try_acquire()
            ab_producer.tail()

        # Specialized MMA warp.  This follows the upstream accumulator
        # pipeline and peeks at the next A/B stage while issuing tcgen05.
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.acc_stages
            )
            for tile in cutlass.range(start_tile, tiles, workers):
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer.reset()
                peek_ab_full_status = ab_consumer.try_wait()
                acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                    for k_block in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        tile_crd = (None, None, k_block, handle.index)
                        cute.gemm(tiled_mma, tCtAcc, tCrA[tile_crd], tCrB[tile_crd], tCtAcc)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    handle.release()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek_ab_full_status = ab_consumer.try_wait()
                acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        # MegaBake register-store epilogue with bounds, split reduction and
        # generated fusion; upstream's standalone epilogue has no table state.
        if warp_idx < self.mma_warp_id:
            tmem.allocate(512)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc = tCtAcc_base[(None, None, None, 0)]
            subtile_cnt = 1 if cutlass.const_expr(self.feature_tile == 64) else 4
            epi_tiler = ((cute.size(acc, mode=[0, 0]), cute.size(acc, mode=[0, 1]) // subtile_cnt),)
            acc_epi = cute.zipped_divide(acc, epi_tiler)
            if cutlass.const_expr(self.feature_tile == 64):
                atom = cute.make_copy_atom(tcgen05.Ld16x256bOp(tcgen05.Repetition.x1), cutlass.Float32)
            else:
                atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition.x2), cutlass.Float32)
            copy = tcgen05.make_tmem_copy(atom, acc_epi[None, 0])
            thread_copy = copy.get_slice(tidx)
            identity = cute.make_identity_tensor(mC_mnl.shape)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.acc_stages
            )
            for tile in cutlass.range(start_tile, tiles, workers):
                acc_pipeline.consumer_wait(acc_consumer_state)
                acc = tCtAcc_base[(None, None, None, acc_consumer_state.index)]
                acc_epi = cute.zipped_divide(acc, epi_tiler)
                src = thread_copy.partition_S(acc_epi)
                output_tile = tile // self.splits
                split_index = tile % self.splits
                coord = (output_tile % feature_tiles, output_tile // feature_tiles, None)
                gC = cute.local_tile(mC_mnl, mma_tiler, coord, proj=(1, 1, None))
                gCoord = cute.local_tile(identity, mma_tiler, coord, proj=(1, 1, None))
                tCgC = thr_mma.partition_C(gC)
                tCgCoord = thr_mma.partition_C(gCoord)
                dst = thread_copy.partition_D(cute.zipped_divide(tCgC, epi_tiler))
                coords = thread_copy.partition_D(cute.zipped_divide(tCgCoord, epi_tiler))
                values = cute.make_rmem_tensor(dst[None, None, 0].shape, acc_dtype)
                if cutlass.const_expr(self.splits == 1):
                    for i in cutlass.range(cute.size(src, mode=[2])):
                        cute.copy(copy, src[None, None, i], values)
                        out = dst[None, None, i]
                        out_coords = coords[None, None, i]
                        for index in cutlass.range_constexpr(cute.size(values)):
                            val_coord = cute.idx2crd(index, values.shape)
                            output_coord = out_coords[val_coord]
                            if output_coord[0] < cute.size(mC_mnl, mode=[0]) and output_coord[1] < cute.size(mC_mnl, mode=[1]):
                                out[val_coord] = _finish_value(
                                    values[val_coord], output_coord, self.epilogues, epilogue_state
                                )
                else:
                    partials, counters, partial_base, counter_base = split_state
                    tile_elements = self.feature_tile * self.token_tile
                    own = partial_base + (output_tile * self.splits + split_index) * tile_elements
                    for i in cutlass.range(cute.size(src, mode=[2])):
                        cute.copy(copy, src[None, None, i], values)
                        out_coords = coords[None, None, i]
                        for index in cutlass.range_constexpr(cute.size(values)):
                            val_coord = cute.idx2crd(index, values.shape)
                            output_coord = out_coords[val_coord]
                            if output_coord[0] < cute.size(mC_mnl, mode=[0]) and output_coord[1] < cute.size(mC_mnl, mode=[1]):
                                offset = (output_coord[0] % self.feature_tile) * self.token_tile + output_coord[1] % self.token_tile
                                cute.arch.store(partials.iterator + own + offset, values[val_coord], cop="cg")
                    cute.arch.fence_acq_rel_gpu()
                    tmem_dealloc_barrier.arrive_and_wait()
                    if tidx == 0:
                        arrived = cute.arch.atomic_add(
                            counters.iterator + counter_base + output_tile,
                            cutlass.Int32(1), sem="acq_rel", scope="gpu",
                        )
                        cute.arch.store(storage.split_arrival.ptr, arrived)
                    tmem_dealloc_barrier.arrive_and_wait()
                    last = cute.arch.load(storage.split_arrival.ptr, cutlass.Int32) == self.splits - 1
                    if last:
                        cute.arch.fence_acq_rel_gpu()
                        first = partial_base + output_tile * self.splits * tile_elements
                        for i in cutlass.range(cute.size(src, mode=[2])):
                            out = dst[None, None, i]
                            out_coords = coords[None, None, i]
                            for index in cutlass.range_constexpr(cute.size(values)):
                                val_coord = cute.idx2crd(index, values.shape)
                                output_coord = out_coords[val_coord]
                                if output_coord[0] < cute.size(mC_mnl, mode=[0]) and output_coord[1] < cute.size(mC_mnl, mode=[1]):
                                    offset = (output_coord[0] % self.feature_tile) * self.token_tile + output_coord[1] % self.token_tile
                                    total = cutlass.Float32(0.0)
                                    for split in cutlass.range_constexpr(self.splits):
                                        total += cute.arch.load(
                                            partials.iterator + first + split * tile_elements + offset,
                                            cutlass.Float32, cop="cg",
                                        )
                                    out[val_coord] = _finish_value(total, output_coord, self.epilogues, epilogue_state)
                        tmem_dealloc_barrier.arrive_and_wait()
                        if tidx == 0:
                            cute.arch.atomic_exch(
                                counters.iterator + counter_base + output_tile,
                                cutlass.Int32(0), sem="relaxed", scope="gpu",
                            )
                acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
            tmem_dealloc_barrier.arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        cute.arch.sync_threads()


class Sm100CutlassForkGemm(Sm100TmaGemm, PersistentDenseGemmKernel):
    """SM100 CUTLASS persistent fork, exposed as a MegaBake table body."""

    def __init__(self, feature_tile=128, splits=1, token_tile=8, epilogues=(), acc_stages=1):
        Sm100TmaGemm.__init__(self, feature_tile, splits, token_tile, epilogues)
        if acc_stages not in (1, 2):
            raise ValueError("persistent SM100 GEMM supports one or two accumulator stages")
        self.acc_stages = acc_stages
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        if acc_stages == 2:
            self.shared_storage = PersistentStorage if token_tile == 8 else PersistentStorageWide

    @cute.jit
    def run_table(
        self, prepared, storage, descriptors, rotated_block,
        split_state=None, c_address=None, epilogue_state=None,
    ):
        operands, epilogue, _ = prepared
        a_atom, a_tensor, b_atom, b_tensor, tiled_mma, _, a_layout, b_layout = operands
        _, c_tensor, _ = epilogue
        desc_a, desc_b, _, _ = descriptors
        _, _, workers = cute.arch.grid_dim()
        tiles = cute.ceil_div(cute.size(c_tensor, mode=[0]), self.feature_tile) * cute.ceil_div(
            cute.size(c_tensor, mode=[1]), self.token_tile
        )
        if rotated_block < tiles * self.splits:
            self.table_kernel(
                tiled_mma, a_atom, a_tensor, b_atom, b_tensor, c_tensor,
                a_layout, b_layout, storage, desc_a, desc_b, c_address,
                split_state, rotated_block, workers, tiles * self.splits, epilogue_state,
            )
