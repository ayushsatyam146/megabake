"""quack's Hopper GEMM (``quack.gemm_sm90.GemmSm90``) as a MegaBake table-GEMM body.

quack's kernel is a whole kernel: it allocates its shared memory, launches its
own persistent grid, splits registers with ``setmaxnreg``, schedules tiles
through a shared-memory scheduler pipeline fed by ``blockIdx.z``, and carries
its TMA descriptors as kernel parameters. Inside the persistent megakernel
none of that holds: a GEMM phase runs on the 256 body threads of a CTA that
also holds MegaBake's producer warpgroup, borrows shared memory, gets its
tiles as ``block, block + workers, ...``, and reads per-phase TMA descriptors
from a global table (one launch holds a hundred GEMM phases, far past the
4 KB parameter limit).

``QuackGemmSm90`` keeps quack's machinery and replaces only the kernel shell,
the pattern of ``flash_decode.FlashDecodeSm90``:

- ``prepare`` (host, inside ``launch``): ``GemmSm90.__call__`` up to the
  launch: attributes, stage counts (within the lent capacity), shared-memory
  layouts and TMA atom templates for A, B and D.
- ``build_quack_table_descriptors``: one warp writes a phase's A/B/D (and
  second A) descriptors into MegaBake's descriptor table from those templates.
- ``run_table`` (device, per phase): ``GemmSm90.kernel``'s structure on the
  lent shared memory: quack's ``load_tma`` (copies naming the table
  descriptors through ``tma_desc_ptr``), ``mma``, its AB pipeline and its
  R2S + TMA-store ``epilogue``, unchanged. Differences: no ``SmemAllocator``,
  no ``setmaxnreg``, no PDL, no cluster, mbarriers initialised per phase, and
  ``MegakernelTileScheduler`` over the phase's tile range instead of the
  shared-memory scheduler pipeline.

MegaBake's fused epilogues (residual, SiLU*up, any graph ``post``) run in
quack's ``epi_visit_subtile`` hook on the accumulator fragment, one generated
function call per output element, exactly as G0 evaluates them. A paired GEMM
(gate/up) stacks 64 rows of each weight in a 128-row A stage (two TMA copies
per stage), so one MMA warpgroup holds both accumulators of an output in one
thread; its epilogue combines the two 64-row halves into one 64-row D tile.

quack is Apache-2.0 (Copyright (c) 2025-2026, QuACK team); nothing here
modifies or monkeypatches it: this module subclasses ``GemmDefaultSm90`` and
calls its methods.
"""


import os
from dataclasses import replace
from functools import partial

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync
from cutlass.utils import LayoutEnum

from quack import copy_utils
from quack import sm90_utils as quack_sm90_utils
from quack.gemm_config import SplitKMode
from quack.gemm_default_epi import GemmDefaultSm90
from quack.pipeline import PipelineStateWAdvance, PipelineTmaAsync, make_pipeline_state
from quack.sm90_utils import partition_for_epilogue
from quack.tile_scheduler import WorkTileInfo

from ..runtime_ops import trap_if
from .gemm import table_descriptor

# Named barrier the 256 body threads meet at after the per-phase mbarrier
# init and again before the phase returns. The megakernel uses 0 (CTA sync)
# and 7 (producer start); quack's epilogue barrier is 1 and FlashAttention's
# are 1-6, all completed within their phase.
PHASE_BARRIER = 8
BODY_THREADS = 256
# mbarrier slots at the head of the shared storage: full + empty per stage.
# 112 Int64 mbarriers (896 B) + 32 Int32 flags (128 B) = 1024 B exact header
# before the 1024-aligned ``data`` arena (zero extra shared memory).
MAX_STAGES = 48
MAX_MBARRIERS = 112
MAX_FLAGS = 32

# Shared memory a quack GEMM phase takes when codegen does not size it.
QUACK_TABLE_SHARED_BYTES = int(os.environ.get("MEGABAKE_QUACK_SHARED_BYTES", 160 * 1024))


def quack_gemm_enabled(mode: str | None = None) -> bool:
    """Routes table-launched Hopper decode GEMMs to QuackGemmSm90 by default.
    MEGABAKE_QUACK_GEMM=0 forces G0; MEGABAKE_QUACK_GEMM=1 forces Quack."""
    explicit = os.environ.get("MEGABAKE_QUACK_GEMM")
    if explicit is not None:
        return explicit == "1"
    if mode is not None and mode != "decode":
        return False
    # Preserve G0-specific test/A-B knobs when MEGABAKE_QUACK_GEMM is unset:
    # test_table_gemm.py sets MEGABAKE_GEMV=0 to exercise G0 unless MEGABAKE_QUACK_GEMM=1.
    if os.environ.get("MEGABAKE_GEMV") == "0":
        return False
    if os.environ.get("MEGABAKE_SPLIT_K_FORCE") or os.environ.get("MEGABAKE_NORM_FOLD") == "1":
        return False
    return True


def quack_shared_storage(capacity: int):
    """The shared storage every quack variant of one launch shares: the
    mbarriers, then ``capacity`` bytes (1024-aligned) that each variant
    carves into its epilogue, A and B stages."""

    @cute.struct
    class QuackSharedStorage:
        mbar: cute.struct.MemRange[Int64, MAX_MBARRIERS]
        flag: cute.struct.MemRange[Int32, MAX_FLAGS]
        data: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, capacity], 1024]

    return QuackSharedStorage


def _round_up(value: int, alignment: int = 1024) -> int:
    return -(-value // alignment) * alignment


class MegakernelTileScheduler:
    """quack's tile-scheduler interface over a megakernel phase's tile range:
    a CTA takes items ``first, first + stride, ...`` below ``total``. An item
    is ``(output tile, split)``; split ``s`` reduces K tiles
    ``[s*K/S, (s+1)*K/S)``. Every warp walks the range itself, so quack's
    shared-memory scheduler pipeline is not used."""

    def __init__(
        self,
        tile_idx: Int32,
        num_tiles_executed: Int32,
        total: Int32,
        stride: Int32,
        tiles_m: Int32,
        split_k: Int32,
        *,
        loc=None,
        ip=None,
    ):
        self._tile_idx = tile_idx
        self.num_tiles_executed = num_tiles_executed
        self._total = total
        self._stride = stride
        self._tiles_m = tiles_m
        self._split_k = split_k
        self._loc = loc

    @staticmethod
    def create(first: Int32, total: Int32, stride: Int32, tiles_m: Int32, split_k: Int32):
        return MegakernelTileScheduler(
            Int32(first), Int32(0), Int32(total), Int32(stride), Int32(tiles_m), Int32(split_k)
        )

    def initial_work_tile_info(self, *, loc=None, ip=None) -> WorkTileInfo:
        return self.get_current_work()

    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        # Split-major: every earlier split has a smaller item index, so a
        # SERIAL turnstile wait is always on an item scheduled no later.
        tiles = self._total // self._split_k
        split = self._tile_idx // tiles
        tile = self._tile_idx - split * tiles
        pid_n = tile // self._tiles_m
        pid_m = tile - pid_n * self._tiles_m
        return WorkTileInfo(
            (pid_m, pid_n, split, Int32(0)), self._tile_idx < self._total
        )

    def advance_to_next_work(self, is_scheduler_warp=False, *, advance_count: int = 1, loc=None, ip=None):
        self._tile_idx += self._stride * advance_count
        self.num_tiles_executed += Int32(advance_count)

    def get_split_k_tile_range(self, k_tile_total, split_idx, *, loc=None, ip=None):
        start = split_idx * k_tile_total // self._split_k
        end = (split_idx + Int32(1)) * k_tile_total // self._split_k
        return start, end - start

    def producer_tail(self):
        pass

    def __extract_mlir_values__(self):
        values = []
        for value in (
            self._tile_idx,
            self.num_tiles_executed,
            self._total,
            self._stride,
            self._tiles_m,
            self._split_k,
        ):
            values += cutlass.extract_mlir_values(value)
        return values

    def __new_from_mlir_values__(self, values):
        fields = [
            self._tile_idx,
            self.num_tiles_executed,
            self._total,
            self._stride,
            self._tiles_m,
            self._split_k,
        ]
        rebuilt = []
        for field in fields:
            count = len(cutlass.extract_mlir_values(field))
            rebuilt.append(cutlass.new_from_mlir_values(field, values[:count]))
            values = values[count:]
        return MegakernelTileScheduler(*rebuilt, loc=self._loc)


class _TileCounter:
    """Minimal scheduler counter passed to Quack's epilogue for RevDetStreamK
    and grouped sibling execution."""

    def __init__(self, count: Int32, *, loc=None):
        self.num_tiles_executed = count
        self._loc = loc

    def __extract_mlir_values__(self):
        return cutlass.extract_mlir_values(self.num_tiles_executed)

    def __new_from_mlir_values__(self, values):
        return _TileCounter(
            cutlass.new_from_mlir_values(self.num_tiles_executed, values), loc=self._loc
        )


@cute.jit
def _wait_norm_epoch_warp(norm_counters: cute.Tensor, slot: Int32, target_epoch: Int32):
    """Producer-warp wait for the immediately preceding RMSNorm turnstile.

    Uses non-destructive ``ld.acquire.gpu`` polling instead of ``atomic_cas``
    so 48-132 waiting CTAs share the cache line cleanly without generating an
    L2 RMW atomic storm against the RMSNorm arrival counter.
    """
    tidx, _, _ = cute.arch.thread_idx()
    if (tidx % Int32(32)) == Int32(0):
        ptr = norm_counters.iterator + slot
        seen = cute.arch.load(ptr, Int32, sem="acquire", scope="gpu")
        while seen < target_epoch:
            seen = cute.arch.load(ptr, Int32, sem="acquire", scope="gpu")
    cute.arch.sync_warp()


class _Element:
    """A tensor binding of the generated epilogue that reads one value: the
    C register of the output element being finished."""

    def __init__(self, value):
        self.value = value

    def __getitem__(self, coord):
        return self.value


class QuackGemmSm90(GemmDefaultSm90):
    """quack's SM90 GEMM in a MegaBake table launch: BF16, FP32 accumulation,
    swapAB (A = weight rows on M, B = token rows on N, D = the transposed
    output, M-major), one MMA warpgroup (tile_m 64, or 128 = 64 + 64 for a
    paired GEMM), cluster 1, no pingpong, optional serial split-K."""

    def __init__(
        self,
        tile_n: int = 32,
        *,
        tile_m: int = 64,
        paired: bool = False,
        bias_features: int = 0,
        epilogues=(),
        c_operand: int | None = None,
        add_to_output: bool = False,
        capacity: int = QUACK_TABLE_SHARED_BYTES,
        mnk: tuple[int, int, int] | None = None,
        split_k: int = 1,
        split_k_mode: int = SplitKMode.SERIAL,
        stream_k: bool = False,
        stream_k_slices: int = 0,
        hybrid_tail: tuple[int, int, int, int] | None = None,
        segment_tiles: tuple[int, ...] | None = None,
        mbar_offset: int = -1,
        flag_offset: int = -1,
    ):
        assert not (paired and split_k > 1), "paired quack GEMMs are unsplit"
        cta_tile_m = 128 if paired else int(tile_m)
        assert cta_tile_m in (64, 128), f"unsupported QuackGemmSm90 tile_m={cta_tile_m}"
        super().__init__(
            Float32,
            BFloat16,
            (cta_tile_m, tile_n, 64),
            (1, 1, 1),
            pingpong=False,
            is_persistent=True,
            use_pdl=False,
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
        if cta_tile_m > 64:
            # One warpgroup computes both 64-row halves: the WGMMA atom
            # repeats along M, so for paired GEMMs a thread holds row r of the
            # gate and of the up product, and for unpaired wide GEMMs (e.g.
            # LM_head) one CTA covers 128 output rows per tile in 256 threads.
            self.atom_layout_mnk = (1, 1, 1)
            self.mma_warp_groups = 1
            self.threads_per_cta = 2 * self.num_threads_per_warp_group
            self.num_epi_warps = 4
            self.epilogue_barrier = pipeline.NamedBarrier(
                barrier_id=int(self.epilogue_barrier.barrier_id), num_threads=128
            )
            self.ab_load_warp_id = 4
        assert self.mma_warp_groups == 1 and self.threads_per_cta == BODY_THREADS
        self.paired = paired
        self.bias_features = bias_features
        self.epilogues = tuple(epilogues)
        # Index, in every epilogue kind's tensors, of the operand read at the
        # output coordinates (the residual): loaded as quack's C operand.
        assert c_operand is None or (epilogues and not paired)
        assert not (add_to_output and c_operand is not None)
        self.c_operand = c_operand
        self.add_to_output = add_to_output
        self.capacity = capacity
        # Problem shape (M features, N tokens, K). Given, the TMA templates
        # get static layouts: shapes, tile counts and offsets are then
        # constants instead of kernel parameters the phase loop keeps live.
        self.mnk = mnk
        self.stream_k = stream_k
        self.stream_k_slices = int(stream_k_slices)
        self.hybrid_tail = tuple(hybrid_tail) if hybrid_tail is not None else None
        self.segment_tiles = tuple(segment_tiles) if segment_tiles is not None else None
        self.mbar_offset = int(mbar_offset)
        self.flag_offset = int(flag_offset)
        self.shared_storage = quack_shared_storage(capacity)
        # Rows of one output (D) tile: a paired tile's halves make 64 outputs;
        # an unpaired tile outputs all ``cta_tile_m`` rows.
        self.out_tile_m = 64 if paired else cta_tile_m

    # ---------------------------------------------------------------- setup
    def _compute_stages(self, *args, **kwargs):
        """quack's stage heuristic within the lent capacity (its smem budget
        argument is the device's; the mbarriers live outside ``data``)."""
        args = list(args)
        args[7] = self.capacity + 1024
        return GemmDefaultSm90._compute_stages.__func__(type(self), *args, **kwargs)

    def _configure(self):
        """``GemmSm90.__call__``'s static setup for the swapAB decode GEMM.
        Layouts and copies are IR values, so ``prepare`` (host) and
        ``run_table`` (device) each build their own."""
        self.a_dtype = self.b_dtype = self.d_dtype = BFloat16
        self.c_dtype = BFloat16 if self.c_operand is not None else None
        self.sf_dtype = None
        self.a_smem_dtype = self.b_smem_dtype = BFloat16
        self.a_tma_internal_dtype = self.b_tma_internal_dtype = None
        self.a_layout = LayoutEnum.ROW_MAJOR  # K-major weight
        self.b_layout = LayoutEnum.ROW_MAJOR  # K-major activation
        self.d_layout = LayoutEnum.COL_MAJOR  # swapAB: D = output^T, M-major
        # C (the residual) is the output's layout: output^T, M-major.
        self.c_layout = LayoutEnum.COL_MAJOR if self.c_operand is not None else None
        self.varlen_m = self.varlen_k = False
        epilogue_args = self.EpilogueArguments(add_to_output=self.add_to_output)
        self._setup_attributes(epilogue_args)
        assert self.ab_stage + self.epi_c_stage <= MAX_STAGES
        self.epilogue_params = self.epi_to_underlying_arguments(epilogue_args)
        self.epi_load_bytes_per_stage = (
            cute.size_in_bytes(BFloat16, cute.slice_(self.epi_c_smem_layout_staged, (None, None, 0)))
            if self.c_operand is not None
            else 0
        )
        a_bytes = cute.size_in_bytes(BFloat16, cute.slice_(self.a_smem_layout_staged, (None, None, 0)))
        b_bytes = cute.size_in_bytes(BFloat16, cute.slice_(self.b_smem_layout_staged, (None, None, 0)))
        self.num_tma_load_bytes = a_bytes + b_bytes
        # Byte offsets in the lent ``data``: D stages, C stages, A, then B.
        self.d_offset = 0
        self.c_offset = _round_up(cute.cosize(self.epi_smem_layout_staged) * 2)
        self.a_offset = self.c_offset + (
            _round_up(cute.cosize(self.epi_c_smem_layout_staged) * 2) if self.c_operand is not None else 0
        )
        self.b_offset = self.a_offset + _round_up(cute.cosize(self.a_smem_layout_staged) * 2)
        used = self.b_offset + cute.cosize(self.b_smem_layout_staged) * 2
        assert used <= self.capacity, (used, self.capacity)
        # TMA writes A in 64-row boxes. A paired stage s is half-stages 2s
        # (gate) and 2s + 1 (up) of a 64-row layout over the same memory: the
        # swizzle atoms stack along M, so rows 64-127 of a stage start where
        # the next 64-row stage would.
        self.a_tma_smem_layout_staged = (
            self._make_smem_layouts(
                (64, *self.cta_tile_shape_mnk[1:]),
                self.epi_tile,
                BFloat16,
                self.a_layout,
                BFloat16,
                self.b_layout,
                2 * self.ab_stage,
                BFloat16,
                self.d_layout,
                self.epi_stage,
                None,
                None,
                0,
            )[0]
            if self.paired
            else self.a_smem_layout_staged
        )
        if self.paired:
            # D tiles hold 64 outputs: row r of both products.
            self.epi_tile = (64, self.epi_tile[1])

    @cute.jit
    def prepare(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, max_active_clusters):
        """TMA atom templates for A (weight, (M, K, 1)), B (activation,
        (N, K, 1)) and D (output^T, (M, N, 1), M-major); descriptors are
        rewritten per phase by ``build_quack_table_descriptors``."""
        self._configure()
        if const_expr(self.mnk is not None):
            m, n, k = self.mnk
            # Build the atom with an N at least one TMA box wide: a static
            # one-token (N=1) layout yields a degenerate tensormap. The
            # descriptor is updated to the real (possibly 1) shape per phase.
            n_atom = max(n, 16)
            a = cute.make_tensor(a.iterator, cute.make_layout((m, k, 1), stride=(k, 1, m * k)))
            b = cute.make_tensor(
                b.iterator, cute.make_layout((n_atom, k, 1), stride=(k, 1, n_atom * k))
            )
            c = cute.make_tensor(
                c.iterator, cute.make_layout((m, n_atom, 1), stride=(1, m, m * n_atom))
            )
        a_smem_layout = cute.slice_(self.a_tma_smem_layout_staged, (None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, 0))
        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(
            a, a_smem_layout, (self.out_tile_m, self.cta_tile_shape_mnk[2]), 1
        )
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(
            b, b_smem_layout, (self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[2]), 1
        )
        tma_atom_d, tma_tensor_d = self._make_tma_epi_atoms_and_tensors(
            c,
            self.epi_smem_layout_staged,
            self.epi_tile,
            op_type="add" if self.add_to_output else "store",
        )
        prepared = (tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_d, tma_tensor_d)
        if const_expr(self.c_operand is not None):
            # C is read where D is written (same shape and layout).
            tma_atom_c, tma_tensor_c = self._make_tma_epi_atoms_and_tensors(
                c, self.epi_c_smem_layout_staged, self.epi_tile, op_type="load"
            )
            prepared = (*prepared, tma_atom_c, tma_tensor_c)
        return prepared

    # ----------------------------------------------------------- pipelines
    def make_ab_pipeline_on(self, tiled_mma, barrier_storage):
        """``GemmTmaBase.make_ab_pipeline`` (cluster 1, no gather) with its
        mbarriers in the lent storage instead of allocator-reserved smem."""
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, tiled_mma.size // cute.arch.WARP_SIZE
        )
        return pipeline.PipelineTmaAsync.create(
            num_stages=self.ab_stage,
            producer_group=producer_group,
            consumer_group=consumer_group,
            tx_count=self.num_tma_load_bytes,
            barrier_storage=barrier_storage,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            defer_sync=True,
        )

    def attach_ab_pipeline_on(self, tiled_mma, barrier_storage, tidx):
        """Attach to a pre-initialised AB ``PipelineTmaAsync`` in lent smem
        without running ``mbarrier_init`` (persistent mbarrier pools)."""
        base = barrier_storage.align(min_align=8)
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, tiled_mma.size // cute.arch.WARP_SIZE
        )

        def _attach_array(ptr, op_type, cg, arrive_count, tx_count):
            arr = object.__new__(pipeline.MbarrierArray)
            arr.barrier_storage = ptr
            arr.tx_count = tx_count
            arr.num_stages = self.ab_stage
            arr.op_type = op_type
            arr.cg = cg
            arr.arrive_count = arrive_count
            arr.mbarrier_layout = pipeline.MbarrierLayout.V0
            arr.name = ""
            arr.mbarrier_base = ptr
            return arr

        sync_full = _attach_array(
            base, pipeline.PipelineOp.TmaLoad, producer_group, 1, self.num_tma_load_bytes
        )
        sync_empty = _attach_array(
            base + self.ab_stage,
            pipeline.PipelineOp.AsyncThread,
            consumer_group,
            tiled_mma.size // cute.arch.WARP_SIZE,
            0,
        )
        _, is_sig = pipeline.PipelineTmaAsync.init_empty_barrier_arrive_signal(
            cute.make_layout((1, 1, 1, 1)), tidx, (1, 1)
        )
        return pipeline.PipelineTmaAsync(
            sync_full, sync_empty, self.ab_stage, None, None, is_sig
        )

    def _persistent_pool_offsets(self) -> tuple[int, int]:
        mbar_off = self.mbar_offset if self.mbar_offset >= 0 else (MAX_STAGES if self.paired else 0)
        flag_base = self.flag_offset if self.flag_offset >= 0 else (4 if self.paired else 0)
        return mbar_off, flag_base

    @cute.jit
    def init_persistent_mbar(self, storage):
        """Initialise this variant's persistent AB mbarrier pool and its saved
        producer/consumer pipeline state once in the megakernel prologue."""
        self._configure()
        mbar_off, flag_base = self._persistent_pool_offsets()
        if const_expr(
            mbar_off + 2 * self.ab_stage <= MAX_MBARRIERS and flag_base + 4 <= MAX_FLAGS
        ):
            self.make_ab_pipeline_on(self.tiled_mma, storage.mbar.data_ptr() + mbar_off)
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == Int32(0):
                flag_t = storage.flag.get_tensor(cute.make_layout(MAX_FLAGS))
                flag_t[flag_base + 0] = Int32(0)
                flag_t[flag_base + 1] = Int32(1)
                flag_t[flag_base + 2] = Int32(0)
                flag_t[flag_base + 3] = Int32(0)

    def make_epi_pipeline_on(self, barrier_storage):
        """``GemmBase.make_epi_pipeline`` (the C-load pipeline: one TMA
        producer, one arrive per epilogue warp) with its mbarriers in the lent
        storage."""
        return PipelineTmaAsync.create(
            num_stages=self.epi_c_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_epi_warps),
            tx_count=self.epi_load_bytes_per_stage,
            barrier_storage=barrier_storage,
            defer_sync=True,
            elect_one_release=True,
            syncwarp_before_release=True,
        )

    # ------------------------------------------------------------- epilogue
    @cute.jit
    def epi_begin(
        self,
        params,
        epi_smem_tensors,
        epi_tile,
        tiled_copy_t2r,
        tiled_copy_r2s,
        tile_coord_mnkl,
        varlen_manager,
        epilogue_barrier,
        tidx,
        tRS_rD_layout=None,
    ):
        results = super().epi_begin(
            params,
            epi_smem_tensors,
            epi_tile,
            tiled_copy_t2r,
            tiled_copy_r2s,
            tile_coord_mnkl,
            varlen_manager,
            epilogue_barrier,
            tidx,
            tRS_rD_layout,
        )
        if const_expr(self._has_element_epilogue()):
            # Each D register's (m, n) in the CTA tile, in tRS_rD order.
            tDcD = partition_for_epilogue(
                cute.make_identity_tensor(self.cta_tile_shape_mnk[:2]),
                epi_tile,
                tiled_copy_r2s,
                tidx,
                True,
            )
            results = {**results, "_megabake": (tDcD, tile_coord_mnkl, self._phase_epilogue())}
        return results

    def epi_begin_loop(self, params, epi_tensors, epi_coord):
        loop = super().epi_begin_loop(params, epi_tensors, epi_coord)
        if const_expr(self._has_element_epilogue()):
            tDcD, tile_coord_mnkl, state = epi_tensors["_megabake"]
            loop = {
                **loop,
                "_megabake": (
                    tDcD[None, None, None, epi_coord[0], epi_coord[1]],
                    tile_coord_mnkl,
                    state,
                ),
            }
        return loop

    @cute.jit
    def epi_visit_subtile(self, params, epi_loop_tensors, tRS_rD, tRS_rC=None):
        # C is MegaBake's epilogue operand, not quack's ``D = AB + C``.
        outs = super().epi_visit_subtile(params, epi_loop_tensors, tRS_rD, None)
        if const_expr(self._has_element_epilogue()):
            tDcD, tile_coord_mnkl, state = epi_loop_tensors["_megabake"]
            for i in cutlass.range_constexpr(cute.size(tRS_rD)):
                coord = tDcD[i]
                feature = tile_coord_mnkl[0] * self.cta_tile_shape_mnk[0] + coord[0]
                token = tile_coord_mnkl[1] * self.cta_tile_shape_mnk[1] + coord[1]
                element_state = state
                if const_expr(self.c_operand is not None):
                    element_state = self._with_c(state, tRS_rC[i])
                tRS_rD[i] = self._finish(tRS_rD[i], Float32(0.0), token, feature, element_state)
        return outs

    def _with_c(self, state, value):
        """``state`` with every kind's C operand replaced by this element's
        value of the C tile (the generated epilogue reads ``tensors[c][o0,
        o1]`` at this element's output coordinates)."""
        kind, tensors, bias, extent_m, extent_n = state
        tensors = tuple(
            tuple(_Element(value) if j == self.c_operand else t for j, t in enumerate(kind_tensors))
            for kind_tensors in tensors
        )
        return kind, tensors, bias, extent_m, extent_n

    def _has_element_epilogue(self) -> bool:
        return len(self.epilogues) > 0 or self.bias_features > 0

    def _phase_epilogue(self):
        """This phase's (kind, tensors, bias, extents) for ``_finish``."""
        kind, tensors = Int32(0), ()
        if const_expr(len(self.epilogues) > 0):
            kind, tensors = self._epilogue_state()
        bias = None
        if const_expr(self.bias_features > 0):
            bias = cute.make_tensor(
                cute.make_ptr(BFloat16, self._bias_address, cute.AddressSpace.gmem, assumed_align=2),
                cute.make_layout(self.bias_features),
            )
        return kind, tensors, bias, self._extent_m, self._extent_n

    @cute.jit
    def _finish(self, accumulator, accumulator_1, token, feature, state):
        """MegaBake's epilogue of one output element, as FP32 for quack's
        store convert (exact: the generated epilogue already rounded it):
        the bias added in FP32 (addmm), or epilogue ``kind``'s expression
        at output (token, feature) (``HopperWgmmaGemmPersistentKernel.
        _apply_epilogue``)."""
        kind, tensors, bias, extent_m, extent_n = state
        value = accumulator
        if const_expr(self.bias_features > 0):
            if feature < extent_m:
                value = accumulator + bias[feature].to(Float32)
        # The generated epilogues guard their own loads; the TMA store clips
        # what they compute outside the output.
        for index in cutlass.range_constexpr(len(self.epilogues)):
            if kind == index + 1:
                value = (
                    self.epilogues[index](value, accumulator_1, token, feature, tensors[index])
                    .to(BFloat16)
                    .to(Float32)
                )
        return value

    @cute.jit
    def _paired_epilogue(
        self,
        acc,
        tiled_mma,
        sD,
        copy_D,
        epi_store_pipeline,
        tile_coord_mnkl,
        tile_scheduler,
        tidx,
        is_tma_warp,
    ):
        """One 64-row D tile from a 128-row paired accumulator: quack's
        epilogue steps (R2S, fence, barrier, TMA store) per (64, epi_n)
        subtile, whose values are ``post(gate row r, up row r)``: subtile
        (0, n) of the accumulator is the gate's, (1, n) the up's."""
        tiled_copy_r2s, tRS_rD, tRS_sD = self.epilog_smem_store_and_partition(
            tiled_mma, self.d_layout, self.d_dtype, sD, tidx
        )
        tRS_rAcc = self.epi_retile_acc(acc, tRS_rD, tiled_copy_r2s)
        r_up = cute.make_rmem_tensor_like(tRS_rD)
        r_out = cute.make_rmem_tensor_like(tRS_rD, self.d_dtype)
        tDcD = partition_for_epilogue(
            cute.make_identity_tensor((64, self.cta_tile_shape_mnk[1])),
            self.epi_tile,
            tiled_copy_r2s,
            tidx,
            True,
        )
        state = self._phase_epilogue()
        epi_n = self.cta_tile_shape_mnk[1] // self.epi_tile[1]
        for n in cutlass.range_constexpr(epi_n):
            self.epi_load_acc_subtile(tRS_rAcc, tRS_rD, (0, n))
            self.epi_load_acc_subtile(tRS_rAcc, r_up, (1, n))
            tDcD_n = tDcD[None, None, None, 0, n]
            for i in cutlass.range_constexpr(cute.size(tRS_rD)):
                coord = tDcD_n[i]
                feature = tile_coord_mnkl[0] * 64 + coord[0]
                token = tile_coord_mnkl[1] * self.cta_tile_shape_mnk[1] + coord[1]
                tRS_rD[i] = self._finish(tRS_rD[i], r_up[i], token, feature, state)
            r_out.store(tRS_rD.load().to(self.d_dtype))
            epi_buffer = (tile_scheduler.num_tiles_executed * epi_n + n) % self.epi_stage
            if is_tma_warp:
                epi_store_pipeline.producer_acquire()
            self.epilogue_barrier.arrive_and_wait()
            cute.copy(tiled_copy_r2s, r_out, tRS_sD[None, None, None, epi_buffer])
            cute.arch.fence_view_async_shared()
            self.epilogue_barrier.arrive_and_wait()
            if is_tma_warp:
                copy_D(src_idx=epi_buffer, dst_idx=(0, n))
                epi_store_pipeline.producer_commit()

    # ---------------------------------------------------------------- shell
    def _split_epilogue_params(self, split_state, tiles_m, tiles_n):
        """The epilogue params with this phase's split-K semaphore and f32
        partial workspace laid over MegaBake's global phase scratch."""
        floats, counters, float_base, counter_base = split_state
        tile_elems = self.cta_tile_shape_mnk[0] * self.cta_tile_shape_mnk[1]
        semaphore = cute.make_tensor(
            cute.make_ptr(
                Int32,
                (counters.iterator + counter_base).toint(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            cute.make_layout((tiles_m, tiles_n, 1), stride=(tiles_n, 1, tiles_m * tiles_n)),
        )
        workspace = cute.make_tensor(
            cute.make_ptr(
                Float32,
                (floats.iterator + float_base).toint(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            cute.make_layout(
                (tile_elems, tiles_m, tiles_n, 1),
                stride=(
                    1,
                    tiles_n * tile_elems,
                    tile_elems,
                    tiles_m * tiles_n * tile_elems,
                ),
            ),
        )
        return replace(
            self.epilogue_params,
            split_k_semaphore=semaphore,
            split_k_workspace=workspace,
        )

    @cute.jit
    def _prefetch_weights(self, prefetch, tidx, first_warp):
        """Warm the next table GEMM's first-wave weight rows into L2. Every
        CTA prefetches rows of tile ``block`` (its first-wave tile in the
        next phase), so collectively the CTAs cover tiles 0..workers-1."""
        base, extent_m, row_stride, row_bytes = prefetch
        if row_bytes > 0:
            _, _, block = cute.arch.block_idx()
            row0 = block * 64
            if row0 < extent_m:
                lines = row_bytes // 128
                if lines > 0:
                    threads = (self.threads_per_cta // 32 - first_warp) * 32
                    lane_tidx = tidx - first_warp * 32
                    for i in cutlass.range(lane_tidx, 64 * lines, threads, unroll=1):
                        row = row0 + i // lines
                        if row < extent_m:
                            pointer = cute.make_ptr(
                                cutlass.Int8,
                                cutlass.Int64(base)
                                + cutlass.Int64(row) * cutlass.Int64(row_stride)
                                + cutlass.Int64(i % lines) * 128,
                                cute.AddressSpace.gmem,
                            )
                            cute.arch.prefetch(pointer.llvm_ptr, cache_level="L2")

    @cute.jit
    def _seg_and_local_m(self, pid_m: Int32):
        seg = Int32(0)
        local_m = pid_m
        prefix = 0
        for s in cutlass.range_constexpr(len(self.segment_tiles) - 1):
            prefix += self.segment_tiles[s]
            in_next = Int32(pid_m >= Int32(prefix))
            seg += in_next
            local_m -= in_next * Int32(self.segment_tiles[s])
        return seg, local_m

    @cute.jit
    def _preload_a_then_norm_wait(
        self,
        ab_pipeline,
        ab_producer_state,
        copy_A,
        copy_A2,
        copy_B,
        desc_b,
        k_tile_cnt: Int32,
        k_tile_start: Int32,
        norm_wait,
        tma_rebuilt=None,
    ):
        """Hide RMSNorm turnstile latency behind cold-HBM weight loads:
        issue up to ``ab_stage - 1`` stages of A (and A2 if paired) *before*
        waiting on the norm turnstile, then acquire desc_b + fence_proxy and
        issue matching B copies onto the exact same stage mbarriers. Returns
        ``(updated_producer_state, preloaded_count)``."""
        # Fast-skip split A-preload when the norm epoch is already published
        # (e.g. CTAs that just ran RMSNorm themselves): start fused A+B immediately.
        preloaded = Int32(0)
        if (
            cute.arch.load(
                norm_wait[0].iterator + norm_wait[1], Int32, sem="acquire", scope="gpu"
            )
            >= norm_wait[2]
        ):
            if const_expr(tma_rebuilt is None):
                cpasync.fence_tma_desc_acquire(desc_b)
            else:
                if tma_rebuilt != Int32(0):
                    cpasync.fence_tma_desc_acquire(desc_b)
            cute.arch.fence_proxy("async.global")
        else:
            preload_cap = int(os.environ.get("MEGABAKE_NORM_PRELOAD_STAGES", "16"))
            preload = cutlass.min(Int32(max(1, min(self.ab_stage, preload_cap))), k_tile_cnt)
            b_state = ab_producer_state.clone()
            for pk in cutlass.range(0, preload, unroll=1):
                ab_pipeline.producer_acquire(ab_producer_state)
                tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
                smem_idx = ab_producer_state.index
                copy_A(k_tile_start + pk, smem_idx, tma_bar_ptr=tma_bar_ptr)
                if const_expr(copy_A2 is not None):
                    copy_A2(k_tile_start + pk, smem_idx, tma_bar_ptr=tma_bar_ptr)
                ab_pipeline.producer_commit(ab_producer_state)
                ab_producer_state.advance()
            _wait_norm_epoch_warp(norm_wait[0], norm_wait[1], norm_wait[2])
            if const_expr(tma_rebuilt is None):
                cpasync.fence_tma_desc_acquire(desc_b)
            else:
                if tma_rebuilt != Int32(0):
                    cpasync.fence_tma_desc_acquire(desc_b)
            cute.arch.fence_proxy("async.global")
            for pk in cutlass.range(0, preload, unroll=1):
                tma_bar_ptr = ab_pipeline.producer_get_barrier(b_state)
                copy_B(k_tile_start + pk, b_state.index, tma_bar_ptr=tma_bar_ptr)
                b_state.advance()
            preloaded = preload
        return ab_producer_state, preloaded

    @cute.jit
    def run_table(
        self,
        prepared,
        storage,
        descriptors,
        rotated_block,
        split_state=None,
        bias_address=None,
        c_address=None,
        epilogue_state=None,
        publish=None,
        prefetch=None,
        stream_k_sem=None,
        norm_wait=None,
        persistent_mbar: cutlass.Constexpr = False,
        tma_rebuilt=None,
    ):
        """One table-launched GEMM phase on the 256 body threads: warps 0-3
        run quack's MMA and epilogue, warp 4 its TMA loads. ``descriptors``
        are this phase's (A, B, D, second A) table descriptors (generic
        pointers); ``storage`` is the launch's ``quack_shared_storage``.
        ``split_state`` is (FP32 partials, Int32 tile counters, this phase's
        float offset, counter offset) for a split-K variant; ``c_address``
        (G0's) is unused and D stores through its descriptor. ``publish`` is
        codegen's per-phase counter mode, passed to every unsplit variant
        once some phase of the launch publishes; quack phases declare no
        counters (``SyncContract()``), so their mode is always 0.
        ``prefetch`` is codegen's next-table-GEMM descriptor (A slot address,
        M, row stride bytes, row bytes); this phase's idle warps warm those
        weight rows into L2 while the mainloop runs."""
        if const_expr(publish is not None):
            trap_if(publish[1] != 0)
        tma_atom_a, mA_mkl, tma_atom_b, mB_nkl, tma_atom_d, mD_mnl = prepared[:6]
        has_c = const_expr(self.c_operand is not None)
        self._configure()
        self._epilogue_state = epilogue_state
        self._bias_address = bias_address
        self._extent_m = cute.size(mD_mnl, mode=[0])
        self._extent_n = cute.size(mD_mnl, mode=[1])
        # Slot 3 is the second A of a paired GEMM, C of one with a C operand.
        desc_a, desc_b, desc_d, desc_a2 = descriptors
        desc_c = desc_a2
        tiled_mma = self.tiled_mma
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        _, _, workers = cute.arch.grid_dim()

        # The lent shared memory: per-phase mbarriers, D, A and B stages.
        data = storage.data.data_ptr()
        sD = cute.make_tensor(
            cute.recast_ptr(data + self.d_offset, self.epi_smem_layout_staged.inner, dtype=BFloat16),
            self.epi_smem_layout_staged.outer,
        )
        sA = cute.make_tensor(
            cute.recast_ptr(data + self.a_offset, self.a_smem_layout_staged.inner, dtype=BFloat16),
            self.a_smem_layout_staged.outer,
        )
        sA_tma = cute.make_tensor(
            cute.recast_ptr(data + self.a_offset, self.a_tma_smem_layout_staged.inner, dtype=BFloat16),
            self.a_tma_smem_layout_staged.outer,
        )
        sB = cute.make_tensor(
            cute.recast_ptr(data + self.b_offset, self.b_smem_layout_staged.inner, dtype=BFloat16),
            self.b_smem_layout_staged.outer,
        )
        mbar_off, flag_base = self._persistent_pool_offsets()
        use_persist = const_expr(
            bool(persistent_mbar)
            and not has_c
            and (mbar_off + 2 * self.ab_stage <= MAX_MBARRIERS)
            and (flag_base + 4 <= MAX_FLAGS)
        )
        flag_t = storage.flag.get_tensor(cute.make_layout(MAX_FLAGS))
        sC, epi_pipeline = None, None
        if const_expr(use_persist):
            ab_pipeline = self.attach_ab_pipeline_on(
                tiled_mma, storage.mbar.data_ptr() + mbar_off, tidx
            )
        else:
            ab_pipeline = self.make_ab_pipeline_on(tiled_mma, storage.mbar.data_ptr())
            if const_expr(has_c):
                sC = cute.make_tensor(
                    cute.recast_ptr(data + self.c_offset, self.epi_c_smem_layout_staged.inner, dtype=BFloat16),
                    self.epi_c_smem_layout_staged.outer,
                )
                epi_pipeline = self.make_epi_pipeline_on(storage.mbar.data_ptr() + 2 * self.ab_stage)
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier(barrier_id=PHASE_BARRIER, number_of_threads=BODY_THREADS)

        tiles_m = cute.ceil_div(cute.size(mA_mkl, mode=[0]), self.out_tile_m)
        tiles_n = cute.ceil_div(cute.size(mB_nkl, mode=[0]), self.cta_tile_shape_mnk[1])
        TileSchedulerCls = partial(
            MegakernelTileScheduler.create,
            rotated_block,
            tiles_m * tiles_n * self.split_k,
            workers,
            tiles_m,
            self.split_k,
        )
        k_tile_total = cute.ceil_div(cute.size(mB_nkl, mode=[1]), self.cta_tile_shape_mnk[2])
        epilogue_params = (
            self._split_epilogue_params(split_state, tiles_m, tiles_n)
            if const_expr(self.split_k > 1)
            else self.epilogue_params
        )
        # Subtile order of quack's epilogue (``GemmBase.epilogue``).
        epi_tile_shape = cute.zipped_divide(
            cute.make_layout((self.out_tile_m, self.cta_tile_shape_mnk[1])), self.epi_tile
        ).shape[1]
        epi_tile_layout = cute.make_ordered_layout(
            epi_tile_shape, order=(0, 1) if const_expr(self.epi_m_major) else (1, 0)
        )
        epi_tile_num = cute.size(epi_tile_shape)

        if warp_idx >= self.ab_load_warp_id:
            if warp_idx == self.ab_load_warp_id:
                if const_expr(tma_rebuilt is None):
                    cpasync.fence_tma_desc_acquire(desc_a)
                    if const_expr(self.paired):
                        cpasync.fence_tma_desc_acquire(desc_a2)
                else:
                    if tma_rebuilt != Int32(0):
                        cpasync.fence_tma_desc_acquire(desc_a)
                        if const_expr(self.paired):
                            cpasync.fence_tma_desc_acquire(desc_a2)
                need_norm_wait = Int32(0)
                if const_expr(norm_wait is not None):
                    if norm_wait[2] > Int32(0):
                        need_norm_wait = Int32(1)
                if need_norm_wait == Int32(0):
                    if const_expr(tma_rebuilt is None):
                        cpasync.fence_tma_desc_acquire(desc_b)
                    else:
                        if tma_rebuilt != Int32(0):
                            cpasync.fence_tma_desc_acquire(desc_b)
                    # Earlier phases wrote the activation with generic stores
                    # before the grid barrier; order them before TMA reads.
                    cute.arch.fence_proxy("async.global")
                if const_expr(use_persist):
                    ab_producer_state = PipelineStateWAdvance(
                        self.ab_stage, Int32(0), flag_t[flag_base + 0], flag_t[flag_base + 1]
                    )
                else:
                    ab_producer_state = make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.ab_stage
                    )
                if const_expr(
                    self.stream_k
                    and self.stream_k_slices > 1
                    and self.add_to_output
                    and self.split_k == 1
                    and not self.paired
                ):
                    if const_expr(norm_wait is not None):
                        if need_norm_wait != Int32(0):
                            _wait_norm_epoch_warp(norm_wait[0], norm_wait[1], norm_wait[2])
                            if const_expr(tma_rebuilt is None):
                                cpasync.fence_tma_desc_acquire(desc_b)
                            else:
                                if tma_rebuilt != Int32(0):
                                    cpasync.fence_tma_desc_acquire(desc_b)
                            cute.arch.fence_proxy("async.global")
                    total_tiles = tiles_m * tiles_n
                    total_units = total_tiles * k_tile_total
                    w0 = rotated_block * total_units // workers
                    w1 = (rotated_block + Int32(1)) * total_units // workers
                    if w0 < w1:
                        start_p = w0 // k_tile_total
                        end_p = (w1 - Int32(1)) // k_tile_total
                        has_nf = Int32(0)
                        p_nf = Int32(0)
                        ks_nf = Int32(0)
                        ke_nf = Int32(0)
                        has_fin = Int32(0)
                        p_fin = Int32(0)
                        ks_fin = Int32(0)
                        ke_fin = Int32(0)
                        if start_p == end_p:
                            tile_k0 = start_p * k_tile_total
                            ks = w0 - tile_k0
                            ke = w1 - tile_k0
                            if ke == k_tile_total:
                                has_fin = Int32(1)
                                p_fin = start_p
                                ks_fin = ks
                                ke_fin = ke
                            else:
                                has_nf = Int32(1)
                                p_nf = start_p
                                ks_nf = ks
                                ke_nf = ke
                        else:
                            has_fin = Int32(1)
                            p_fin = start_p
                            ks_fin = w0 - start_p * k_tile_total
                            ke_fin = k_tile_total
                            has_nf = Int32(1)
                            p_nf = end_p
                            ks_nf = Int32(0)
                            ke_nf = w1 - end_p * k_tile_total
                        if has_nf == Int32(1):
                            pid_n_nf = p_nf // tiles_m
                            pid_m_nf = p_nf - pid_n_nf * tiles_m
                            gA_mk_nf = cute.local_tile(
                                mA_mkl[None, None, 0],
                                (64, self.cta_tile_shape_mnk[2]),
                                (pid_m_nf, None),
                            )
                            copy_A_nf = copy_utils.tma_get_block_copy_fn(
                                tma_atom_a, src_tensor=gA_mk_nf, dst_tensor=sA_tma, tma_desc_ptr=desc_a
                            )
                            gB_nk_nf = cute.local_tile(
                                mB_nkl[None, None, 0],
                                (self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[2]),
                                (pid_n_nf, None),
                            )
                            copy_B_nf = copy_utils.tma_get_block_copy_fn(
                                tma_atom_b, src_tensor=gB_nk_nf, dst_tensor=sB, tma_desc_ptr=desc_b
                            )
                            ab_producer_state = self.load_tma(
                                ab_pipeline,
                                ab_producer_state,
                                [copy_A_nf, None, copy_B_nf],
                                ke_nf - ks_nf,
                                k_tile_start=ks_nf,
                            )
                        if has_fin == Int32(1):
                            pid_n_f = p_fin // tiles_m
                            pid_m_f = p_fin - pid_n_f * tiles_m
                            gA_mk_f = cute.local_tile(
                                mA_mkl[None, None, 0],
                                (64, self.cta_tile_shape_mnk[2]),
                                (pid_m_f, None),
                            )
                            copy_A_f = copy_utils.tma_get_block_copy_fn(
                                tma_atom_a, src_tensor=gA_mk_f, dst_tensor=sA_tma, tma_desc_ptr=desc_a
                            )
                            gB_nk_f = cute.local_tile(
                                mB_nkl[None, None, 0],
                                (self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[2]),
                                (pid_n_f, None),
                            )
                            copy_B_f = copy_utils.tma_get_block_copy_fn(
                                tma_atom_b, src_tensor=gB_nk_f, dst_tensor=sB, tma_desc_ptr=desc_b
                            )
                            ab_producer_state = self.load_tma(
                                ab_pipeline,
                                ab_producer_state,
                                [copy_A_f, None, copy_B_f],
                                ke_fin - ks_fin,
                                k_tile_start=ks_fin,
                            )
                elif const_expr(self.hybrid_tail is not None and self.paired and self.split_k == 1):
                    dp_waves, workers_c, tail_tiles, tail_splits = self.hybrid_tail
                    gB_nk = cute.local_tile(
                        mB_nkl[None, None, 0],
                        (self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[2]),
                        (Int32(0), None),
                    )
                    copy_B = copy_utils.tma_get_block_copy_fn(
                        tma_atom_b, src_tensor=gB_nk, dst_tensor=sB, tma_desc_ptr=desc_b
                    )
                    for w_step in cutlass.range(0, dp_waves, unroll=1):
                        pid_m = rotated_block + w_step * Int32(workers_c)
                        gA_mk = cute.local_tile(
                            mA_mkl[None, None, 0], (64, self.cta_tile_shape_mnk[2]), (pid_m, None)
                        )
                        copy_gate = copy_utils.tma_get_block_copy_fn(
                            tma_atom_a, src_tensor=gA_mk, dst_tensor=sA_tma, tma_desc_ptr=desc_a
                        )
                        copy_up = copy_utils.tma_get_block_copy_fn(
                            tma_atom_a, src_tensor=gA_mk, dst_tensor=sA_tma, tma_desc_ptr=desc_a2
                        )

                        def cA_dp(src_idx, dst_idx, **kwargs):
                            copy_gate(src_idx, 2 * dst_idx, **kwargs)

                        def cA2_dp(src_idx, dst_idx, **kwargs):
                            copy_up(src_idx, 2 * dst_idx + 1, **kwargs)

                        k_load_start = Int32(0)
                        k_load_cnt = k_tile_total
                        if const_expr(norm_wait is not None):
                            if need_norm_wait != Int32(0):
                                ab_producer_state, preloaded = self._preload_a_then_norm_wait(
                                    ab_pipeline,
                                    ab_producer_state,
                                    cA_dp,
                                    cA2_dp,
                                    copy_B,
                                    desc_b,
                                    k_tile_total,
                                    Int32(0),
                                    norm_wait,
                                    tma_rebuilt=tma_rebuilt,
                                )
                                need_norm_wait = Int32(0)
                                k_load_start = preloaded
                                k_load_cnt = k_tile_total - preloaded
                        if k_load_cnt > Int32(0):
                            ab_producer_state = self.load_tma(
                                ab_pipeline,
                                ab_producer_state,
                                [cA_dp, cA2_dp, copy_B],
                                k_load_cnt,
                                k_tile_start=k_load_start,
                            )
                    if const_expr(norm_wait is not None and dp_waves == 0):
                        if need_norm_wait != Int32(0):
                            _wait_norm_epoch_warp(norm_wait[0], norm_wait[1], norm_wait[2])
                            if const_expr(tma_rebuilt is None):
                                cpasync.fence_tma_desc_acquire(desc_b)
                            else:
                                if tma_rebuilt != Int32(0):
                                    cpasync.fence_tma_desc_acquire(desc_b)
                            cute.arch.fence_proxy("async.global")
                    if rotated_block < Int32(tail_tiles * tail_splits):
                        tail_idx = rotated_block // Int32(tail_splits)
                        s_idx = rotated_block - tail_idx * Int32(tail_splits)
                        pid_m = Int32(dp_waves * workers_c) + tail_idx
                        ks = (s_idx * k_tile_total) // Int32(tail_splits)
                        ke = ((s_idx + Int32(1)) * k_tile_total) // Int32(tail_splits)
                        gA_mk_sk = cute.local_tile(
                            mA_mkl[None, None, 0], (64, self.cta_tile_shape_mnk[2]), (pid_m, None)
                        )
                        copy_gate_sk = copy_utils.tma_get_block_copy_fn(
                            tma_atom_a, src_tensor=gA_mk_sk, dst_tensor=sA_tma, tma_desc_ptr=desc_a
                        )
                        copy_up_sk = copy_utils.tma_get_block_copy_fn(
                            tma_atom_a, src_tensor=gA_mk_sk, dst_tensor=sA_tma, tma_desc_ptr=desc_a2
                        )

                        def cA_sk(src_idx, dst_idx, **kwargs):
                            copy_gate_sk(src_idx, 2 * dst_idx, **kwargs)

                        def cA2_sk(src_idx, dst_idx, **kwargs):
                            copy_up_sk(src_idx, 2 * dst_idx + 1, **kwargs)

                        ab_producer_state = self.load_tma(
                            ab_pipeline,
                            ab_producer_state,
                            [cA_sk, cA2_sk, copy_B],
                            ke - ks,
                            k_tile_start=ks,
                        )
                else:
                    tile_scheduler = TileSchedulerCls()
                    work_tile = tile_scheduler.initial_work_tile_info()
                    while work_tile.is_valid_tile:
                        tile_coord_mnkl = work_tile.tile_idx
                        # (out_tile_m, bK, RestK) weight rows of this tile
                        gA_mk = cute.local_tile(
                            mA_mkl[None, None, 0], (self.out_tile_m, self.cta_tile_shape_mnk[2]), (tile_coord_mnkl[0], None)
                        )
                        copy_A = copy_utils.tma_get_block_copy_fn(
                            tma_atom_a, src_tensor=gA_mk, dst_tensor=sA_tma, tma_desc_ptr=desc_a
                        )
                        copy_A2 = None
                        if const_expr(self.paired):
                            copy_gate = copy_A
                            copy_up = copy_utils.tma_get_block_copy_fn(
                                tma_atom_a, src_tensor=gA_mk, dst_tensor=sA_tma, tma_desc_ptr=desc_a2
                            )

                            def copy_A(src_idx, dst_idx, **kwargs):
                                copy_gate(src_idx, 2 * dst_idx, **kwargs)

                            def copy_A2(src_idx, dst_idx, **kwargs):
                                copy_up(src_idx, 2 * dst_idx + 1, **kwargs)

                        gB_nk = cute.local_tile(
                            mB_nkl[None, None, 0],
                            (self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[2]),
                            (tile_coord_mnkl[1], None),
                        )
                        copy_B = copy_utils.tma_get_block_copy_fn(
                            tma_atom_b, src_tensor=gB_nk, dst_tensor=sB, tma_desc_ptr=desc_b
                        )
                        k_start, k_count = tile_scheduler.get_split_k_tile_range(
                            k_tile_total, tile_coord_mnkl[2]
                        )
                        k_load_start = k_start
                        k_load_cnt = k_count
                        if const_expr(norm_wait is not None):
                            if need_norm_wait != Int32(0):
                                ab_producer_state, preloaded = self._preload_a_then_norm_wait(
                                    ab_pipeline,
                                    ab_producer_state,
                                    copy_A,
                                    copy_A2,
                                    copy_B,
                                    desc_b,
                                    k_count,
                                    k_start,
                                    norm_wait,
                                    tma_rebuilt=tma_rebuilt,
                                )
                                need_norm_wait = Int32(0)
                                k_load_start = k_start + preloaded
                                k_load_cnt = k_count - preloaded
                        if k_load_cnt > Int32(0):
                            ab_producer_state = self.load_tma(
                                ab_pipeline,
                                ab_producer_state,
                                [copy_A, copy_A2, copy_B],
                                k_load_cnt,
                                k_tile_start=k_load_start,
                            )
                        tile_scheduler.advance_to_next_work()
                        work_tile = tile_scheduler.get_current_work()
                if const_expr(use_persist):
                    # Save BEFORE producer_tail, which mutates ab_producer_state in place.
                    if (tidx % Int32(32)) == Int32(0):
                        flag_t[flag_base + 0] = ab_producer_state.index
                        flag_t[flag_base + 1] = ab_producer_state.phase
                ab_pipeline.producer_tail(ab_producer_state)
            if const_expr(has_c):
                if warp_idx == self.ab_load_warp_id + 1:
                    # The C-load warp: quack's epilogue C loads (copy_C) moved
                    # ahead of the mainloop, so a tile's residual is in shared
                    # memory by the time its epilogue waits on epi_pipeline.
                    tma_atom_c, mC_mnl = prepared[6:]
                    cpasync.fence_tma_desc_acquire(desc_c)
                    cute.arch.fence_proxy("async.global")
                    tile_scheduler = TileSchedulerCls()
                    work_tile = tile_scheduler.initial_work_tile_info()
                    epi_producer_state = make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.epi_c_stage
                    )
                    while work_tile.is_valid_tile:
                        tile_coord_mnkl = work_tile.tile_idx
                        if const_expr(self.split_k == 1) or (
                            tile_coord_mnkl[2] == self.split_k - 1
                        ):
                            gC = cute.local_tile(
                                mC_mnl[None, None, 0],
                                (self.out_tile_m, self.cta_tile_shape_mnk[1]),
                                (tile_coord_mnkl[0], tile_coord_mnkl[1]),
                            )
                            copy_C_fn, _, _ = copy_utils.tma_get_copy_fn(
                                tma_atom_c,
                                cta_coord=0,
                                cta_layout=cute.make_layout(1),
                                src_tensor=cute.zipped_divide(gC, self.epi_tile),
                                dst_tensor=sC,
                                tma_desc_ptr=desc_c,
                            )
                            copy_C = copy_utils.tma_producer_copy_fn(copy_C_fn, epi_pipeline)
                            for epi_idx in cutlass.range_constexpr(epi_tile_num):
                                epi_pipeline.producer_acquire(epi_producer_state)
                                copy_C(
                                    src_idx=epi_tile_layout.get_hier_coord(epi_idx),
                                    producer_state=epi_producer_state,
                                )
                                epi_pipeline.producer_commit(epi_producer_state)
                                epi_producer_state.advance()
                        tile_scheduler.advance_to_next_work()
                        work_tile = tile_scheduler.get_current_work()
                    epi_pipeline.producer_tail(epi_producer_state)
            if const_expr(prefetch is not None):
                first_prefetch_warp = self.ab_load_warp_id + (
                    2 if self.c_operand is not None else 1
                )
                if warp_idx >= first_prefetch_warp:
                    self._prefetch_weights(prefetch, tidx, first_prefetch_warp)

        if warp_idx < self.ab_load_warp_id:
            is_tma_warp = Boolean(warp_idx == 0)
            thr_mma = tiled_mma.get_slice(0)  # one MMA warpgroup (quack: per-warpgroup slice)
            acc, tCrA, tCrB = quack_sm90_utils.partition_fragment_ABC(
                thr_mma, self.cta_tile_shape_mnk, sA, sB
            )
            mma_fn = partial(quack_sm90_utils.gemm_w_idx, tiled_mma, acc, tCrA, tCrB)
            if is_tma_warp:
                if const_expr(tma_rebuilt is None):
                    cpasync.fence_tma_desc_acquire(desc_d)
                else:
                    if tma_rebuilt != Int32(0):
                        cpasync.fence_tma_desc_acquire(desc_d)
            if const_expr(use_persist):
                ab_read_state = PipelineStateWAdvance(
                    self.ab_stage, Int32(0), flag_t[flag_base + 2], flag_t[flag_base + 3]
                )
            else:
                ab_read_state = make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage
                )
            epi_store_pipeline = self.make_epi_store_pipeline()
            epi_read_state = make_pipeline_state(pipeline.PipelineUserType.Consumer, self.epi_c_stage)
            epi_producer_state = make_pipeline_state(pipeline.PipelineUserType.Producer, self.epi_c_stage)
            if const_expr(
                self.stream_k
                and self.stream_k_slices > 1
                and self.add_to_output
                and self.split_k == 1
                and not self.paired
            ):
                part_floats, sem_counters, float_base, sem_base = stream_k_sem
                acc_len = cute.size(acc)
                max_prior = max(1, self.stream_k_slices - 1)
                total_tiles = tiles_m * tiles_n
                total_units = total_tiles * k_tile_total
                ws = cute.make_tensor(
                    cute.make_ptr(
                        Float32,
                        (part_floats.iterator + float_base).toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout(
                        (total_tiles, max_prior, acc_len, 128),
                        stride=(max_prior * acc_len * 128, acc_len * 128, 128, 1),
                    ),
                )
                w0 = rotated_block * total_units // workers
                w1 = (rotated_block + Int32(1)) * total_units // workers
                if w0 < w1:
                    start_p = w0 // k_tile_total
                    end_p = (w1 - Int32(1)) // k_tile_total
                    has_nf = Int32(0)
                    p_nf = Int32(0)
                    ks_nf = Int32(0)
                    ke_nf = Int32(0)
                    has_fin = Int32(0)
                    p_fin = Int32(0)
                    ks_fin = Int32(0)
                    ke_fin = Int32(0)
                    if start_p == end_p:
                        tile_k0 = start_p * k_tile_total
                        ks = w0 - tile_k0
                        ke = w1 - tile_k0
                        if ke == k_tile_total:
                            has_fin = Int32(1)
                            p_fin = start_p
                            ks_fin = ks
                            ke_fin = ke
                        else:
                            has_nf = Int32(1)
                            p_nf = start_p
                            ks_nf = ks
                            ke_nf = ke
                    else:
                        has_fin = Int32(1)
                        p_fin = start_p
                        ks_fin = w0 - start_p * k_tile_total
                        ke_fin = k_tile_total
                        has_nf = Int32(1)
                        p_nf = end_p
                        ks_nf = Int32(0)
                        ke_nf = w1 - end_p * k_tile_total
                    # 1) Non-final slice first: store partial fragment and signal.
                    if has_nf == Int32(1):
                        ab_read_state = self.mma(
                            ab_pipeline, ab_read_state, mma_fn, acc, None, ke_nf - ks_nf, Int32(0)
                        )
                        fc_nf = (
                            (p_nf * k_tile_total + Int32(1)) * workers + total_units - Int32(1)
                        ) // total_units - Int32(1)
                        s_ord = rotated_block - fc_nf
                        for i in cutlass.range_constexpr(acc_len):
                            ws[p_nf, s_ord, i, tidx] = acc[i]
                        self.epilogue_barrier.arrive_and_wait()
                        if tidx == Int32(0):
                            cute.arch.atomic_add(
                                sem_counters.iterator + sem_base + p_nf,
                                Int32(1),
                                sem="release",
                                scope="gpu",
                            )
                    # 2) Final slice second: keep acc in registers, acquire+reset
                    # prior partials in fixed deterministic order, run 1 epilogue.
                    if has_fin == Int32(1):
                        ab_read_state = self.mma(
                            ab_pipeline, ab_read_state, mma_fn, acc, None, ke_fin - ks_fin, Int32(0)
                        )
                        fc_fin = (
                            (p_fin * k_tile_total + Int32(1)) * workers + total_units - Int32(1)
                        ) // total_units - Int32(1)
                        prior = rotated_block - fc_fin
                        if prior > Int32(0):
                            if tidx == Int32(0):
                                sem_ptr = sem_counters.iterator + sem_base + p_fin
                                while (
                                    cute.arch.load(sem_ptr, Int32, sem="acquire", scope="gpu")
                                    != prior
                                ):
                                    pass
                                cute.arch.store(sem_ptr, Int32(0), sem="relaxed", scope="gpu")
                            self.epilogue_barrier.arrive_and_wait()
                            for i in cutlass.range_constexpr(acc_len):
                                s_val = Float32(0.0)
                                for sp in cutlass.range_constexpr(max_prior):
                                    if Int32(sp) < prior:
                                        s_val = s_val + ws[p_fin, sp, i, tidx]
                                acc[i] = s_val + acc[i]
                        pid_n = p_fin // tiles_m
                        pid_m = p_fin - pid_n * tiles_m
                        gD = cute.local_tile(
                            mD_mnl[None, None, 0],
                            (self.out_tile_m, self.cta_tile_shape_mnk[1]),
                            (pid_m, pid_n),
                        )
                        copy_D, _, _ = copy_utils.tma_get_copy_fn(
                            tma_atom_d,
                            cta_coord=0,
                            cta_layout=cute.make_layout(1),
                            src_tensor=sD,
                            dst_tensor=cute.zipped_divide(gD, self.epi_tile),
                            tma_desc_ptr=desc_d,
                        )
                        tiled_copy_r2s, tRS_rD, tRS_sD = self.epilog_smem_store_and_partition(
                            tiled_mma, self.d_layout, self.d_dtype, sD, tidx
                        )
                        tRS_rAcc = self.epi_retile_acc(acc, tRS_rD, tiled_copy_r2s)
                        load_acc_subtile = partial(self.epi_load_acc_subtile, tRS_rAcc)
                        cnt = _TileCounter(Int32(0))
                        epi_read_state, epi_producer_state = partial(
                            self.epilogue,
                            epilogue_params,
                            {},
                            None,
                            epi_store_pipeline,
                            epi_read_state,
                            epi_producer_state,
                            self.epi_tile,
                            tRS_rD=tRS_rD,
                            tRS_rC=None,
                            tiled_copy_t2r=None,
                            tiled_copy_r2s=tiled_copy_r2s,
                            tRS_sD=tRS_sD,
                            tiled_copy_s2r=None,
                            tSR_rC=None,
                            tSR_sC=None,
                            copy_D=copy_D,
                            copy_C=None,
                            tile_coord_mnkl=(pid_m, pid_n, Int32(0), Int32(0)),
                            varlen_manager=None,
                            epilogue_barrier=self.epilogue_barrier,
                            tile_scheduler=cnt,
                            tidx=tidx,
                            is_tma_warp=is_tma_warp,
                        )(load_acc_subtile)
            elif const_expr(self.hybrid_tail is not None and self.paired and self.split_k == 1):
                dp_waves, workers_c, tail_tiles, tail_splits = self.hybrid_tail
                part_floats, sem_counters, float_base, sem_base = stream_k_sem
                acc_len = cute.size(acc)
                max_prior = max(1, tail_splits - 1)
                tail_ws = cute.make_tensor(
                    cute.make_ptr(
                        Float32,
                        (part_floats.iterator + float_base).toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout(
                        (tail_tiles, max_prior, acc_len, 128),
                        stride=(max_prior * acc_len * 128, acc_len * 128, 128, 1),
                    ),
                )
                cnt = _TileCounter(Int32(0))
                for w_step in cutlass.range(0, dp_waves, unroll=1):
                    pid_m = rotated_block + w_step * Int32(workers_c)
                    ab_read_state = self.mma(
                        ab_pipeline, ab_read_state, mma_fn, acc, None, k_tile_total, Int32(0)
                    )
                    gD = cute.local_tile(
                        mD_mnl[None, None, 0],
                        (self.out_tile_m, self.cta_tile_shape_mnk[1]),
                        (pid_m, Int32(0)),
                    )
                    copy_D, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_d,
                        cta_coord=0,
                        cta_layout=cute.make_layout(1),
                        src_tensor=sD,
                        dst_tensor=cute.zipped_divide(gD, self.epi_tile),
                        tma_desc_ptr=desc_d,
                    )
                    self._paired_epilogue(
                        acc,
                        tiled_mma,
                        sD,
                        copy_D,
                        epi_store_pipeline,
                        (pid_m, Int32(0), Int32(0), Int32(0)),
                        cnt,
                        tidx,
                        is_tma_warp,
                    )
                    cnt.num_tiles_executed += Int32(1)
                if rotated_block < Int32(tail_tiles * tail_splits):
                    tail_idx = rotated_block // Int32(tail_splits)
                    s_idx = rotated_block - tail_idx * Int32(tail_splits)
                    pid_m = Int32(dp_waves * workers_c) + tail_idx
                    ks = (s_idx * k_tile_total) // Int32(tail_splits)
                    ke = ((s_idx + Int32(1)) * k_tile_total) // Int32(tail_splits)
                    ab_read_state = self.mma(
                        ab_pipeline, ab_read_state, mma_fn, acc, None, ke - ks, Int32(0)
                    )
                    if s_idx < Int32(tail_splits - 1):
                        for i in cutlass.range_constexpr(acc_len):
                            tail_ws[tail_idx, s_idx, i, tidx] = acc[i]
                        self.epilogue_barrier.arrive_and_wait()
                        if tidx == Int32(0):
                            cute.arch.atomic_add(
                                sem_counters.iterator + sem_base + tail_idx,
                                Int32(1),
                                sem="release",
                                scope="gpu",
                            )
                    else:
                        if tidx == Int32(0):
                            sem_ptr = sem_counters.iterator + sem_base + tail_idx
                            while (
                                cute.arch.load(sem_ptr, Int32, sem="acquire", scope="gpu")
                                != Int32(tail_splits - 1)
                            ):
                                pass
                            cute.arch.store(sem_ptr, Int32(0), sem="relaxed", scope="gpu")
                        self.epilogue_barrier.arrive_and_wait()
                        for sp in cutlass.range(0, tail_splits - 1, unroll=1):
                            for i in cutlass.range_constexpr(acc_len):
                                acc[i] = acc[i] + tail_ws[tail_idx, sp, i, tidx]
                        gD_sk = cute.local_tile(
                            mD_mnl[None, None, 0],
                            (self.out_tile_m, self.cta_tile_shape_mnk[1]),
                            (pid_m, Int32(0)),
                        )
                        copy_D_sk, _, _ = copy_utils.tma_get_copy_fn(
                            tma_atom_d,
                            cta_coord=0,
                            cta_layout=cute.make_layout(1),
                            src_tensor=sD,
                            dst_tensor=cute.zipped_divide(gD_sk, self.epi_tile),
                            tma_desc_ptr=desc_d,
                        )
                        self._paired_epilogue(
                            acc,
                            tiled_mma,
                            sD,
                            copy_D_sk,
                            epi_store_pipeline,
                            (pid_m, Int32(0), Int32(0), Int32(0)),
                            cnt,
                            tidx,
                            is_tma_warp,
                        )
                        cnt.num_tiles_executed += Int32(1)
            else:
                tile_scheduler = TileSchedulerCls()
                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    tile_coord_mnkl = work_tile.tile_idx
                    _, k_tile_cnt = tile_scheduler.get_split_k_tile_range(
                        k_tile_total, tile_coord_mnkl[2]
                    )
                    ab_read_state = self.mma(
                        ab_pipeline, ab_read_state, mma_fn, acc, None, k_tile_cnt, Int32(0)
                    )
                    # D tile of this work tile (64 output rows), stored by TMA
                    # through the phase's D descriptor.
                    gD = cute.local_tile(
                        mD_mnl[None, None, 0],
                        (self.out_tile_m, self.cta_tile_shape_mnk[1]),
                        (tile_coord_mnkl[0], tile_coord_mnkl[1]),
                    )
                    copy_D, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_d,
                        cta_coord=0,
                        cta_layout=cute.make_layout(1),
                        src_tensor=sD,
                        dst_tensor=cute.zipped_divide(gD, self.epi_tile),
                        tma_desc_ptr=desc_d,
                    )
                    if const_expr(self.paired):
                        self._paired_epilogue(
                            acc,
                            tiled_mma,
                            sD,
                            copy_D,
                            epi_store_pipeline,
                            tile_coord_mnkl,
                            tile_scheduler,
                            tidx,
                            is_tma_warp,
                        )
                    else:
                        tiled_copy_r2s, tRS_rD, tRS_sD = self.epilog_smem_store_and_partition(
                            tiled_mma, self.d_layout, self.d_dtype, sD, tidx
                        )
                        tRS_rAcc = self.epi_retile_acc(acc, tRS_rD, tiled_copy_r2s)
                        load_acc_subtile = partial(self.epi_load_acc_subtile, tRS_rAcc)
                        tiled_copy_s2r, tRS_rC, tSR_rC, tSR_sC = None, None, None, None
                        if const_expr(has_c):
                            tiled_copy_s2r, tRS_rC, tSR_rC, tSR_sC = self.epilog_smem_load_and_partition(
                                tiled_mma, self.c_layout, self.c_dtype, sC, tRS_rD.layout, tidx
                            )
                        # With epi_pipeline and no copy_C, quack's epilogue waits
                        # for C loaded by the C-load warp.
                        epi_fn = partial(
                            self.epilogue,
                            epilogue_params,
                            {},
                            epi_pipeline,
                            epi_store_pipeline,
                            epi_read_state,
                            epi_producer_state,
                            self.epi_tile,
                            tRS_rD=tRS_rD,
                            tRS_rC=tRS_rC,
                            tiled_copy_t2r=None,
                            tiled_copy_r2s=tiled_copy_r2s,
                            tRS_sD=tRS_sD,
                            tiled_copy_s2r=tiled_copy_s2r,
                            tSR_rC=tSR_rC,
                            tSR_sC=tSR_sC,
                            copy_D=copy_D,
                            copy_C=None,
                            tile_coord_mnkl=tile_coord_mnkl,
                            varlen_manager=None,
                            epilogue_barrier=self.epilogue_barrier,
                            tile_scheduler=tile_scheduler,
                            tidx=tidx,
                            is_tma_warp=is_tma_warp,
                        )
                        epi_read_state, epi_producer_state = self.epilogue_split_k(
                            epilogue_params,
                            epi_fn,
                            load_acc_subtile,
                            tRS_rD,
                            self.epi_tile,
                            epi_read_state,
                            epi_producer_state,
                            epi_store_pipeline,
                            tile_coord_mnkl,
                            self.epilogue_barrier,
                            tidx,
                            is_tma_warp,
                        )
                    tile_scheduler.advance_to_next_work()
                    work_tile = tile_scheduler.get_current_work()
            if const_expr(use_persist):
                if tidx == Int32(0):
                    flag_t[flag_base + 2] = ab_read_state.index
                    flag_t[flag_base + 3] = ab_read_state.phase
            if is_tma_warp:
                epi_store_pipeline.producer_tail()
                # The tail only waits until shared memory has been read. Other
                # CTAs read D after the enclosing grid barrier: wait for the
                # global writes and order them with the generic proxy.
                cute.arch.cp_async_bulk_wait_group(0, read=False)
                cute.arch.fence_proxy("async.global")
        # Every body thread is done with the mbarriers and stages before the
        # next phase re-initialises or borrows them.
        cute.arch.barrier(barrier_id=PHASE_BARRIER, number_of_threads=BODY_THREADS)

    @cute.jit
    def run_grouped_table(
        self,
        prepared,
        storage,
        descriptors_table: cute.Tensor,
        base_gemm: Int32,
        rotated_block: Int32,
        norm_wait=None,
        persistent_mbar: cutlass.Constexpr = False,
        tma_rebuilt=None,
    ):
        """Zero-copy horizontal sibling grouping (e.g. Q, K, V) sharing one B
        activation slot, N tokens and K reduction over contiguous gemm_table
        rows ``base_gemm .. base_gemm + len(segment_tiles) - 1``."""
        tma_atom_a, mA_mkl, tma_atom_b, mB_nkl, tma_atom_d, mD_mnl = prepared[:6]
        self._configure()
        tiled_mma = self.tiled_mma
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        _, _, workers = cute.arch.grid_dim()

        data = storage.data.data_ptr()
        sD = cute.make_tensor(
            cute.recast_ptr(data + self.d_offset, self.epi_smem_layout_staged.inner, dtype=BFloat16),
            self.epi_smem_layout_staged.outer,
        )
        sA = cute.make_tensor(
            cute.recast_ptr(data + self.a_offset, self.a_smem_layout_staged.inner, dtype=BFloat16),
            self.a_smem_layout_staged.outer,
        )
        sB = cute.make_tensor(
            cute.recast_ptr(data + self.b_offset, self.b_smem_layout_staged.inner, dtype=BFloat16),
            self.b_smem_layout_staged.outer,
        )
        mbar_off, flag_base = self._persistent_pool_offsets()
        use_persist = const_expr(
            bool(persistent_mbar)
            and (mbar_off + 2 * self.ab_stage <= MAX_MBARRIERS)
            and (flag_base + 4 <= MAX_FLAGS)
        )
        flag_t = storage.flag.get_tensor(cute.make_layout(MAX_FLAGS))
        if const_expr(use_persist):
            ab_pipeline = self.attach_ab_pipeline_on(tiled_mma, storage.mbar.data_ptr() + mbar_off, tidx)
        else:
            ab_pipeline = self.make_ab_pipeline_on(tiled_mma, storage.mbar.data_ptr())
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier(barrier_id=PHASE_BARRIER, number_of_threads=BODY_THREADS)

        total_tiles_m = sum(self.segment_tiles)
        tiles_n = cute.ceil_div(cute.size(mB_nkl, mode=[0]), self.cta_tile_shape_mnk[1])
        total_tiles = Int32(total_tiles_m) * tiles_n
        k_tile_total = cute.ceil_div(cute.size(mB_nkl, mode=[1]), self.cta_tile_shape_mnk[2])
        desc_b = table_descriptor(descriptors_table, base_gemm, 1)

        if warp_idx >= self.ab_load_warp_id:
            if warp_idx == self.ab_load_warp_id:
                if const_expr(tma_rebuilt is None):
                    for s in cutlass.range_constexpr(len(self.segment_tiles)):
                        cpasync.fence_tma_desc_acquire(
                            table_descriptor(descriptors_table, base_gemm + Int32(s), 0)
                        )
                else:
                    if tma_rebuilt != Int32(0):
                        for s in cutlass.range_constexpr(len(self.segment_tiles)):
                            cpasync.fence_tma_desc_acquire(
                                table_descriptor(descriptors_table, base_gemm + Int32(s), 0)
                            )
                need_norm_wait = Int32(0)
                if const_expr(norm_wait is not None):
                    if norm_wait[2] > Int32(0):
                        need_norm_wait = Int32(1)
                if need_norm_wait == Int32(0):
                    if const_expr(tma_rebuilt is None):
                        cpasync.fence_tma_desc_acquire(desc_b)
                    else:
                        if tma_rebuilt != Int32(0):
                            cpasync.fence_tma_desc_acquire(desc_b)
                    cute.arch.fence_proxy("async.global")
                if const_expr(use_persist):
                    ab_producer_state = PipelineStateWAdvance(
                        self.ab_stage, Int32(0), flag_t[flag_base + 0], flag_t[flag_base + 1]
                    )
                else:
                    ab_producer_state = make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.ab_stage
                    )
                idx = rotated_block
                while idx < total_tiles:
                    pid_n = idx // Int32(total_tiles_m)
                    pid_m = idx - pid_n * Int32(total_tiles_m)
                    seg, local_m = self._seg_and_local_m(pid_m)
                    desc_a = table_descriptor(descriptors_table, base_gemm + seg, 0)
                    gA_mk = cute.local_tile(
                        mA_mkl[None, None, 0], (64, self.cta_tile_shape_mnk[2]), (local_m, None)
                    )
                    copy_A = copy_utils.tma_get_block_copy_fn(
                        tma_atom_a, src_tensor=gA_mk, dst_tensor=sA, tma_desc_ptr=desc_a
                    )
                    gB_nk = cute.local_tile(
                        mB_nkl[None, None, 0],
                        (self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[2]),
                        (pid_n, None),
                    )
                    copy_B = copy_utils.tma_get_block_copy_fn(
                        tma_atom_b, src_tensor=gB_nk, dst_tensor=sB, tma_desc_ptr=desc_b
                    )
                    k_load_start = Int32(0)
                    k_load_cnt = k_tile_total
                    if const_expr(norm_wait is not None):
                        if need_norm_wait != Int32(0):
                            ab_producer_state, preloaded = self._preload_a_then_norm_wait(
                                ab_pipeline,
                                ab_producer_state,
                                copy_A,
                                None,
                                copy_B,
                                desc_b,
                                k_tile_total,
                                Int32(0),
                                norm_wait,
                                tma_rebuilt=tma_rebuilt,
                            )
                            need_norm_wait = Int32(0)
                            k_load_start = preloaded
                            k_load_cnt = k_tile_total - preloaded
                    if k_load_cnt > Int32(0):
                        ab_producer_state = self.load_tma(
                            ab_pipeline,
                            ab_producer_state,
                            [copy_A, None, copy_B],
                            k_load_cnt,
                            k_tile_start=k_load_start,
                        )
                    idx += workers
                if const_expr(use_persist):
                    if (tidx % Int32(32)) == Int32(0):
                        flag_t[flag_base + 0] = ab_producer_state.index
                        flag_t[flag_base + 1] = ab_producer_state.phase
                ab_pipeline.producer_tail(ab_producer_state)

        if warp_idx < self.ab_load_warp_id:
            is_tma_warp = Boolean(warp_idx == 0)
            thr_mma = tiled_mma.get_slice(0)
            acc, tCrA, tCrB = quack_sm90_utils.partition_fragment_ABC(
                thr_mma, self.cta_tile_shape_mnk, sA, sB
            )
            mma_fn = partial(quack_sm90_utils.gemm_w_idx, tiled_mma, acc, tCrA, tCrB)
            if is_tma_warp:
                if const_expr(tma_rebuilt is None):
                    for s in cutlass.range_constexpr(len(self.segment_tiles)):
                        cpasync.fence_tma_desc_acquire(
                            table_descriptor(descriptors_table, base_gemm + Int32(s), 2)
                        )
                else:
                    if tma_rebuilt != Int32(0):
                        for s in cutlass.range_constexpr(len(self.segment_tiles)):
                            cpasync.fence_tma_desc_acquire(
                                table_descriptor(descriptors_table, base_gemm + Int32(s), 2)
                            )
            if const_expr(use_persist):
                ab_read_state = PipelineStateWAdvance(
                    self.ab_stage, Int32(0), flag_t[flag_base + 2], flag_t[flag_base + 3]
                )
            else:
                ab_read_state = make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.ab_stage
                )
            epi_store_pipeline = self.make_epi_store_pipeline()
            epi_read_state = make_pipeline_state(pipeline.PipelineUserType.Consumer, self.epi_c_stage)
            epi_producer_state = make_pipeline_state(pipeline.PipelineUserType.Producer, self.epi_c_stage)
            cnt = _TileCounter(Int32(0))
            idx = rotated_block
            while idx < total_tiles:
                pid_n = idx // Int32(total_tiles_m)
                pid_m = idx - pid_n * Int32(total_tiles_m)
                seg, local_m = self._seg_and_local_m(pid_m)
                desc_d = table_descriptor(descriptors_table, base_gemm + seg, 2)
                ab_read_state = self.mma(
                    ab_pipeline, ab_read_state, mma_fn, acc, None, k_tile_total, Int32(0)
                )
                gD = cute.local_tile(
                    mD_mnl[None, None, 0],
                    (self.out_tile_m, self.cta_tile_shape_mnk[1]),
                    (local_m, pid_n),
                )
                copy_D, _, _ = copy_utils.tma_get_copy_fn(
                    tma_atom_d,
                    cta_coord=0,
                    cta_layout=cute.make_layout(1),
                    src_tensor=sD,
                    dst_tensor=cute.zipped_divide(gD, self.epi_tile),
                    tma_desc_ptr=desc_d,
                )
                tiled_copy_r2s, tRS_rD, tRS_sD = self.epilog_smem_store_and_partition(
                    tiled_mma, self.d_layout, self.d_dtype, sD, tidx
                )
                tRS_rAcc = self.epi_retile_acc(acc, tRS_rD, tiled_copy_r2s)
                load_acc_subtile = partial(self.epi_load_acc_subtile, tRS_rAcc)
                epi_read_state, epi_producer_state = partial(
                    self.epilogue,
                    self.epilogue_params,
                    {},
                    None,
                    epi_store_pipeline,
                    epi_read_state,
                    epi_producer_state,
                    self.epi_tile,
                    tRS_rD=tRS_rD,
                    tRS_rC=None,
                    tiled_copy_t2r=None,
                    tiled_copy_r2s=tiled_copy_r2s,
                    tRS_sD=tRS_sD,
                    tiled_copy_s2r=None,
                    tSR_rC=None,
                    tSR_sC=None,
                    copy_D=copy_D,
                    copy_C=None,
                    tile_coord_mnkl=(local_m, pid_n, Int32(0), Int32(0)),
                    varlen_manager=None,
                    epilogue_barrier=self.epilogue_barrier,
                    tile_scheduler=cnt,
                    tidx=tidx,
                    is_tma_warp=is_tma_warp,
                )(load_acc_subtile)
                cnt.num_tiles_executed += Int32(1)
                idx += workers
            if const_expr(use_persist):
                if tidx == Int32(0):
                    flag_t[flag_base + 2] = ab_read_state.index
                    flag_t[flag_base + 3] = ab_read_state.phase
            if is_tma_warp:
                epi_store_pipeline.producer_tail()
                cute.arch.cp_async_bulk_wait_group(0, read=False)
                cute.arch.fence_proxy("async.global")
        cute.arch.barrier(barrier_id=PHASE_BARRIER, number_of_threads=BODY_THREADS)


@cute.jit
def build_quack_table_descriptors(
    prepared,
    descriptors: cute.Tensor,
    gemm: Int32,
    a_address: Int64,
    b_address: Int64,
    c_address: Int64,
    mnk: cutlass.Constexpr,
    c_m_major: cutlass.Constexpr = True,
    splits: cutlass.Constexpr = 1,
    a2_address=None,
    epilogue_c_address=None,
):
    """Write one GEMM phase's A, B, D (and second A, or C) descriptors from its
    variant's templates into MegaBake's descriptor table (``gemm.
    table_descriptor`` slots 0-3). Warp-collective; the caller publishes the
    writes with ``fence_tma_desc_release`` before the grid barrier."""
    m, n, k = mnk
    tma_atom_a, _, tma_atom_b, _, tma_atom_d, _ = prepared[:6]

    def bf16(address, shape, stride):
        return cute.make_tensor(
            cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout(shape, stride=stride),
        )

    atoms = (tma_atom_a, tma_atom_b, tma_atom_d)
    tensors = (
        bf16(a_address, (m, k, 1), (k, 1, m * k)),
        bf16(b_address, (n, k, 1), (k, 1, n * k)),
        # swapAB writes D = output^T, M-major.
        bf16(c_address, (m, n, 1), (1, m, m * n)),
    )
    if const_expr(a2_address is not None):
        atoms = (*atoms, tma_atom_a)
        tensors = (*tensors, bf16(a2_address, (m, k, 1), (k, 1, m * k)))
    if const_expr(epilogue_c_address is not None):
        # The fused epilogue's output-indexed operand, read as D is written.
        atoms = (*atoms, prepared[6])
        tensors = (*tensors, bf16(epilogue_c_address, (m, n, 1), (1, m, m * n)))
    for operand in cutlass.range_constexpr(len(atoms)):
        pointer = table_descriptor(descriptors, gemm, operand, cute.AddressSpace.gmem)
        with cute.arch.elect_one():
            cpasync.copy_tensormap(atoms[operand], pointer)
        cute.arch.sync_warp()
        cpasync.update_tma_descriptor(atoms[operand], tensors[operand], pointer)
        cute.arch.sync_warp()
