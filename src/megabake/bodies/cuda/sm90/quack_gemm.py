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
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.utils import LayoutEnum

from quack import copy_utils
from quack import sm90_utils as quack_sm90_utils
from quack.gemm_base import Semaphore
from quack.gemm_config import SplitKMode
from quack.gemm_default_epi import GemmDefaultSm90
from quack.pipeline import PipelineTmaAsync, make_pipeline_state
from quack.sm90_utils import partition_for_epilogue
from quack.tile_scheduler import WorkTileInfo

from megabake.runtime import STALL_RING_EMPTY

from ..ring import (
    RING_CURSOR_SLOT,
    WeightRing,
    init_ring_storage,
    read_stall_base,
)
from ..runtime_ops import trap_if
from .gemm import table_descriptor


@dsl_user_op
def _nanosleep(ns: Int32, *, loc=None, ip=None) -> None:
    _nvvm.nanosleep(ns.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)

# Named barrier the 256 body threads meet at after the per-phase mbarrier
# init and again before the phase returns. The megakernel uses 0 (CTA sync)
# and 7 (producer start); quack's epilogue barrier is 1 and FlashAttention's
# are 1-6, all completed within their phase.
PHASE_BARRIER = 8
BODY_THREADS = 256
# mbarrier slots at the head of the shared storage: full + empty per stage.
MAX_STAGES = 48

# Shared memory a quack GEMM phase takes when codegen does not size it.
QUACK_TABLE_SHARED_BYTES = int(os.environ.get("MEGABAKE_QUACK_SHARED_BYTES", 160 * 1024))


def quack_gemm_enabled() -> bool:
    """MEGABAKE_QUACK_GEMM=1 routes table-launched Hopper GEMMs to this body."""
    return os.environ.get("MEGABAKE_QUACK_GEMM", "0") == "1"


def quack_shared_storage(capacity: int, ring_pages: int = 0):
    """The shared storage every quack variant of one launch shares: the
    mbarriers, optional persistent ring state, then ``capacity`` bytes
    (1024-aligned) that each variant carves into its epilogue, A and B stages."""

    @cute.struct
    class QuackSharedStorage:
        mbar: cute.struct.MemRange[Int64, 2 * MAX_STAGES]
        ring_state: cute.struct.MemRange[Int32, 4]
        data: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, capacity], 1024]

    return QuackSharedStorage


@cute.jit
def quack_ring_init(storage, ring_pages: cutlass.Constexpr, stall_base=None):
    """Initialize persistent ring mbarriers and cursor inside ``quack_shared_storage``."""
    init_ring_storage(
        storage.mbar.data_ptr(),
        storage.ring_state,
        ring_pages,
        4,
        RING_CURSOR_SLOT,
        stall_base,
    )


def _round_up(value: int, alignment: int = 1024) -> int:
    return -(-value // alignment) * alignment


@cute.jit
def _stream_k_init(
    rotated_block: Int32,
    workers: Int32,
    total_tiles: Int32,
    k_tile_total: Int32,
):
    """Hybrid Data-Parallel + Stream-K partition across ``workers`` CTAs.

    Keeps full waves beyond the last wave-and-a-bit data-parallel (zero split
    overhead) and splits the remaining ``sk_tiles * k_tile_total`` K-iterations
    evenly across all CTAs.
    """
    dp_tiles = Int32(0)
    if total_tiles > workers:
        full_waves = total_tiles // workers
        if full_waves > Int32(1):
            dp_tiles = (full_waves - Int32(1)) * workers
    sk_tiles = total_tiles - dp_tiles
    total_sk_iters = sk_tiles * k_tile_total
    base_iters = total_sk_iters // workers
    rem_iters = total_sk_iters - base_iters * workers
    extra_before = rotated_block if rotated_block < rem_iters else rem_iters
    sk_start = rotated_block * base_iters + extra_before
    extra_self = Int32(1) if rotated_block < rem_iters else Int32(0)
    sk_end = sk_start + base_iters + extra_self
    return dp_tiles, sk_start, sk_end


@cute.jit
def _stream_k_current(
    dp_idx: Int32,
    dp_tiles: Int32,
    cur_end: Int32,
    sk_start: Int32,
    tiles_m: Int32,
    k_total: Int32,
):
    """Current work slice for this CTA: DP tiles first, then Stream-K slices
    in reverse K-order (CUTLASS 3.x Stream-K) so every CTA produces its
    ``k_start == 0`` partial first and overlaps independent work with waits."""
    valid = (dp_idx < dp_tiles) | (cur_end > sk_start)
    tile = Int32(0)
    k_start = Int32(0)
    k_end = k_total
    sk_tile = Int32(0)
    if dp_idx < dp_tiles:
        tile = dp_idx
        k_start = Int32(0)
        k_end = k_total
        sk_tile = Int32(0)
    elif cur_end > sk_start:
        last_iter = cur_end - Int32(1)
        sk_tile = last_iter // k_total
        tile_base = sk_tile * k_total
        k_end = cur_end - tile_base
        lo = tile_base if tile_base > sk_start else sk_start
        k_start = lo - tile_base
        tile = dp_tiles + sk_tile
    pid_n = tile // tiles_m
    pid_m = tile - pid_n * tiles_m
    k_count = k_end - k_start
    return valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile


@cute.jit
def _stream_k_advance(
    dp_idx: Int32,
    dp_tiles: Int32,
    cur_end: Int32,
    sk_start: Int32,
    stride: Int32,
    k_total: Int32,
):
    next_dp = dp_idx
    next_cur = cur_end
    if dp_idx < dp_tiles:
        next_dp = dp_idx + stride
    elif cur_end > sk_start:
        last_iter = cur_end - Int32(1)
        tile_base = (last_iter // k_total) * k_total
        next_cur = tile_base if tile_base > sk_start else sk_start
    return next_dp, next_cur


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
        paired: bool = False,
        bias_features: int = 0,
        epilogues=(),
        c_operand: int | None = None,
        add_to_output: bool = False,
        colvec_scale: bool = False,
        colvec_rank: int = 2,
        capacity: int = QUACK_TABLE_SHARED_BYTES,
        mnk: tuple[int, int, int] | None = None,
        split_k: int = 1,
        split_k_mode: int = SplitKMode.SERIAL,
        stream_k: bool = False,
        fold: bool = False,
        fold_width: int = 0,
        fold_eps: float = 0.0,
        fold_slots: int = 0,
        fold_role: int = 3,
        ring_pages: int = 0,
        ring_rows: int = 0,
    ):
        assert not (paired and split_k > 1), "paired quack GEMMs are unsplit"
        assert not (stream_k and split_k > 1), "stream_k and uniform split_k are mutually exclusive"
        self.ring_pages = int(ring_pages)
        self.ring_rows = int(ring_rows) if ring_pages else 0
        if self.ring_pages:
            assert self.ring_pages % 2 == 0 and self.ring_pages <= MAX_STAGES - 12
        tile_m = 128 if paired else 64
        super().__init__(
            Float32,
            BFloat16,
            (tile_m, tile_n, 64),
            (1, 1, 1),
            pingpong=False,
            is_persistent=True,
            use_pdl=False,
            split_k=split_k,
            split_k_mode=split_k_mode,
        )
        if paired:
            # One warpgroup computes both 64-row halves: the WGMMA atom
            # repeats along M, so a thread holds row r of the gate and of the
            # up product (the MegaBake paired-epilogue contract).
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
        self.colvec_scale = colvec_scale
        self.colvec_rank = colvec_rank
        self.capacity = capacity
        # Problem shape (M features, N tokens, K). Given, the TMA templates
        # get static layouts: shapes, tile counts and offsets are then
        # constants instead of kernel parameters the phase loop keeps live.
        self.mnk = mnk
        self.stream_k = bool(stream_k)
        self.fold = bool(fold)
        self.fold_role = int(fold_role) if self.fold else 0
        self.fold_produces = bool(self.fold_role & 1)
        self.fold_consumes = bool(self.fold_role & 2)
        self.fold_width = int(fold_width)
        self.fold_eps = float(fold_eps)
        self.fold_slots = int(fold_slots)
        # Producer stages a (tile_n, 64) BF16 tile of h (~4 KiB); consumer
        # needs only tile_n FP32 scales (128 B).
        self.fold_h_elems = tile_n * 64 if self.fold_produces else 0
        self.fold_bytes = (
            _round_up(self.fold_h_elems * 2)
            if self.fold_produces
            else (_round_up(tile_n * 4) if self.fold_consumes else 0)
        )
        self.fold_lanes = min(32, max(1, 128 // tile_n)) if self.fold_consumes else 1
        self.fold_levels = self.fold_lanes.bit_length() - 1
        self._sFoldScale = None
        self._sFoldH = None
        self._fold_state = None
        self.shared_storage = quack_shared_storage(capacity, self.ring_pages)
        # Rows of one output (D) tile: a paired tile's halves make one.
        self.out_tile_m = 64

    # ---------------------------------------------------------------- setup
    def _compute_stages(self, *args, **kwargs):
        """quack's stage heuristic within the lent capacity (its smem budget
        argument is the device's; the mbarriers live outside ``data``)."""
        args = list(args)
        args[7] = self.capacity - self.fold_bytes + 1024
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
        if self.ring_pages:
            self.epi_stage = min(self.epi_stage, 2)
            if self.c_operand is not None:
                self.epi_c_stage = min(self.epi_c_stage, 2)
            self.ab_stage = self.ring_pages // 2 if self.paired else self.ring_pages
            (
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.epi_smem_layout_staged,
                self.epi_c_smem_layout_staged,
            ) = self._make_smem_layouts(
                self.cta_tile_shape_mnk,
                self.epi_tile,
                self.a_smem_dtype,
                self.a_layout,
                self.b_smem_dtype,
                self.b_layout,
                self.ab_stage,
                self.d_dtype,
                self.d_layout,
                self.epi_stage,
                self.c_dtype,
                self.c_layout,
                self.epi_c_stage,
            )
            if self.paired:
                self.b_smem_layout_staged = self._make_smem_layouts(
                    self.cta_tile_shape_mnk,
                    self.epi_tile,
                    self.a_smem_dtype,
                    self.a_layout,
                    self.b_smem_dtype,
                    self.b_layout,
                    self.ring_pages,
                    self.d_dtype,
                    self.d_layout,
                    self.epi_stage,
                    self.c_dtype,
                    self.c_layout,
                    self.epi_c_stage,
                )[1]
        else:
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
        if self.ring_pages:
            # Persistent ring layout: [sA][sB][sFold][sD][sC] so sB+sD+sC is
            # contiguous after sA and can be lent to attention_staging.
            self.a_offset = 0
            self.b_offset = self.ring_pages * 64 * 64 * 2
            self.fold_offset = self.b_offset + self.ring_pages * self.ring_rows * 64 * 2
            self.d_offset = self.fold_offset + self.fold_bytes
            self.c_offset = self.d_offset + _round_up(cute.cosize(self.epi_smem_layout_staged) * 2)
            used = self.c_offset + (
                _round_up(cute.cosize(self.epi_c_smem_layout_staged) * 2)
                if self.c_operand is not None
                else 0
            )
            assert used <= self.capacity, (used, self.capacity)
        else:
            # Byte offsets in the lent ``data``: optional fold buffer, D, C, A, B.
            self.fold_offset = 0
            self.d_offset = self.fold_bytes
            self.c_offset = self.d_offset + _round_up(cute.cosize(self.epi_smem_layout_staged) * 2)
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
            a, a_smem_layout, (64, self.cta_tile_shape_mnk[2]), 1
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
            fold_mode = (
                self._fold_state()[0]
                if const_expr(self.fold and self._fold_state is not None)
                else Int32(0)
            )
            s_fold_scale = self._sFoldScale if const_expr(self.fold_consumes) else None
            s_fold_h = self._sFoldH if const_expr(self.fold_produces) else None
            for i in cutlass.range_constexpr(cute.size(tRS_rD)):
                coord = tDcD[i]
                feature = tile_coord_mnkl[0] * self.cta_tile_shape_mnk[0] + coord[0]
                token = tile_coord_mnkl[1] * self.cta_tile_shape_mnk[1] + coord[1]
                val = tRS_rD[i]
                if const_expr(self.fold_consumes and self._fold_state is not None):
                    if fold_mode == Int32(2):
                        val = val * s_fold_scale[coord[1]]
                element_state = state
                if const_expr(self.c_operand is not None):
                    element_state = self._with_c(state, tRS_rC[i])
                out_val = self._finish(val, Float32(0.0), token, feature, element_state)
                tRS_rD[i] = out_val
                if const_expr(self.fold_produces and self._fold_state is not None):
                    if fold_mode == Int32(1):
                        s_fold_h[coord[1] * Int32(64) + coord[0]] = out_val.to(BFloat16)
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
        return len(self.epilogues) > 0 or self.bias_features > 0 or self.fold

    @cute.jit
    def _fold_scales(self, fold_words, fold, tidx: Int32):
        """Consumer (mode 2): compute rsqrt(mean(h^2) + eps) per token row into
        ``fold_words[0..tile_n-1]`` from the producer's FP32 tile partials."""
        _, partials, base, count, _, _ = fold
        lanes = self.fold_lanes
        per = -(-self.fold_slots // lanes)
        token = tidx // Int32(lanes)
        part = tidx - token * Int32(lanes)
        if token < Int32(self.cta_tile_shape_mnk[1]):
            first = base + token * count + part * Int32(per)
            last = base + token * count + count - Int32(1)
            values = cute.make_rmem_tensor(cute.make_layout(per), Float32)
            for j in cutlass.range_constexpr(per):
                idx = first + Int32(j)
                if idx > last:
                    idx = last
                values[j] = cute.arch.load(partials.iterator + idx, Float32, cop="cg")
            total = Float32(0.0)
            for j in cutlass.range_constexpr(per):
                if part * Int32(per) + Int32(j) < count:
                    total = total + values[j]
            for level in cutlass.range_constexpr(self.fold_levels):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << level)
            if part == Int32(0):
                fold_words[token] = cute.rsqrt(
                    total / Float32(self.fold_width) + Float32(self.fold_eps)
                )
        self.epilogue_barrier.arrive_and_wait()

    @cute.jit
    def _fold_finish(self, sH, fold, tidx: Int32, tile_coord_mnkl):
        """Producer (mode 1): 128-bit vectorized BF16(h * w) global store +
        8-lane warp-reduced sum(h^2) per token from the (tile_n, 64) BF16 tile
        staged in ``sH`` (already synchronized by ``epilogue()``'s barrier)."""
        _, partials, base, count, weight_address, folded_address = fold
        feat_base = tile_coord_mnkl[0] * Int32(64)
        tok_base = tile_coord_mnkl[1] * Int32(self.cta_tile_shape_mnk[1])
        aligned_vec = (
            (feat_base + Int32(64) <= self._extent_m)
            & ((self._extent_m % Int32(8)) == Int32(0))
            & ((folded_address % Int64(16)) == Int64(0))
            & ((weight_address % Int64(16)) == Int64(0))
        )
        if aligned_vec:
            g_row = tidx >> Int32(3)
            g_lane = tidx & Int32(7)
            f_off = feat_base + g_lane * Int32(8)
            w_vec = cute.make_tensor(
                cute.make_ptr(
                    BFloat16,
                    weight_address + Int64(f_off) * Int64(2),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout(8),
            ).load()
            w_f = cute.make_rmem_tensor(cute.make_layout(8), Float32)
            for k in cutlass.range_constexpr(8):
                w_f[k] = w_vec[k].to(Float32)
            out_vec = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            for t in cutlass.range(g_row, self.cta_tile_shape_mnk[1], 16, unroll=1):
                token = tok_base + t
                if token < self._extent_n:
                    h_base = t * Int32(64) + g_lane * Int32(8)
                    sq = Float32(0.0)
                    for k in cutlass.range_constexpr(8):
                        hk = sH[h_base + Int32(k)].to(Float32)
                        sq = sq + hk * hk
                        out_vec[k] = (hk * w_f[k]).to(BFloat16)
                    dst_addr = (
                        folded_address
                        + (Int64(token) * Int64(self._extent_m) + Int64(f_off)) * Int64(2)
                    )
                    cute.make_tensor(
                        cute.make_ptr(BFloat16, dst_addr, cute.AddressSpace.gmem, assumed_align=16),
                        cute.make_layout(8),
                    ).store(out_vec.load())
                    sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=4)
                    sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=2)
                    sq = sq + cute.arch.shuffle_sync_bfly(sq, offset=1)
                    if g_lane == Int32(0):
                        cute.arch.store(
                            partials.iterator + base + token * count + tile_coord_mnkl[0],
                            sq,
                            cop="cg",
                        )
        else:
            warp = tidx >> Int32(5)
            lane = tidx & Int32(31)
            f0 = feat_base + lane
            f1 = feat_base + lane + Int32(32)
            v0 = f0 < self._extent_m
            v1 = f1 < self._extent_m
            w0 = (
                cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        weight_address + Int64(f0) * Int64(2),
                        cute.AddressSpace.gmem,
                        assumed_align=2,
                    ),
                    cute.make_layout(1),
                )[0].to(Float32)
                if v0
                else Float32(0.0)
            )
            w1 = (
                cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        weight_address + Int64(f1) * Int64(2),
                        cute.AddressSpace.gmem,
                        assumed_align=2,
                    ),
                    cute.make_layout(1),
                )[0].to(Float32)
                if v1
                else Float32(0.0)
            )
            for t in cutlass.range(warp, self.cta_tile_shape_mnk[1], 4, unroll=1):
                token = tok_base + t
                if token < self._extent_n:
                    h0 = sH[t * Int32(64) + lane].to(Float32)
                    h1 = sH[t * Int32(64) + lane + Int32(32)].to(Float32)
                    row_addr = folded_address + Int64(token) * Int64(self._extent_m) * Int64(2)
                    if v0:
                        cute.make_tensor(
                            cute.make_ptr(BFloat16, row_addr + Int64(f0) * Int64(2), cute.AddressSpace.gmem, assumed_align=2),
                            cute.make_layout(1),
                        )[0] = (h0 * w0).to(BFloat16)
                    if v1:
                        cute.make_tensor(
                            cute.make_ptr(BFloat16, row_addr + Int64(f1) * Int64(2), cute.AddressSpace.gmem, assumed_align=2),
                            cute.make_layout(1),
                        )[0] = (h1 * w1).to(BFloat16)
                    sq = (h0 * h0 if v0 else Float32(0.0)) + (h1 * h1 if v1 else Float32(0.0))
                    sq = cute.arch.warp_reduction_sum(sq)
                    if lane == Int32(0):
                        cute.arch.store(
                            partials.iterator + base + token * count + tile_coord_mnkl[0],
                            sq,
                            cop="cg",
                        )
        self.epilogue_barrier.arrive_and_wait()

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
        if const_expr(self.colvec_scale):
            for index in cutlass.range_constexpr(len(self.epilogues)):
                if kind == index + 1:
                    scale = tensors[index][0]
                    if const_expr(self.colvec_rank == 1):
                        value = accumulator * scale[token].to(Float32)
                    elif const_expr(self.colvec_rank == 2):
                        value = accumulator * scale[token, 0].to(Float32)
                    else:
                        value = accumulator * scale[token, 0, 0].to(Float32)
            return value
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
        sk_state=None,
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
        if const_expr(sk_state is not None):
            floats, counters, float_base, counter_base, sk_tile, k_start, k_end, k_tile_total = sk_state
            tile_elems = self.cta_tile_shape_mnk[0] * self.cta_tile_shape_mnk[1]
            num_epi_threads = self.num_epi_warps * cute.arch.WARP_SIZE
            frag_elems = cute.size(tRS_rD)
            ws_ptr = cute.make_ptr(
                Float32,
                (floats.iterator + float_base).toint() + Int64(sk_tile) * Int64(tile_elems) * 4,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            sem_ptr = cute.make_ptr(
                Int32,
                (counters.iterator + counter_base + sk_tile).toint(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            sem = Semaphore(sem_ptr, tidx, sync=self.epilogue_barrier)
            if k_end < k_tile_total:
                sem.wait_eq(k_start, skip_zero=True)
                for n in cutlass.range_constexpr(epi_n):
                    self.epi_load_acc_subtile(tRS_rAcc, tRS_rD, (0, n))
                    self.epi_load_acc_subtile(tRS_rAcc, r_up, (1, n))
                    base_0 = ws_ptr + n * num_epi_threads * frag_elems
                    base_1 = ws_ptr + (epi_n + n) * num_epi_threads * frag_elems
                    if k_start == Int32(0):
                        self._frag_stripe_op("store", base_0, tidx, num_epi_threads, tRS_rD)
                        self._frag_stripe_op("store", base_1, tidx, num_epi_threads, r_up)
                    else:
                        self._frag_stripe_op("red_add", base_0, tidx, num_epi_threads, tRS_rD)
                        self._frag_stripe_op("red_add", base_1, tidx, num_epi_threads, r_up)
                sem.release_store(k_end)
            else:
                if k_start > Int32(0):
                    sem.wait_eq(k_start)
                for n in cutlass.range_constexpr(epi_n):
                    self.epi_load_acc_subtile(tRS_rAcc, tRS_rD, (0, n))
                    self.epi_load_acc_subtile(tRS_rAcc, r_up, (1, n))
                    if k_start > Int32(0):
                        self._frag_stripe_op(
                            "load_add",
                            ws_ptr + n * num_epi_threads * frag_elems,
                            tidx,
                            num_epi_threads,
                            tRS_rD,
                        )
                        self._frag_stripe_op(
                            "load_add",
                            ws_ptr + (epi_n + n) * num_epi_threads * frag_elems,
                            tidx,
                            num_epi_threads,
                            r_up,
                        )
                    tDcD_n = tDcD[None, None, None, 0, n]
                    fold_mode = self._fold_state()[0] if const_expr(self.fold_consumes and self._fold_state is not None) else Int32(0)
                    s_fold_scale = self._sFoldScale if const_expr(self.fold_consumes) else None
                    for i in cutlass.range_constexpr(cute.size(tRS_rD)):
                        coord = tDcD_n[i]
                        feature = tile_coord_mnkl[0] * 64 + coord[0]
                        token = tile_coord_mnkl[1] * self.cta_tile_shape_mnk[1] + coord[1]
                        v0 = tRS_rD[i]
                        v1 = r_up[i]
                        if const_expr(self.fold_consumes and self._fold_state is not None):
                            if fold_mode == Int32(2):
                                sc = s_fold_scale[coord[1]]
                                v0 = v0 * sc
                                v1 = v1 * sc
                        tRS_rD[i] = self._finish(v0, v1, token, feature, state)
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
                if k_start > Int32(0):
                    sem.release_store(Int32(0))
                    if is_tma_warp:
                        epi_store_pipeline.producer_tail()
        else:
            for n in cutlass.range_constexpr(epi_n):
                self.epi_load_acc_subtile(tRS_rAcc, tRS_rD, (0, n))
                self.epi_load_acc_subtile(tRS_rAcc, r_up, (1, n))
                tDcD_n = tDcD[None, None, None, 0, n]
                fold_mode = self._fold_state()[0] if const_expr(self.fold_consumes and self._fold_state is not None) else Int32(0)
                s_fold_scale = self._sFoldScale if const_expr(self.fold_consumes) else None
                for i in cutlass.range_constexpr(cute.size(tRS_rD)):
                    coord = tDcD_n[i]
                    feature = tile_coord_mnkl[0] * 64 + coord[0]
                    token = tile_coord_mnkl[1] * self.cta_tile_shape_mnk[1] + coord[1]
                    v0 = tRS_rD[i]
                    v1 = r_up[i]
                    if const_expr(self.fold_consumes and self._fold_state is not None):
                        if fold_mode == Int32(2):
                            sc = s_fold_scale[coord[1]]
                            v0 = v0 * sc
                            v1 = v1 * sc
                    tRS_rD[i] = self._finish(v0, v1, token, feature, state)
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

    @cute.jit
    def _stream_k_epilogue(
        self,
        epi_fn,
        load_acc_subtile,
        tRS_rD,
        epi_read_state,
        epi_producer_state,
        epi_store_pipeline,
        tidx,
        is_tma_warp,
        sk_state,
    ):
        """Stream-K finalization around ``epi_fn`` for unpaired GEMMs."""
        floats, counters, float_base, counter_base, sk_tile, k_start, k_end, k_tile_total = sk_state
        tile_elems = self.cta_tile_shape_mnk[0] * self.cta_tile_shape_mnk[1]
        num_epi_threads = self.num_epi_warps * cute.arch.WARP_SIZE
        frag_elems = cute.size(tRS_rD)
        epi_tile_shape = cute.zipped_divide(
            cute.make_layout(self.cta_tile_shape_mnk[:2]), self.epi_tile
        ).shape[1]
        epi_tile_layout = cute.make_ordered_layout(
            epi_tile_shape, order=(0, 1) if const_expr(self.epi_m_major) else (1, 0)
        )
        ws_ptr = cute.make_ptr(
            Float32,
            (floats.iterator + float_base).toint() + Int64(sk_tile) * Int64(tile_elems) * 4,
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        sem_ptr = cute.make_ptr(
            Int32,
            (counters.iterator + counter_base + sk_tile).toint(),
            cute.AddressSpace.gmem,
            assumed_align=4,
        )
        sem = Semaphore(sem_ptr, tidx, sync=self.epilogue_barrier)
        if k_end < k_tile_total:
            sem.wait_eq(k_start, skip_zero=True)
            for epi_idx in cutlass.range_constexpr(cute.size(epi_tile_shape)):
                epi_coord = epi_tile_layout.get_hier_coord(epi_idx)
                load_acc_subtile(tRS_rD, epi_coord)
                frag_base = ws_ptr + epi_idx * num_epi_threads * frag_elems
                if k_start == Int32(0):
                    self._frag_stripe_op("store", frag_base, tidx, num_epi_threads, tRS_rD)
                else:
                    self._frag_stripe_op("red_add", frag_base, tidx, num_epi_threads, tRS_rD)
            sem.release_store(k_end)
        else:
            if k_start > Int32(0):
                sem.wait_eq(k_start)

            def load_acc_maybe_fold(tRS_rD_, epi_coord, **kwargs):
                load_acc_subtile(tRS_rD_, epi_coord, **kwargs)
                if k_start > Int32(0):
                    epi_idx = cute.crd2idx(epi_coord, epi_tile_layout)
                    frag_base = ws_ptr + epi_idx * num_epi_threads * cute.size(tRS_rD_)
                    self._frag_stripe_op("load_add", frag_base, tidx, num_epi_threads, tRS_rD_)

            epi_read_state, epi_producer_state = epi_fn(load_acc_maybe_fold)
            if k_start > Int32(0):
                sem.release_store(Int32(0))
                if const_expr(epi_store_pipeline is not None):
                    if is_tma_warp:
                        epi_store_pipeline.producer_tail()
        return epi_read_state, epi_producer_state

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
    def _load_tma_a(
        self,
        ab_pipeline,
        a_state,
        copy_a,
        copy_a2,
        count: Int32,
        k_start: Int32,
    ):
        peek_a = Boolean(True)
        if Int32(0) < count:
            peek_a = ab_pipeline.producer_try_acquire(a_state)
        for _i in cutlass.range(count, unroll=1):
            ab_pipeline.producer_acquire(a_state, peek_a)
            tma_bar_ptr = ab_pipeline.producer_get_barrier(a_state)
            smem_idx = a_state.index
            k_a = k_start + _i
            copy_a(k_a, smem_idx, tma_bar_ptr=tma_bar_ptr)
            if const_expr(copy_a2 is not None):
                copy_a2(k_a, smem_idx, tma_bar_ptr=tma_bar_ptr)
            a_state.advance()
            peek_a = Boolean(True)
            if _i + Int32(1) < count:
                peek_a = ab_pipeline.producer_try_acquire(a_state)
        return a_state

    @cute.jit
    def _load_tma_b(
        self,
        ab_pipeline,
        ab_producer_state,
        copy_b,
        count: Int32,
        k_start: Int32,
    ):
        for _j in cutlass.range(count, unroll=1):
            tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
            copy_b(k_start + _j, ab_producer_state.index, tma_bar_ptr=tma_bar_ptr)
            ab_pipeline.producer_commit(ab_producer_state)
            ab_producer_state.advance()
        return ab_producer_state

    @cute.jit
    def load_tma_counted(
        self,
        ab_pipeline,
        ab_producer_state,
        copy_a,
        copy_a2,
        copy_b,
        k_count: Int32,
        k_start: Int32,
        wait_src,
    ):
        """Counted consumer TMA producer loop: issue weight A loads up to
        ``ab_stage`` ahead of polling the activation counters, then issue B
        into those same acquired stages."""
        wait_target = wait_src[1] - Int32(1)
        wait_counters, _, wait_base = wait_src
        a_state = ab_producer_state.clone()
        a_ahead = Int32(0)
        k_done = Int32(0)
        max_pre = self.ab_stage - 1 if self.ab_stage > 1 else 1
        while k_done < k_count:
            rem = k_count - k_done
            pre_target = rem if rem < Int32(max_pre) else Int32(max_pre)
            new_a = pre_target - a_ahead
            a_state = self._load_tma_a(
                ab_pipeline,
                a_state,
                copy_a,
                copy_a2,
                new_a,
                k_start + k_done + a_ahead,
            )
            a_ahead = pre_target
            check_n = pre_target if pre_target < Int32(32) else Int32(32)
            min_chunk = Int32(8) if wait_target == Int32(1) else Int32(4)
            if check_n < min_chunk:
                min_chunk = check_n
            lane = cute.arch.lane_idx()
            wait_tile = k_start + k_done + lane
            wait_seen = wait_target
            if lane < check_n:
                wait_seen = cute.arch.load(
                    wait_counters.iterator + wait_base + wait_tile,
                    Int32,
                    sem="acquire",
                    scope="gpu",
                )
            while cute.arch.vote_any_sync((lane < min_chunk) & (wait_seen < wait_target)):
                _nanosleep(Int32(64))
                if lane < check_n:
                    wait_seen = cute.arch.load(
                        wait_counters.iterator + wait_base + wait_tile,
                        Int32,
                        sem="acquire",
                        scope="gpu",
                    )
            not_ready = Int32(
                cute.arch.vote_ballot_sync((lane < check_n) & (wait_seen < wait_target))
            )
            chunk = check_n
            if not_ready != Int32(0):
                lsb = not_ready & (Int32(0) - not_ready)
                chunk = Int32(31) - Int32(cute.arch.clz(lsb))
            cute.arch.fence_proxy("async.global")
            ab_producer_state = self._load_tma_b(
                ab_pipeline,
                ab_producer_state,
                copy_b,
                chunk,
                k_start + k_done,
            )
            k_done = k_done + chunk
            a_ahead = a_ahead - chunk
        return ab_producer_state

    @cute.jit
    def ring_init(self, storage, stall_base=None):
        """Initialize persistent ring mbarriers and cursor inside ``quack_shared_storage``."""
        quack_ring_init(storage, self.ring_pages, stall_base)

    @cute.jit
    def _produce_k_range(
        self,
        ring: WeightRing,
        bars,
        empty,
        stall_base,
        page: Int32,
        lap: Int32,
        copy_gate,
        copy_up,
        k_start: Int32,
        k_count: Int32,
        stage_bytes: cutlass.Constexpr,
    ):
        for _k in cutlass.range(k_count, unroll=1):
            k_tile = k_start + _k
            ring.wait(empty + page, lap ^ Int32(1), STALL_RING_EMPTY, page, stall_base)
            if const_expr(self.paired):
                ring.wait(
                    empty + page + Int32(1),
                    lap ^ Int32(1),
                    STALL_RING_EMPTY,
                    page + Int32(1),
                    stall_base,
                )
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bars + page, stage_bytes)
                if const_expr(self.paired):
                    cute.arch.mbarrier_arrive(bars + page + Int32(1))
            copy_gate(k_tile, page, tma_bar_ptr=bars + page)
            if const_expr(self.paired):
                copy_up(k_tile, page + Int32(1), tma_bar_ptr=bars + page)
                page, lap = ring.advance(page, lap, 2)
            else:
                page, lap = ring.advance(page, lap, 1)
        return page, lap

    @cute.jit
    def produce_table(
        self,
        prepared,
        storage,
        descriptors,
        rotated_block,
        page: Int32,
        lap: Int32,
    ):
        """Producer warp: fill ring A pages for this CTA's tiles without waiting
        on grid barriers or activation dependencies."""
        tma_atom_a, mA_mkl, _, mB_nkl, _, _ = prepared[:6]
        self._configure()
        desc_a, _, _, desc_a2 = descriptors
        _, _, workers = cute.arch.grid_dim()
        data = storage.data.data_ptr()
        sA_tma = cute.make_tensor(
            cute.recast_ptr(data + self.a_offset, self.a_tma_smem_layout_staged.inner, dtype=BFloat16),
            self.a_tma_smem_layout_staged.outer,
        )
        ring = WeightRing(self.ring_pages, paired=self.paired)
        bars = storage.mbar.data_ptr()
        empty = bars + self.ring_pages
        stall_base = read_stall_base(storage.ring_state)
        stage_bytes = self.num_tma_load_bytes
        cpasync.fence_tma_desc_acquire(desc_a)
        if const_expr(self.paired):
            cpasync.fence_tma_desc_acquire(desc_a2)
        tiles_m = cute.ceil_div(cute.size(mA_mkl, mode=[0]), 64)
        tiles_n = cute.ceil_div(cute.size(mB_nkl, mode=[0]), self.cta_tile_shape_mnk[1])
        k_tile_total = cute.ceil_div(cute.size(mB_nkl, mode=[1]), self.cta_tile_shape_mnk[2])
        if const_expr(self.paired):
            if page % Int32(2) == Int32(1):
                ring.wait(empty + page, lap ^ Int32(1), STALL_RING_EMPTY, page, stall_base)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(bars + page)
                page, lap = ring.advance(page, lap, 1)
        if const_expr(self.stream_k):
            dp_tiles, sk_start, sk_end = _stream_k_init(
                rotated_block, workers, tiles_m * tiles_n, k_tile_total
            )
            dp_idx = rotated_block
            cur_end = sk_end
            valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
            )
            while valid:
                gA_mk = cute.local_tile(
                    mA_mkl[None, None, 0], (64, self.cta_tile_shape_mnk[2]), (pid_m, None)
                )
                copy_gate = copy_utils.tma_get_block_copy_fn(
                    tma_atom_a, src_tensor=gA_mk, dst_tensor=sA_tma, tma_desc_ptr=desc_a
                )
                copy_up = None
                if const_expr(self.paired):
                    copy_up = copy_utils.tma_get_block_copy_fn(
                        tma_atom_a, src_tensor=gA_mk, dst_tensor=sA_tma, tma_desc_ptr=desc_a2
                    )
                page, lap = self._produce_k_range(
                    ring, bars, empty, stall_base, page, lap, copy_gate, copy_up, k_start, k_count, stage_bytes
                )
                dp_idx, cur_end = _stream_k_advance(
                    dp_idx, dp_tiles, cur_end, sk_start, workers, k_tile_total
                )
                valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                    dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
                )
        else:
            tile_scheduler = MegakernelTileScheduler.create(
                rotated_block,
                tiles_m * tiles_n * self.split_k,
                workers,
                tiles_m,
                self.split_k,
            )
            work_tile = tile_scheduler.initial_work_tile_info()
            while work_tile.is_valid_tile:
                tile_coord_mnkl = work_tile.tile_idx
                gA_mk = cute.local_tile(
                    mA_mkl[None, None, 0],
                    (64, self.cta_tile_shape_mnk[2]),
                    (tile_coord_mnkl[0], None),
                )
                copy_gate = copy_utils.tma_get_block_copy_fn(
                    tma_atom_a, src_tensor=gA_mk, dst_tensor=sA_tma, tma_desc_ptr=desc_a
                )
                copy_up = None
                if const_expr(self.paired):
                    copy_up = copy_utils.tma_get_block_copy_fn(
                        tma_atom_a, src_tensor=gA_mk, dst_tensor=sA_tma, tma_desc_ptr=desc_a2
                    )
                k_start, k_count = tile_scheduler.get_split_k_tile_range(
                    k_tile_total, tile_coord_mnkl[2]
                )
                page, lap = self._produce_k_range(
                    ring, bars, empty, stall_base, page, lap, copy_gate, copy_up, k_start, k_count, stage_bytes
                )
                tile_scheduler.advance_to_next_work()
                work_tile = tile_scheduler.get_current_work()
        return page, lap

    @cute.jit
    def _load_b_ring(
        self,
        ring: WeightRing,
        ring_full,
        ring_empty,
        stall_base,
        page: Int32,
        lap: Int32,
        copy_b,
        k_start: Int32,
        k_count: Int32,
        wait_src,
    ):
        for _k in cutlass.range(k_count, unroll=1):
            k_tile = k_start + _k
            ring.wait(ring_empty + page, lap ^ Int32(1), STALL_RING_EMPTY, page, stall_base)
            if const_expr(wait_src is not None):
                if wait_src[1] >= Int32(2):
                    if _k % Int32(32) == Int32(0):
                        _wt = wait_src[1] - Int32(1)
                        _wc, _, _wb = wait_src
                        _lane = cute.arch.lane_idx()
                        _rem = k_count - _k
                        _cn = _rem if _rem < Int32(32) else Int32(32)
                        _wtile = k_tile + _lane
                        _ws = _wt
                        if _lane < _cn:
                            _ws = cute.arch.load(
                                _wc.iterator + _wb + _wtile,
                                Int32,
                                sem="acquire",
                                scope="gpu",
                            )
                        while cute.arch.vote_any_sync((_lane < _cn) & (_ws < _wt)):
                            _nanosleep(Int32(64))
                            if _lane < _cn:
                                _ws = cute.arch.load(
                                    _wc.iterator + _wb + _wtile,
                                    Int32,
                                    sem="acquire",
                                    scope="gpu",
                                )
                        cute.arch.fence_proxy("async.global")
            copy_b(k_tile, page, tma_bar_ptr=ring_full + page)
            if const_expr(self.paired):
                page, lap = ring.advance(page, lap, 2)
            else:
                page, lap = ring.advance(page, lap, 1)
        return page, lap

    @cute.jit
    def _publish_tile(self, publish, tile_m, is_tma_warp):
        if const_expr(publish is not None):
            pub_counters, pub_flag, pub_base = publish
            if pub_flag == 1:
                if is_tma_warp:
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                    cute.arch.fence_proxy("async.global")
                    with cute.arch.elect_one():
                        cute.arch.red(
                            pub_counters.iterator + pub_base + tile_m,
                            Int32(1),
                            op="add",
                            dtype="s32",
                            sem="release",
                            scope="gpu",
                        )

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
        wait=None,
        prefetch=None,
        fold_state=None,
        caller_syncs: cutlass.Constexpr = False,
    ):
        """One table-launched GEMM phase on the 256 body threads: warps 0-3
        run quack's MMA and epilogue, warp 4 its TMA loads. ``descriptors``
        are this phase's (A, B, D, second A) table descriptors (generic
        pointers); ``storage`` is the launch's ``quack_shared_storage``.
        ``split_state`` is (FP32 partials, Int32 tile counters, this phase's
        float offset, counter offset) for a split-K variant; ``c_address``
        (G0's) is unused and D stores through its descriptor. ``publish`` is
        codegen's per-phase counter ``(counters, mode, base)`` (1 to publish
        per M tile, >=2 to wait if ``wait`` is None). ``wait`` is an optional
        separate ``(counters, mode, base)`` when a phase both waits and
        publishes. ``prefetch`` is codegen's next-table-GEMM descriptor (A slot
        address, M, row stride bytes, row bytes); this phase's idle warps warm
        those weight rows into L2 while the mainloop runs."""
        if const_expr(publish is not None):
            trap_if(publish[1] < 0)
        if const_expr(wait is not None):
            trap_if(wait[1] < 0)
        tma_atom_a, mA_mkl, tma_atom_b, mB_nkl, tma_atom_d, mD_mnl = prepared[:6]
        has_c = const_expr(self.c_operand is not None)
        self._configure()
        self._epilogue_state = epilogue_state
        self._bias_address = bias_address
        self._fold_state = fold_state
        self._extent_m = cute.size(mD_mnl, mode=[0])
        self._extent_n = cute.size(mD_mnl, mode=[1])
        # Slot 3 is the second A of a paired GEMM, C of one with a C operand.
        desc_a, desc_b, desc_d, desc_a2 = descriptors
        desc_c = desc_a2
        tiled_mma = self.tiled_mma
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        _, _, workers = cute.arch.grid_dim()

        # The lent shared memory: per-phase mbarriers, optional fold buffer, D, A and B stages.
        data = storage.data.data_ptr()
        if const_expr(self.fold_produces):
            self._sFoldH = cute.make_tensor(
                cute.recast_ptr(data + self.fold_offset, dtype=BFloat16),
                cute.make_layout(self.fold_h_elems),
            )
        if const_expr(self.fold_consumes):
            self._sFoldScale = cute.make_tensor(
                cute.recast_ptr(data + self.fold_offset, dtype=Float32),
                cute.make_layout(self.cta_tile_shape_mnk[1]),
            )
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
        ab_pipeline = (
            None
            if const_expr(self.ring_pages > 0)
            else self.make_ab_pipeline_on(tiled_mma, storage.mbar.data_ptr())
        )
        sC, epi_pipeline = None, None
        if const_expr(has_c):
            sC = cute.make_tensor(
                cute.recast_ptr(data + self.c_offset, self.epi_c_smem_layout_staged.inner, dtype=BFloat16),
                self.epi_c_smem_layout_staged.outer,
            )
            epi_mbar_offset = 2 * self.ring_pages if const_expr(self.ring_pages > 0) else 2 * self.ab_stage
            epi_pipeline = self.make_epi_pipeline_on(storage.mbar.data_ptr() + epi_mbar_offset)
        if const_expr(self.ring_pages == 0 or has_c):
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier(barrier_id=PHASE_BARRIER, number_of_threads=BODY_THREADS)

        tiles_m = cute.ceil_div(cute.size(mA_mkl, mode=[0]), 64)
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
            wait_src = wait if const_expr(wait is not None) else publish
            if warp_idx == self.ab_load_warp_id:
                cpasync.fence_tma_desc_acquire(desc_b)
                if const_expr(self.ring_pages == 0):
                    cpasync.fence_tma_desc_acquire(desc_a)
                    if const_expr(self.paired):
                        cpasync.fence_tma_desc_acquire(desc_a2)
                # Earlier phases wrote the activation with generic stores
                # before the grid barrier; order them before TMA reads.
                cute.arch.fence_proxy("async.global")
                if const_expr(self.ring_pages > 0):
                    ring = WeightRing(self.ring_pages, paired=self.paired)
                    ring_full = storage.mbar.data_ptr()
                    ring_empty = ring_full + self.ring_pages
                    stall_base = read_stall_base(storage.ring_state)
                    page = storage.ring_state[RING_CURSOR_SLOT]
                    lap = storage.ring_state[RING_CURSOR_SLOT + 1]
                    if const_expr(self.paired):
                        page, lap = ring.align(page, lap)
                    if const_expr(self.stream_k):
                        dp_tiles, sk_start, sk_end = _stream_k_init(
                            rotated_block, workers, tiles_m * tiles_n, k_tile_total
                        )
                        dp_idx = rotated_block
                        cur_end = sk_end
                        valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                            dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
                        )
                        while valid:
                            gB_nk = cute.local_tile(
                                mB_nkl[None, None, 0],
                                (self.cta_tile_shape_mnk[1], self.cta_tile_shape_mnk[2]),
                                (pid_n, None),
                            )
                            copy_B = copy_utils.tma_get_block_copy_fn(
                                tma_atom_b, src_tensor=gB_nk, dst_tensor=sB, tma_desc_ptr=desc_b
                            )
                            page, lap = self._load_b_ring(
                                ring, ring_full, ring_empty, stall_base, page, lap, copy_B, k_start, k_count, wait_src
                            )
                            dp_idx, cur_end = _stream_k_advance(
                                dp_idx, dp_tiles, cur_end, sk_start, workers, k_tile_total
                            )
                            valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                                dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
                            )
                    else:
                        tile_scheduler = TileSchedulerCls()
                        work_tile = tile_scheduler.initial_work_tile_info()
                        while work_tile.is_valid_tile:
                            tile_coord_mnkl = work_tile.tile_idx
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
                            page, lap = self._load_b_ring(
                                ring, ring_full, ring_empty, stall_base, page, lap, copy_B, k_start, k_count, wait_src
                            )
                            tile_scheduler.advance_to_next_work()
                            work_tile = tile_scheduler.get_current_work()
                else:
                    ab_producer_state = make_pipeline_state(pipeline.PipelineUserType.Producer, self.ab_stage)
                    if const_expr(self.stream_k):
                        dp_tiles, sk_start, sk_end = _stream_k_init(
                            rotated_block, workers, tiles_m * tiles_n, k_tile_total
                        )
                        dp_idx = rotated_block
                        cur_end = sk_end
                        valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                            dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
                        )
                        while valid:
                            gA_mk = cute.local_tile(
                                mA_mkl[None, None, 0], (64, self.cta_tile_shape_mnk[2]), (pid_m, None)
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
                                (pid_n, None),
                            )
                            copy_B = copy_utils.tma_get_block_copy_fn(
                                tma_atom_b, src_tensor=gB_nk, dst_tensor=sB, tma_desc_ptr=desc_b
                            )
                            if const_expr(wait_src is not None):
                                if wait_src[1] >= Int32(2):
                                    ab_producer_state = self.load_tma_counted(
                                        ab_pipeline,
                                        ab_producer_state,
                                        copy_A,
                                        copy_A2,
                                        copy_B,
                                        k_count,
                                        k_start,
                                        wait_src,
                                    )
                                else:
                                    ab_producer_state = self.load_tma(
                                        ab_pipeline,
                                        ab_producer_state,
                                        [copy_A, copy_A2, copy_B],
                                        k_count,
                                        k_tile_start=k_start,
                                    )
                            else:
                                ab_producer_state = self.load_tma(
                                    ab_pipeline,
                                    ab_producer_state,
                                    [copy_A, copy_A2, copy_B],
                                    k_count,
                                    k_tile_start=k_start,
                                )
                            dp_idx, cur_end = _stream_k_advance(
                                dp_idx, dp_tiles, cur_end, sk_start, workers, k_tile_total
                            )
                            valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                                dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
                            )
                    else:
                        tile_scheduler = TileSchedulerCls()
                        work_tile = tile_scheduler.initial_work_tile_info()
                        while work_tile.is_valid_tile:
                            tile_coord_mnkl = work_tile.tile_idx
                            # (64, bK, RestK) weight rows of this tile
                            gA_mk = cute.local_tile(
                                mA_mkl[None, None, 0], (64, self.cta_tile_shape_mnk[2]), (tile_coord_mnkl[0], None)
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
                            if const_expr(wait_src is not None):
                                if wait_src[1] >= Int32(2):
                                    ab_producer_state = self.load_tma_counted(
                                        ab_pipeline,
                                        ab_producer_state,
                                        copy_A,
                                        copy_A2,
                                        copy_B,
                                        k_count,
                                        k_start,
                                        wait_src,
                                    )
                                else:
                                    ab_producer_state = self.load_tma(
                                        ab_pipeline,
                                        ab_producer_state,
                                        [copy_A, copy_A2, copy_B],
                                        k_count,
                                        k_tile_start=k_start,
                                    )
                            else:
                                ab_producer_state = self.load_tma(
                                    ab_pipeline,
                                    ab_producer_state,
                                    [copy_A, copy_A2, copy_B],
                                    k_count,
                                    k_tile_start=k_start,
                                )
                            tile_scheduler.advance_to_next_work()
                            work_tile = tile_scheduler.get_current_work()
                    ab_pipeline.producer_tail(ab_producer_state)
            if const_expr(has_c):
                if warp_idx == self.ab_load_warp_id + 1:
                    # The C-load warp: quack's epilogue C loads (copy_C) moved
                    # ahead of the mainloop, so a tile's residual is in shared
                    # memory by the time its epilogue waits on epi_pipeline.
                    tma_atom_c, mC_mnl = prepared[6:]
                    if const_expr(wait_src is not None):
                        if wait_src[1] >= Int32(2):
                            _wc, _, _wb = wait_src
                            _wt = wait_src[1] - Int32(1)
                            _lane = cute.arch.lane_idx()
                            _ws = _wt
                            if _lane == Int32(0):
                                _ws = cute.arch.load(
                                    _wc.iterator + _wb, Int32, sem="acquire", scope="gpu"
                                )
                            while cute.arch.vote_any_sync(
                                (_lane == Int32(0)) & (_ws < _wt)
                            ):
                                _nanosleep(Int32(64))
                                if _lane == Int32(0):
                                    _ws = cute.arch.load(
                                        _wc.iterator + _wb,
                                        Int32,
                                        sem="acquire",
                                        scope="gpu",
                                    )
                    cpasync.fence_tma_desc_acquire(desc_c)
                    cute.arch.fence_proxy("async.global")
                    epi_producer_state = make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.epi_c_stage
                    )
                    if const_expr(self.stream_k):
                        dp_tiles, sk_start, sk_end = _stream_k_init(
                            rotated_block, workers, tiles_m * tiles_n, k_tile_total
                        )
                        dp_idx = rotated_block
                        cur_end = sk_end
                        valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                            dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
                        )
                        while valid:
                            if k_end == k_tile_total:
                                gC = cute.local_tile(
                                    mC_mnl[None, None, 0],
                                    (self.out_tile_m, self.cta_tile_shape_mnk[1]),
                                    (pid_m, pid_n),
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
                            dp_idx, cur_end = _stream_k_advance(
                                dp_idx, dp_tiles, cur_end, sk_start, workers, k_tile_total
                            )
                            valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                                dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
                            )
                    else:
                        tile_scheduler = TileSchedulerCls()
                        work_tile = tile_scheduler.initial_work_tile_info()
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
            if const_expr(self.fold_consumes and fold_state is not None):
                _fold_init = fold_state()
                if _fold_init[0] == Int32(2):
                    self._fold_scales(self._sFoldScale, _fold_init, tidx)
            is_tma_warp = Boolean(warp_idx == 0)
            thr_mma = tiled_mma.get_slice(0)  # one MMA warpgroup (quack: per-warpgroup slice)
            acc, tCrA, tCrB = quack_sm90_utils.partition_fragment_ABC(
                thr_mma, self.cta_tile_shape_mnk, sA, sB
            )
            mma_fn = partial(quack_sm90_utils.gemm_w_idx, tiled_mma, acc, tCrA, tCrB)
            if is_tma_warp:
                cpasync.fence_tma_desc_acquire(desc_d)
            if const_expr(self.ring_pages > 0):
                _ring = WeightRing(self.ring_pages, paired=self.paired)
                _ring_full = storage.mbar.data_ptr()
                _ring_empty = _ring_full + self.ring_pages
                ab_pipeline_use = _ring.consumer_pipeline(_ring_full, _ring_empty)
                _page0 = storage.ring_state[RING_CURSOR_SLOT]
                _lap0 = storage.ring_state[RING_CURSOR_SLOT + 1]
                if const_expr(self.paired):
                    _page0, _lap0 = _ring.align(_page0, _lap0)
                ab_read_state = _ring.consumer_state(_page0, _lap0)
                if const_expr(self.paired):
                    def mma_fn_use(A_idx, B_idx, zero_init):
                        return mma_fn(A_idx=A_idx, B_idx=Int32(2) * B_idx, zero_init=zero_init)
                else:
                    mma_fn_use = mma_fn
            else:
                ab_pipeline_use = ab_pipeline
                ab_read_state = make_pipeline_state(pipeline.PipelineUserType.Consumer, self.ab_stage)
                mma_fn_use = mma_fn
            epi_store_pipeline = self.make_epi_store_pipeline()
            epi_read_state = make_pipeline_state(pipeline.PipelineUserType.Consumer, self.epi_c_stage)
            epi_producer_state = make_pipeline_state(pipeline.PipelineUserType.Producer, self.epi_c_stage)
            tile_scheduler = TileSchedulerCls()
            if const_expr(self.stream_k):
                floats, counters, float_base, counter_base = split_state
                dp_tiles, sk_start, sk_end = _stream_k_init(
                    rotated_block, workers, tiles_m * tiles_n, k_tile_total
                )
                dp_idx = rotated_block
                cur_end = sk_end
                valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                    dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
                )
                while valid:
                    tile_coord_mnkl = (pid_m, pid_n, Int32(0), Int32(0))
                    ab_read_state = self.mma(
                        ab_pipeline_use, ab_read_state, mma_fn_use, acc, None, k_count, Int32(0)
                    )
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
                    sk_state = (
                        floats,
                        counters,
                        float_base,
                        counter_base,
                        sk_tile,
                        k_start,
                        k_end,
                        k_tile_total,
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
                            sk_state=sk_state,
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
                        epi_read_state, epi_producer_state = self._stream_k_epilogue(
                            epi_fn,
                            load_acc_subtile,
                            tRS_rD,
                            epi_read_state,
                            epi_producer_state,
                            epi_store_pipeline,
                            tidx,
                            is_tma_warp,
                            sk_state,
                        )
                    if k_end == Int32(k_tile_total):
                        self._publish_tile(publish, pid_m, is_tma_warp)
                    tile_scheduler.num_tiles_executed += Int32(1)
                    dp_idx, cur_end = _stream_k_advance(
                        dp_idx, dp_tiles, cur_end, sk_start, workers, k_tile_total
                    )
                    valid, pid_m, pid_n, k_start, k_count, k_end, sk_tile = _stream_k_current(
                        dp_idx, dp_tiles, cur_end, sk_start, tiles_m, k_tile_total
                    )
            else:
                work_tile = tile_scheduler.initial_work_tile_info()
                while work_tile.is_valid_tile:
                    tile_coord_mnkl = work_tile.tile_idx
                    _, k_tile_cnt = tile_scheduler.get_split_k_tile_range(
                        k_tile_total, tile_coord_mnkl[2]
                    )
                    ab_read_state = self.mma(
                        ab_pipeline_use, ab_read_state, mma_fn_use, acc, None, k_tile_cnt, Int32(0)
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
                        if const_expr(self.fold_produces and fold_state is not None):
                            _fold_cur = fold_state()
                            if _fold_cur[0] == Int32(1):
                                self._fold_finish(
                                    self._sFoldH, _fold_cur, tidx, tile_coord_mnkl
                                )
                    self._publish_tile(publish, tile_coord_mnkl[0], is_tma_warp)
                    tile_scheduler.advance_to_next_work()
                    work_tile = tile_scheduler.get_current_work()
            if const_expr(self.fold_produces and fold_state is not None):
                if fold_state()[0] == Int32(1):
                    cute.arch.fence_proxy("async.global")
            if is_tma_warp:
                epi_store_pipeline.producer_tail()
                # The tail only waits until shared memory has been read. Other
                # CTAs read D after the enclosing grid barrier: wait for the
                # global writes and order them with the generic proxy.
                cute.arch.cp_async_bulk_wait_group(0, read=False)
                cute.arch.fence_proxy("async.global")
            if const_expr(self.ring_pages > 0):
                if tidx == Int32(0):
                    storage.ring_state[RING_CURSOR_SLOT] = (
                        Int32(2) * ab_read_state.index if const_expr(self.paired) else ab_read_state.index
                    )
                    storage.ring_state[RING_CURSOR_SLOT + 1] = ab_read_state.phase
        # Every body thread is done with the mbarriers and stages before the
        # next phase re-initialises or borrows them. When the caller immediately
        # synchronizes the full CTA (single-role launch), skip the duplicate barrier.
        if const_expr(not caller_syncs):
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
