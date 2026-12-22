"""MegaBake's G0 GEMM body: provider, table-launch descriptors, fused epilogues.

The kernel itself is ``cutlass_gemm.HopperWgmmaGemmPersistentKernel``, MegaBake's
fork of NVIDIA CUTLASS's persistent Hopper GEMM (the pinned upstream file is in
``cutlass_upstream/``; ``tools/vendor_cutlass.py`` shows the changes); this
module only drives it.
"""

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from types import SimpleNamespace
from math import prod
from typing import Any

from ....graph import ComputeGraph, Region
from ....ir import TensorProgram
from ....ops import ViewPlusGemm
from ..platform import TensorMapManager, TensorMapUpdateMode, cuda, cute, cutlass
from ...interface import (
    BodyConfig,
    CandidateSet,
    CompletionContract,
    InvalidBodyConfig,
    LayoutContract,
    MemoryContract,
    NormFoldContract,
    ParticipantContract,
    PipelineContract,
    ProviderRejection,
    ResourceEvidence,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    StagingContract,
    SyncContract,
    TargetFacts,
    TensorLayout,
    TileContract,
    access_effects,
    validate_body_config,
)
from .cutlass_gemm import SPLIT_ARRIVAL_SLOTS, HopperWgmmaGemmPersistentKernel

# Pipeline barriers (1 KiB), eight 64x64x64 BF16 A/B stages, and four 64x32
# BF16 epilogue stages; HopperWgmmaGemmPersistentKernel derives eight stages
# when this is its shared-memory capacity.
TABLE_GEMM_SHARED_BYTES = 1024 + 8 * 2 * 64 * 64 * 2 + 4 * 64 * 32 * 2
# The scratch pool of table-launched GEMMs (ScratchContract.pool).
TABLE_GEMM_POOL = "table_gemm"

_TABLE_TENSORMAPS = TensorMapManager(TensorMapUpdateMode.GMEM, 128)

# Table GEMM descriptors: A, B, C, and the second A of a paired GEMM.
TABLE_DESCRIPTORS_PER_GEMM = 4


@cute.jit
def table_descriptor(
    descriptors: cute.Tensor,
    gemm: cutlass.Int32,
    operand: cutlass.Constexpr,
    space: cutlass.Constexpr = cute.AddressSpace.generic,
):
    """Pointer to the A (0), B (1), C (2), or second A (3) TMA descriptor of
    one table GEMM.

    ``descriptors`` is an Int64 buffer holding TABLE_DESCRIPTORS_PER_GEMM
    128-byte descriptors per GEMM phase. TMA copies take generic pointers;
    descriptor writes take global ones."""
    return _TABLE_TENSORMAPS.get_tensormap_ptr(
        descriptors.iterator + (gemm * TABLE_DESCRIPTORS_PER_GEMM + operand) * 16, space
    )


@cute.jit
def table_descriptors(descriptors: cute.Tensor, gemm: cutlass.Int32):
    return (
        table_descriptor(descriptors, gemm, 0),
        table_descriptor(descriptors, gemm, 1),
        table_descriptor(descriptors, gemm, 2),
        table_descriptor(descriptors, gemm, 3),
    )


@cute.jit
def _bf16_tensor(address: cutlass.Int64, shape: cutlass.Constexpr, stride: cutlass.Constexpr):
    return cute.make_tensor(
        cute.make_ptr(cutlass.BFloat16, address, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout(shape, stride=stride),
    )


@cute.jit
def build_table_descriptors(
    prepared,
    descriptors: cute.Tensor,
    gemm: cutlass.Int32,
    a_address: cutlass.Int64,
    b_address: cutlass.Int64,
    c_address: cutlass.Int64,
    mnk: cutlass.Constexpr,
    c_m_major: cutlass.Constexpr = False,
    splits: cutlass.Constexpr = 1,
    a2_address=None,
):
    """Write one GEMM phase's descriptors from its variant's templates.

    Called by one full warp: the descriptor update is warp-collective, so a
    single thread deadlocks. The caller publishes the writes with
    ``fence_tma_desc_release`` before the grid barrier, and the GEMM body
    acquires them before its first TMA copy. Split-K variants see A and B as
    ``(rows, k / splits, splits)``: the L mode selects a split's K range.
    Paired variants also take the second A, which shares A's template."""
    m, n, k = mnk
    tensor_bindings, epilogue, _ = prepared
    atoms = (tensor_bindings[0], tensor_bindings[2], epilogue[0], tensor_bindings[0])
    chunk = k // splits
    tensors = (
        _bf16_tensor(a_address, (m, chunk, splits), (k, 1, chunk if splits > 1 else m * k)),
        _bf16_tensor(b_address, (n, chunk, splits), (k, 1, chunk if splits > 1 else n * k)),
        # swapAB writes C^T, so its C is M-major.
        _bf16_tensor(c_address, (m, n, 1), (1, m, m * n) if c_m_major else (n, 1, m * n)),
    )
    operands = 3
    if cutlass.const_expr(a2_address is not None):
        tensors = (
            *tensors,
            _bf16_tensor(a2_address, (m, chunk, splits), (k, 1, chunk if splits > 1 else m * k)),
        )
        operands = 4
    for operand in cutlass.range_constexpr(operands):
        pointer = table_descriptor(descriptors, gemm, operand, cute.AddressSpace.gmem)
        with cute.arch.elect_one():
            cute.nvgpu.cpasync.copy_tensormap(atoms[operand], pointer)
        cute.arch.sync_warp()
        cute.nvgpu.cpasync.update_tma_descriptor(atoms[operand], tensors[operand], pointer)
        cute.arch.sync_warp()


def union_shared_storage(kernels):
    """One shared-storage struct that every prepared variant fits: each
    variant reads its own layouts from the same fields, so every field takes
    the largest size any variant needs."""
    stages, a_elements, b_elements, c_elements = (
        max(sizes) for sizes in zip(*(kernel.storage_sizes for kernel in kernels))
    )
    first = kernels[0]
    align = first.buffer_align_bytes

    @cute.struct
    class SharedStorage:
        mainloop_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, stages * 2]
        split_arrival: cute.struct.MemRange[cutlass.Int32, SPLIT_ARRIVAL_SLOTS]
        sA: cute.struct.Align[cute.struct.MemRange[first.a_dtype, a_elements], align]
        sB: cute.struct.Align[cute.struct.MemRange[first.b_dtype, b_elements], align]
        sC: cute.struct.Align[cute.struct.MemRange[first.c_dtype, c_elements], align]

    return SharedStorage


def table_gemm_shared_bytes(tiles: Sequence[tuple[int, int]], capacity: int) -> int:
    """Shared bytes of ``union_shared_storage`` for BF16 variants with these
    CUTLASS tiles, each staged within ``capacity`` (see ``_compute_stages``)."""
    stages = a_bytes = b_bytes = c_bytes = 0
    for tile_m, tile_n in tiles:
        ab_bytes = (tile_m + tile_n) * 64 * 2
        epilogue_bytes = 4 * min(64, tile_m) * min(32, tile_n) * 2
        stage_count = (capacity - 1024 - epilogue_bytes) // ab_bytes
        stages = max(stages, stage_count)
        a_bytes = max(a_bytes, stage_count * tile_m * 64 * 2)
        b_bytes = max(b_bytes, stage_count * tile_n * 64 * 2)
        c_bytes = max(c_bytes, epilogue_bytes)
    barrier_bytes = stages * 2 * 8 + SPLIT_ARRIVAL_SLOTS * 4
    return -(-barrier_bytes // 1024) * 1024 + a_bytes + b_bytes + c_bytes


def plain_contraction(program) -> bool:
    """Whether ``program``'s result is its accumulator rounded once."""
    from ....ir import Accumulator, Cast

    return (
        len(program.loads) == 2
        and isinstance(program.post, Cast)
        and isinstance(program.post.operand, Accumulator)
    )


def residual_add_input(program) -> str | None:
    """The input value of a pure ``residual + accumulator`` post, else None.

    Storage assignment aliases that value with the GEMM output and quack's
    TMA reduce-add writes D into it. A serial split writes partials through
    the same workspace, so such a GEMM must stay at split_k = 1.
    """
    from ....ir import Accumulator, Binary, Cast, Load

    def uncast(expr):
        while isinstance(expr, Cast):
            expr = expr.operand
        return expr

    post = uncast(program.post)
    if not isinstance(post, Binary) or post.operator != "add":
        return None
    left, right = uncast(post.lhs), uncast(post.rhs)
    if isinstance(left, Accumulator) and isinstance(right, Load):
        load_id = right.load_id
    elif isinstance(right, Accumulator) and isinstance(left, Load):
        load_id = left.load_id
    else:
        return None
    return next((load.value_id for load in program.loads if load.id == load_id), None)


def add_residual_enabled() -> bool:
    """Whether quack residuals alias the GEMM output (``add_to_output``)."""
    from .quack_gemm import quack_gemm_enabled

    return (
        os.environ.get(
            "MEGABAKE_ADD_RESIDUAL",
            "1" if quack_gemm_enabled("decode") else "0",
        )
        == "1"
    )


def paired_contraction(program) -> bool:
    """Whether ``program`` multiplies one left operand by two right operands
    (loads 1 and 2), its post reading accumulator 1 for the second."""
    from ....ir import Accumulator

    def reads_second(expression) -> bool:
        if isinstance(expression, Accumulator):
            return expression.index == 1
        return any(
            reads_second(getattr(expression, name))
            for name in ("operand", "lhs", "rhs", "condition", "true_value", "false_value")
            if getattr(expression, name, None) is not None
        )

    return program.post is not None and reads_second(program.post)


def epilogue_loads(program) -> tuple:
    """The loads a fused epilogue reads beyond the GEMM operands."""
    return program.loads[3:] if paired_contraction(program) else program.loads[2:]


def epilogue_source(program, symbol: str) -> str:
    """A CuTe function ``symbol(accumulator, accumulator_1, o0, o1,
    tensor_bindings)`` evaluating ``program.post`` at output (o0, o1), with
    ``tensor_bindings`` holding the tensors of ``epilogue_loads(program)``."""
    from ..generic import _cast_expression, _emit_expression

    loads = epilogue_loads(program)
    value = _cast_expression(
        _emit_expression(
            program.post,
            {load.id: index for index, load in enumerate(loads)},
            {"o0": "o0", "o1": "o1"},
            tuple(loads),
        ),
        program.store.dtype,
    )
    return (
        "@cute.jit\n"
        f"def {symbol}(accumulator, accumulator_1, o0, o1, tensor_bindings):\n"
        f"    return {value.code}\n"
    )


def _epilogue_rejection(program, policy: SelectionPolicy) -> str | None:
    """Why ``program``'s fused epilogue does not fit the GEMM, or None."""
    from ....ir import AxisAffine
    from ..generic import UnsupportedMapBody

    if not (policy.table_launch and launch_options_of(policy).swap_ab):
        return "fused epilogues run in swapAB table GEMMs, which store from registers"
    if paired_contraction(program):
        first, second = program.loads[1:3]
        if (first.axes, first.strides, first.dtype, first.source_shape) != (
            second.axes,
            second.strides,
            second.dtype,
            second.source_shape,
        ):
            return "paired operands must share one layout"
    for load in epilogue_loads(program):
        for axis in load.axes:
            references = (
                (axis,)
                if isinstance(axis, str)
                else tuple(term.axis for term in axis.terms)
                if isinstance(axis, AxisAffine)
                else ()
                if isinstance(axis, int)
                else None
            )
            if references is None or not set(references) <= {"o0", "o1"}:
                return "epilogue operands must be indexed by the output coordinates"
    try:
        epilogue_source(program, "_epilogue")
    except UnsupportedMapBody as error:
        return f"epilogue expression is not supported: {error}"
    return None


def norm_fold_enabled() -> bool:
    """Fold RMSNorms between swapAB GEMMs into the GEMMs' epilogues
    (schedule._fold_norms, through ``NormFoldContract``), opt-in with
    MEGABAKE_NORM_FOLD=1. Off, a norm phase sits between two grid barriers.

    Off by default because it measured slower (Llama-3.2-1B batch-64 decode
    at 16 keys, docs/decode-dataflow-plan.md §8.9): 1,541 -> 1,975-2,028 us.
    The fold code alone (every GEMM variant compiled with it, nothing
    folded) took 1,621 us: the kernel grew from 23,449 to 39,225 SASS lines.
    The norm intervals it removes cost 98 us."""
    return os.environ.get("MEGABAKE_NORM_FOLD", "0") == "1"


def weight_streaming_enabled() -> bool:
    """Opt-in weight streaming (MEGABAKE_WEIGHT_STREAM_STAGES > 0) preloads a
    GEMM's A stages across the grid barrier in front of its interval, and
    codegen then builds no producer ring for counted GEMMs to wait in.
    Codegen binds the stage count at import, so a test that patches the
    runtime's or the codegen module's constant counts too; codegen is only
    consulted once imported."""
    import sys

    from .. import runtime_ops

    if os.environ.get("MEGABAKE_WEIGHT_STREAM_STAGES", "0") not in {"", "0"}:
        return True
    if runtime_ops.WEIGHT_STREAM_STAGES > 0:
        return True
    codegen = sys.modules.get("megabake.bodies.cuda.codegen")
    return codegen is not None and getattr(codegen, "WEIGHT_STREAM_STAGES", 0) > 0


# The producer ring's pages: 64 weight rows of a 64-wide K tile plus an
# activation slot of the launch's token rows, BF16
# (HopperWgmmaGemmPersistentKernel.ring_pages). One GEMM pipeline stage holds
# the same 64x64 weight tile.
RING_PAGE_WEIGHT_BYTES = 64 * 64 * 2
# The producer warpgroup joins CTAs of one or two 128-thread warpgroups.
_RING_THREAD_MULTIPLE = 128
_RING_MAX_BODY_THREADS = 256


def ring_page_bytes(token_rows: int) -> int:
    return RING_PAGE_WEIGHT_BYTES + token_rows * 64 * 2


def g0_staging_contract(swap_ab: bool, tile: tuple[int, int], splits: int) -> StagingContract:
    """A swapAB GEMM whose token tile the ring's pages hold reads its
    weights from the producer ring (unsplit, unless MEGABAKE_RING_SPLIT
    takes split GEMMs too); any other G0 GEMM keeps the ring from the
    launch. Weight streaming replaces the ring altogether."""
    from ..runtime_ops import producer_warp_enabled, ring_split_enabled, ring_token_rows

    streaming = weight_streaming_enabled()
    rows = tile[0]
    if (
        swap_ab
        and producer_warp_enabled()
        and not streaming
        and rows in ring_token_rows()
        and (ring_split_enabled() or splits == 1)
    ):
        return StagingContract(
            supports_producer_ring=True,
            ring_group=rows,
            page_bytes=ring_page_bytes(rows),
            staged_bytes_per_page=RING_PAGE_WEIGHT_BYTES,
            max_body_threads=_RING_MAX_BODY_THREADS,
            body_thread_multiple=_RING_THREAD_MULTIPLE,
        )
    return StagingContract(blocks_producer_ring=True, preloads_across_barrier=streaming)


def g0_norm_fold_contract(swap_ab: bool, tile: tuple[int, int], paired: bool) -> NormFoldContract:
    """swapAB GEMMs fold an RMSNorm between them (``schedule._fold_norms``):
    any of them scales its rows by the norm's statistics, and an unpaired
    one also produces them."""
    if not (swap_ab and norm_fold_enabled()):
        return NormFoldContract()
    return NormFoldContract(can_produce=not paired, can_consume=True, max_rows=tile[0])


def _table_gemm_work(program: TensorProgram, config: BodyConfig, ctx: Any, splits: int) -> Any:
    """A persistent swapAB/TMA GEMM phase for the cost model: its tiles,
    split ``splits`` ways, streaming through its pipeline stages or, when a
    producer stages them, the ring's pages."""
    from ....costmodel import gemm_work
    from ....einsum import einsum_view, traffic_lower_bound_bytes
    from ..runtime_ops import ring_split_enabled

    tree = ctx.tree
    view = einsum_view(program)
    bound = traffic_lower_bound_bytes(view, tree.leaf.capacity_bytes) + view.bytes_written()
    paged = "swapab" in config.name and (splits == 1 or ring_split_enabled())
    ring = ctx.ring_pages if paged else 0
    depth = (ring or config.pipeline.stage_count) * RING_PAGE_WEIGHT_BYTES
    items = ctx.items
    return gemm_work(
        ctx.region_id,
        tree,
        tiles=items,
        tile_bytes=ctx.bytes_moved / items,
        tile_flops=ctx.flops / items,
        splits=splits,
        staged=ctx.staged and paged,
        paged=paged,
        depth_bytes=depth,
        bound_bytes=bound / items,
    )


class G0RangeBodyProvider:
    provider_name = "g0_range"

    def describe_work(self, program: TensorProgram, config: BodyConfig, ctx: Any) -> Any:
        return _table_gemm_work(program, config, ctx, config.tiles.reduction_splits)

    def emit(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
    ):
        # The persistent TMA/WGMMA kernel is instantiated once per tile shape
        # in the kernel module, with its tensor maps and shared storage; codegen
        # emits that, not a nested per-phase body.
        raise NotImplementedError("g0_range GEMMs are emitted with the kernel module")

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig:
        # The GEMM runs its own warp-specialized CTA, whatever the launch's.
        return config

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        def reject(reason: str) -> CandidateSet:
            return CandidateSet((), (ProviderRejection(self.provider_name, reason),))

        if not policy.allow_tuned:
            return reject("tuned providers disabled")
        options = launch_options_of(policy)
        if not options.tma_gemm:
            return reject("TMA GEMM bodies are disabled by policy")
        if not region.tensor_programs or len(region.tensor_programs) != 1:
            return reject("region has no single tensor program")

        program = region.tensor_programs[0]
        if program.family != "contraction":
            return reject("provider supports contraction only")
        paired = paired_contraction(program)
        fused = paired or not (
            plain_contraction(program)
            or len(program.loads) == 3
            and _bias_epilogue_rejection(program) is None
        )
        if fused:
            reason = _epilogue_rejection(program, policy)
            if reason is not None:
                return reject(reason)
        elif len(program.loads) == 3 and not policy.table_launch:
            return reject("bias epilogues need a table launch")
        if len(program.store.shape) != 2:
            return reject("provider supports two-dimensional GEMM only")
        operands = program.loads[: 3 if paired else 2 if fused else len(program.loads)]
        if (
            any(load.dtype != "torch.bfloat16" for load in operands)
            or program.store.dtype != "torch.bfloat16"
        ):
            return reject("provider supports BF16 only")

        rows, columns = program.store.shape
        reduction_size = next(
            domain.size
            for domain in program.iteration_domains
            if domain.axis in program.reduction_axes
        )
        if rows < 1 or columns < 64 or reduction_size < 64:
            return reject("M must be positive and N/K must be nonempty multiples of 64")
        if columns % 64 or reduction_size % 64:
            return reject("N and K must be multiples of 64")

        left, right = program.loads[:2]
        left_strides = dict(zip(left.axes, left.strides, strict=True))
        right_strides = dict(zip(right.axes, right.strides, strict=True))
        if (
            left.axes != ("o0", "r0")
            or left_strides != {"o0": reduction_size, "r0": 1}
            or "r0" not in right_strides
            or "o1" not in right_strides
            or right_strides["r0"] != 1
            or right_strides["o1"] != reduction_size
            or program.store.strides != (columns, 1)
        ):
            return reject("provider requires K-major BF16 operands and row-major output")
        if target.architecture != "sm90a":
            return reject("provider targets sm90a only")
        if not target.supports_tma or not target.supports_wgmma:
            return reject("target lacks TMA or WGMMA")

        if policy.table_launch:
            # Every table-launched GEMM shares one staged shared-memory budget,
            # sized to leave room for the other bodies' scratch.
            if options.swap_ab:
                token_tile = options.swap_ab_rows
                if rows > token_tile:
                    return reject(f"swapAB GEMMs of this launch take at most {token_tile} rows")
                tiles = -(-columns // 64)
                splits = (
                    split_k_count(tiles, reduction_size // 64, target.multiprocessor_count)
                    if options.split_k and not fused
                    else 1
                )
                if options.splits:
                    # The planner's split applies to fused-epilogue GEMMs too
                    # (the fixed-owner split-K sums partials before the
                    # epilogue): Llama-3.2-1B's o_proj and down (32 tiles on
                    # 132 SMs) split 4 ways ran 2,080 -> 1,881 us at batch 32
                    # and 2,736 -> 2,588 us at batch 64 (Nsight, 2026-11).
                    splits = dict(options.splits).get((tiles, reduction_size // 64), 1)
                    splits = dict(options.program_splits).get(program.store.value_id, splits)
                forced = _forced_splits(tiles, reduction_size // 64)
                if forced is not None:
                    splits = forced
                return CandidateSet(
                    (
                        _g0_config(
                            region,
                            program,
                            (token_tile, 64),
                            8,
                            TABLE_GEMM_SHARED_BYTES,
                            swap_ab=True,
                            splits=splits,
                            epilogue=fused,
                            paired=paired,
                        ),
                    ),
                    (),
                )
            return CandidateSet(
                (_g0_config(region, program, (64, 64), 8, TABLE_GEMM_SHARED_BYTES),),
                (),
            )
        return CandidateSet(
            (
                _g0_config(region, program, (64, 64), 13, 230_400),
                _g0_config(region, program, (64, 128), 8, 214_016),
            ),
            (),
        )


class QuackGemmBodyProvider:
    """quack's Hopper GEMM (``quack_gemm.QuackGemmSm90``) for the GEMMs G0
    would run in a swapAB table launch, behind MEGABAKE_QUACK_GEMM=1.

    It offers G0's own candidate under its name, unsplit (quack variants run
    split-K 1), so it wins exactly the regions G0 would: listed first, its
    config ties G0's in the planner's order. Regions it rejects keep G0, but
    a launch with any quack phase emits every table GEMM through quack
    (``bodies/cuda/sm90/quack_table.py``)."""

    provider_name = "quack_sm90"

    def describe_work(self, program: TensorProgram, config: BodyConfig, ctx: Any) -> Any:
        return _table_gemm_work(program, config, ctx, config.tiles.reduction_splits)

    def emit(self, program: TensorProgram, config: BodyConfig, *, workers: int | None = None):
        raise NotImplementedError("quack GEMMs are emitted with the kernel module")

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig:
        return config

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        from .quack_gemm import quack_gemm_enabled

        def reject(reason: str) -> CandidateSet:
            return CandidateSet((), (ProviderRejection(self.provider_name, reason),))

        if not quack_gemm_enabled(policy.mode):
            return reject("quack GEMM disabled for this mode/configuration")
        if os.environ.get("MEGABAKE_QUACK_GEMM") != "1":
            from .. import codegen as cuda_codegen

            if cuda_codegen.WEIGHT_STREAM_STAGES > 0:
                return reject("weight streaming uses G0 when MEGABAKE_QUACK_GEMM is unset")
        if not policy.table_launch or not launch_options_of(policy).swap_ab:
            return reject("quack GEMM bodies run in swapAB table launches")
        if norm_fold_enabled():
            return reject("quack GEMMs do not implement G0's folded-norm epilogue")
        base = G0RangeBodyProvider().get_candidates(region, target, policy)
        if not base.configurations:
            return CandidateSet(
                (),
                tuple(
                    ProviderRejection(self.provider_name, rejection.reason)
                    for rejection in base.rejections
                ),
            )
        config = base.configurations[0]
        if not config.name.startswith("g0_range_swapab_"):
            return reject("quack GEMM bodies are swapAB only")
        if config.tiles.cta_shape[1] != 64 or config.tiles.cta_shape[0] not in (16, 32, 64):
            return reject("quack GEMM tiles are 64 features x 16/32/64 tokens")
        program = region.tensor_programs[0]
        paired = paired_contraction(program)
        residual = add_residual_enabled() and residual_add_input(program) is not None
        suffix = config.name[len("g0_range_") :]
        # quack split-K is on by default; the fitted split fixup rate decides
        # where it pays. MEGABAKE_QUACK_SPLIT_K=0 turns it off (or force splits
        # with MEGABAKE_SPLIT_K_FORCE). Paired GEMMs are unsplit, and a
        # residual-aliased output (quack's add_to_output) must stay at
        # split_k = 1 so its workspace alias survives teacher-forced reruns.
        automatic_split = os.environ.get("MEGABAKE_QUACK_SPLIT_K", "1") == "1" or os.environ.get(
            "MEGABAKE_SPLIT_K_FORCE"
        )
        # Declarative override from HopperLaunchOptions.quack_choices (when
        # explicit force/disable env knobs are unset and sibling grouping has
        # not pinned this projection to splits=1).
        if not os.environ.get("MEGABAKE_SPLIT_K_FORCE") and os.environ.get("MEGABAKE_QUACK_SPLIT_K") != "0":
            options = launch_options_of(policy)
            columns = program.store.shape[1]
            reduction = next(
                domain.size
                for domain in program.iteration_domains
                if domain.axis in program.reduction_axes
            )
            if (
                columns % 64 == 0
                and reduction % 64 == 0
                and dict(options.program_splits).get(program.store.value_id) != 1
            ):
                q_choice = options.quack_choice_for(
                    columns // 64, reduction // 64, paired, residual, False
                )
                if q_choice is not None and not paired:
                    suffix = re.sub(r"_k\d+(?=_|$)", "", suffix)
                    if q_choice.mode == "split_k" and q_choice.splits > 1:
                        match = re.match(r"^(swapab_\d+x\d+)(.*)$", suffix)
                        if match:
                            suffix = f"{match.group(1)}_k{q_choice.splits}{match.group(2)}"
        if paired or (residual and not re.search(r"_k\d+(?=_|$)", suffix)) or not automatic_split:
            suffix = re.sub(r"_k\d+(?=_|$)", "", suffix)
        name = "quack_" + suffix
        from .quack_table import split_k as quack_split_k

        quack_splits = quack_split_k(SimpleNamespace(name=name))
        return CandidateSet(
            (
                replace(
                    config,
                    provider=self.provider_name,
                    name=name,
                    # No counters: the phase ends at its grid barrier.
                    sync=SyncContract(),
                    # quack takes no producer ring pages and folds no norms.
                    staging=StagingContract(),
                    norm_fold=NormFoldContract(),
                    # Every quack variant reuses one shared-memory buffer.
                    scratch=replace(config.scratch, pool_mode="max"),
                    # A residual-aliased output: quack's TMA reduce-add
                    # (add_to_output) writes D into the residual's bytes. A
                    # split writes partials through the same workspace, so
                    # only an unsplit GEMM accumulates in place.
                    memory=MemoryContract(
                        inplace_output_accumulation=residual and quack_splits == 1
                    ),
                    tiles=replace(
                        config.tiles,
                        work_partition="persistent range of output tiles",
                        reduction_splits=quack_splits,
                    ),
                    evidence=replace(
                        config.evidence,
                        source="quack 0.6.5 quack/gemm_sm90.py via bodies/cuda/sm90/quack_gemm.py",
                    ),
                ),
            ),
            (),
        )


# Mirage's linear_swapAB_hopper: with 1-16 token rows, a 64-row activation
# tile is mostly padding, so each pipeline stage carries little weight data.
# Swapping the operands puts 64 weight rows on WGMMA's M side and the tokens
# on N=16. On 60 SMs this doubles decode GEMM bandwidth (0.84-1.04 to
# 1.78-2.07 TB/s), matching cuBLAS.
#
# MEGABAKE_SWAP_AB_MAX_ROWS=128 takes a 128-token prefill too (WGMMA N=128,
# five pipeline stages of 64 weight rows and 128 token rows in the shared
# GEMM budget, the producer ring off): its GEMMs get swapAB's fused
# epilogues, paired gate + up and split-K (a 2-layer canary went from 137 to
# 39 phases), but Llama-3.2-1B's 128-token prefill ran slower, 2,096 ->
# 2,520 us (sdpa) and 2,173 -> 2,609 us (eager), H200 2026-11-30, so 64
# stays the default.
SWAP_AB_MAX_ROWS = int(os.environ.get("MEGABAKE_SWAP_AB_MAX_ROWS", "64"))
# WGMMA N tiles for the token rows of swapAB launches; a launch takes the
# smallest that holds its largest GEMM.
SWAP_AB_ROW_TILES = (16, 32, 64, 128)


# Split-K (Mirage splits small-N linears the same way): a decode projection
# with fewer 64-row weight tiles than SMs leaves most SMs idle, and each busy
# SM cannot pull its share of HBM bandwidth alone. Splitting K multiplies the
# work tiles; the last split of each tile sums the FP32 partials in order.
SPLIT_K_MAX = 16
# Each split keeps at least this many 64-wide K tiles in its pipeline.
SPLIT_K_MIN_K_TILES = 2


def split_k_count(tiles: int, k_tiles: int, workers: int) -> int:
    """The largest split of ``k_tiles`` that keeps ``tiles * splits`` within
    ``workers`` and every split at least ``SPLIT_K_MIN_K_TILES`` deep."""
    best = 1
    for splits in range(2, SPLIT_K_MAX + 1):
        if (
            k_tiles % splits == 0
            and k_tiles // splits >= SPLIT_K_MIN_K_TILES
            and tiles * splits <= workers
        ):
            best = splits
    return best


def _forced_splits(tiles: int, k_tiles: int) -> int | None:
    """Experiment knob: ``MEGABAKE_SPLIT_K_FORCE="tiles,k_tiles:splits;..."``
    forces the split of GEMMs with that many output tiles and K tiles."""
    spec = os.environ.get("MEGABAKE_SPLIT_K_FORCE")
    if not spec:
        return None
    for entry in spec.split(";"):
        shape, splits = entry.split(":")
        if tuple(int(v) for v in shape.split(",")) == (tiles, k_tiles):
            splits = int(splits)
            if k_tiles % splits or k_tiles // splits < SPLIT_K_MIN_K_TILES:
                raise ValueError(f"cannot split {k_tiles} K tiles {splits} ways")
            return splits
    return None


def has_bias(body: BodyConfig) -> bool:
    """Whether a G0 GEMM body adds a bias in its epilogue (addmm)."""
    return body.name.endswith("_bias")


def has_fused_epilogue(body: BodyConfig) -> bool:
    """Whether a G0 GEMM body evaluates its program's post expression as a
    generated epilogue (see ``epilogue_source``)."""
    return body.name.endswith("_epilogue")


def is_paired(body: BodyConfig) -> bool:
    """Whether a G0 GEMM body computes a paired contraction."""
    return "_paired" in body.name


def _bias_epilogue_rejection(program) -> str | None:
    """Why ``program``'s bias does not fit the GEMM epilogue, or None.

    The epilogue adds a contiguous BF16 bias over the output columns to the
    FP32 accumulators and rounds once, exactly ``post`` with alpha = beta = 1.
    """
    from ....ir import Accumulator, Binary, Cast, Load

    bias = program.loads[2]
    columns = program.store.shape[1]
    axes = dict(zip(bias.axes, bias.strides, strict=True))
    if bias.dtype != "torch.bfloat16":
        return "bias must be BF16"
    if axes.get("o1") != 1 or any(not isinstance(axis, int) for axis in bias.axes if axis != "o1"):
        return "bias must be contiguous over the output columns"
    if bias.source_shape is not None and prod(bias.source_shape) != columns:
        return "bias must hold one value per output column"
    product = program.combine.rhs if isinstance(program.combine, Binary) else None
    if not (
        isinstance(product, Binary)
        and product.operator == "mul"
        and all(isinstance(operand, Cast) for operand in (product.lhs, product.rhs))
    ):
        return "only alpha = 1 is supported"
    post = program.post
    if not (
        isinstance(post, Cast)
        and isinstance(post.operand, Binary)
        and post.operand.operator == "add"
        and isinstance(post.operand.lhs, Accumulator)
        and isinstance(post.operand.rhs, Cast)
        and isinstance(post.operand.rhs.operand, Load)
        and post.operand.rhs.operand.load_id == bias.id
    ):
        return "only beta = 1 is supported"
    return None


def split_k(body: BodyConfig) -> int:
    """K splits of a G0 GEMM body (1 without split-K, and for other
    providers' bodies, such as SM100's, which name their splits alike)."""
    if not body.name.startswith("g0_range_"):
        return 1
    match = re.search(r"_k(\d+)(?=_|$)", body.name)
    return int(match.group(1)) if match else 1


def is_swap_ab(body: BodyConfig) -> bool:
    return body.provider == G0RangeBodyProvider.provider_name and body.name.startswith(
        "g0_range_swapab_"
    )


def kernel_tile(body: BodyConfig) -> tuple[int, int]:
    """The CUTLASS CTA tile. ``body.tiles.cta_shape`` is in output (rows,
    columns) coordinates, which swapAB transposes."""
    rows, columns = body.tiles.cta_shape[:2]
    return (columns, rows) if is_swap_ab(body) else (rows, columns)


def swap_ab_rows(shapes: Sequence[tuple[int, int]]) -> int:
    """The swapAB token tile for a launch's ``(rows, columns)`` GEMMs."""
    largest = max((rows for rows, _ in shapes), default=0)
    return next(tile for tile in SWAP_AB_ROW_TILES if largest <= tile)


def plan_token_tile(
    programs: Sequence[TensorProgram], tree: Any, default: int
) -> int:
    """The swapAB token tile (quack's ``tile_n`` / G0's WGMMA N) for a launch.

    Every legal tile that still covers the rows is a candidate; the calibrated
    tree's wave and bandwidth model scores them and the default wins unless
    another beats it by the search margin."""
    if tree is None or not tree.measured:
        return default
    from ....costmodel import Interval, gemm_work, interval_time
    from ....search import Joined, best_of

    counts: dict[tuple[int, int, int], int] = {}
    for program in programs:
        rows, columns = program.store.shape[:2]
        reduction = next(
            domain.size
            for domain in program.iteration_domains
            if domain.axis in program.reduction_axes
        )
        if columns % 64 or reduction % 64:
            return default
        key = (columns // 64, reduction // 64, rows)
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return default
    largest = max(rows for _, _, rows in counts)
    options = [tile for tile in SWAP_AB_ROW_TILES if tile >= largest]
    if default not in options:
        options.append(default)
        options.sort()

    def seconds(token: int) -> float:
        total = 0.0
        for (tiles, k_tiles, rows), count in counts.items():
            output_tiles = tiles * -(-rows // token)
            tile_bytes = (
                64 * k_tiles * 64 * 2 + (token * k_tiles * 64 + token * 64) * 2
            )
            work = gemm_work(
                "gemm",
                tree,
                tiles=output_tiles,
                tile_bytes=tile_bytes,
                tile_flops=2.0 * token * 64 * k_tiles * 64,
                staged=False,
            )
            total += count * interval_time(
                Interval((work,), tree.workers, "none"), tree
            ).critical_s
        return total

    return best_of({token: Joined(seconds(token), {}, {}) for token in options})


def wants_swap_ab(shapes: Sequence[tuple[int, int]]) -> bool:
    """Whether every ``(rows, columns)`` GEMM of a launch is small-M."""
    return bool(shapes) and all(rows <= SWAP_AB_MAX_ROWS for rows, _ in shapes)


@dataclass(frozen=True)
class QuackShapeChoice:
    """Declarative realization of a Hopper Quack table-GEMM shape class.

    Keyed by ``(out_tiles, k_tiles, paired, residual_add, is_sibling_group)``.
    ``mode`` selects the scheduling/reduction strategy emitted by codegen:
    ``"unsplit"``, ``"split_k"``, ``"stream_k"``, ``"hybrid_tail"``, or
    ``"grouped"``.
    """

    mode: str = "unsplit"
    splits: int = 1
    strided_ctas: bool = True


@dataclass(frozen=True)
class FlashDecodeChoice:
    """Declarative realization of a Hopper decode-attention shape class.

    Keyed by ``(batch, query_heads, kv_heads, head_dim, capacity)``.
    ``use_flash=False`` yields to ``attention_stateful_decode_rows``.
    """

    use_flash: bool = True
    tile_n: int = 0
    num_stages: int = 2
    split_mode: int = 0
    q_lo: int = 1
    q_hi: int = 1
    c_lo: int = 0
    c_hi: int = 0


@dataclass(frozen=True)
class WarpRowChoice:
    """Declarative realization of a B=1 warp-row contraction interval class.

    Keyed by interval role tuple:
    - ``("sibling_group", total_cols, k)``
    - ``("counted_pair", prod_cols, prod_k, cons_cols, cons_k)``
    - ``("attn_consumer", attn_items, cons_cols, cons_k)``
    - ``("single", cols, k, paired)``
    """

    rows_per_warp: int = 0
    consumer_rows_per_warp: int = 0
    stages: int = 0
    norm_staging: bool = False
    group_siblings: bool = True
    counted_mode: str = "shared"  # "shared" | "free_cta" | "partition" | "barrier"
    consumer_ctas: int = 0


@dataclass(frozen=True)
class HopperLaunchOptions:
    """Launch-wide GEMM and decode-interval choices (``SelectionPolicy.target_options`` on sm90a)."""

    tma_gemm: bool = True
    # Table-launched GEMMs with at most ``swap_ab_rows`` rows put the weight
    # on WGMMA's M side (Mirage's swapAB). One orientation serves the whole
    # launch because its GEMMs share one shared-memory layout.
    swap_ab: bool = False
    # The token tile (WGMMA N) of swapAB launches: 16, 32, or 64 rows.
    swap_ab_rows: int = 16
    # Split the K range of swapAB GEMMs that have fewer weight tiles than
    # SMs (see split_k_count).
    split_k: bool = False
    # The planner's choice with a device tree (``plan_splits``): K splits of
    # the GEMMs with (output tiles, K tiles), 1 for shapes not listed.
    splits: tuple[tuple[tuple[int, int], int], ...] = ()
    # Per-GEMM overrides of ``splits``, keyed by the GEMM's output value:
    # sibling GEMMs of one activation (``sibling_splits``).
    program_splits: tuple[tuple[str, int], ...] = ()
    # Declarative choices consumed by codegen & providers (empty => legacy defaults).
    quack_choices: tuple[tuple[tuple[int, int, bool, bool, bool], QuackShapeChoice], ...] = ()
    flash_choices: tuple[tuple[tuple[int, int, int, int, int], FlashDecodeChoice], ...] = ()
    warp_row_choices: tuple[tuple[tuple[Any, ...], WarpRowChoice], ...] = ()
    norm_turnstile: bool = True

    def quack_choice_for(
        self,
        out_tiles: int,
        k_tiles: int,
        paired: bool,
        residual_add: bool,
        is_sibling_group: bool = False,
    ) -> QuackShapeChoice | None:
        key = (out_tiles, k_tiles, bool(paired), bool(residual_add), bool(is_sibling_group))
        for k, choice in self.quack_choices:
            if k == key:
                return choice
        return None

    def flash_choice_for(
        self,
        batch: int,
        query_heads: int,
        kv_heads: int,
        head_dim: int,
        capacity: int,
    ) -> FlashDecodeChoice | None:
        key = (int(batch), int(query_heads), int(kv_heads), int(head_dim), int(capacity))
        for k, choice in self.flash_choices:
            if k == key:
                return choice
        return None

    def warp_row_choice_for(self, key: tuple[Any, ...]) -> WarpRowChoice | None:
        for k, choice in self.warp_row_choices:
            if k == key:
                return choice
        return None

    def prefers_counted_barrier(self, producer: Any, consumer: Any) -> bool:
        """Whether a declarative ``WarpRowChoice`` asks to keep a grid barrier
        between ``producer`` and ``consumer`` instead of counted hand-off."""
        if not self.warp_row_choices:
            return False
        if producer.program.family == "attention":
            g = producer.semantic.semantics.grouping if getattr(producer, "semantic", None) and getattr(producer.semantic, "semantics", None) else None
            if g is None:
                return False
            c_red = next(
                d.size for d in consumer.program.iteration_domains if d.axis in consumer.program.reduction_axes
            )
            key = ("attn_consumer", g.batch * g.kv_heads, consumer.program.store.shape[1], c_red)
            choice = self.warp_row_choice_for(key)
            return choice is not None and choice.counted_mode == "barrier"
        if producer.program.family == "contraction":
            p_red = next(
                d.size for d in producer.program.iteration_domains if d.axis in producer.program.reduction_axes
            )
            c_red = next(
                d.size for d in consumer.program.iteration_domains if d.axis in consumer.program.reduction_axes
            )
            key = (
                "counted_pair",
                producer.program.store.shape[1],
                p_red,
                consumer.program.store.shape[1],
                c_red,
            )
            choice = self.warp_row_choice_for(key)
            return choice is not None and choice.counted_mode == "barrier"
        return False


def legal_quack_choices(
    out_tiles: int,
    k_tiles: int,
    workers: int,
    *,
    paired: bool = False,
    residual_add: bool = False,
    is_sibling_group: bool = False,
    tiles_n: int = 1,
) -> tuple[QuackShapeChoice, ...]:
    """Enumerate all mathematically and structurally legal Quack realizations
    for one contraction shape class—zero hardcoded bandwidth or wave cutoffs."""
    if out_tiles < 1 or k_tiles < 1 or workers < 1:
        return (QuackShapeChoice("unsplit", 1, strided_ctas=False),)
    if is_sibling_group:
        choices: list[QuackShapeChoice] = [QuackShapeChoice("grouped", 1, strided_ctas=False)]
        if out_tiles < workers:
            for s in (2, 4, 8):
                if (
                    k_tiles % s == 0
                    and k_tiles // s >= SPLIT_K_MIN_K_TILES
                    and out_tiles * s <= workers
                ):
                    choices.append(QuackShapeChoice("split_k", s, strided_ctas=False))
        return tuple(choices)
    if paired:
        choices = [QuackShapeChoice("unsplit", 1, strided_ctas=False)]
        if tiles_n == 1 and out_tiles > workers:
            tail_rem = out_tiles % workers
            if tail_rem > 0:
                max_t = min(k_tiles // 2, workers // tail_rem)
                for t_splits in range(2, max_t + 1):
                    choices.append(QuackShapeChoice("hybrid_tail", t_splits, strided_ctas=False))
        return tuple(choices)
    # Plain or residual-aliased single GEMM.
    can_stride = 0 < out_tiles and out_tiles * 2 < workers
    choices = [QuackShapeChoice("unsplit", 1, strided_ctas=can_stride)]
    if can_stride:
        choices.append(QuackShapeChoice("unsplit", 1, strided_ctas=False))
    # 2-slice Stream-K invariant: every CTA covers at most 2 tiles and never a whole tile >= k_tiles.
    if (
        residual_add
        and 0 < out_tiles < workers
        and k_tiles >= 2
        and -(-(out_tiles * k_tiles) // workers) < k_tiles
    ):
        slices = -(-workers // out_tiles) + 1
        choices.append(QuackShapeChoice("stream_k", slices, strided_ctas=False))
    if not residual_add and out_tiles < workers:
        for s in (2, 4, 8):
            if (
                k_tiles % s == 0
                and k_tiles // s >= SPLIT_K_MIN_K_TILES
                and out_tiles * s <= workers
            ):
                choices.append(QuackShapeChoice("split_k", s, strided_ctas=False))
    return tuple(choices)


def quack_interval_seconds(
    choice: QuackShapeChoice,
    out_tiles: int,
    k_tiles: int,
    token_rows: int,
    tree: Any,
    *,
    paired: bool = False,
    residual_add: bool = False,
) -> float:
    """Analytical DeviceTree time estimate for one Quack shape choice."""
    from ....costmodel import Interval, gemm_work, interval_time, split_fixup_seconds

    workers = tree.workers
    ways = 2 if paired else 1
    tile_bytes = ways * 64 * k_tiles * 64 * 2 + (token_rows * k_tiles * 64 + token_rows * 64) * 2
    tile_flops = 2.0 * ways * token_rows * 64 * k_tiles * 64
    rates = tree.body("gemm")
    start_s = rates.get("start_s", 0.0)
    tile_s = rates.get("tile_s", 0.0)
    if choice.mode == "stream_k":
        total_bytes = out_tiles * tile_bytes
        total_flops = out_tiles * tile_flops
        bw = tree.read_bandwidth(workers)
        peak = tree.flops_per_s("bfloat16") * workers
        # Boundary CTAs span 2 tiles and exchange FP32 partials (write + read) + atomic counter.
        partial_bytes = out_tiles * max(1, choice.splits - 1) * 64 * token_rows * 4.0
        fixup = tree.sync.counter_round_trip_s + 2.0 * partial_bytes / max(1.0, tree.read_bandwidth(workers))
        return start_s + 2.0 * tile_s + max(total_bytes / bw, total_flops / peak) + fixup
    if choice.mode == "hybrid_tail" and choice.splits > 1:
        dp_waves = out_tiles // workers
        tail_rem = out_tiles % workers
        t_dp = dp_waves * (
            tile_s + max(tile_bytes / tree.read_share(workers), tile_flops / tree.flops_per_s("bfloat16"))
        )
        tail_active = min(workers, tail_rem * choice.splits)
        t_tail = (
            tile_s
            + max(
                (tile_bytes / choice.splits) / tree.read_share(tail_active),
                (tile_flops / choice.splits) / tree.flops_per_s("bfloat16"),
            )
            + split_fixup_seconds(tree, choice.splits)
            + tree.sync.counter_round_trip_s
        )
        return start_s + t_dp + t_tail
    splits = choice.splits if choice.mode == "split_k" else 1
    work = gemm_work(
        "gemm",
        tree,
        tiles=out_tiles,
        tile_bytes=tile_bytes,
        tile_flops=tile_flops,
        splits=splits,
        staged=False,
    )
    return interval_time(Interval((work,), workers, "none"), tree).critical_s


def launch_options(
    graph: ComputeGraph,
    table_launch: bool,
    device: Any = None,
    *,
    kv_valid_length: int | None = None,
) -> HopperLaunchOptions:
    """SwapAB when every GEMM of a table launch is small-M. With a calibrated
    device tree, the planner picks each shape class's optimal split/Stream-K/
    hybrid-tail/Split-KV choice from ``DeviceTree`` physics; without one,
    split-K is on request (``MEGABAKE_SPLIT_K=1``)."""
    programs = _contractions(graph)
    shapes = tuple(tuple(program.store.shape) for program in programs)
    swap_ab = table_launch and wants_swap_ab(shapes)
    rows = (
        plan_token_tile(programs, device, swap_ab_rows(shapes)) if swap_ab else 16
    )
    forced = os.environ.get("MEGABAKE_SPLIT_K") == "1"
    # Only on a calibrated tree: a spec tree's rates are assumptions.
    splits = (
        plan_splits(programs, rows, device)
        if swap_ab and device is not None and device.measured and not forced
        else ()
    )
    return HopperLaunchOptions(
        swap_ab=swap_ab,
        swap_ab_rows=rows,
        split_k=swap_ab and forced,
        splits=splits,
        program_splits=(
            sibling_splits(programs, device.workers, rows, device) if splits else ()
        ),
        quack_choices=(),
        flash_choices=(),
        warp_row_choices=(),
    )


def sibling_splits(
    programs: Sequence[TensorProgram],
    workers: int,
    token_rows: int = 16,
    tree: Any | None = None,
) -> tuple[tuple[str, int], ...]:
    """One K split for every plain GEMM of a group that reads the same
    activation (Llama's q, k and v): the largest whose items, summed over
    the group, fit on the CTAs at once, keyed by each GEMM's output value.

    Siblings share a barrier interval, and the interval places each phase's
    items after the previous phase's, so with one wave in total they run
    side by side on disjoint CTAs instead of one after another. Per-shape
    splits fill the CTAs with each sibling in turn: on Llama-3.2-1B batch-64
    decode, q (4 ways), k and v (16 ways each) took 7.2 + 5.1 + 5.0 us per
    layer, k and v mostly fixup latency (2 K tiles per split). The merged
    Q/K/V GEMM of docs/decode-dataflow-plan.md (rule 2) has the same effect
    without concatenating weights. Groups whose tiles alone exceed the CTAs
    keep the per-shape splits.

    By token tile (MEGABAKE_SIBLING_SPLITS=auto, the default): on for
    launches whose token tile has at most 32 rows. After the tensor-core
    decode attention (docs/decode-dataflow-plan.md §8.8) batch 32 ran
    1,356 -> 1,274 us at 16 keys and 1,979 -> 1,915 us at 2,048 keys, while
    batch 64 (64-row tiles) ran 1,555 -> 1,583-1,588 us at 16 keys: there a
    2-way split q streams 16 K tiles of 8 KB weights plus 8 KB activations
    per CTA. ``1`` and ``0`` force it on or off. Before §8.8 the joint
    split slowed batch 32 at 2,048 keys (2,644 -> 3,247 us) through the
    kernel's register count (159 -> 141), which the staged attention no
    longer depends on."""
    mode = os.environ.get("MEGABAKE_SIBLING_SPLITS", "auto")
    if mode == "0" or mode != "1" and token_rows > 32:
        return ()
    groups: dict[tuple[str, int], list[tuple[str, int]]] = {}
    for program in programs:
        if not plain_contraction(program):
            continue
        columns = program.store.shape[1]
        reduction = next(
            domain.size
            for domain in program.iteration_domains
            if domain.axis in program.reduction_axes
        )
        if columns % 64 or reduction % 64:
            continue
        groups.setdefault((program.loads[0].value_id, reduction // 64), []).append(
            (program.store.value_id, columns // 64)
        )

    def seconds(members, k_tiles: int, splits: int) -> float:
        from ....costmodel import Interval, gemm_work, interval_time

        works = tuple(
            gemm_work(
                "gemm",
                tree,
                tiles=tiles,
                tile_bytes=64 * k_tiles * 64 * 2
                + (token_rows * k_tiles * 64 + token_rows * 64) * 2,
                tile_flops=2.0 * token_rows * 64 * k_tiles * 64,
                splits=splits,
                staged=False,
            )
            for _, tiles in members
        )
        return interval_time(Interval(works, workers, "none"), tree).critical_s

    chosen: list[tuple[str, int]] = []
    for (_, k_tiles), members in groups.items():
        total = sum(tiles for _, tiles in members)
        if len(members) < 2 or total > workers:
            continue
        splits = max(
            count
            for count in range(1, SPLIT_K_MAX + 1)
            if count == 1
            or k_tiles % count == 0
            and k_tiles // count >= SPLIT_K_MIN_K_TILES
            and total * count <= workers
        )
        if splits > 1 and tree is not None and seconds(members, k_tiles, splits) >= seconds(
            members, k_tiles, 1
        ):
            continue
        chosen.extend((value_id, splits) for value_id, _ in members)
    return tuple(sorted(chosen))


def _contractions(graph: ComputeGraph) -> tuple[TensorProgram, ...]:
    return tuple(
        operation.tensor_program
        for operation in graph.ops.values()
        if isinstance(operation.tensor_program, TensorProgram)
        and operation.tensor_program.family == "contraction"
        and len(operation.tensor_program.store.shape) == 2
    )


# The K splits the timed plan search tries for each swapAB shape class.
SPLIT_SEARCH = (1, 2, 4, 8, 16)


def split_variants(
    options: HopperLaunchOptions, graph: ComputeGraph, workers: int
) -> tuple[HopperLaunchOptions, ...]:
    """``options`` with one swapAB GEMM shape class (output tiles, K tiles)
    moved to another split of SPLIT_SEARCH, for the timed plan search: the
    model's choice (``plan_splits``) is one candidate and timing decides."""
    if not options.swap_ab:
        return ()
    chosen = dict(options.splits)
    classes = set()
    for program in _contractions(graph):
        columns = program.store.shape[1]
        reduction = next(
            domain.size
            for domain in program.iteration_domains
            if domain.axis in program.reduction_axes
        )
        if columns % 64 == 0 and reduction % 64 == 0:
            classes.add((columns // 64, reduction // 64))
    variants = []
    for tiles, k_tiles in sorted(classes):
        for splits in SPLIT_SEARCH:
            if (
                splits == chosen.get((tiles, k_tiles), 1)
                or k_tiles % splits
                or k_tiles // splits < SPLIT_K_MIN_K_TILES
                or tiles * splits > workers
            ):
                continue
            changed = {**chosen, (tiles, k_tiles): splits}
            variants.append(
                replace(options, splits=tuple(sorted(item for item in changed.items() if item[1] > 1)))
            )
    return tuple(variants)


def plan_splits(
    programs: Sequence[TensorProgram], token_rows: int, tree: Any
) -> tuple[tuple[tuple[int, int], int], ...]:
    """The K split of each swapAB GEMM shape class of a launch, from the cost
    model: ``((output tiles, K tiles), splits)`` for the shapes that split.

    Splitting is a launch-wide trade. A split GEMM puts more leaves on the
    root edge, which pays where the edge is not yet saturated. The producer
    ring takes split items too (MEGABAKE_RING_SPLIT), so both kernels keep
    its staged starts; without that, one split GEMM takes the producer away
    from every GEMM of the kernel. Both kernels are joined class by class
    and the split one must win by the model's margin."""
    from ....costmodel import Interval, gemm_work, interval_time
    from ....einsum import einsum_view
    from ..runtime_ops import producer_warp_enabled, ring_split_enabled, ring_token_rows
    from ....search import Candidate, ShapeClass, best_of, join

    workers = tree.workers
    counts: dict[tuple[int, int, int], int] = {}
    for program in programs:
        view = einsum_view(program)
        reduction = next(view.ranks[axis] for axis in program.reduction_axes)
        columns = program.store.shape[1]
        if columns % 64 or reduction % 64:
            continue
        key = (-(-columns // 64), reduction // 64, program.store.shape[0])
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return ()
    staged = token_rows in ring_token_rows() and producer_warp_enabled()
    if staged and not ring_split_enabled():
        # Keep the producer. Its gain is run-ahead: the next interval's weights
        # load during norms, attention and barriers. The per-interval model
        # below has no term for that (fitted on a full H200, staged_start_s
        # 1.44 us against start_s 1.42 us), so it prefers split-K. Measured on
        # Llama-3.2-1B decode, 132 SMs (2026-11-20): split q/k/v with no
        # producer 1,327-1,330 us; unsplit with the producer 1,176 us, and
        # 1,159 us with counted GEMMs, which need the producer.
        return ()

    def seconds(tiles: int, k_tiles: int, token: int, splits: int, staged: bool) -> float:
        tile_bytes = 64 * k_tiles * 64 * 2 + (token * k_tiles * 64 + token * 64) * 2
        work = gemm_work(
            "gemm", tree, tiles=tiles, tile_bytes=tile_bytes,
            tile_flops=2.0 * token * 64 * k_tiles * 64, splits=splits, staged=staged,
        )
        return interval_time(Interval((work,), workers, "none"), tree).critical_s

    def classes(split: bool) -> list[ShapeClass]:
        result = []
        for (tiles, k_tiles, token), count in counts.items():
            options = [1]
            if split:
                options += [
                    splits
                    for splits in range(2, SPLIT_K_MAX + 1)
                    if k_tiles % splits == 0
                    and k_tiles // splits >= SPLIT_K_MIN_K_TILES
                    and tiles * splits <= workers
                ]
            result.append(
                ShapeClass(
                    (tiles, k_tiles, token),
                    count,
                    tuple(
                        Candidate(
                            splits,
                            seconds(tiles, k_tiles, token, splits, staged),
                            # Split partials: FP32 accumulators in phase scratch.
                            {"phase_scratch_bytes": 0.0 if splits == 1 else token * 64 * 4.0 * splits},
                        )
                        for splits in options
                    ),
                )
            )
        return result

    alternatives = {"unsplit": join(classes(False)), "split": join(classes(True))}
    if best_of(alternatives) != "split":
        return ()
    return tuple(
        sorted(
            ((tiles, k_tiles), splits)
            for (tiles, k_tiles, _), splits in alternatives["split"].choices.items()
            if splits > 1
        )
    )


def launch_options_of(policy: SelectionPolicy) -> HopperLaunchOptions:
    options = policy.target_options
    return options if isinstance(options, HopperLaunchOptions) else HopperLaunchOptions()


def gemm_candidates(
    region: Region,
    target: TargetFacts,
    policy: SelectionPolicy | None = None,
) -> CandidateSet:
    result = G0RangeBodyProvider().get_candidates(region, target, policy or SelectionPolicy())
    configurations = []
    rejections = list(result.rejections)
    for config in result.configurations:
        try:
            validate_body_config(config, target, policy or SelectionPolicy())
        except InvalidBodyConfig as error:
            rejections.append(ProviderRejection(config.provider, str(error)))
        else:
            configurations.append(config)
    return CandidateSet(tuple(configurations), tuple(rejections))


def g0_range_body(config: BodyConfig) -> HopperWgmmaGemmPersistentKernel:
    return HopperWgmmaGemmPersistentKernel(cutlass.Float32, config.tiles.cta_shape, (1, 1), 1, True)


def cute_gemm_tensors(a, b, c, splits: int = 1):
    """CuTe ``(A, B, C)`` with an L mode. Split-K views A and B as
    ``(rows, k / splits, splits)``, so L selects a split's K range."""
    from cutlass.cute.runtime import from_dlpack

    # Activations can arrive as [batch, sequence, hidden]; swapAB binds them
    # as B rather than A.
    if a.ndim > 2:
        a = a.reshape(-1, a.shape[-1])
    if b.ndim > 2:
        b = b.reshape(-1, b.shape[-1])
    if any(tensor.data_ptr() % 16 for tensor in (a, b, c)):
        raise ValueError("GEMM tensor base addresses must be 16-byte aligned")

    def view(tensor):
        leading_dim = next(index for index, stride in enumerate(tensor.stride()) if stride == 1)
        return from_dlpack(tensor.unsqueeze(-1), assumed_align=16).mark_layout_dynamic(
            leading_dim=leading_dim
        )

    def split_view(tensor):
        rows, reduction = tensor.shape
        chunk = reduction // splits
        split = tensor.as_strided((rows, chunk, splits), (tensor.stride(0), 1, chunk))
        return from_dlpack(split, assumed_align=16).mark_layout_dynamic(leading_dim=1)

    if splits > 1:
        return split_view(a), split_view(b), view(c)
    return view(a), view(b), view(c)


class CompiledG0RangeGemm:
    def __init__(self, compiled):
        self.compiled = compiled

    def __call__(self, a, b, c, stream):
        return self.compiled(*cute_gemm_tensors(a, b, c), stream)


def g0_range_resources(compiled, threads, shared_bytes):
    compiled = getattr(compiled, "compiled", compiled)
    resources = []
    for symbol in compiled.kernel_info:
        status, kernel = cuda.cuLibraryGetKernel(
            cuda.CUlibrary(int(compiled.library)), symbol.encode()
        )
        if int(status) != 0:
            raise RuntimeError(f"failed to open compiled kernel {symbol}: {status}")
        values = {"name": symbol}
        for label, attribute in (
            ("registers_per_thread", cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS),
            ("static_shared_bytes", cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
            (
                "local_bytes_per_thread",
                cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
            ),
        ):
            status, value = cuda.cuKernelGetAttribute(attribute, kernel, 0)
            if int(status) != 0:
                raise RuntimeError(f"failed to query {label}: {status}")
            values[label] = value
        status, function = cuda.cuKernelGetFunction(kernel)
        if int(status) != 0:
            raise RuntimeError(f"failed to get kernel function: {status}")
        (status,) = cuda.cuFuncSetAttribute(
            function,
            cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            shared_bytes,
        )
        if int(status) != 0:
            raise RuntimeError(f"failed to admit {shared_bytes} shared bytes: {status}")
        status, active_blocks = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            function, threads, shared_bytes
        )
        if int(status) != 0:
            raise RuntimeError(f"failed to query occupancy: {status}")
        values.update({"shared_storage_bytes": shared_bytes, "active_blocks_per_sm": active_blocks})
        resources.append(values)
    if len(resources) != 1:
        raise RuntimeError(f"expected one GEMM kernel, found {len(resources)}")
    return resources[0]


def compile_g0_range_gemm(body, a, b, c, max_active_clusters, stream):
    return CompiledG0RangeGemm(
        cute.compile(body, *cute_gemm_tensors(a, b, c), max_active_clusters, stream)
    )


def g0_sync_contract(swap_ab: bool, splits: int) -> SyncContract:
    """A swapAB tile publishes one counter per 64 output columns once it is
    stored, unless split-K (its partials are not final). A swapAB GEMM waits
    on 64-column producer blocks in the ring's B loader: unsplit, or split-K
    with MEGABAKE_COUNTED_BATCH=1 (schedule.counted_batch_enabled)."""
    from ....schedule import counted_batch_enabled

    if not swap_ab:
        return SyncContract()
    return SyncContract(
        publish_block_elements=64 if splits == 1 else 0,
        supports_counted_wait=splits == 1 or counted_batch_enabled(),
        required_wait_block=64,
        wait_mechanism="ring",
    )


def _g0_config(
    region: Region,
    program,
    tile: tuple[int, int],
    stages: int,
    shared_bytes: int,
    *,
    swap_ab: bool = False,
    splits: int = 1,
    epilogue: bool = False,
    paired: bool = False,
) -> BodyConfig:
    return BodyConfig(
        sync=g0_sync_contract(swap_ab, splits),
        provider=G0RangeBodyProvider.provider_name,
        name=(
            f"g0_range_{'swapab_' if swap_ab else ''}{tile[0]}x{tile[1]}"
            + (f"_k{splits}" if splits > 1 else "")
            + ("_paired" if paired else "")
            + ("_epilogue" if epilogue else "_bias" if len(program.loads) == 3 else "")
        ),
        semantic=SemanticContract(
            operation_family="view_plus_gemm"
            if isinstance(region.semantics, ViewPlusGemm)
            else "contraction",
            source_op_ids=region.source_op_ids,
            numerical_policy="source_semantics",
            expression_hooks=(),
            access_effects=access_effects(program),
        ),
        layouts=_layouts(program, alignment_bytes=16),
        tiles=TileContract(
            cta_shape=tile,
            cluster_shape=(1, 1),
            work_partition=(
                f"persistent range of output tiles, K split {splits} ways"
                if splits > 1
                else "persistent range of output tiles"
            ),
            mma_family="wgmma",
            reduction_tile=(64,),
            reduction_splits=splits,
        ),
        staging=g0_staging_contract(swap_ab, tile, splits),
        norm_fold=g0_norm_fold_contract(swap_ab, tile, paired),
        # In quack launches (MEGABAKE_ADD_RESIDUAL) an unsplit swapAB GEMM's
        # pure residual add shares the residual's storage; G0's epilogue
        # reads each residual element before it stores the same element.
        memory=MemoryContract(
            inplace_output_accumulation=swap_ab
            and splits == 1
            and add_residual_enabled()
            and residual_add_input(program) is not None
        ),
        participants=ParticipantContract(
            participating_threads=256,
            waiting_threads=256,
            warp_roles=(
                "tma_load",
                "tma_load",
                "tma_load",
                "tma_load",
                "wgmma_epilogue",
                "wgmma_epilogue",
                "wgmma_epilogue",
                "wgmma_epilogue",
            ),
            registers_per_thread=232,
        ),
        pipeline=PipelineContract(
            stage_count=stages,
            barriers=("producer_tail", "wgmma_wait_group_0", "tma_store_producer_tail"),
            async_operations=("tma_load", "wgmma", "tma_store"),
            descriptors={
                "A": "TMA input descriptor",
                "B": "TMA input descriptor",
                "C": "TMA output descriptor",
            },
            drain_rule=(
                "run returns only after input producer tail, WGMMA wait, "
                "and TMA store producer tail"
            ),
        ),
        scratch=ScratchContract(
            owner="cta",
            size_bytes=shared_bytes,
            alignment_bytes=128,
            # One copy of each GEMM variant's staged shared storage per CTA,
            # beside the other phases' scratch union.
            pool=TABLE_GEMM_POOL,
        ),
        completion=CompletionContract(
            outputs_ready=(
                "all assigned range outputs are globally stored when run returns; "
                "another CTA may read them after the enclosing kernel grid-synchronizes"
            ),
            scratch_reusable="scratch is reusable when run returns",
            register_fragments=("WGMMA accumulators feed the body epilogue without conversion"),
        ),
        evidence=ResourceEvidence(
            measured=True,
            source=(
                "src/megabake/bodies/cuda/sm90/gemm.py from NVIDIA CUTLASS; "
                "experiments/g0_2026_10_09/resident_range.json"
            ),
            revision="0b55a2f691d69981583568fd9eb69687b1f0de8a",
            resources={
                "threads": 256,
                "registers_per_thread": 232,
                "shared_storage_bytes": shared_bytes,
                "active_blocks_per_sm": 1,
            },
            measurements={
                "selected_tile": tile,
                "pipeline_stages": stages,
                "max_admitted_workers": 60,
                "resident_range_gpu_us_by_m": {4: 4.057, 256: 4.339}
                if tile == (64, 64)
                else {256: 5.602, 1024: 9.458},
                "standalone_persistent_gpu_us_by_m": {4: 3.086, 256: 4.019}
                if tile == (64, 64)
                else {256: 4.019},
            },
        ),
    )


def _layouts(program, alignment_bytes: int) -> LayoutContract:
    domain_sizes = {domain.axis: domain.size for domain in program.iteration_domains}
    inputs = {
        load.value_id: TensorLayout(
            dtype=load.dtype,
            axes=tuple(load.axes),
            strides=tuple(load.strides),
            alignment_bytes=alignment_bytes,
            # Epilogue operands may index by affine maps of the output axes;
            # their shape is the source tensor's.
            shape=tuple(1 if isinstance(axis, int) else domain_sizes[axis] for axis in load.axes)
            if all(isinstance(axis, (int, str)) for axis in load.axes)
            else load.source_shape,
        )
        for load in program.loads
    }
    output_axes = tuple(
        domain.axis
        for domain in program.iteration_domains
        if domain.axis not in program.reduction_axes
    )
    outputs = {
        program.store.value_id: TensorLayout(
            dtype=program.store.dtype,
            axes=output_axes,
            strides=tuple(program.store.strides),
            alignment_bytes=alignment_bytes,
            shape=tuple(program.store.shape),
        )
    }
    return LayoutContract(inputs, outputs)
