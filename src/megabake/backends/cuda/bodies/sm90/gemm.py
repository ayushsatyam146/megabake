"""Hopper (sm90a) TMA/WGMMA GEMM provider (``quack_sm90``) and launch-option planner."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import Any

from .....graph import ComputeGraph, Region
from .....ir import Accumulator, Binary, Cast, Load, TensorProgram
from .....ops import ViewPlusGemm
from ....interface import (
    BodyConfig,
    BodyPlan,
    CandidateSet,
    MemoryContract,
    ParticipantContract,
    PipelineContract,
    ProviderRejection,
    ResourceEvidence,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    SyncContract,
    TileContract,
)
from ...config import quack_gemm_enabled, split_k_force_spec
from ...interface import FlashDecodeAdapter, TableGemmAdapter, TargetFacts, WorkContext
from ...runtime.primitives import (
    DESCRIPTORS_PER_GEMM as TABLE_DESCRIPTORS_PER_GEMM,
)
from ...runtime.primitives import (
    PERSISTENT_MAX_FLAGS as QUACK_MAX_FLAGS,
)
from ...runtime.primitives import (
    PERSISTENT_MAX_MBARRIERS as QUACK_MAX_MBARRIERS,
)
from ...runtime.primitives import table_descriptor, table_descriptors
from ..contraction.gemm_common import (
    cute_gemm_tensors,
    epilogue_loads,
    epilogue_rejection,
    epilogue_source,
    paired_contraction,
    split_k_from_name,
)
from ..generic import layouts_for_program
from .flash_plan import FlashDecodeChoice

# Scratch pool name shared by table-launched GEMMs (ScratchContract.pool).
TABLE_GEMM_POOL = "table_gemm"

# Default shared memory budget of QuackGemmSm90.
QUACK_TABLE_SHARED_BYTES = 160 * 1024

# WGMMA N tiles for token rows in swapAB launches; a launch picks the smallest
# tile covering its largest GEMM.
SWAP_AB_ROW_TILES = (16, 32, 64)
SWAP_AB_MAX_ROWS = 64

# Split-K bounds for small-N decode projections.
SPLIT_K_MAX = 16
SPLIT_K_MIN_K_TILES = 2


def swap_ab_max_rows() -> int:
    return SWAP_AB_MAX_ROWS


def plain_contraction(program: TensorProgram) -> bool:
    """Whether ``program``'s result is its accumulator rounded once."""
    return (
        len(program.loads) == 2
        and isinstance(program.post, Cast)
        and isinstance(program.post.operand, Accumulator)
    )


def residual_add_input(program: TensorProgram) -> str | None:
    """Input value ID of a pure ``residual + accumulator`` post, else None.

    Storage assignment aliases that value with the GEMM output and Quack's TMA
    reduce-add writes D into it. Serial split-K shares the same partial
    workspace, so residual-aliased GEMMs stay at ``split_k = 1`` unless handled
    via Stream-K or explicit C load.
    """

    def uncast(expr: Any) -> Any:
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
    """Whether Quack residuals alias the GEMM output (``add_to_output``)."""
    return quack_gemm_enabled()


def _epilogue_rejection(program: TensorProgram, policy: SelectionPolicy) -> str | None:
    if not policy.table_launch:
        return "fused epilogues run in table GEMMs, which store from registers"
    if not launch_options_of(policy).swap_ab and paired_contraction(program):
        return "paired gate+up GEMMs require swapAB table launches"
    return epilogue_rejection(program)


def _prefill_quack_tile(rows: int, columns: int, workers: int) -> tuple[int, int]:
    """Select Hopper non-swapAB prefill GEMM tile from shape and worker count."""
    min_tiles = max(1, workers // 2)
    if rows >= 128 and columns % 128 == 0 and -(-rows // 128) * (columns // 128) >= min_tiles:
        return (128, 128)
    if rows >= 128 and -(-rows // 128) * (columns // 64) >= min_tiles:
        return (128, 64)
    if columns % 128 == 0 and -(-rows // 64) * (columns // 128) >= min_tiles:
        return (64, 128)
    return (64, 64)


def _table_gemm_work(program: TensorProgram, config: BodyConfig, ctx: WorkContext, splits: int) -> Any:
    """Persistent TMA/WGMMA GEMM phase descriptor for the CUDA cost model."""
    from ...planning.costmodel import gemm_work

    depth = config.pipeline.stage_count * (64 * 64 * 2)
    items = ctx.items
    return gemm_work(
        ctx.region_id,
        ctx.tree,
        tiles=items,
        tile_bytes=ctx.bytes_moved / items,
        tile_flops=ctx.flops / items,
        splits=splits,
        staged=False,
        depth_bytes=depth,
    )


def _allows_strided_placement(units: int, workers: int) -> bool:
    """True when strided worker placement spreads ``units`` evenly across ``workers``."""
    return 0 < units and units * 2 < workers


def _forced_splits(tiles: int, k_tiles: int) -> int | None:
    """Parse ``MEGABAKE_SPLIT_K_FORCE="tiles,k_tiles:splits;..."`` overrides."""
    spec = split_k_force_spec()
    if not spec:
        return None
    for entry in spec.split(";"):
        shape, splits_raw = entry.split(":")
        if tuple(int(v) for v in shape.split(",")) == (tiles, k_tiles):
            splits = int(splits_raw)
            if k_tiles % splits or k_tiles // splits < SPLIT_K_MIN_K_TILES:
                raise ValueError(f"cannot split {k_tiles} K tiles {splits} ways")
            return splits
    return None


def has_bias(body: BodyConfig) -> bool:
    """Whether a table GEMM body adds a bias in its epilogue (addmm)."""
    return body.name.endswith("_bias")


def has_fused_epilogue(body: BodyConfig) -> bool:
    """Whether a table GEMM body evaluates its program's post expression."""
    return body.name.endswith("_epilogue")


def is_paired(body: BodyConfig) -> bool:
    """Whether a table GEMM body computes a paired contraction."""
    return "_paired" in body.name


def _bias_epilogue_rejection(program: TensorProgram) -> str | None:
    """Validate contiguous BF16 column bias with ``alpha = beta = 1``."""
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
    """K splits of a Hopper table GEMM body (1 without split-K)."""
    return split_k_from_name(body.name, prefix="quack_")


def is_swap_ab(body: BodyConfig) -> bool:
    return body.provider == QuackGemmBodyProvider.provider_name and body.name.startswith(
        "quack_swapab_"
    )


def swap_ab_rows(shapes: Sequence[tuple[int, int]]) -> int:
    """Smallest swapAB token tile covering every ``(rows, columns)`` GEMM."""
    largest = max((rows for rows, _ in shapes), default=0)
    return next(tile for tile in SWAP_AB_ROW_TILES if largest <= tile)


def wants_swap_ab(shapes: Sequence[tuple[int, int]]) -> bool:
    """Whether every ``(rows, columns)`` GEMM of a launch is small-M."""
    return bool(shapes) and all(rows <= swap_ab_max_rows() for rows, _ in shapes)


def plan_token_tile(programs: Sequence[TensorProgram], tree: Any, default: int) -> int:
    """Select swapAB token tile (``tile_n``) using the calibrated DeviceTree."""
    if tree is None or not tree.measured:
        return default
    from .....search import Joined, best_of
    from ...planning.costmodel import Interval, gemm_work, interval_time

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
            tile_bytes = 64 * k_tiles * 64 * 2 + (token * k_tiles * 64 + token * 64) * 2
            work = gemm_work(
                "gemm",
                tree,
                tiles=output_tiles,
                tile_bytes=tile_bytes,
                tile_flops=2.0 * token * 64 * k_tiles * 64,
                staged=False,
            )
            total += count * interval_time(Interval((work,), tree.workers, "none"), tree).critical_s
        return total

    return best_of({token: Joined(seconds(token), {}, {}) for token in options})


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
    tile_m: int = 64
    tile_n: int = 0


@dataclass(frozen=True)
class WarpRowChoice:
    """Declarative realization of a B=1 warp-row contraction interval class."""

    rows_per_warp: int = 0
    consumer_rows_per_warp: int = 0
    stages: int = 0
    norm_staging: bool = False
    group_siblings: bool = True
    counted_mode: str = "shared"  # "shared" | "free_cta" | "partition" | "barrier"
    consumer_ctas: int = 0
    split_k: int = 1
    consumer_split_k: int = 1
    cta_threads: int = 256


@dataclass(frozen=True)
class HopperLaunchOptions:
    """Launch-wide GEMM and decode-interval choices (``SelectionPolicy.target_options`` on sm90a)."""

    tma_gemm: bool = True
    swap_ab: bool = False
    swap_ab_rows: int = 16
    splits: tuple[tuple[tuple[int, int], int], ...] = ()
    program_splits: tuple[tuple[str, int], ...] = ()
    quack_choices: tuple[tuple[tuple[int, int, bool, bool, bool], QuackShapeChoice], ...] = ()
    flash_choices: tuple[tuple[tuple[int, int, int, int, int], FlashDecodeChoice], ...] = ()
    warp_row_choices: tuple[tuple[tuple[Any, ...], WarpRowChoice], ...] = ()
    warp_row_threads: int = 256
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
        """Whether a declarative ``WarpRowChoice`` requests keeping a grid
        barrier between ``producer`` and ``consumer`` instead of counted hand-off."""
        if not self.warp_row_choices:
            return False
        if producer.program.family == "attention":
            sem = getattr(producer, "semantic", None)
            inner = getattr(sem, "semantics", None) if sem is not None else None
            grouping = getattr(inner, "grouping", None) if inner is not None else None
            if grouping is None:
                return False
            c_red = next(
                d.size
                for d in consumer.program.iteration_domains
                if d.axis in consumer.program.reduction_axes
            )
            key = (
                "attn_consumer",
                grouping.batch * grouping.kv_heads,
                consumer.program.store.shape[1],
                c_red,
            )
            choice = self.warp_row_choice_for(key)
            return choice is not None and choice.counted_mode == "barrier"
        if producer.program.family == "contraction":
            p_red = next(
                d.size
                for d in producer.program.iteration_domains
                if d.axis in producer.program.reduction_axes
            )
            c_red = next(
                d.size
                for d in consumer.program.iteration_domains
                if d.axis in consumer.program.reduction_axes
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
    token_rows: int = 0,
) -> tuple[QuackShapeChoice, ...]:
    """Enumerate all structurally legal Quack realizations for one shape class."""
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

    can_stride = _allows_strided_placement(out_tiles, workers)
    choices = [QuackShapeChoice("unsplit", 1, strided_ctas=can_stride)]
    if can_stride:
        choices.append(QuackShapeChoice("unsplit", 1, strided_ctas=False))
    m_tiles = out_tiles // max(1, tiles_n)
    if out_tiles > workers and m_tiles > 0 and (m_tiles % 2) == 0:
        choices.append(QuackShapeChoice("unsplit", 1, strided_ctas=False, tile_m=128))
    if token_rows > 16 and 0 < out_tiles < workers:
        out_16 = out_tiles * -(-token_rows // 16) // max(1, tiles_n)
        can_stride_16 = _allows_strided_placement(out_16, workers)
        choices.append(QuackShapeChoice("unsplit", 1, strided_ctas=can_stride_16, tile_n=16))
        if can_stride_16:
            choices.append(QuackShapeChoice("unsplit", 1, strided_ctas=False, tile_n=16))
        if (
            residual_add
            and 0 < out_16 < workers
            and k_tiles >= 2
            and -(-(out_16 * k_tiles) // workers) < k_tiles
        ):
            slices_16 = -(-workers // out_16) + 1
            choices.append(QuackShapeChoice("stream_k", slices_16, strided_ctas=False, tile_n=16))
    if (
        residual_add
        and 0 < out_tiles < workers
        and k_tiles >= 2
        and -(-(out_tiles * k_tiles) // workers) < k_tiles
    ):
        slices = -(-workers // out_tiles) + 1
        choices.append(QuackShapeChoice("stream_k", slices, strided_ctas=False))
    if out_tiles < workers:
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
    from ...planning.costmodel import Interval, gemm_work, interval_time, split_fixup_seconds

    del residual_add
    workers = tree.workers
    ways = 2 if paired else 1
    eff_tm = choice.tile_m if (not paired and choice.tile_m in (64, 128)) else 64
    eff_tn = choice.tile_n if (choice.tile_n in (16, 32, 64)) else token_rows
    eff_tiles = out_tiles
    if eff_tm != 64:
        eff_tiles = max(1, eff_tiles * 64 // eff_tm)
    if eff_tn != token_rows and eff_tn > 0:
        eff_tiles = max(1, eff_tiles * -(-token_rows // eff_tn))
    tile_bytes = ways * eff_tm * k_tiles * 64 * 2 + (eff_tn * k_tiles * 64 + eff_tn * eff_tm) * 2
    tile_flops = 2.0 * ways * eff_tn * eff_tm * k_tiles * 64
    rates = tree.body("gemm")
    start_s = rates.get("start_s", 0.0)
    tile_s = rates.get("tile_s", 0.0)
    if choice.mode == "stream_k":
        total_bytes = eff_tiles * tile_bytes
        total_flops = eff_tiles * tile_flops
        bw = tree.read_bandwidth(workers)
        peak = tree.flops_per_s("bfloat16") * workers
        partial_bytes = eff_tiles * max(1, choice.splits - 1) * eff_tm * eff_tn * 4.0
        fixup = tree.sync.counter_round_trip_s + 2.0 * partial_bytes / max(
            1.0, tree.read_bandwidth(workers)
        )
        return start_s + 2.0 * tile_s + max(total_bytes / bw, total_flops / peak) + fixup
    if choice.mode == "hybrid_tail" and choice.splits > 1:
        dp_waves = eff_tiles // workers
        tail_rem = eff_tiles % workers
        t_dp = dp_waves * (
            tile_s
            + max(
                tile_bytes / tree.read_share(workers),
                tile_flops / tree.flops_per_s("bfloat16"),
            )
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
        tiles=eff_tiles,
        tile_bytes=tile_bytes,
        tile_flops=tile_flops,
        splits=splits,
        staged=False,
    )
    return interval_time(Interval((work,), workers, "none"), tree).critical_s


def analytical_quack_choice(
    out_tiles: int,
    k_tiles: int,
    token_rows: int,
    workers: int,
    tree: Any,
    *,
    paired: bool = False,
    residual_add: bool = False,
    tiles_n: int = 1,
) -> QuackShapeChoice | None:
    """Canonical analytical Quack choice selector backed by ``DeviceTree``."""
    if tree is None or not getattr(tree, "measured", False):
        return None
    eff_workers = tree.workers if not paired else workers
    choices = legal_quack_choices(
        out_tiles,
        k_tiles,
        eff_workers,
        paired=paired,
        residual_add=residual_add,
        tiles_n=tiles_n,
    )
    return min(
        choices,
        key=lambda c: quack_interval_seconds(
            c,
            out_tiles,
            k_tiles,
            token_rows,
            tree,
            paired=paired,
            residual_add=residual_add,
        ),
    )


def _contractions(graph: ComputeGraph) -> tuple[TensorProgram, ...]:
    return tuple(
        operation.tensor_program
        for operation in graph.ops.values()
        if isinstance(operation.tensor_program, TensorProgram)
        and operation.tensor_program.family == "contraction"
        and len(operation.tensor_program.store.shape) == 2
    )


def launch_options(
    graph: ComputeGraph,
    table_launch: bool,
    device: Any = None,
) -> HopperLaunchOptions:
    """Build launch-wide Hopper options (swapAB orientation and token tile)."""
    programs = _contractions(graph)
    shapes = tuple(tuple(program.store.shape) for program in programs)
    swap_ab = table_launch and wants_swap_ab(shapes)
    rows = plan_token_tile(programs, device, swap_ab_rows(shapes)) if swap_ab else 16
    return HopperLaunchOptions(
        swap_ab=swap_ab,
        swap_ab_rows=rows,
        splits=(),
        program_splits=(),
        quack_choices=(),
        flash_choices=(),
        warp_row_choices=(),
    )


def launch_options_of(policy: SelectionPolicy) -> HopperLaunchOptions:
    options = policy.target_options
    return options if isinstance(options, HopperLaunchOptions) else HopperLaunchOptions()


class QuackGemmBodyProvider:
    """Canonical Hopper TMA/WGMMA GEMM provider (``quack_sm90``).

    Serves both decode (swapAB with fused epilogues, paired gate+up, residual
    TMA reduce-add, split-K, stream-K, hybrid-tail, and grouped siblings) and
    prefill (non-swapAB) inside table launches.
    """

    provider_name = "quack_sm90"

    @property
    def supports_table_launch(self) -> bool:
        return True

    def table_gemm_adapter(self) -> TableGemmAdapter:
        from .quack_table import QUACK_TABLE_ADAPTER

        return QUACK_TABLE_ADAPTER

    def flash_adapter(self) -> FlashDecodeAdapter | None:
        return None

    def plan_body(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        **options: Any,
    ) -> BodyPlan:
        del workers, options
        rows, columns = program.store.shape[:2]
        tile_rows, tile_cols = config.tiles.worker_tile_shape[:2]
        splits = config.tiles.reduction_splits
        tile_count = -(-rows // tile_rows) * -(-columns // tile_cols) * splits
        return BodyPlan(
            tile_count=tile_count,
            threads_per_worker=config.participants.participating_threads,
            scratch_bytes=config.scratch.size_bytes,
            work_step=1,
        )

    def describe_work(
        self, program: TensorProgram, config: BodyConfig, ctx: WorkContext
    ) -> Any:
        return _table_gemm_work(program, config, ctx, config.tiles.reduction_splits)

    def emit(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        **options: Any,
    ) -> Any:
        del program, config, workers, options
        raise NotImplementedError("Quack GEMMs are emitted with the enclosing table kernel module")

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig:
        del program, threads
        return config

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        def reject(reason: str) -> CandidateSet:
            return CandidateSet((), (ProviderRejection(self.provider_name, reason),))

        if not policy.allow_tuned:
            return reject("tuned providers disabled")
        if not quack_gemm_enabled():
            return reject("Quack GEMM disabled for this mode/configuration")
        if not policy.table_launch:
            return reject("Quack GEMM bodies run in table launches")
        options = launch_options_of(policy)
        if not options.tma_gemm:
            return reject("TMA GEMM bodies are disabled by policy")
        if not region.tensor_programs or len(region.tensor_programs) != 1:
            return reject("region has no single tensor program")

        program = region.tensor_programs[0]
        if not isinstance(program, TensorProgram) or program.family != "contraction":
            return reject("provider supports contraction only")
        paired = paired_contraction(program)
        has_bias_load = len(program.loads) == 3 and _bias_epilogue_rejection(program) is None
        fused = paired or not (plain_contraction(program) or has_bias_load)
        if fused:
            reason = _epilogue_rejection(program, policy)
            if reason is not None:
                return reject(reason)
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

        swap_ab = options.swap_ab
        if swap_ab:
            token_tile = options.swap_ab_rows
            if rows > token_tile:
                return reject(f"swapAB GEMMs of this launch take at most {token_tile} rows")
            if token_tile not in SWAP_AB_ROW_TILES:
                return reject("Quack swapAB GEMM tiles are 64 features x 16/32/64 tokens")
            tile = (token_tile, 64)
        else:
            tile = _prefill_quack_tile(rows, columns, target.worker_count)

        residual = add_residual_enabled() and residual_add_input(program) is not None
        tiles = -(-columns // 64)
        k_tiles = reduction_size // 64
        splits = 1
        if swap_ab and not paired:
            if options.splits or options.program_splits:
                splits = dict(options.splits).get((tiles, k_tiles), 1)
                splits = dict(options.program_splits).get(program.store.value_id, splits)
            forced = _forced_splits(tiles, k_tiles)
            if forced is not None:
                splits = forced
            elif dict(options.program_splits).get(program.store.value_id) != 1:
                q_choice = options.quack_choice_for(tiles, k_tiles, paired, residual, False)
                if q_choice is not None:
                    splits = q_choice.splits if q_choice.mode == "split_k" else 1

        name = (
            f"quack_{'swapab_' if swap_ab else ''}{tile[0]}x{tile[1]}"
            + (f"_k{splits}" if splits > 1 else "")
            + ("_paired" if paired else "")
            + ("_epilogue" if fused else "_bias" if has_bias_load else "")
        )
        shared_bytes = QUACK_TABLE_SHARED_BYTES
        return CandidateSet(
            (
                BodyConfig(
                    provider=self.provider_name,
                    name=name,
                    semantic=SemanticContract(
                        operation_family="view_plus_gemm"
                        if isinstance(region.semantics, ViewPlusGemm)
                        else "contraction",
                        source_op_ids=region.source_op_ids,
                        numerical_policy="source_semantics",
                    ),
                    layouts=layouts_for_program(program, alignment_bytes=16),
                    tiles=TileContract(
                        worker_tile_shape=tile,
                        group_shape=(1, 1),
                        work_partition="persistent range of output tiles",
                        accelerator_op_family="wgmma",
                        reduction_tile=(64,),
                        reduction_splits=splits,
                    ),
                    sync=SyncContract(),
                    memory=MemoryContract(
                        inplace_output_accumulation=residual and splits == 1
                    ),
                    participants=ParticipantContract(
                        participating_threads=256,
                        waiting_threads=256,
                        participant_roles=(
                            "tma_load",
                            "tma_load",
                            "tma_load",
                            "tma_load",
                            "wgmma_epilogue",
                            "wgmma_epilogue",
                            "wgmma_epilogue",
                            "wgmma_epilogue",
                        ),
                        private_state_per_thread=232,
                    ),
                    pipeline=PipelineContract(
                        stage_count=8,
                        barriers=(
                            "producer_tail",
                            "wgmma_wait_group_0",
                            "tma_store_producer_tail",
                        ),
                        descriptors={
                            "A": "TMA input descriptor",
                            "B": "TMA input descriptor",
                            "C": "TMA output descriptor",
                        },
                    ),
                    scratch=ScratchContract(
                        owner="cta",
                        size_bytes=shared_bytes,
                        alignment_bytes=128,
                        pool=TABLE_GEMM_POOL,
                        pool_mode="max",
                        memory_space="smem",
                    ),
                    evidence=ResourceEvidence(
                        measured=True,
                        source="quack quack/gemm_sm90.py via bodies/sm90/quack_gemm.py",
                        revision="quack_sm90",
                        resources={
                            "threads": 256,
                            "private_state_per_thread": 232,
                            "shared_storage_bytes": shared_bytes,
                            "max_active_workers_per_unit": 1,
                        },
                        measurements={
                            "selected_tile": tile,
                            "pipeline_stages": 8,
                        },
                    ),
                ),
            ),
            (),
        )


__all__ = [
    "QUACK_MAX_FLAGS",
    "QUACK_MAX_MBARRIERS",
    "QUACK_TABLE_SHARED_BYTES",
    "SPLIT_K_MAX",
    "SPLIT_K_MIN_K_TILES",
    "SWAP_AB_MAX_ROWS",
    "SWAP_AB_ROW_TILES",
    "TABLE_DESCRIPTORS_PER_GEMM",
    "TABLE_GEMM_POOL",
    "FlashDecodeChoice",
    "HopperLaunchOptions",
    "QuackGemmBodyProvider",
    "QuackShapeChoice",
    "WarpRowChoice",
    "add_residual_enabled",
    "analytical_quack_choice",
    "cute_gemm_tensors",
    "epilogue_loads",
    "epilogue_rejection",
    "epilogue_source",
    "has_bias",
    "has_fused_epilogue",
    "is_paired",
    "is_swap_ab",
    "launch_options",
    "launch_options_of",
    "legal_quack_choices",
    "paired_contraction",
    "plain_contraction",
    "plan_token_tile",
    "quack_interval_seconds",
    "residual_add_input",
    "split_k",
    "swap_ab_max_rows",
    "swap_ab_rows",
    "table_descriptor",
    "table_descriptors",
    "wants_swap_ab",
]
