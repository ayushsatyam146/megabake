"""The contract between the planner, codegen and device bodies.

A body provider proposes ``BodyConfig``s for a region and emits the device
code of the one the planner selects. Providers are grouped by GPU
generation (``Generation``); ``catalog`` offers a target the generic
providers plus its generation's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

from ..ir import AxisAffine, DataIndex, ExprIndex, TensorProgram

if TYPE_CHECKING:
    from ..graph import ComputeGraph, Region
    from ..ops import Semantics

AxisExpression = str | int | AxisAffine | DataIndex | ExprIndex


@dataclass(frozen=True)
class TargetFacts:
    architecture: str
    threads_per_warp: int
    max_threads_per_cta: int
    max_shared_memory_per_cta: int
    max_registers_per_thread: int
    multiprocessor_count: int
    supports_tma: bool
    supports_wgmma: bool
    # Per-thread asynchronous global-to-shared copies (cp.async, sm80+).
    supports_cp_async: bool = True
    # Warp-level tensor-core MMA (mma.sync m16n8k16, sm80+).
    supports_warp_mma: bool = True
    # Blackwell's tcgen05 MMA with tensor memory (sm100/sm103).
    supports_tcgen05: bool = False
    # Alignment of every buffer the storage planner places in global memory.
    min_buffer_alignment_bytes: int = 128

    # Architecture-neutral names for the planner: a worker is one resident
    # CTA slot's multiprocessor, its leaf the shared memory one CTA can use.
    @property
    def worker_count(self) -> int:
        return self.multiprocessor_count

    @property
    def leaf_capacity_bytes(self) -> int:
        return self.max_shared_memory_per_cta

    @property
    def max_threads_per_worker(self) -> int:
        return self.max_threads_per_cta


@dataclass(frozen=True)
class SelectionPolicy:
    mode: str = "prefill"
    allow_generic: bool = True
    allow_tuned: bool = True
    # Large graphs use a table-driven launch: tensors come from a device
    # address table and TMA GEMM descriptors are written per phase in the
    # kernel prologue, so bodies must share one GEMM shared-memory layout.
    table_launch: bool = False
    # Launch-wide choices of the target generation's providers, made once
    # per graph (``Generation.launch_options``); each generation defines its
    # own type, and None means its defaults.
    target_options: Any = None
    numerical_policy: str = "source_semantics"
    require_measured: bool = False
    # The launch's ``device.DeviceTree``: the rates and capacities providers
    # and the planner decide with. None plans as before the tree existed.
    device: Any = None
    event_schedule: bool = False
    # Active decode KV valid length (power-of-two bucket when inferred from
    # live inputs); None falls back to each cache's static capacity.
    kv_valid_length: int | None = None
    # Pre-ranked target_options from the generation's autotuner; search_plans
    # compiles and times them in order after ``target_options``.
    autotuned_variants: tuple[Any, ...] = ()


@dataclass(frozen=True)
class WorkItem:
    output_tile: tuple[int, ...]
    reduction_range: tuple[int, int] | None = None


@dataclass(frozen=True)
class DeviceEntry:
    name: str = "run"
    arguments: tuple[str, ...] = (
        "work_iterator",
        "tensor_bindings",
        "scratch",
        "epilogue",
    )
    whole_kernel_launch: bool = False


@dataclass(frozen=True)
class SemanticContract:
    operation_family: str
    source_op_ids: tuple[str, ...]
    numerical_policy: str
    expression_hooks: tuple[str, ...]
    access_effects: Mapping[str, Any]
    # The region's descriptor (an ``ops`` family) when the body implements one.
    semantics: Semantics | None = None


@dataclass(frozen=True)
class TensorLayout:
    dtype: str
    axes: tuple[AxisExpression, ...]
    strides: tuple[int, ...]
    alignment_bytes: int
    shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class LayoutContract:
    inputs: Mapping[str, TensorLayout]
    outputs: Mapping[str, TensorLayout]


@dataclass(frozen=True)
class TileContract:
    cta_shape: tuple[int, ...]
    cluster_shape: tuple[int, ...]
    work_partition: str
    mma_family: str | None
    reduction_tile: tuple[int, ...]
    # Ways the reduction axis is split across workers (split-K); each split
    # is a separate work item and partials are combined after the last.
    reduction_splits: int = 1


@dataclass(frozen=True)
class ParticipantContract:
    participating_threads: int
    waiting_threads: int
    warp_roles: tuple[str, ...]
    registers_per_thread: int


@dataclass(frozen=True)
class PipelineContract:
    stage_count: int
    barriers: tuple[str, ...]
    async_operations: tuple[str, ...]
    drain_rule: str
    descriptors: Mapping[str, str] = field(default_factory=dict)
    # Bytes per pipeline barrier and per descriptor in the worker's scratch.
    barrier_size_bytes: int = 8
    descriptor_size_bytes: int = 128


@dataclass(frozen=True)
class SyncContract:
    """How a body takes part in counted (barrier-free) producer/consumer
    hand-offs inside one barrier interval.

    A producer publishes one release counter per ``publish_block_elements``
    elements of its output's last axis once they are stored (0: it does not
    publish). A consumer with ``supports_counted_wait`` can wait on its
    activation producer's counters instead of a grid barrier: ``"self"`` in
    its own K loop, ``"ring"`` in the producer warp's B loader (so only when
    the kernel has the ring). ``required_wait_block``, when nonzero, is the
    only producer block it can wait on (the ring's 64-column K tiles)."""

    publish_block_elements: int = 0
    supports_counted_wait: bool = False
    required_wait_block: int = 0
    wait_mechanism: str = "none"  # "none" | "self" | "ring"

    def __post_init__(self) -> None:
        if self.wait_mechanism not in {"none", "self", "ring"}:
            raise ValueError(f"unknown wait mechanism {self.wait_mechanism!r}")
        if self.supports_counted_wait and self.wait_mechanism == "none":
            raise ValueError("a counted wait needs a wait mechanism")
        if self.publish_block_elements < 0 or self.required_wait_block < 0:
            raise ValueError("sync blocks must be nonnegative")


@dataclass(frozen=True)
class ScratchContract:
    owner: str
    size_bytes: int
    alignment_bytes: int
    # A named leaf-memory pool shared by the bodies that declare it, laid out
    # beside (not inside) the per-phase worker scratch union. "" is the
    # union. A pool holds one copy of each distinct variant (provider, tile,
    # cluster, size): summed, or only the largest when every variant in the
    # pool says "max" (one buffer reused by every variant).
    pool: str = ""
    pool_mode: str = "sum"  # "sum" | "max"

    def __post_init__(self) -> None:
        if self.pool_mode not in {"sum", "max"}:
            raise ValueError(f"unknown scratch pool mode {self.pool_mode!r}")


@dataclass(frozen=True)
class MemoryContract:
    """Storage aliasing a body supports."""

    # The body accumulates into its output in place, so storage assignment
    # may give a pure ``residual + accumulator`` output its residual's bytes.
    inplace_output_accumulation: bool = False


@dataclass(frozen=True)
class StagingContract:
    """How a body takes part in a launch-wide producer ring: a producer
    that stages the body's operand pages in leaf memory ahead of it.

    A launch has the ring only when no body ``blocks_producer_ring``, every
    body that ``supports_producer_ring`` names the same ``ring_group``, and
    the launch's threads per worker are a multiple of
    ``body_thread_multiple`` and at most ``max_body_threads``."""

    supports_producer_ring: bool = False
    blocks_producer_ring: bool = False
    # The body preloads its operands across the barrier in front of its
    # interval, so no counted hand-off may drop that barrier.
    preloads_across_barrier: bool = False
    ring_group: Any = None
    page_bytes: int = 0
    staged_bytes_per_page: int = 0
    max_body_threads: int = 0
    body_thread_multiple: int = 1


@dataclass(frozen=True)
class NormFoldContract:
    """Whether a contraction folds an adjacent RMSNorm into its epilogue
    (schedule._fold_norms): ``can_produce`` stores the normed output and
    its row statistics, ``can_consume`` scales its accumulator rows by them.
    Both need at most ``max_rows`` rows. The producer stores one row
    statistic per token for every ``feature_tile`` output features."""

    can_produce: bool = False
    can_consume: bool = False
    max_rows: int = 0
    feature_tile: int = 64


@dataclass(frozen=True)
class RecomputeContract:
    """Whether every worker may run the body's whole program by itself, so
    a short interval folds into the next instead of costing a barrier
    (schedule._fold_small_intervals)."""

    allow_worker_recompute: bool = False
    # Elements one thread covers per tile of a map body.
    elements_per_thread: int = 4


@dataclass(frozen=True)
class WorkContext:
    """What the cost model knows about one phase when it asks the body's
    provider for its ``costmodel.Work`` (``BodyProvider.describe_work``)."""

    region_id: str
    items: int
    bytes_moved: float
    flops: float
    workers: int
    threads_per_worker: int
    tree: Any
    kv_valid_length: int | None = None
    # A producer stages the launch's ring pages, ``ring_pages`` of them.
    staged: bool = False
    ring_pages: int = 0
    # The phase runs on every worker (a folded recompute phase).
    every_worker: bool = False
    # Launch-wide options (``SelectionPolicy.target_options``) for option-aware
    # work descriptions (Stream-K, hybrid tail, Split-KV, warp-row choices).
    target_options: Any = None


@dataclass(frozen=True)
class CompletionContract:
    outputs_ready: str
    scratch_reusable: str
    register_fragments: str


@dataclass(frozen=True)
class ResourceEvidence:
    measured: bool
    source: str
    revision: str
    resources: Mapping[str, Any]
    measurements: Mapping[str, Any]


@dataclass(frozen=True)
class BodyConfig:
    provider: str
    name: str
    semantic: SemanticContract
    layouts: LayoutContract
    tiles: TileContract
    participants: ParticipantContract
    pipeline: PipelineContract
    scratch: ScratchContract
    completion: CompletionContract
    evidence: ResourceEvidence
    entrypoint: DeviceEntry = DeviceEntry()
    # Counted producer/consumer hand-offs (schedule._count_gemm_inputs).
    sync: SyncContract = SyncContract()
    memory: MemoryContract = MemoryContract()
    staging: StagingContract = StagingContract()
    norm_fold: NormFoldContract = NormFoldContract()
    recompute: RecomputeContract = RecomputeContract()
    # Providers may prioritize a compatible implementation over the default
    # cost ordering. Zero retains the generic planner's normal ordering.
    selection_priority: int = 0
    # Inside the planner's default contraction ordering (selection_priority
    # zero), lower is tried first: a body that should win the shapes it
    # offers itself for (a warp-row decode contraction) says so here.
    selection_preference: int = 0


@dataclass(frozen=True)
class ProviderRejection:
    provider: str
    reason: str


@dataclass(frozen=True)
class CandidateSet:
    configurations: tuple[BodyConfig, ...]
    rejections: tuple[ProviderRejection, ...]


class GeneratedBody(Protocol):
    """Device source of one body variant and how its work is iterated."""

    source: str
    threads_per_cta: int
    tile_count: int
    # The difference between consecutive work-iterator entries: tile base
    # indices step by the elements or rows one tile covers, tile indices by 1.
    work_step: int
    work_iterator_encoding: str


class BodyProvider(Protocol):
    provider_name: str

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        """Legal configs for the region, or rejections saying why none fit."""

    def emit(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
    ) -> GeneratedBody:
        """The device body of a selected config. ``workers`` is given for
        table launches, whose bodies may split work across CTAs."""

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig:
        """The config run by CTAs of ``threads`` threads, so every phase of a
        launch shares one block size."""

    # Optional: ``describe_work(program, config, ctx: WorkContext) ->
    # costmodel.Work``, the cost model's view of one phase of the body.
    # Providers without it are costed as generic latency-bound work
    # (``catalog.describe_work``).


@dataclass(frozen=True)
class Generation:
    """The providers a GPU generation adds to the generic ones."""

    architectures: frozenset[str]
    providers: tuple[BodyProvider, ...]
    # The ``SelectionPolicy.target_options`` of a graph:
    # (graph, table_launch, device tree or None).
    launch_options: Callable[[ComputeGraph, bool, Any], Any] | None = None
    # Alternatives to a graph's launch options a timed search also tries:
    # (options, graph, workers) -> options; empty when there are none.
    option_variants: Callable[[Any, ComputeGraph, int], tuple[Any, ...]] | None = None
    # Optional compile-time shape-class explorer returning ranked
    # target_options tuples for measured plan search:
    # (graph, target, policy, example_inputs) -> tuple[options, ...].
    autotune_options: Callable[..., tuple[Any, ...]] | None = None
    # Whether the generation's GEMMs absorb an RMSNorm's row scale into
    # their epilogue cheaply (prepare.absorb_rms_norms).
    norm_absorption: Callable[[], bool] | None = None


def widened_participants(config: BodyConfig, threads: int) -> ParticipantContract:
    """``config``'s participants repeated to fill ``threads`` threads."""
    current = config.participants.participating_threads
    if threads % current:
        raise InvalidBodyConfig(f"body uses {current} threads; cannot share {threads}")
    return replace(
        config.participants,
        participating_threads=threads,
        warp_roles=config.participants.warp_roles * (threads // current),
    )


def access_effects(program: TensorProgram) -> dict[str, Any]:
    """The values a body reads and writes for ``program``: its store, and the
    inputs its absorbed scatters write in place."""
    return {
        "reads": tuple(load.value_id for load in program.loads),
        "writes": tuple(
            dict.fromkeys(
                (program.store.value_id, *(s.target_value_id for s in program.absorbed_scatters))
            )
        ),
        "owns_storage": program.store.owns_storage,
    }


class InvalidBodyConfig(ValueError):
    pass


def validate_body_config(
    config: BodyConfig,
    target: TargetFacts | None = None,
    policy: SelectionPolicy | None = None,
) -> None:
    if policy is not None and policy.mode not in {"prefill", "decode"}:
        raise InvalidBodyConfig(f"selection mode {policy.mode!r} must be 'prefill' or 'decode'")
    if config.entrypoint.name != "run" or config.entrypoint.arguments != (
        "work_iterator",
        "tensor_bindings",
        "scratch",
        "epilogue",
    ):
        raise InvalidBodyConfig(
            "device entry must be run(work_iterator, tensor_bindings, scratch, epilogue)"
        )
    if config.entrypoint.whole_kernel_launch:
        raise InvalidBodyConfig("whole-kernel launch wrappers are not device bodies")

    for label, layouts in (
        ("input", config.layouts.inputs),
        ("output", config.layouts.outputs),
    ):
        if not layouts and label == "output":
            raise InvalidBodyConfig(f"body has no {label} layouts")
        for value_id, layout in layouts.items():
            if not value_id or not layout.dtype:
                raise InvalidBodyConfig(f"body has an incomplete {label} layout")
            if len(layout.axes) != len(layout.strides):
                raise InvalidBodyConfig(
                    f"{label} layout {value_id} has mismatched axes and strides"
                )
            if layout.shape is not None and len(layout.shape) != len(layout.axes):
                raise InvalidBodyConfig(f"{label} layout {value_id} has mismatched shape and axes")
            if layout.alignment_bytes <= 0 or layout.alignment_bytes & (layout.alignment_bytes - 1):
                raise InvalidBodyConfig(f"{label} layout {value_id} has invalid alignment")

    for dimensions in (config.tiles.cta_shape, config.tiles.cluster_shape):
        if not dimensions or any(dimension <= 0 for dimension in dimensions):
            raise InvalidBodyConfig("body tile dimensions must be positive")

    participants = config.participants
    if participants.participating_threads <= 0:
        raise InvalidBodyConfig("body must have participating threads")
    if (
        participants.waiting_threads < 0
        or participants.waiting_threads > participants.participating_threads
    ):
        raise InvalidBodyConfig("body waiting threads are outside the participant set")
    if participants.registers_per_thread <= 0:
        raise InvalidBodyConfig("body register requirement must be positive")
    if not participants.warp_roles:
        raise InvalidBodyConfig("body must declare warp roles")
    if config.pipeline.stage_count <= 0:
        raise InvalidBodyConfig("body must declare at least one pipeline stage")
    if config.scratch.size_bytes < 0 or config.scratch.alignment_bytes <= 0:
        raise InvalidBodyConfig("body scratch requirements are invalid")
    if not config.completion.outputs_ready or not config.completion.scratch_reusable:
        raise InvalidBodyConfig("body must declare output and scratch completion rules")

    if target is not None:
        if participants.participating_threads > target.max_threads_per_cta:
            raise InvalidBodyConfig("body requires more threads than the target allows")
        if participants.registers_per_thread > target.max_registers_per_thread:
            raise InvalidBodyConfig("body requires more registers than the target allows")
        if config.scratch.size_bytes > target.max_shared_memory_per_cta:
            raise InvalidBodyConfig("body requires more shared memory than the target allows")
        if (
            len(participants.warp_roles)
            != participants.participating_threads // target.threads_per_warp
        ):
            raise InvalidBodyConfig("body warp roles do not match participating threads")

    if policy is not None and config.semantic.numerical_policy != policy.numerical_policy:
        raise InvalidBodyConfig("body numerical policy does not match the selection policy")
    if policy is not None and policy.require_measured and not config.evidence.measured:
        raise InvalidBodyConfig("body lacks required measured evidence")
