"""The target-agnostic contract between the core compiler and target backends.

A target backend declares its hardware via ``TargetDescriptor`` (or a target-
specific subclass such as CUDA's ``TargetFacts``) and provides ``BodyProvider``s
that propose ``BodyConfig``s for semantic regions.

Nothing in this module assumes SIMT warps, CTAs, CUDA, or CuTe:
- ``MemorySpace`` models arbitrary memory tiers (off-chip HBM, transient GPU
  shared memory, or persistent 2D-tiled TPU VMEM/CMEM).
- ``TargetDescriptor`` models arbitrary parallel accelerators (GPUs, TPUs, CPUs).
- ``SyncEdge`` models point-to-point producer/consumer dependencies lowered by
  each target backend into grid barriers, atomic turnstiles, or DMA semaphores.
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
class MemorySpace:
    """One addressable memory tier of a target accelerator.

    Examples:
    - CUDA GPU: ``hbm`` (off-chip, persistent) + ``smem`` (per-SM, transient).
    - TPU: ``hbm`` (off-chip, persistent) + ``vmem`` (per-core, 16-64 MiB,
      ``persistent_across_ops=True``, ``supported_layouts=("tiled_8x128",)``).
    """

    name: str
    capacity_bytes: int | None = None
    persistent_across_ops: bool = False
    supported_layouts: tuple[str, ...] = ("row_major",)
    alignment_bytes: int = 16


@dataclass(frozen=True)
class TargetDescriptor:
    """Pure target-agnostic hardware descriptor consumed by core planning,
    scheduling, and multi-space memory allocation.

    Non-GPU targets (such as a TPU with systolic MXU/VPU cores and persistent
    VMEM) instantiate ``TargetDescriptor`` directly without declaring warps,
    CTAs, registers, TMA, or WGMMA.
    """

    backend: str
    architecture: str
    parallel_units: int
    memory_spaces: Mapping[str, MemorySpace]
    capabilities: frozenset[str] = frozenset()
    min_buffer_alignment_bytes: int = 128
    max_threads_per_unit: int = 1

    @property
    def worker_count(self) -> int:
        return self.parallel_units

    @property
    def leaf_capacity_bytes(self) -> int:
        on_chip = [
            space.capacity_bytes
            for name, space in self.memory_spaces.items()
            if name != "hbm" and space.capacity_bytes is not None
        ]
        return max(on_chip) if on_chip else 0

    @property
    def max_threads_per_worker(self) -> int:
        return self.max_threads_per_unit

    def persistent_on_chip_spaces(self) -> tuple[MemorySpace, ...]:
        """On-chip memory spaces whose allocations can survive across ops
        (e.g. TPU VMEM/CMEM)."""
        return tuple(
            space
            for name, space in self.memory_spaces.items()
            if name != "hbm" and space.persistent_across_ops
        )


@dataclass(frozen=True)
class TargetFacts:
    """GPU capability record implementing the ``TargetDescriptor`` interface."""

    architecture: str
    threads_per_warp: int
    max_threads_per_cta: int
    max_shared_memory_per_cta: int
    max_registers_per_thread: int
    multiprocessor_count: int
    supports_tma: bool
    supports_wgmma: bool
    supports_cp_async: bool = True
    supports_warp_mma: bool = True
    supports_tcgen05: bool = False
    min_buffer_alignment_bytes: int = 128
    backend: str = "cuda"

    @property
    def parallel_units(self) -> int:
        return self.multiprocessor_count

    @property
    def worker_count(self) -> int:
        return self.multiprocessor_count

    @property
    def leaf_capacity_bytes(self) -> int:
        return self.max_shared_memory_per_cta

    @property
    def max_threads_per_worker(self) -> int:
        return self.max_threads_per_cta

    @property
    def capabilities(self) -> frozenset[str]:
        caps = set()
        if self.supports_tma:
            caps.add("tma")
        if self.supports_wgmma:
            caps.add("wgmma")
        if self.supports_cp_async:
            caps.add("cp_async")
        if self.supports_warp_mma:
            caps.add("warp_mma")
        if self.supports_tcgen05:
            caps.add("tcgen05")
        return frozenset(caps)

    @property
    def memory_spaces(self) -> Mapping[str, MemorySpace]:
        return {
            "hbm": MemorySpace(
                name="hbm",
                capacity_bytes=None,
                persistent_across_ops=True,
                supported_layouts=("row_major",),
                alignment_bytes=self.min_buffer_alignment_bytes,
            ),
            "smem": MemorySpace(
                name="smem",
                capacity_bytes=self.max_shared_memory_per_cta,
                persistent_across_ops=False,
                supported_layouts=("row_major", "swizzled"),
                alignment_bytes=16,
            ),
        }

    def persistent_on_chip_spaces(self) -> tuple[MemorySpace, ...]:
        return ()

    def to_descriptor(self) -> TargetDescriptor:
        return TargetDescriptor(
            backend=self.backend,
            architecture=self.architecture,
            parallel_units=self.multiprocessor_count,
            memory_spaces=self.memory_spaces,
            capabilities=self.capabilities,
            min_buffer_alignment_bytes=self.min_buffer_alignment_bytes,
            max_threads_per_unit=self.max_threads_per_cta,
        )


TargetSpec = TargetDescriptor | TargetFacts


@dataclass(frozen=True)
class SyncEdge:
    """Target-agnostic point-to-point dependency edge between two steps.

    Backends lower ``SyncEdge``s into their native synchronization primitives:
    CUDA lowers them to cooperative grid barriers, per-tile counters, or L0
    atomic turnstiles; a TPU backend lowers them to async DMA + hardware
    semaphores.
    """

    producer_region_id: str
    consumer_region_id: str
    value_id: str | None = None
    granularity: str = "full_tensor"  # "full_tensor" | "tile_slice" | "state_hazard"
    tile_elements: int = 0


@dataclass(frozen=True)
class SelectionPolicy:
    mode: str = "prefill"
    allow_generic: bool = True
    allow_tuned: bool = True
    table_launch: bool = True
    # Launch-wide choices of the target backend (opaque to core).
    target_options: Any = None
    numerical_policy: str = "source_semantics"
    require_measured: bool = False
    # Target device performance profile (opaque to core; CUDA passes DeviceTree).
    device: Any = None
    # Active decode KV valid length inferred from live inputs when available.
    kv_valid_length: int | None = None
    # Pre-ranked target_options from the target backend's autotuner.
    autotuned_variants: tuple[Any, ...] = ()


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
    semantics: Semantics | None = None


@dataclass(frozen=True)
class TensorLayout:
    dtype: str
    axes: tuple[AxisExpression, ...]
    strides: tuple[int, ...]
    alignment_bytes: int
    shape: tuple[int, ...] | None = None
    memory_space: str = "hbm"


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
    barrier_size_bytes: int = 8
    descriptor_size_bytes: int = 128


@dataclass(frozen=True)
class SyncContract:
    """Fine-grained producer/consumer hand-off capabilities of a body."""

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
    pool: str = ""
    pool_mode: str = "sum"  # "sum" | "max"
    memory_space: str = "smem"

    def __post_init__(self) -> None:
        if self.pool_mode not in {"sum", "max"}:
            raise ValueError(f"unknown scratch pool mode {self.pool_mode!r}")


@dataclass(frozen=True)
class MemoryContract:
    """Storage aliasing and preferred output memory-space contract."""

    inplace_output_accumulation: bool = False
    preferred_output_space: str = "hbm"


@dataclass(frozen=True)
class StagingContract:
    """Optional launch-wide producer staging contract (opaque to core)."""

    supports_producer_ring: bool = False
    blocks_producer_ring: bool = False
    ring_group: Any = None
    page_bytes: int = 0
    staged_bytes_per_page: int = 0
    max_body_threads: int = 0
    body_thread_multiple: int = 1


@dataclass(frozen=True)
class RecomputeContract:
    """Whether every worker may recompute the body locally to avoid a sync."""

    allow_worker_recompute: bool = False
    elements_per_thread: int = 4


@dataclass(frozen=True)
class WorkContext:
    """Context passed to ``BodyProvider.describe_work`` during target costing."""

    region_id: str
    items: int
    bytes_moved: float
    flops: float
    workers: int
    threads_per_worker: int
    tree: Any
    kv_valid_length: int | None = None
    staged: bool = False
    ring_pages: int = 0
    every_worker: bool = False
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
    sync: SyncContract = SyncContract()
    memory: MemoryContract = MemoryContract()
    staging: StagingContract = StagingContract()
    recompute: RecomputeContract = RecomputeContract()
    selection_priority: int = 0
    selection_preference: int = 0
    # Opaque backend-specific payload (e.g. TPU VMEM tiling hints or CUDA metadata).
    target_payload: Any = None


@dataclass(frozen=True)
class ProviderRejection:
    provider: str
    reason: str


@dataclass(frozen=True)
class CandidateSet:
    configurations: tuple[BodyConfig, ...]
    rejections: tuple[ProviderRejection, ...]


class GeneratedBody(Protocol):
    source: str
    threads_per_cta: int
    tile_count: int
    work_step: int
    work_iterator_encoding: str


class BodyProvider(Protocol):
    provider_name: str

    def get_candidates(
        self, region: Region, target: TargetSpec, policy: SelectionPolicy
    ) -> CandidateSet: ...

    def emit(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
    ) -> GeneratedBody: ...

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig: ...


@dataclass(frozen=True)
class Generation:
    """Providers and tuning hooks for one hardware architecture family."""

    architectures: frozenset[str]
    providers: tuple[BodyProvider, ...]
    launch_options: Callable[[ComputeGraph, bool, Any], Any] | None = None
    option_variants: Callable[[Any, ComputeGraph, int], tuple[Any, ...]] | None = None
    autotune_options: Callable[..., tuple[Any, ...]] | None = None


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
    """The values a body reads and writes for ``program``."""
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
    target: TargetSpec | None = None,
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
    if participants.registers_per_thread < 0:
        raise InvalidBodyConfig("body register requirement must be nonnegative")
    if isinstance(target, TargetFacts) and participants.registers_per_thread <= 0:
        raise InvalidBodyConfig("body register requirement must be positive")
    if not participants.warp_roles:
        raise InvalidBodyConfig("body must declare participant roles")
    if config.pipeline.stage_count <= 0:
        raise InvalidBodyConfig("body must declare at least one pipeline stage")
    if config.scratch.size_bytes < 0 or config.scratch.alignment_bytes <= 0:
        raise InvalidBodyConfig("body scratch requirements are invalid")
    if not config.completion.outputs_ready or not config.completion.scratch_reusable:
        raise InvalidBodyConfig("body must declare output and scratch completion rules")

    if target is not None:
        if participants.participating_threads > target.max_threads_per_worker:
            raise InvalidBodyConfig("body requires more threads than the target allows")
        if config.scratch.size_bytes > target.leaf_capacity_bytes:
            raise InvalidBodyConfig("body requires more on-chip shared memory than the target allows")
        if isinstance(target, TargetFacts):
            if participants.registers_per_thread > target.max_registers_per_thread:
                raise InvalidBodyConfig("body requires more registers than the target allows")
            if (
                len(participants.warp_roles)
                != participants.participating_threads // target.threads_per_warp
            ):
                raise InvalidBodyConfig("body warp roles do not match participating threads")

    if policy is not None and config.semantic.numerical_policy != policy.numerical_policy:
        raise InvalidBodyConfig("body numerical policy does not match the selection policy")
    if policy is not None and policy.require_measured and not config.evidence.measured:
        raise InvalidBodyConfig("body lacks required measured evidence")
