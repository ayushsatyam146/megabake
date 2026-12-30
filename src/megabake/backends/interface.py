"""Target-agnostic contract between MegaBake's core compiler and target backends.

All primary fields are strictly hardware-neutral: no SIMT threads/warps/CTAs,
no CUDA/CuTe/TMA/WGMMA concepts. Each concrete accelerator implements
``TargetSpec`` (or instantiates ``TargetDescriptor``) and supplies
``BodyProvider`` implementations under ``backends/<target>/bodies/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..ir import AxisExpression, RegionProgram

if TYPE_CHECKING:
    from ..graph import Region
    from ..ops import Semantics


@dataclass(frozen=True)
class MemorySpace:
    """One addressable memory tier of an accelerator (e.g. off-chip HBM,
    transient per-unit scratchpad, or persistent 2D-tiled TPU VMEM)."""

    name: str
    capacity_bytes: int | None = None
    persistent_across_ops: bool = False
    supported_layouts: tuple[str, ...] = ("row_major",)
    alignment_bytes: int = 16


@dataclass(frozen=True)
class TargetDescriptor:
    """Pure target-agnostic hardware capability descriptor."""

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
        return tuple(
            space
            for name, space in self.memory_spaces.items()
            if name != "hbm" and space.persistent_across_ops
        )


class TargetSpec(Protocol):
    """Structural hardware capability protocol consumed by core stages."""

    @property
    def backend(self) -> str: ...
    @property
    def architecture(self) -> str: ...
    @property
    def worker_count(self) -> int: ...
    @property
    def leaf_capacity_bytes(self) -> int: ...
    @property
    def max_threads_per_worker(self) -> int: ...
    @property
    def min_buffer_alignment_bytes(self) -> int: ...
    @property
    def memory_spaces(self) -> Mapping[str, MemorySpace]: ...
    @property
    def capabilities(self) -> frozenset[str]: ...
    def persistent_on_chip_spaces(self) -> tuple[MemorySpace, ...]: ...


@runtime_checkable
class DeviceProfile(Protocol):
    @property
    def digest(self) -> str: ...
    def sync_overhead_s(self, workers: int | None = None) -> float: ...


@runtime_checkable
class TargetTuningOptions(Protocol):
    def prefers_counted_barrier(self, producer: Any, consumer: Any) -> bool: ...


@runtime_checkable
class PlanEstimate(Protocol):
    @property
    def total_s(self) -> float: ...


@runtime_checkable
class PlanMapping(Protocol):
    @property
    def device(self) -> str: ...
    @property
    def kv_valid_length(self) -> int | None: ...
    @property
    def profile(self) -> DeviceProfile | None: ...
    @property
    def estimate(self) -> PlanEstimate | None: ...


@dataclass(frozen=True)
class SelectionPolicy:
    mode: str = "prefill"
    allow_generic: bool = True
    allow_tuned: bool = True
    table_launch: bool = True
    target_options: TargetTuningOptions | Any = None
    numerical_policy: str = "source_semantics"
    require_measured: bool = False
    device: DeviceProfile | None = None
    kv_valid_length: int | None = None
    autotuned_variants: tuple[Any, ...] = ()


@dataclass(frozen=True)
class SemanticContract:
    operation_family: str
    source_op_ids: tuple[str, ...]
    numerical_policy: str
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
    worker_tile_shape: tuple[int, ...]
    group_shape: tuple[int, ...]
    work_partition: str
    accelerator_op_family: str | None
    reduction_tile: tuple[int, ...]
    reduction_splits: int = 1


@dataclass(frozen=True)
class ParticipantContract:
    participating_threads: int
    waiting_threads: int
    participant_roles: tuple[str, ...]
    private_state_per_thread: int


@dataclass(frozen=True)
class PipelineContract:
    stage_count: int
    barriers: tuple[str, ...]
    descriptors: Mapping[str, str] = field(default_factory=dict)
    barrier_size_bytes: int = 8
    descriptor_size_bytes: int = 128


@dataclass(frozen=True)
class SyncContract:
    """Fine-grained producer/consumer hand-off capabilities of a body."""

    publish_block_elements: int = 0
    supports_counted_wait: bool = False
    required_wait_block: int = 0
    wait_mechanism: str = "none"  # "none" | "self"

    def __post_init__(self) -> None:
        if self.wait_mechanism not in {"none", "self"}:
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
    memory_space: str = "on_chip"

    def __post_init__(self) -> None:
        if self.pool_mode not in {"sum", "max"}:
            raise ValueError(f"unknown scratch pool mode {self.pool_mode!r}")


@dataclass(frozen=True)
class MemoryContract:
    inplace_output_accumulation: bool = False
    preferred_output_space: str = "hbm"


@dataclass(frozen=True)
class RecomputeContract:
    allow_worker_recompute: bool = False
    elements_per_thread: int = 4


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
    evidence: ResourceEvidence
    sync: SyncContract = SyncContract()
    memory: MemoryContract = MemoryContract()
    recompute: RecomputeContract = RecomputeContract()
    selection_priority: int = 0
    selection_preference: int = 0


@dataclass(frozen=True)
class BodyPlan:
    """Single source of truth for a body's geometry, tile count, and scratch.

    Produced by ``BodyProvider.plan_body`` and consumed identically by
    scheduling, cost modeling, and code emission so predictors can never drift.
    """

    tile_count: int
    threads_per_worker: int
    scratch_bytes: int
    work_step: int = 1
    details: Any = None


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
    threads_per_worker: int
    tile_count: int
    work_step: int


class BodyProvider(Protocol):
    provider_name: str

    def get_candidates(
        self, region: Region, target: TargetSpec, policy: SelectionPolicy
    ) -> CandidateSet: ...

    def plan_body(
        self,
        program: RegionProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        **options: Any,
    ) -> BodyPlan: ...

    def emit(
        self,
        program: RegionProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        **options: Any,
    ) -> GeneratedBody: ...

    def widen(
        self, program: RegionProgram, config: BodyConfig, threads: int
    ) -> BodyConfig: ...


class InvalidBodyConfig(ValueError):
    pass


def validate_body_config(
    config: BodyConfig,
    target: TargetSpec | None = None,
    policy: SelectionPolicy | None = None,
) -> None:
    if policy is not None and policy.mode not in {"prefill", "decode"}:
        raise InvalidBodyConfig(f"selection mode {policy.mode!r} must be 'prefill' or 'decode'")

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

    for dimensions in (config.tiles.worker_tile_shape, config.tiles.group_shape):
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
    if participants.private_state_per_thread < 0:
        raise InvalidBodyConfig("body private state requirement must be nonnegative")
    if not participants.participant_roles:
        raise InvalidBodyConfig("body must declare participant roles")
    if config.pipeline.stage_count <= 0:
        raise InvalidBodyConfig("body must declare at least one pipeline stage")
    if config.scratch.size_bytes < 0 or config.scratch.alignment_bytes <= 0:
        raise InvalidBodyConfig("body scratch requirements are invalid")

    if target is not None:
        if participants.participating_threads > target.max_threads_per_worker:
            raise InvalidBodyConfig("body requires more threads than the target allows")
        if config.scratch.size_bytes > target.leaf_capacity_bytes:
            raise InvalidBodyConfig("body requires more on-chip memory than the target allows")
        target_validator = getattr(target, "validate_body_config", None)
        if target_validator is not None:
            target_validator(config)

    if policy is not None and config.semantic.numerical_policy != policy.numerical_policy:
        raise InvalidBodyConfig("body numerical policy does not match the selection policy")
    if policy is not None and policy.require_measured and not config.evidence.measured:
        raise InvalidBodyConfig("body lacks required measured evidence")
