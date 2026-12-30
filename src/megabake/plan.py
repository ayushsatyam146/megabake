"""Target-agnostic kernel plan data structures and bounded plan search."""

from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass, replace
from math import prod
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol

from .backends.interface import (
    BodyConfig,
    ParticipantContract,
    PlanEstimate,
    PlanMapping,
    SelectionPolicy,
    TargetSpec,
    TensorLayout,
)
from .backends.registry import backend_for_target
from .graph import ComputeGraph
from .ir import RegionProgram
from .safety import BarrierElisionSpec

if TYPE_CHECKING:
    from .memory import LaunchRequirements, StoragePlan
    from .schedule import DependencyPlan, ScheduledPhase


class InvalidTileMap(ValueError):
    pass


class WeakMemoCache:
    """Thread-safe per-object weak-keyed memoization cache shared across
    planning and scheduling passes."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[int, tuple[weakref.ReferenceType[Any], dict[Any, Any]]] = {}

    def _evict(self, owner_id: int) -> None:
        with self._lock:
            self._entries.pop(owner_id, None)

    def get(self, owner: Any, key: Any = None) -> tuple[bool, Any]:
        owner_id = id(owner)
        with self._lock:
            entry = self._entries.get(owner_id)
            if entry is not None and entry[0]() is owner and key in entry[1]:
                return True, entry[1][key]
        return False, None

    def put(self, owner: Any, key: Any, value: Any) -> None:
        owner_id = id(owner)
        with self._lock:
            entry = self._entries.get(owner_id)
            if entry is not None and entry[0]() is owner:
                per_owner = entry[1]
            else:
                per_owner = {}
                self._entries[owner_id] = (
                    weakref.ref(owner, lambda _ref, oid=owner_id: self._evict(oid)),
                    per_owner,
                )
            per_owner[key] = value


@dataclass(frozen=True)
class TensorBufferLayout:
    """A buffer's dtype, row-major shape, element strides, and alignment."""

    dtype: str
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    alignment_bytes: int

    def __post_init__(self) -> None:
        if len(self.shape) != len(self.strides):
            raise InvalidTileMap("layout shape and stride ranks differ")
        if any(dimension <= 0 for dimension in self.shape):
            raise InvalidTileMap("layout dimensions must be positive")
        if self.alignment_bytes <= 0 or self.alignment_bytes & (self.alignment_bytes - 1):
            raise InvalidTileMap("layout alignment must be a power of two")

    @classmethod
    def from_contract(cls, layout: TensorLayout) -> TensorBufferLayout:
        shape = layout.shape or (1,) * len(layout.axes)
        if len(shape) != len(layout.axes) or len(shape) != len(layout.strides):
            raise InvalidTileMap(f"layout {layout.dtype} has mismatched axes, shape, and strides")
        return cls(layout.dtype, shape, layout.strides, layout.alignment_bytes)

    def same_dense_memory(self, other: TensorBufferLayout) -> bool:
        """Whether both layouts are row-major and dense over the same number
        of elements, so one is a reshape of the other in memory."""

        def dense(layout: TensorBufferLayout) -> bool:
            stride = 1
            for size, actual in zip(reversed(layout.shape), reversed(layout.strides)):
                if size != 1 and actual != stride:
                    return False
                stride *= size
            return True

        return (
            self.dtype == other.dtype
            and prod(self.shape) == prod(other.shape)
            and dense(self)
            and dense(other)
        )


@dataclass(frozen=True)
class TileGrid:
    shape: tuple[int, ...]
    tile_shape: tuple[int, ...]

    @property
    def counts(self) -> tuple[int, ...]:
        if len(self.shape) != len(self.tile_shape) or any(
            dimension <= 0 for dimension in self.tile_shape
        ):
            raise InvalidTileMap("tile shape does not match the output rank")
        return tuple(
            (dimension + tile - 1) // tile
            for dimension, tile in zip(self.shape, self.tile_shape, strict=True)
        )


@dataclass(frozen=True)
class ResourceRequirements:
    scratch_bytes: int
    private_state_per_thread: int = 0
    maximum_active_workers: int | None = None


@dataclass(frozen=True)
class RejectionRecord:
    region_id: str
    provider: str
    reason: str


@dataclass(frozen=True)
class UnsupportedRegion:
    region_id: str
    reason: str


@dataclass(frozen=True)
class SelectedBody:
    region_id: str
    source_op_ids: tuple[str, ...]
    body: BodyConfig
    program: RegionProgram
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    dependencies: tuple[str, ...]
    participants: ParticipantContract
    resources: ResourceRequirements


@dataclass(frozen=True)
class PlanReport:
    rejections: tuple[RejectionRecord, ...]
    unsupported_regions: tuple[UnsupportedRegion, ...]

    @property
    def complete(self) -> bool:
        return not self.unsupported_regions


@dataclass(frozen=True)
class BodySelectionPlan:
    selections: tuple[SelectedBody, ...]
    rejections: tuple[RejectionRecord, ...]
    unsupported_regions: tuple[UnsupportedRegion, ...]
    graph: ComputeGraph | None = None
    target: TargetSpec | None = None
    target_options: Any = None

    @property
    def report(self) -> PlanReport:
        return PlanReport(
            self.rejections,
            self.unsupported_regions,
        )


@dataclass(frozen=True)
class KernelPlan:
    selection: BodySelectionPlan
    dependencies: DependencyPlan
    phases: tuple[ScheduledPhase, ...]
    storage: StoragePlan
    launch: LaunchRequirements
    # Opaque target-owned execution schedule populated once by TargetBackend.
    target_execution: Any = None
    # Barrier elisions declared by TargetBackend and verified by safety.py.
    barrier_elisions: BarrierElisionSpec | None = None
    # Target-produced mapping and cost estimate for this plan.
    mapping: PlanMapping | None = None

    @property
    def bodies(self) -> tuple[BodyConfig, ...]:
        return tuple(phase.body for phase in self.phases)

    @property
    def target(self) -> TargetSpec | None:
        return self.selection.target

    @property
    def graph(self) -> ComputeGraph | None:
        return self.selection.graph


class PlanEvaluator(Protocol):
    def __call__(self, plan: KernelPlan, budget: SearchBudget) -> PlanMeasurement: ...


@dataclass(frozen=True)
class SearchBudget:
    max_plans: int = 8
    max_compilations: int = 8
    timing_samples: int = 8
    deadline_seconds: float | None = None
    evaluator: PlanEvaluator | None = None

    def __post_init__(self) -> None:
        if self.max_plans < 1 or self.max_compilations < 1 or self.timing_samples < 1:
            raise ValueError("search limits and timing sample count must be positive")
        if self.deadline_seconds is not None and self.deadline_seconds <= 0:
            raise ValueError("search deadline must be positive")


@dataclass(frozen=True)
class PlanMeasurement:
    compiled: Any | None = None
    resources: Any | None = None
    correct: bool = False
    complete_call_samples_us: tuple[float, ...] = ()
    median_complete_call_us: float | None = None
    median_device_event_span_us: float | None = None
    median_isolated_launch_us: float | None = None
    verification_complete_call_us: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class PlanCandidate:
    plan: KernelPlan | None
    worker_count: int
    description: str
    status: str
    reason: str | None = None
    measurement: PlanMeasurement | None = None


@dataclass(frozen=True)
class PlanSearchResult:
    selected: KernelPlan | None
    selected_compiled: Any | None
    candidates: tuple[PlanCandidate, ...]
    rejections: tuple[RejectionRecord, ...]
    budget_exhausted: bool = False
    selected_description: str | None = None

    @property
    def measured_candidates(self) -> tuple[PlanCandidate, ...]:
        return tuple(candidate for candidate in self.candidates if candidate.status == "measured")

    def report(self) -> dict[str, Any]:
        return {
            "selected": None if self.selected_description is None else self.selected_description,
            "budget_exhausted": self.budget_exhausted,
            "provider_rejections": [
                {
                    "region_id": rejection.region_id,
                    "provider": rejection.provider,
                    "reason": rejection.reason,
                }
                for rejection in self.rejections
            ],
            "candidates": [
                {
                    "description": candidate.description,
                    "worker_count": candidate.worker_count,
                    "status": candidate.status,
                    "reason": candidate.reason,
                    "median_complete_call_us": (
                        candidate.measurement.median_complete_call_us
                        if candidate.measurement is not None
                        else None
                    ),
                    "median_device_event_span_us": (
                        candidate.measurement.median_device_event_span_us
                        if candidate.measurement is not None
                        else None
                    ),
                    "median_isolated_launch_us": (
                        candidate.measurement.median_isolated_launch_us
                        if candidate.measurement is not None
                        else None
                    ),
                    "verification_complete_call_us": (
                        candidate.measurement.verification_complete_call_us
                        if candidate.measurement is not None
                        else None
                    ),
                    "complete_call_samples_us": (
                        list(candidate.measurement.complete_call_samples_us)
                        if candidate.measurement is not None
                        else []
                    ),
                    "resources": (
                        _resource_report(candidate.measurement.resources)
                        if candidate.measurement is not None
                        else None
                    ),
                }
                for candidate in self.candidates
            ],
        }


def _resource_report(resources: Any) -> Any:
    if resources is None:
        return None
    if isinstance(resources, dict):
        return resources
    return {
        name: getattr(resources, name)
        for name in (
            "private_state_per_thread",
            "static_scratch_bytes",
            "dynamic_scratch_bytes",
            "local_memory_bytes_per_thread",
            "active_blocks_per_unit",
            "max_cooperative_workers",
            "workspace_bytes",
            "peak_live_workspace_bytes",
            "body_variant_count",
            "phase_runner_count",
            "code_bytes",
            "generated_code_bytes",
        )
        if hasattr(resources, name)
    }


def search_plans(
    graph: ComputeGraph,
    target: TargetSpec,
    policy: Any | None = None,
    budget: SearchBudget | int | None = None,
) -> PlanSearchResult:
    from .memory import assign_storage, verify_plan
    from .planner import enumerate_body_selections, region_tile_count
    from .schedule import derive_dependencies, make_phase_schedule

    if budget is None:
        selected_budget = SearchBudget()
    elif isinstance(budget, int):
        if budget < 1:
            raise ValueError("search budget must be positive")
        selected_budget = SearchBudget(max_plans=budget)
    else:
        selected_budget = budget

    selected_policy = policy or SelectionPolicy()
    has_autotuned = bool(getattr(selected_policy, "autotuned_variants", ()))
    use_option_list = (
        has_autotuned
        and selected_budget.evaluator is not None
        and selected_budget.max_compilations > 1
    )
    selections = enumerate_body_selections(
        graph,
        target,
        selected_policy,
        max_plans=1 if use_option_list else selected_budget.max_plans,
    )
    if (
        selected_budget.evaluator is not None
        and selected_budget.max_compilations > 1
        and has_autotuned
    ):
        selections = (
            *selections,
            *_option_list_selections(graph, target, selected_policy),
        )
    unique_selections: list[BodySelectionPlan] = []
    seen_selections: set[tuple[Any, ...]] = set()
    for selection in selections:
        identity = (
            tuple((selected.region_id, selected.body.name) for selected in selection.selections),
            selection.target_options,
        )
        if identity in seen_selections:
            continue
        seen_selections.add(identity)
        unique_selections.append(selection)
    selections = tuple(unique_selections)

    rejections = tuple(
        dict.fromkeys(rejection for selection in selections for rejection in selection.rejections)
    )
    candidates: list[PlanCandidate] = []
    seen_plans: set[tuple[Any, ...]] = set()
    legal_plan_count = 0
    started = monotonic()
    exhausted = False

    worker_variants: list[tuple[BodySelectionPlan, tuple[int, ...]]] = []
    backend = backend_for_target(target)
    for selection in selections:
        projected_leaf_memory = backend.projected_leaf_memory_bytes(selection)
        if target.leaf_capacity_bytes and projected_leaf_memory > target.leaf_capacity_bytes:
            candidates.append(
                PlanCandidate(
                    None,
                    0,
                    _selection_description(selection, 0),
                    "rejected",
                    (
                        f"projected on-chip memory {projected_leaf_memory} bytes "
                        f"exceeds {target.leaf_capacity_bytes}"
                    ),
                )
            )
            continue
        try:
            maximum_work = max(
                (region_tile_count(selected) for selected in selection.selections), default=0
            )
            active_workers = min(
                (
                    selected.resources.maximum_active_workers or 1
                    for selected in selection.selections
                ),
                default=1,
            )
            default_workers = min(
                maximum_work or 1,
                target.worker_count * active_workers,
            )
            worker_counts = {default_workers}
            if selected_budget.max_plans > 1:
                if default_workers >= 2:
                    worker_counts.add(max(1, default_workers // 2))
                if default_workers >= 4:
                    worker_counts.add(max(1, default_workers // 4))
        except Exception as error:  # noqa: BLE001  # Preserve diagnostic/fallback boundary.
            candidates.append(
                PlanCandidate(
                    None,
                    0,
                    _selection_description(selection, 0),
                    "rejected",
                    f"tile enumeration failed: {error}",
                )
            )
            continue

        counts = tuple(sorted(worker_counts, reverse=selected_policy.mode != "decode"))
        if selected_policy.table_launch or min(
            selected_budget.max_plans, selected_budget.max_compilations
        ) < len(counts):
            counts = (default_workers,) + tuple(
                count for count in counts if count != default_workers
            )
        worker_variants.append((selection, counts))

    worker_search_selections = max(1, selected_budget.max_compilations // 3)
    if selected_policy.autotuned_variants:
        search_variants = [(selection, counts[0]) for selection, counts in worker_variants]
        for selection, counts in worker_variants[:worker_search_selections]:
            search_variants.extend((selection, worker_count) for worker_count in counts[1:])
    else:
        search_variants = []
        for selection, counts in worker_variants[:worker_search_selections]:
            search_variants.extend((selection, worker_count) for worker_count in counts)
        for selection, counts in worker_variants[worker_search_selections:]:
            search_variants.append((selection, counts[0]))

    for selection, worker_count in search_variants:
        if legal_plan_count >= selected_budget.max_plans:
            exhausted = True
            break
        identity = (
            _selection_description(selection, worker_count),
            tuple(selected.body.name for selected in selection.selections),
            selection.target_options,
        )
        if identity in seen_plans:
            continue
        seen_plans.add(identity)
        description = _selection_description(selection, worker_count)
        try:
            dependencies = derive_dependencies(selection)
            schedule = make_phase_schedule(
                selection,
                dependencies,
                worker_count=worker_count,
                fold_small_intervals=selected_policy.table_launch,
                device=selected_policy.device,
            )
            plan = assign_storage(schedule)
            # Run target execution planning ONCE per candidate plan.
            plan = backend.plan_target_execution(
                plan,
                selected_policy.device,
                kv_valid_length=selected_policy.kv_valid_length,
            )
            verify_plan(plan)
            projected_leaf_memory = backend.projected_leaf_memory_bytes(plan)
            if target.leaf_capacity_bytes and projected_leaf_memory > target.leaf_capacity_bytes:
                candidates.append(
                    PlanCandidate(
                        plan,
                        worker_count,
                        description,
                        "rejected",
                        (
                            f"projected on-chip memory {projected_leaf_memory} bytes "
                            f"exceeds {target.leaf_capacity_bytes}"
                        ),
                    )
                )
                continue
        except Exception as error:  # noqa: BLE001  # Preserve diagnostic/fallback boundary.
            candidates.append(
                PlanCandidate(
                    None,
                    worker_count,
                    description,
                    "rejected",
                    f"invalid complete plan: {error}",
                )
            )
            continue
        candidates.append(PlanCandidate(plan, worker_count, description, "unmeasured"))
        legal_plan_count += 1

    if selected_policy.device is not None and not has_autotuned:
        candidates = _rank_by_estimate(candidates)

    compiled_count = 0
    for index, candidate in enumerate(candidates):
        if candidate.status != "unmeasured":
            continue
        if compiled_count >= selected_budget.max_compilations:
            candidates[index] = PlanCandidate(
                candidate.plan,
                candidate.worker_count,
                candidate.description,
                "unmeasured",
                "compilation budget exhausted",
            )
            exhausted = True
            continue
        if (
            selected_budget.deadline_seconds is not None
            and monotonic() - started >= selected_budget.deadline_seconds
        ):
            candidates[index] = PlanCandidate(
                candidate.plan,
                candidate.worker_count,
                candidate.description,
                "unmeasured",
                "search deadline reached",
            )
            exhausted = True
            continue
        if selected_budget.evaluator is None:
            candidates[index] = PlanCandidate(
                candidate.plan,
                candidate.worker_count,
                candidate.description,
                "unmeasured",
                "no plan evaluator was provided",
            )
            continue

        compiled_count += 1
        assert candidate.plan is not None
        try:
            measurement = selected_budget.evaluator(candidate.plan, selected_budget)
        except Exception as error:  # noqa: BLE001  # Preserve diagnostic/fallback boundary.
            measurement = PlanMeasurement(error=f"evaluator failed: {error}")
        status = (
            "measured"
            if measurement.correct and measurement.median_complete_call_us is not None
            else "rejected"
        )
        reason = None
        if status == "rejected":
            reason = measurement.error or "candidate failed correctness or timing"
        candidates[index] = PlanCandidate(
            candidate.plan,
            candidate.worker_count,
            candidate.description,
            status,
            reason,
            measurement,
        )

    measured = tuple(
        candidate
        for candidate in candidates
        if candidate.status == "measured" and candidate.measurement is not None
    )
    selected = None
    if measured:
        fastest = min(_measurement_rank(candidate.measurement) for candidate in measured)
        close = [
            candidate
            for candidate in measured
            if _measurement_rank(candidate.measurement) <= fastest * (1 + _TIE_TOLERANCE)
        ]
        selected = min(
            close,
            key=lambda candidate: (
                len(candidate.plan.phases) if candidate.plan is not None else float("inf"),
                _measurement_rank(candidate.measurement),
            ),
        )
    return PlanSearchResult(
        None if selected is None else selected.plan,
        None if selected is None or selected.measurement is None else selected.measurement.compiled,
        tuple(candidates),
        rejections,
        exhausted,
        None if selected is None else selected.description,
    )


def _option_list_selections(
    graph: ComputeGraph, target: TargetSpec, policy: Any
) -> tuple[BodySelectionPlan, ...]:
    """Selections built from empirically ranked ``policy.autotuned_variants``."""
    from .planner import enumerate_body_selections

    return tuple(
        selection
        for options in policy.autotuned_variants
        for selection in enumerate_body_selections(
            graph,
            target,
            replace(policy, target_options=options, autotuned_variants=()),
            max_plans=1,
        )
    )


def _rank_by_estimate(candidates: list[PlanCandidate]) -> list[PlanCandidate]:
    """Legal plans in the order the target backend's cost model ranks them."""

    def seconds(candidate: PlanCandidate) -> float:
        mapping = candidate.plan.mapping if candidate.plan is not None else None
        if candidate.status != "unmeasured" or mapping is None:
            return float("inf")
        estimate = mapping.estimate
        if not isinstance(estimate, PlanEstimate):
            return float("inf")
        return estimate.total_s

    legal = [candidate for candidate in candidates if seconds(candidate) != float("inf")]
    if len(legal) < 2:
        return candidates
    margin = backend_for_target(
        legal[0].plan.target if legal[0].plan is not None else None
    ).estimate_margin()
    default = legal[0]
    ranked = sorted(legal[1:], key=seconds)
    if seconds(ranked[0]) < seconds(default) * (1.0 - margin):
        ranked = sorted(legal, key=seconds)
    else:
        ranked = [default, *ranked]
    chosen = {id(candidate) for candidate in legal}
    return ranked + [candidate for candidate in candidates if id(candidate) not in chosen]


def _selection_description(selection: BodySelectionPlan, worker_count: int) -> str:
    bodies = ",".join(
        f"{selected.region_id}:{selected.body.provider}/{selected.body.name}"
        for selected in selection.selections
    )
    return f"workers={worker_count};bodies={bodies}"


# Relative timing difference treated as measurement noise when ranking plans.
_TIE_TOLERANCE = 0.05


def _measurement_rank(measurement: PlanMeasurement | None) -> float:
    if measurement is None:
        return float("inf")
    if measurement.median_isolated_launch_us is not None:
        return measurement.median_isolated_launch_us
    if measurement.median_device_event_span_us is not None:
        return measurement.median_device_event_span_us
    if measurement.median_complete_call_us is not None:
        return measurement.median_complete_call_us
    return float("inf")
