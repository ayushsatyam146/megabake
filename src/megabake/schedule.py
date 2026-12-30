"""Target-agnostic dependency derivation, barrier-level scheduling, worker
recompute folding, and counted producer/consumer overlap."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from math import prod
from typing import Any

from .backends.interface import (
    BodyConfig,
    DeviceProfile,
    ParticipantContract,
    TargetTuningOptions,
)
from .graph import ComputeGraph, op_written_values, storage_roots
from .ir import RegionProgram, TensorProgram, reduced_row_axes
from .plan import (
    BodySelectionPlan,
    ResourceRequirements,
    SelectedBody,
    WeakMemoCache,
)
from .planner import region_tile_count, topological_sort_ids
from .safety import barrier_intervals


class InvalidSchedule(ValueError):
    pass


class DependencyKind(StrEnum):
    PRODUCER_TO_CONSUMER = "producer_to_consumer"
    READ_AFTER_WRITE = "read_after_write"
    WRITE_AFTER_READ = "write_after_read"
    WRITE_AFTER_WRITE = "write_after_write"


@dataclass(frozen=True)
class RegionDependency:
    producer_region_id: str
    consumer_region_id: str
    value_id: str
    kind: DependencyKind
    reason: str = ""


@dataclass(frozen=True)
class PrerequisiteSet:
    region_id: str
    prerequisites: tuple[str, ...]


@dataclass(frozen=True)
class DependencyPlan:
    dependencies: tuple[RegionDependency, ...]
    prerequisite_sets: tuple[PrerequisiteSet, ...]
    _prereq_map: dict[str, frozenset[str]] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_prereq_map",
            {record.region_id: frozenset(record.prerequisites) for record in self.prerequisite_sets},
        )

    def prerequisites_for(self, region_id: str) -> frozenset[str]:
        prereqs = self._prereq_map.get(region_id)
        if prereqs is None:
            raise InvalidSchedule(f"region {region_id} has no prerequisite set")
        return prereqs


@dataclass(frozen=True)
class PhaseBarrier:
    id: str
    participating_workers: tuple[int, ...]
    kind: str = "global"


@dataclass(frozen=True)
class ScheduledPhase:
    index: int
    region_id: str
    body: BodyConfig
    participants: ParticipantContract
    resources: ResourceRequirements
    work_item_count: int
    dependencies: tuple[str, ...]
    barrier: PhaseBarrier | None = None
    # Prerequisites running earlier in the same barrier interval via counted wait.
    counted: tuple[str, ...] = ()
    # Every worker runs all of this phase's work items before the remaining
    # phases of its barrier interval.
    recompute: bool = False


@dataclass(frozen=True)
class PhaseSchedule:
    phases: tuple[ScheduledPhase, ...]
    worker_count: int
    prerequisite_sets: tuple[PrerequisiteSet, ...]
    selection: BodySelectionPlan | None = None
    dependency_plan: DependencyPlan | None = None
    _prereq_map: dict[str, frozenset[str]] = field(
        init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_prereq_map",
            {record.region_id: frozenset(record.prerequisites) for record in self.prerequisite_sets},
        )

    @property
    def region_ids(self) -> tuple[str, ...]:
        return tuple(phase.region_id for phase in self.phases)

    @property
    def barriers(self) -> tuple[PhaseBarrier, ...]:
        return tuple(phase.barrier for phase in self.phases if phase.barrier)

    def prerequisites_for(self, region_id: str) -> frozenset[str]:
        prereqs = self._prereq_map.get(region_id)
        if prereqs is None:
            raise InvalidSchedule(f"region {region_id} has no prerequisite set")
        return prereqs


_DEPENDENCY_CACHE = WeakMemoCache()


def worker_rounds(program: RegionProgram, threads: int, elements_per_thread: int) -> int:
    """Rounds of dependent memory latency one worker spends running every
    tile of a map or reduction program alone."""
    elements = prod(program.store.shape) if program.store.shape else 1
    if program.family != "reduction":
        step = max(1, threads * max(1, elements_per_thread))
        return -(-elements // step)
    output_domains = [
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    ]
    reduced_axes = reduced_row_axes(program) if isinstance(program, TensorProgram) else None
    row_domains = [
        domain for domain in output_domains if reduced_axes is None or domain.axis in reduced_axes
    ]
    if len(row_domains) == len(output_domains):
        return elements
    return prod(domain.size for domain in row_domains)


def derive_dependencies(selection: BodySelectionPlan) -> DependencyPlan:
    """Dependencies of ``selection``'s regions; memoized weakly per selection."""
    hit, cached = _DEPENDENCY_CACHE.get(selection)
    if hit:
        return cached
    result = _derive_dependencies(selection)
    _DEPENDENCY_CACHE.put(selection, None, result)
    return result


def _derive_dependencies(selection: BodySelectionPlan) -> DependencyPlan:
    if not selection.report.complete:
        raise InvalidSchedule("cannot schedule a plan with unsupported regions")
    if selection.graph is None:
        raise InvalidSchedule("body selection is missing its source graph")

    graph_values = selection.graph.values
    selected_by_region = {selected.region_id: selected for selected in selection.selections}
    dependencies: list[RegionDependency] = []

    for consumer in selection.selections:
        for producer_region_id in consumer.dependencies:
            producer = selected_by_region.get(producer_region_id)
            if producer is None:
                continue
            produced: set[str] = set()
            for output_id in producer.outputs:
                produced.add(output_id)
                produced.update(storage_roots(graph_values, output_id))
            for value_id in consumer.inputs:
                aliases = {value_id, *storage_roots(graph_values, value_id)}
                if not aliases.intersection(produced):
                    continue
                dependencies.append(
                    RegionDependency(
                        producer_region_id,
                        consumer.region_id,
                        value_id,
                        DependencyKind.PRODUCER_TO_CONSUMER,
                    )
                )

    dependencies.extend(_storage_order_dependencies(selection, dependencies))
    plan = _dependency_plan(tuple(dependencies), selected_by_region)
    _topological_order(selection.selections, plan)
    return plan


def make_phase_schedule(
    selection: BodySelectionPlan,
    dependencies: DependencyPlan,
    *,
    worker_count: int | None = None,
    fold_small_intervals: bool = False,
    device: Any = None,
) -> PhaseSchedule:
    """Build a barrier-minimized phase schedule for ``selection``."""
    if not selection.report.complete:
        raise InvalidSchedule("cannot schedule a plan with unsupported regions")
    if not isinstance(dependencies, DependencyPlan):
        raise InvalidSchedule("dependencies must come from derive_dependencies")

    selected_by_region = {selected.region_id: selected for selected in selection.selections}
    for dependency in dependencies.dependencies:
        if dependency.producer_region_id not in selected_by_region:
            raise InvalidSchedule(
                f"dependency names unscheduled producer {dependency.producer_region_id}"
            )
        if dependency.consumer_region_id not in selected_by_region:
            raise InvalidSchedule(
                f"dependency names unscheduled consumer {dependency.consumer_region_id}"
            )

    order, barrier_after = _level_order(
        _topological_order(selection.selections, dependencies), dependencies, selected_by_region
    )
    recompute: frozenset[str] = frozenset()
    if fold_small_intervals:
        order, barrier_after, recompute = _fold_small_intervals(
            order,
            barrier_after,
            selection,
            selected_by_region,
            worker_count,
            device,
            dependencies=dependencies,
        )
    selection = replace(
        selection, selections=tuple(selected_by_region[region_id] for region_id in order)
    )
    tile_counts = {
        selected.region_id: region_tile_count(selected) for selected in selection.selections
    }
    default_worker_count = _worker_count(selection, tile_counts)
    worker_capacity = (
        selection.target.worker_count
        * min(selected.resources.maximum_active_workers or 1 for selected in selection.selections)
        if selection.target is not None and selection.selections
        else None
    )
    if worker_count is None:
        worker_count = default_worker_count
    elif worker_count < 1:
        raise InvalidSchedule(f"worker count {worker_count} is not positive")
    elif worker_capacity is not None and worker_count > worker_capacity:
        raise InvalidSchedule(f"worker count {worker_count} exceeds capacity {worker_capacity}")

    phases: list[ScheduledPhase] = []
    for phase_index, region_id in enumerate(order):
        selected = selected_by_region[region_id]
        barrier = (
            PhaseBarrier(
                f"phase:{phase_index}:global",
                tuple(range(worker_count)),
            )
            if barrier_after[phase_index]
            else None
        )
        phases.append(
            ScheduledPhase(
                index=phase_index,
                region_id=region_id,
                body=selected.body,
                participants=selected.participants,
                resources=selected.resources,
                work_item_count=tile_counts[region_id],
                dependencies=tuple(sorted(dependencies.prerequisites_for(region_id))),
                barrier=barrier,
                recompute=region_id in recompute,
            )
        )

    phases = _count_gemm_inputs(
        phases,
        dependencies,
        selected_by_region,
        target_options=getattr(selection, "target_options", None),
    )
    return PhaseSchedule(
        tuple(phases),
        worker_count,
        dependencies.prerequisite_sets,
        selection,
        dependencies,
    )


def _count_gemm_inputs(
    phases: list[ScheduledPhase],
    dependencies: DependencyPlan,
    selected_by_region: Mapping[str, SelectedBody],
    *,
    target_options: Any = None,
) -> list[ScheduledPhase]:
    """Drop the barrier in front of a B=1 contraction whose only prerequisite
    in the previous interval publishes per-tile counters."""
    phases = list(phases)
    intervals = barrier_intervals(phases)
    if len(intervals) < 2:
        return phases
    deps_by_consumer_value: dict[tuple[str, str], list[RegionDependency]] = {}
    for dependency in dependencies.dependencies:
        deps_by_consumer_value.setdefault(
            (dependency.consumer_region_id, dependency.value_id), []
        ).append(dependency)

    active_start = intervals[0].start_pos
    for iv in intervals[1:]:
        index = iv.start_pos
        phase = phases[index]
        producer_region = _counted_source(
            phase,
            dependencies,
            selected_by_region,
            deps_by_consumer_value=deps_by_consumer_value,
        )
        if producer_region is None or (
            isinstance(target_options, TargetTuningOptions)
            and target_options.prefers_counted_barrier(
                selected_by_region[producer_region], selected_by_region[phase.region_id]
            )
        ):
            active_start = index
            continue
        interval = {item.region_id: item for item in phases[active_start:index]}
        needed = dependencies.prerequisites_for(phase.region_id) & set(interval)
        sibling_has_dep = any(
            bool(dependencies.prerequisites_for(phases[sib_idx].region_id) & set(interval))
            for sib_idx in range(index + 1, iv.end_pos + 1)
        )
        if (
            needed == {producer_region}
            and not sibling_has_dep
            and not interval[producer_region].recompute
            and not interval[producer_region].counted
        ):
            phases[index - 1] = replace(phases[index - 1], barrier=None)
            phases[index] = replace(phase, counted=(producer_region,))
        else:
            active_start = index
    return phases


def _counted_source(
    phase: ScheduledPhase,
    dependencies: DependencyPlan,
    selected_by_region: Mapping[str, SelectedBody] | None,
    *,
    deps_by_consumer_value: Mapping[tuple[str, str], Sequence[RegionDependency]] | None = None,
) -> str | None:
    """The region whose counters ``phase`` can wait on instead of a barrier."""
    if selected_by_region is None or phase.recompute:
        return None
    sync = phase.body.sync
    if not sync.supports_counted_wait or sync.wait_mechanism != "self":
        return None
    program = selected_by_region[phase.region_id].program
    if program.family != "contraction" or not program.store.shape:
        return None
    rows = program.store.shape[0]
    if rows != 1:
        return None
    activation = program.loads[0].value_id
    if deps_by_consumer_value is not None:
        sources = deps_by_consumer_value.get((phase.region_id, activation), ())
    else:
        sources = [
            dependency
            for dependency in dependencies.dependencies
            if dependency.consumer_region_id == phase.region_id and dependency.value_id == activation
        ]
    if len(sources) != 1:
        return None
    producer = selected_by_region.get(sources[0].producer_region_id)
    if producer is None:
        return None
    block = producer.body.sync.publish_block_elements
    if block <= 0 or (sync.required_wait_block and block != sync.required_wait_block):
        return None
    reduction = next(
        domain.size for domain in program.iteration_domains if domain.axis in program.reduction_axes
    )
    shape = tuple(producer.program.store.shape)
    if producer.program.family == "contraction":
        if shape != (rows, reduction) or rows > producer.body.tiles.worker_tile_shape[0]:
            return None
    else:
        if prod(shape) != reduction:
            return None
    return sources[0].producer_region_id


def _storage_order_dependencies(
    selection: BodySelectionPlan,
    ssa_dependencies: Sequence[RegionDependency] = (),
) -> tuple[RegionDependency, ...]:
    graph = selection.graph
    assert graph is not None
    unknown_effects = any(
        graph.ops[operation_id].effects.unknown
        for selected in selection.selections
        for operation_id in selected.source_op_ids
    )
    op_order = {op_id: pos for pos, op_id in enumerate(graph.ops)}
    ssa_edge_set = {
        (dep.producer_region_id, dep.consumer_region_id) for dep in ssa_dependencies
    }
    accesses_by_storage: dict[str, list[tuple[int, int, str, bool]]] = {}

    for sel_idx, selected in enumerate(selection.selections):
        region_id = selected.region_id
        op_positions = [op_order[oid] for oid in selected.source_op_ids if oid in op_order]
        min_pos = min(op_positions) if op_positions else len(op_order) + sel_idx
        max_pos = max(op_positions) if op_positions else len(op_order) + sel_idx

        read_pos: dict[str, int] = {}
        write_pos: dict[str, int] = {}
        region_mutates = False

        for oid in selected.source_op_ids:
            operation = graph.ops[oid]
            pos = op_order.get(oid, max_pos)
            for sid in _storage_ids(graph, operation.operands):
                if sid not in read_pos or pos < read_pos[sid]:
                    read_pos[sid] = pos
            if operation.effects.mutates_inputs or operation.effects.may_mutate_inputs:
                region_mutates = True
                for sid in _storage_ids(graph, op_written_values(operation)):
                    if sid not in read_pos or pos < read_pos[sid]:
                        read_pos[sid] = pos
                    if sid not in write_pos or pos > write_pos[sid]:
                        write_pos[sid] = pos

        for sid in _storage_ids(graph, selected.inputs):
            read_pos.setdefault(sid, max_pos)
        source_op_set = set(selected.source_op_ids)
        for value_id in selected.outputs:
            if value_id not in graph.values:
                raise InvalidSchedule(f"body selection references unknown value {value_id}")
            val = graph.values[value_id]
            if not region_mutates and val.storage_relation.aliases:
                continue
            out_pos = (
                op_order[val.producer]
                if val.producer in source_op_set and val.producer in op_order
                else max_pos
            )
            for sid in _storage_ids(graph, (value_id,)):
                write_pos.setdefault(sid, out_pos)
        if unknown_effects:
            read_pos.setdefault("unknown:global-storage", min_pos)
            write_pos.setdefault("unknown:global-storage", max_pos)

        for sid, pos in read_pos.items():
            accesses_by_storage.setdefault(sid, []).append((pos, sel_idx, region_id, False))
        for sid, pos in write_pos.items():
            accesses_by_storage.setdefault(sid, []).append((pos, sel_idx, region_id, True))

    waw: dict[tuple[str, str], set[str]] = {}
    war: dict[tuple[str, str], set[str]] = {}
    raw: dict[tuple[str, str], set[str]] = {}

    for sid, accesses in accesses_by_storage.items():
        if len(accesses) < 2:
            continue
        accesses.sort(key=lambda item: (item[0], item[1], 1 if item[3] else 0))
        earlier_writers: list[str] = []
        earlier_readers: list[str] = []
        for _pos, _sel_idx, region_id, is_write in accesses:
            if is_write:
                for earlier_id in earlier_writers:
                    if earlier_id != region_id:
                        waw.setdefault((earlier_id, region_id), set()).add(sid)
                for earlier_id in earlier_readers:
                    if earlier_id != region_id and (region_id, earlier_id) not in ssa_edge_set:
                        war.setdefault((earlier_id, region_id), set()).add(sid)
                earlier_writers.append(region_id)
            else:
                for earlier_id in earlier_writers:
                    if earlier_id != region_id and (earlier_id, region_id) not in ssa_edge_set:
                        raw.setdefault((earlier_id, region_id), set()).add(sid)
                earlier_readers.append(region_id)

    dependencies: list[RegionDependency] = []
    for pair in sorted(waw.keys() | war.keys() | raw.keys()):
        earlier_id, current_id = pair
        if pair in waw:
            dependencies.append(
                RegionDependency(
                    earlier_id,
                    current_id,
                    ",".join(sorted(waw[pair])),
                    DependencyKind.WRITE_AFTER_WRITE,
                    "regions write the same storage",
                )
            )
        if pair in war:
            dependencies.append(
                RegionDependency(
                    earlier_id,
                    current_id,
                    ",".join(sorted(war[pair])),
                    DependencyKind.WRITE_AFTER_READ,
                    "later write overlaps an earlier read",
                )
            )
        if pair in raw:
            dependencies.append(
                RegionDependency(
                    earlier_id,
                    current_id,
                    ",".join(sorted(raw[pair])),
                    DependencyKind.READ_AFTER_WRITE,
                    "later read observes an earlier write to the same storage",
                )
            )
    return tuple(dependencies)


def _storage_ids(graph: ComputeGraph, value_ids: Sequence[str]) -> frozenset[str]:
    result: set[str] = set()
    for value_id in value_ids:
        val = graph.values.get(value_id)
        if val is None:
            raise InvalidSchedule(f"body selection references unknown value {value_id}")
        result.update(storage_roots(graph.values, value_id))
        if val.storage_relation.unknown or val.storage_relation.storage_id is None:
            result.add(f"unknown:{value_id}")
    return frozenset(result)


def _dependency_plan(
    dependencies: tuple[RegionDependency, ...],
    selected_by_region: Mapping[str, SelectedBody],
) -> DependencyPlan:
    prerequisites: dict[str, set[str]] = {region_id: set() for region_id in selected_by_region}
    for dependency in dependencies:
        if dependency.producer_region_id == dependency.consumer_region_id:
            raise InvalidSchedule(f"region {dependency.producer_region_id} depends on itself")
        if dependency.producer_region_id not in selected_by_region:
            raise InvalidSchedule(
                f"dependency names unscheduled producer {dependency.producer_region_id}"
            )
        if dependency.consumer_region_id not in selected_by_region:
            raise InvalidSchedule(
                f"dependency names unscheduled consumer {dependency.consumer_region_id}"
            )
        prerequisites[dependency.consumer_region_id].add(dependency.producer_region_id)
    return DependencyPlan(
        dependencies,
        tuple(
            PrerequisiteSet(region_id, tuple(sorted(values)))
            for region_id, values in prerequisites.items()
        ),
    )


def _level_order(
    order: tuple[str, ...],
    dependencies: DependencyPlan,
    selected_by_region: Mapping[str, SelectedBody] | None = None,
) -> tuple[tuple[str, ...], tuple[bool, ...]]:
    """Group regions by dependency level and place one barrier per level."""
    position = {region_id: index for index, region_id in enumerate(order)}
    prerequisites: dict[str, set[str]] = {region_id: set() for region_id in order}
    consumers: dict[str, set[str]] = {region_id: set() for region_id in order}
    for dependency in dependencies.dependencies:
        prerequisites[dependency.consumer_region_id].add(dependency.producer_region_id)
        consumers[dependency.producer_region_id].add(dependency.consumer_region_id)
    level: dict[str, int] = {}
    for region_id in order:
        level[region_id] = 1 + max(
            (level[producer] for producer in prerequisites[region_id]), default=-1
        )
    sink_state_writes: set[str] = set()
    if selected_by_region is not None and level:
        max_level = max(level.values())
        for region_id in order:
            if consumers[region_id]:
                continue
            selected = selected_by_region.get(region_id)
            if (
                selected is not None
                and not selected.program.store.owns_storage
                and selected.program.family == "elementwise"
            ):
                level[region_id] = max(level[region_id], max_level)
                sink_state_writes.add(region_id)
    leveled = tuple(
        sorted(
            order,
            key=lambda region_id: (
                level[region_id],
                region_id in sink_state_writes,
                position[region_id],
            ),
        )
    )
    barrier_after = tuple(
        index + 1 < len(leveled) and level[leveled[index]] != level[leveled[index + 1]]
        for index in range(len(leveled))
    )
    return leveled, barrier_after


def _topological_order(
    selections: tuple[SelectedBody, ...], dependencies: DependencyPlan
) -> tuple[str, ...]:
    ids = tuple(selected.region_id for selected in selections)
    known = set(ids)
    edges: list[tuple[str, str]] = []
    for dependency in dependencies.dependencies:
        producer = dependency.producer_region_id
        consumer = dependency.consumer_region_id
        if producer not in known or consumer not in known:
            raise InvalidSchedule("dependency references an unscheduled region")
        edges.append((producer, consumer))
    try:
        return topological_sort_ids(ids, edges)
    except ValueError as error:
        raise InvalidSchedule("body dependencies contain a cycle") from error


def _worker_count(selection: BodySelectionPlan, tile_counts: Mapping[str, int]) -> int:
    maximum_work = max(tile_counts.values(), default=0)
    if maximum_work == 0:
        return 1
    if selection.target is None:
        return maximum_work
    active_workers = min(
        selected.resources.maximum_active_workers or 1 for selected in selection.selections
    )
    return min(maximum_work, selection.target.worker_count * active_workers)


_FOLD_FAMILIES = frozenset({"elementwise", "copy", "reduction", "gather", "concat"})
_FOLD_MAX_ROUNDS_PER_PHASE = 8
_FOLD_MAX_ROUNDS = 24
_FOLD_MAX_PHASES = 12


def _fold_small_intervals(
    order: tuple[str, ...],
    barrier_after: tuple[bool, ...],
    selection: BodySelectionPlan,
    selected_by_region: Mapping[str, SelectedBody],
    worker_count: int | None = None,
    device: Any = None,
    dependencies: DependencyPlan | None = None,
) -> tuple[tuple[str, ...], tuple[bool, ...], frozenset[str]]:
    """Fold runs of small map/reduction barrier intervals into the next
    interval as per-worker recompute phases when sync overhead is nonzero."""
    if isinstance(device, DeviceProfile) and device.sync_overhead_s(worker_count) <= 0.0:
        return order, barrier_after, frozenset()
    graph = selection.graph
    default_threads = (
        selection.target.max_threads_per_worker if selection.target is not None else 1
    )
    threads = max(
        (selected.participants.participating_threads for selected in selection.selections),
        default=max(1, default_threads),
    )
    prerequisites: dict[str, set[str]] = {region_id: set() for region_id in order}
    if dependencies is not None:
        for dep in dependencies.dependencies:
            if dep.consumer_region_id in prerequisites:
                prerequisites[dep.consumer_region_id].add(dep.producer_region_id)

    def rounds(region_id: str) -> int | None:
        selected = selected_by_region[region_id]
        program = selected.program
        if (
            not selected.body.recompute.allow_worker_recompute
            or selected.body.tiles.reduction_splits > 1
            or program.family not in _FOLD_FAMILIES
            or program.absorbed_scatters
            or not program.store.owns_storage
        ):
            return None
        count = worker_rounds(program, threads, selected.body.recompute.elements_per_thread)
        return count if count <= _FOLD_MAX_ROUNDS_PER_PHASE else None

    def storage(region_ids: Sequence[str], *, writes: bool) -> frozenset[str]:
        values: list[str] = []
        for region_id in region_ids:
            selected = selected_by_region[region_id]
            values.extend(selected.outputs)
            if not writes:
                values.extend(selected.inputs)
            else:
                values.extend(
                    scatter.target_value_id for scatter in selected.program.absorbed_scatters
                )
                values.extend(
                    target_id for _, target_id in selected.program.inplace_targets
                )
                if graph is not None and not selected.program.absorbed_scatters:
                    for op_id in selected.source_op_ids:
                        op = graph.ops.get(op_id)
                        if op is not None and (
                            op.effects.mutates_inputs or op.effects.may_mutate_inputs
                        ):
                            values.extend(op_written_values(op))
        return _storage_ids(graph, values) if graph is not None else frozenset()

    intervals: list[list[str]] = [[]]
    for region_id, barrier in zip(order, barrier_after, strict=True):
        intervals[-1].append(region_id)
        if barrier:
            intervals.append([])
    if not intervals[-1]:
        intervals.pop()

    result: list[list[str]] = []
    folded: set[str] = set()
    pending: list[list[str]] = []
    pending_rounds = 0
    done_regions: set[str] = set()

    def flush() -> None:
        nonlocal pending_rounds
        for group in pending:
            result.append(group)
            done_regions.update(group)
        pending.clear()
        pending_rounds = 0

    idx = 0
    while idx < len(intervals):
        interval = intervals[idx]
        costs = [rounds(region_id) for region_id in interval]
        if all(cost is not None for cost in costs):
            interval_cost = sum(c for c in costs if c is not None)
            if (
                pending_rounds + interval_cost > _FOLD_MAX_ROUNDS
                or sum(len(group) for group in pending) + len(interval) > _FOLD_MAX_PHASES
            ):
                flush()
            if (
                pending_rounds + interval_cost <= _FOLD_MAX_ROUNDS
                and sum(len(group) for group in pending) + len(interval) <= _FOLD_MAX_PHASES
            ):
                pending.append(interval)
                pending_rounds += interval_cost
            else:
                result.append(interval)
                done_regions.update(interval)
            idx += 1
            continue

        prologue: list[str] = []
        prologue_rounds = 0
        if pending:
            run = [region_id for group in pending for region_id in group]
            receiver_writes = storage(interval, writes=True)
            if receiver_writes & (storage(run, writes=False) | storage(run, writes=True)):
                flush()
            else:
                folded.update(run)
                prologue = list(run)
                prologue_rounds = pending_rounds
                pending.clear()
                pending_rounds = 0

        heavy = list(interval)
        if dependencies is not None:
            available = done_regions | set(prologue)
            side_small: list[str] = []
            side_costs: list[int] = []
            remaining_heavy: list[str] = []
            for region_id, cost in zip(interval, costs, strict=True):
                if (
                    cost is not None
                    and prerequisites[region_id] <= available
                    and not any(region_id in prerequisites[other] for other in interval)
                ):
                    side_small.append(region_id)
                    side_costs.append(cost)
                else:
                    remaining_heavy.append(region_id)
            if side_small and remaining_heavy:
                heavy_writes = storage(remaining_heavy, writes=True)
                heavy_reads = storage(remaining_heavy, writes=False)
                side_writes = storage(side_small, writes=True)
                side_reads = storage(side_small, writes=False)
                if (
                    prologue_rounds + sum(side_costs) <= _FOLD_MAX_ROUNDS
                    and len(prologue) + len(side_small) <= _FOLD_MAX_PHASES
                    and not (heavy_writes & (side_reads | side_writes))
                    and not (side_writes & heavy_reads)
                ):
                    folded.update(side_small)
                    prologue.extend(side_small)
                    prologue_rounds += sum(side_costs)
                    heavy = remaining_heavy
                    available = done_regions | set(prologue)
                    while idx + 1 < len(intervals):
                        nxt = intervals[idx + 1]
                        nxt_costs = [rounds(r) for r in nxt]
                        if not all(c is not None for c in nxt_costs):
                            break
                        if not all(prerequisites[r] <= available for r in nxt):
                            break
                        nxt_round_sum = sum(c for c in nxt_costs if c is not None)
                        if (
                            prologue_rounds + nxt_round_sum > _FOLD_MAX_ROUNDS
                            or len(prologue) + len(nxt) > _FOLD_MAX_PHASES
                        ):
                            break
                        nxt_writes = storage(nxt, writes=True)
                        nxt_reads = storage(nxt, writes=False)
                        if (heavy_writes & (nxt_reads | nxt_writes)) or (
                            nxt_writes & heavy_reads
                        ):
                            break
                        folded.update(nxt)
                        prologue.extend(nxt)
                        prologue_rounds += nxt_round_sum
                        available.update(nxt)
                        idx += 1

        combined = prologue + heavy
        result.append(combined)
        done_regions.update(combined)
        idx += 1
    flush()

    new_order = tuple(region_id for interval in result for region_id in interval)
    new_barriers = tuple(
        position + 1 == len(interval) and index + 1 < len(result)
        for index, interval in enumerate(result)
        for position in range(len(interval))
    )
    return new_order, new_barriers, frozenset(folded)
