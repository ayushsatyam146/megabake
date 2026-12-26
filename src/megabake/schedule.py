from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from .bodies.interface import BodyConfig, ParticipantContract, SyncEdge
from .graph import ComputeGraph
from .ir import worker_rounds
from .plan import (
    BodySelectionPlan,
    ResourceRequirements,
    SelectedBody,
)
from .planner import region_tile_count


class InvalidSchedule(ValueError):
    pass


class DependencyKind(StrEnum):
    PRODUCER_TO_CONSUMER = "producer_to_consumer"
    WRITE_AFTER_READ = "write_after_read"
    WRITE_AFTER_WRITE = "write_after_write"


@dataclass(frozen=True)
class RegionDependency:
    producer_region_id: str
    consumer_region_id: str
    value_id: str
    kind: DependencyKind
    conservative: bool = False
    reason: str = ""


@dataclass(frozen=True)
class PrerequisiteSet:
    region_id: str
    prerequisites: tuple[str, ...]


@dataclass(frozen=True)
class DependencyPlan:
    dependencies: tuple[RegionDependency, ...]
    prerequisite_sets: tuple[PrerequisiteSet, ...]

    @property
    def conservative(self) -> bool:
        return any(dependency.conservative for dependency in self.dependencies)

    def prerequisites_for(self, region_id: str) -> frozenset[str]:
        for record in self.prerequisite_sets:
            if record.region_id == region_id:
                return frozenset(record.prerequisites)
        raise InvalidSchedule(f"region {region_id} has no prerequisite set")


@dataclass(frozen=True)
class PhaseBarrier:
    id: str
    participating_workers: tuple[int, ...]
    kind: str = "grid"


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
    # Prerequisites that run earlier in this phase's own barrier interval: the
    # producer publishes a counter per output tile and this phase waits on
    # the tiles it reads (see _count_gemm_inputs).
    counted: tuple[str, ...] = ()
    # Every worker runs all of this phase's work items before the other
    # phases of its barrier interval, which may then depend on it. Small
    # producers fold into the interval of their consumers this way instead
    # of costing a barrier interval of their own (see _fold_small_intervals).
    recompute: bool = False


@dataclass(frozen=True)
class PhaseSchedule:
    phases: tuple[ScheduledPhase, ...]
    worker_count: int
    prerequisite_sets: tuple[PrerequisiteSet, ...]
    selection: BodySelectionPlan | None = None
    dependency_plan: DependencyPlan | None = None

    @property
    def region_ids(self) -> tuple[str, ...]:
        return tuple(phase.region_id for phase in self.phases)

    @property
    def barriers(self) -> tuple[PhaseBarrier, ...]:
        return tuple(phase.barrier for phase in self.phases if phase.barrier)

    def prerequisites_for(self, region_id: str) -> frozenset[str]:
        for record in self.prerequisite_sets:
            if record.region_id == region_id:
                return frozenset(record.prerequisites)
        raise InvalidSchedule(f"region {region_id} has no prerequisite set")


def derive_dependencies(selection: BodySelectionPlan) -> DependencyPlan:
    """Dependencies of ``selection``'s regions; computed once per selection
    object, since plan search derives them for every worker count."""
    cached = _DEPENDENCY_CACHE.get(id(selection))
    if cached is not None and cached[0] is selection:
        return cached[1]
    result = _derive_dependencies(selection)
    if len(_DEPENDENCY_CACHE) >= 8:
        _DEPENDENCY_CACHE.pop(next(iter(_DEPENDENCY_CACHE)))
    _DEPENDENCY_CACHE[id(selection)] = (selection, result)
    return result


_DEPENDENCY_CACHE: dict[int, tuple[BodySelectionPlan, DependencyPlan]] = {}


def _derive_dependencies(selection: BodySelectionPlan) -> DependencyPlan:
    if not selection.report.complete:
        raise InvalidSchedule("cannot schedule a plan with unsupported regions")
    if selection.graph is None:
        raise InvalidSchedule("body selection is missing its source graph")

    selected_by_region = {selected.region_id: selected for selected in selection.selections}
    dependencies: list[RegionDependency] = []

    for consumer in selection.selections:
        for producer_region_id in consumer.dependencies:
            producer = selected_by_region.get(producer_region_id)
            if producer is None:
                continue
            # A producer output may itself be a view (SDPA's getitem(..., 0)
            # aliases the tuple result), so match on its storage root too.
            produced = {
                identity
                for output_id in producer.outputs
                for identity in (
                    output_id,
                    selection.graph.values[output_id].storage_relation.storage_id,
                )
                if identity is not None
            }
            for value_id in consumer.inputs:
                aliases = {
                    value_id,
                    *selection.graph.values[value_id].storage_relation.aliases,
                    selection.graph.values[value_id].storage_relation.storage_id,
                }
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

    dependencies.extend(_storage_order_dependencies(selection))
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
    """``device`` (a ``device.DeviceTree``) prices the barriers that
    ``fold_small_intervals`` would save; without one every fold is tried."""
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
            order, barrier_after, selection, selected_by_region, worker_count, device
        )
    # Plans list bodies in phase order.
    selection = replace(
        selection, selections=tuple(selected_by_region[region_id] for region_id in order)
    )
    tile_counts = {
        selected.region_id: region_tile_count(selected) for selected in selection.selections
    }
    default_worker_count = _worker_count(selection, tile_counts)
    worker_capacity = (
        selection.target.worker_count
        * min(selected.resources.maximum_active_blocks or 1 for selected in selection.selections)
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
        folded = region_id in recompute
        barrier = (
            PhaseBarrier(
                f"phase:{phase_index}:grid",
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
                recompute=folded,
            )
        )

    if counted_gemm_enabled() or counted_gemv_enabled():
        phases = _count_gemm_inputs(
            phases,
            dependencies,
            selected_by_region,
            ring=_ring_possible(phases),
            target_options=getattr(selection, "target_options", None),
        )
    return PhaseSchedule(
        tuple(phases),
        worker_count,
        dependencies.prerequisite_sets,
        selection,
        dependencies,
    )


def derive_sync_edges(
    selection: BodySelectionPlan,
    dependencies: DependencyPlan,
) -> tuple[SyncEdge, ...]:
    """Target-agnostic point-to-point dependency edges derived from the DAG.

    Each target backend lowers these edges into its native synchronization
    primitives (CUDA barriers / tile counters / atomic turnstiles, or TPU
    async DMA + hardware semaphores).
    """
    selected_by_region = {selected.region_id: selected for selected in selection.selections}
    edges: list[SyncEdge] = []
    for dep in dependencies.dependencies:
        producer = selected_by_region.get(dep.producer_region_id)
        consumer = selected_by_region.get(dep.consumer_region_id)
        granularity = "state_hazard" if dep.kind != "data" else "full_tensor"
        tile_elements = 0
        if (
            dep.kind == "data"
            and producer is not None
            and consumer is not None
            and producer.body.sync.publish_block_elements > 0
            and consumer.body.sync.supports_counted_wait
        ):
            granularity = "tile_slice"
            tile_elements = producer.body.sync.publish_block_elements
        edges.append(
            SyncEdge(
                producer_region_id=dep.producer_region_id,
                consumer_region_id=dep.consumer_region_id,
                value_id=dep.value_id,
                granularity=granularity,
                tile_elements=tile_elements,
            )
        )
    return tuple(edges)


def counted_gemm_enabled() -> bool:
    """Whether counted GEMM->GEMM hand-offs are permitted by the schedule."""
    return True


def counted_gemv_enabled() -> bool:
    """Whether counted producer->GEMV hand-offs are permitted by the schedule."""
    return True


def counted_batch_enabled() -> bool:
    """Whether multi-row counted GEMM->GEMM hand-offs are permitted."""
    return True


def _ring_possible(phases: list[ScheduledPhase]) -> bool:
    """Whether codegen can give this schedule the producer ring, which
    counted GEMMs wait in (``StagingContract``): no body blocks it and the
    bodies that read from it share one ring. A split-K GEMM blocks it unless
    MEGABAKE_RING_SPLIT takes split GEMMs, and a 128-row swapAB launch
    (prefill) does: the ring's pages hold 16-, 32- or 64-row token tiles.
    Without the ring the GEMMs keep their grid barriers; counting them would
    fail in codegen (seen on 132 SMs, where the planner splits the narrow
    projections). The launch's thread count is checked when it is known
    (planner.kernel_staging_contract)."""
    contracts = [phase.body.staging for phase in phases]
    if any(contract.blocks_producer_ring for contract in contracts):
        return False
    groups = {contract.ring_group for contract in contracts if contract.supports_producer_ring}
    return len(groups) <= 1


def _count_gemm_inputs(
    phases: list[ScheduledPhase],
    dependencies: DependencyPlan,
    selected_by_region,
    *,
    ring: bool = True,
    target_options: Any = None,
) -> list[ScheduledPhase]:
    """Drop the grid barrier in front of a decode contraction whose only
    prerequisite in the previous interval produces its whole activation
    (_counted_source); the consumer then waits on the producer's counters,
    K block by K block, and overlaps the producer's last tiles.

    Consumers: a swapAB GEMM, which waits in the ring's B loader (``ring``),
    and a GEMV, which waits in its own K loop. Producers: an unsplit swapAB
    GEMM (a counter per 64 output columns) and, for GEMVs, split-context
    decode attention (a counter per query head).

    Measured on Llama-3.2-1B decode (2026-11-19, 60 SMs): gate.up -> down as
    GEMMs, 1,529 -> 1,454 us. As GEMVs on a 132-SM H200 (2026-11-23, Nsight
    Systems kernel time, attention -> o and gate.up -> down counted): 1,079
    -> 1,058 us at 16 cached tokens, 1,194 -> 1,180 us at 4,000. Doing the same for decode attention after q/k/v
    (waiting on its heads' tiles) was 1,564 us and was removed. The memory
    planner releases storage at the barrier that closes its last use, so the
    merged interval keeps every buffer it touches distinct."""
    phases = list(phases)
    for index, phase in enumerate(phases):
        if index == 0 or phases[index - 1].barrier is None:
            continue
        producer_region = _counted_source(phase, dependencies, selected_by_region, ring)
        if producer_region is None:
            continue
        if (
            target_options is not None
            and hasattr(target_options, "prefers_counted_barrier")
            and target_options.prefers_counted_barrier(
                selected_by_region[producer_region], selected_by_region[phase.region_id]
            )
        ):
            continue
        # The interval that ends at index - 1 began after the barrier before it.
        start = max(
            (position + 1 for position in range(index - 1) if phases[position].barrier is not None),
            default=0,
        )
        interval = {item.region_id: item for item in phases[start:index]}
        needed = dependencies.prerequisites_for(phase.region_id) & set(interval)
        # A counted phase cannot also publish (codegen keeps one counter mode
        # and base per phase), so a producer that itself waits keeps its barrier.
        if (
            needed == {producer_region}
            and not interval[producer_region].recompute
            and not interval[producer_region].counted
        ):
            phases[index - 1] = replace(phases[index - 1], barrier=None)
            phases[index] = replace(phase, counted=(producer_region,))
    return phases


def _counted_source(
    phase: ScheduledPhase, dependencies, selected_by_region, ring: bool
) -> str | None:
    """The region whose counters ``phase`` can wait on instead of a barrier:
    the single producer of its activation (the program's first load), whose
    output is exactly the K extent the consumer reduces over.

    Both sides say what they can do in their ``BodyConfig.sync``: the
    consumer whether and where it waits (its own K loop, or the producer
    ring's B loader, which needs the kernel to have the ring), the producer
    how many output columns each of its counters covers."""
    if selected_by_region is None or phase.recompute:
        return None
    sync = phase.body.sync
    if not sync.supports_counted_wait:
        # Only bodies that wait on counters qualify; other phases may store
        # 0-dim values (StaticCache's per-layer length counters).
        return None
    program = selected_by_region[phase.region_id].program
    if program.family != "contraction" or not program.store.shape:
        return None
    rows = program.store.shape[0]
    if sync.wait_mechanism == "ring":
        if not (counted_gemm_enabled() and ring and rows <= phase.body.tiles.cta_shape[0]):
            return None
    elif sync.wait_mechanism != "self":
        return None
    if rows != 1 and (sync.wait_mechanism != "ring" or not counted_batch_enabled()):
        return None
    activation = program.loads[0].value_id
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
        # Column tiles: the producer's token tile holds every row, so one
        # counter per block of output columns means the whole block.
        if shape != (rows, reduction) or rows > producer.body.tiles.cta_shape[0]:
            return None
    elif sync.wait_mechanism == "self" and rows == 1:
        # Per-head counters (decode attention -> o_proj): co-schedule o_proj on
        # the CTAs left free by attention so o_proj streams its weights while
        # attention runs and drops the grid barrier between them.
        if _numel(shape) != reduction:
            return None
    else:
        # The ring's B loader reads 64-column tiles of a GEMM output only.
        return None
    return sources[0].producer_region_id


def counter_block(producer) -> int:
    """Consumer K elements one producer counter covers (the producer's
    ``sync.publish_block_elements``): a GEMM output tile (64 columns), a GEMV
    output tile (its rows, a multiple of 4) or one attention head (head_dim)."""
    return producer.body.sync.publish_block_elements


def _decode_attention(program) -> bool:
    """A decode step's attention: one that writes the new key and value rows
    into its K/V buffers itself (absorbed scatters)."""
    return program.family == "attention" and bool(program.absorbed_scatters)


def counted_attention_producer(producer) -> bool:
    """Split-context decode attention with a contiguous row-major output,
    which publishes a counter per query head once its row is final
    (``attention_common.attention_sync_contract``)."""
    return (
        producer.program.family == "attention"
        and producer.body.sync.publish_block_elements > 0
    )


def _numel(shape) -> int:
    count = 1
    for size in shape:
        count *= size
    return count


def _counted_producer(phase: ScheduledPhase) -> bool:
    return _counted_producer_body(phase.body) and not phase.recompute


def _counted_producer_body(body: BodyConfig) -> bool:
    """A body that publishes counters for counted consumers."""
    return body.sync.publish_block_elements > 0


def _storage_order_dependencies(
    selection: BodySelectionPlan,
) -> tuple[RegionDependency, ...]:
    graph = selection.graph
    assert graph is not None
    unknown_effects = any(
        graph.ops[operation_id].effects.get("unknown")
        for selected in selection.selections
        for operation_id in selected.source_op_ids
    )
    reads: dict[str, frozenset[str]] = {}
    writes: dict[str, frozenset[str]] = {}
    for selected in selection.selections:
        reads[selected.region_id] = _storage_ids(graph, selected.inputs)
        writes[selected.region_id] = _storage_ids(graph, selected.outputs)
        for operation_id in selected.source_op_ids:
            operation = graph.ops[operation_id]
            if operation.effects.get("mutates_inputs") and "mutated_operands" in operation.effects:
                mutated = _storage_ids(graph, operation.effects["mutated_operands"])
                reads[selected.region_id] = reads[selected.region_id] | mutated
                writes[selected.region_id] = writes[selected.region_id] | mutated
            elif operation.effects.get("mutates_inputs") or operation.effects.get(
                "may_mutate_inputs"
            ):
                operand_storage = _storage_ids(graph, operation.operands)
                reads[selected.region_id] = reads[selected.region_id] | operand_storage
                writes[selected.region_id] = writes[selected.region_id] | operand_storage
        if unknown_effects:
            reads[selected.region_id] = reads[selected.region_id] | {"unknown:global-storage"}
            writes[selected.region_id] = writes[selected.region_id] | {"unknown:global-storage"}

    dependencies: list[RegionDependency] = []
    selections = selection.selections
    for later_index, later in enumerate(selections[1:], start=1):
        for earlier in selections[:later_index]:
            write_after_write = writes[earlier.region_id] & writes[later.region_id]
            if write_after_write:
                dependencies.append(
                    RegionDependency(
                        earlier.region_id,
                        later.region_id,
                        ",".join(sorted(write_after_write)),
                        DependencyKind.WRITE_AFTER_WRITE,
                        True,
                        "regions write the same storage",
                    )
                )
            write_after_read = writes[later.region_id] & reads[earlier.region_id]
            if write_after_read:
                dependencies.append(
                    RegionDependency(
                        earlier.region_id,
                        later.region_id,
                        ",".join(sorted(write_after_read)),
                        DependencyKind.WRITE_AFTER_READ,
                        True,
                        "later write overlaps an earlier read",
                    )
                )
    return tuple(dependencies)


def _storage_ids(graph: ComputeGraph, value_ids: tuple[str, ...]) -> frozenset[str]:
    storage_ids: set[str] = set()
    for value_id in value_ids:
        if value_id not in graph.values:
            raise InvalidSchedule(f"body selection references unknown value {value_id}")
        relation = graph.values[value_id].storage_relation
        if relation.storage_id is not None:
            storage_ids.add(relation.storage_id)
        storage_ids.update(relation.aliases)
        if relation.unknown or relation.storage_id is None:
            storage_ids.add(f"unknown:{value_id}")
    return frozenset(storage_ids)


def _dependency_plan(
    dependencies: tuple[RegionDependency, ...],
    selected_by_region: Mapping[str, SelectedBody],
) -> DependencyPlan:
    prerequisites = {region_id: set() for region_id in selected_by_region}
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
    """Group regions by dependency level and place one grid barrier per level.

    A region's level is one more than its deepest prerequisite (data, state,
    and storage-order dependencies alike), so regions in one level never
    depend on each other and can share a barrier interval. Within a level the
    topological order is kept. This needs the fewest barriers any phase
    schedule of this graph can have.
    """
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
        # In-place state writes nothing depends on (StaticCache's per-layer
        # ``copy_`` of cumulative_length) would otherwise land at
        # level(attention) + 1 beside o_proj and keep o_proj from counting on
        # the attention's heads. Moving a region nothing depends on to the
        # last level is always legal and adds no barrier.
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
    positions = {selected.region_id: position for position, selected in enumerate(selections)}
    consumers = {region_id: [] for region_id in positions}
    indegree = {region_id: 0 for region_id in positions}
    for dependency in dependencies.dependencies:
        producer = dependency.producer_region_id
        consumer = dependency.consumer_region_id
        if producer not in positions or consumer not in positions:
            raise InvalidSchedule("dependency references an unscheduled region")
        consumers[producer].append(consumer)
        indegree[consumer] += 1

    ready = [positions[region_id] for region_id, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        position = heapq.heappop(ready)
        region_id = selections[position].region_id
        order.append(region_id)
        for consumer in consumers[region_id]:
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                heapq.heappush(ready, positions[consumer])
    if len(order) != len(selections):
        raise InvalidSchedule("body dependencies contain a cycle")
    return tuple(order)


def _worker_count(selection: BodySelectionPlan, tile_counts: Mapping[str, int]) -> int:
    maximum_work = max(tile_counts.values(), default=0)
    if maximum_work == 0:
        return 1
    if selection.target is None:
        return maximum_work
    active_blocks = min(
        selected.resources.maximum_active_blocks or 1 for selected in selection.selections
    )
    return min(maximum_work, selection.target.worker_count * active_blocks)


# Limits on what folds into a later interval: a folded producer runs on every
# worker by itself, so it must be a few rounds of memory latency for one CTA.
_FOLD_FAMILIES = frozenset({"elementwise", "copy", "reduction", "gather", "concat"})
_FOLD_MAX_ROUNDS_PER_PHASE = 2
_FOLD_MAX_ROUNDS = 6
_FOLD_MAX_PHASES = 6


def _fold_small_intervals(
    order: tuple[str, ...],
    barrier_after: tuple[bool, ...],
    selection: BodySelectionPlan,
    selected_by_region: Mapping[str, SelectedBody],
    worker_count: int | None = None,
    device: Any = None,
) -> tuple[tuple[str, ...], tuple[bool, ...], frozenset[str]]:
    """Fold runs of barrier intervals that hold only small map and reduction
    bodies into the next interval, as recompute phases.

    Decode spends most of its barrier intervals on norms, residual adds,
    RoPE, and gated activations over a few thousand elements; each costs a
    grid barrier and a dispatch round for a fraction of a microsecond of
    work. Recomputed by every CTA at the start of the consumer interval they
    cost one CTA's latency instead (Mirage fuses the same operators into its
    linear and attention tasks). Every CTA writes the same values, and reads
    only what it has written itself. A run does not fold if the receiving
    interval writes storage the run reads or writes. A device whose
    barriers (and interval skew) cost nothing gains nothing from a fold.
    """
    if device is not None and (device.barrier_s(worker_count) + device.sync.interval_skew_s) <= 0.0:
        return order, barrier_after, frozenset()
    graph = selection.graph
    threads = max(
        (selected.participants.participating_threads for selected in selection.selections),
        default=128,
    )
    def rounds(region_id: str) -> int | None:
        selected = selected_by_region[region_id]
        program = selected.program
        if (
            not selected.body.recompute.allow_worker_recompute
            or program.family not in _FOLD_FAMILIES
            or program.absorbed_scatters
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
                # Bodies with absorbed scatters write their targets (KV rows),
                # not their other inputs: counting every input kept a decode
                # attention's q/k-norm statistics in an interval of their own.
                values.extend(
                    scatter.target_value_id for scatter in selected.program.absorbed_scatters
                )
        return _storage_ids(graph, tuple(values)) if graph is not None else frozenset()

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

    def flush() -> None:
        nonlocal pending_rounds
        result.extend(pending)
        pending.clear()
        pending_rounds = 0

    for interval in intervals:
        costs = [rounds(region_id) for region_id in interval]
        if all(cost is not None for cost in costs):

            def fits() -> bool:
                phases = sum(len(group) for group in pending) + len(interval)  # noqa: B023  # Called immediately; intentionally reads current pending state after flush().
                return (
                    pending_rounds + sum(costs) <= _FOLD_MAX_ROUNDS  # noqa: B023  # Called immediately; intentionally reads current pending state after flush().
                    and phases <= _FOLD_MAX_PHASES
                )

            if not fits():
                flush()
            if fits():
                pending.append(interval)
                pending_rounds += sum(costs)
            else:
                result.append(interval)
            continue
        if pending:
            run = [region_id for group in pending for region_id in group]
            receiver_writes = storage(interval, writes=True)
            if receiver_writes & (storage(run, writes=False) | storage(run, writes=True)):
                flush()
            else:
                folded.update(run)
                interval = run + interval
                pending.clear()
                pending_rounds = 0
        result.append(interval)
    flush()

    new_order = tuple(region_id for interval in result for region_id in interval)
    new_barriers = tuple(
        position + 1 == len(interval) and index + 1 < len(result)
        for index, interval in enumerate(result)
        for position in range(len(interval))
    )
    return new_order, new_barriers, frozenset(folded)
