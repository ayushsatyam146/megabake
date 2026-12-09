from __future__ import annotations

import heapq
import os
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from .bodies.interface import BodyConfig, ParticipantContract, WorkItem
from .graph import ComputeGraph
from .ir import worker_rounds
from .plan import (
    BodySelectionPlan,
    ConversionBody,
    ResourceRequirements,
    SelectedBody,
    TileMap,
)
from .planner import make_tile_maps


class InvalidSchedule(ValueError):
    pass


class DependencyKind(StrEnum):
    PRODUCER_TO_CONSUMER = "producer_to_consumer"
    LAYOUT_CONVERSION = "layout_conversion"
    WRITE_AFTER_READ = "write_after_read"
    WRITE_AFTER_WRITE = "write_after_write"


@dataclass(frozen=True)
class RegionDependency:
    producer_region_id: str
    consumer_region_id: str
    value_id: str
    kind: DependencyKind
    producer_tiles: tuple[tuple[int, ...], ...]
    consumer_tiles: tuple[tuple[int, ...], ...]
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
class WorkerAssignment:
    worker_id: int
    region_id: str
    work_items: tuple[WorkItem, ...]
    participates_in_barrier: bool = True


@dataclass(frozen=True)
class ScheduledPhase:
    index: int
    region_id: str
    body: BodyConfig
    participants: ParticipantContract
    resources: ResourceRequirements
    work_items: tuple[WorkItem, ...]
    workers: tuple[WorkerAssignment, ...]
    dependencies: tuple[str, ...]
    conversion_bodies: tuple[ConversionBody, ...] = ()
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
    # An RMSNorm whose work the producer GEMM's epilogue and its consumer
    # GEMMs' epilogues do instead (_fold_norms): the producer region. The
    # phase runs no tiles and sits in the producer's barrier interval.
    folded: str | None = None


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


@dataclass(frozen=True)
class ScheduleSimulation:
    phase_order: tuple[str, ...]
    barrier_order: tuple[str, ...]
    work_item_counts: Mapping[str, int]
    idle_worker_counts: Mapping[str, int]


@dataclass(frozen=True)
class TilePrerequisite:
    consumer_task_id: str
    producer_task_ids: tuple[str, ...]
    dependencies: tuple[RegionDependency, ...]
    conservative_analysis: bool = False

    @property
    def conservative(self) -> bool:
        return self.conservative_analysis or any(
            dependency.conservative for dependency in self.dependencies
        )


@dataclass(frozen=True)
class EventScheduleEvent:
    id: int
    producer_task_ids: tuple[str, ...]
    consumer_task_ids: tuple[str, ...]
    trigger_count: int
    prerequisites: tuple[TilePrerequisite, ...]


@dataclass(frozen=True)
class ScheduledTask:
    id: str
    order: int
    region_id: str
    work_item: WorkItem
    worker_id: int
    wait_event_ids: tuple[int, ...]
    release_event_ids: tuple[int, ...]
    work_items: tuple[WorkItem, ...] = ()


@dataclass(frozen=True)
class EventWorker:
    worker_id: int
    task_ids: tuple[str, ...]


@dataclass(frozen=True)
class EventSchedule:
    tasks: tuple[ScheduledTask, ...]
    events: tuple[EventScheduleEvent, ...]
    workers: tuple[EventWorker, ...]
    worker_count: int
    selection: BodySelectionPlan
    dependency_plan: DependencyPlan
    phase_schedule: PhaseSchedule
    prerequisites: tuple[TilePrerequisite, ...]

    def task_for(self, task_id: str) -> ScheduledTask:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise InvalidSchedule(f"event schedule has no task {task_id}")

    def event_for(self, event_id: int) -> EventScheduleEvent:
        for event in self.events:
            if event.id == event_id:
                return event
        raise InvalidSchedule(f"event schedule has no event {event_id}")


@dataclass(frozen=True)
class EventScheduleSimulation:
    task_order: tuple[str, ...]
    event_order: tuple[int, ...]
    finish_time: int
    phase_finish_time: int
    completed_task_ids: tuple[str, ...]
    event_completion_times: Mapping[int, int]
    worker_idle_ticks: Mapping[int, int]
    output_tiles_by_region: Mapping[str, tuple[tuple[int, ...], ...]]
    outputs_match_phase: bool

    @property
    def speedup_ticks(self) -> int:
        return self.phase_finish_time - self.finish_time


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
    tile_maps = {tile_map.region_id: tile_map for tile_map in make_tile_maps(selection)}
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
                    _tile_dependency(
                        producer_region_id,
                        consumer.region_id,
                        value_id,
                        tile_maps[producer_region_id],
                        tile_maps[consumer.region_id],
                    )
                )

    for conversion in selection.conversions:
        dependencies.append(
            RegionDependency(
                producer_region_id=conversion.source_region_id,
                consumer_region_id=conversion.target_region_id,
                value_id=conversion.value_id,
                kind=DependencyKind.LAYOUT_CONVERSION,
                producer_tiles=_output_tiles(tile_maps[conversion.source_region_id]),
                consumer_tiles=_consumer_tiles(
                    tile_maps[conversion.target_region_id], conversion.value_id
                ),
            )
        )

    dependencies.extend(_storage_order_dependencies(selection, tile_maps))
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
    tile_maps = {tile_map.region_id: tile_map for tile_map in make_tile_maps(selection)}
    default_worker_count = _worker_count(selection, tile_maps)
    worker_capacity = (
        selection.target.multiprocessor_count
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
        tile_map = tile_maps[region_id]
        work_items = tile_map.work_items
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
                work_items=work_items,
                workers=(
                    _recompute_assignments(region_id, work_items, worker_count)
                    if folded
                    else _worker_assignments(region_id, work_items, worker_count)
                ),
                dependencies=tuple(sorted(dependencies.prerequisites_for(region_id))),
                conversion_bodies=tuple(
                    conversion
                    for conversion in selection.conversions
                    if conversion.source_region_id == region_id
                ),
                barrier=barrier,
                recompute=folded,
            )
        )

    phases = _fold_norms(
        phases,
        dependencies,
        selected_by_region,
        ring=_ring_possible(phases),
        norms=norm_semantics(selection.graph),
    )
    if (counted_gemm_enabled() or counted_gemv_enabled()) and not _preloads_across_barrier(phases):
        phases = _count_edges(
            phases,
            dependencies,
            selected_by_region,
            ring=_ring_possible(phases),
            attentions=attention_semantics(selection.graph),
            graph=selection.graph,
        )
    return PhaseSchedule(
        tuple(phases),
        worker_count,
        dependencies.prerequisite_sets,
        selection,
        dependencies,
    )


def counted_gemm_enabled() -> bool:
    """A decode GEMM whose activation is exactly another GEMM's output joins
    that GEMM's interval and waits per K tile on the producer's tile counters
    (MEGABAKE_COUNTED=0 or MEGABAKE_COUNTED_GEMM=0: a grid barrier)."""
    import os

    return os.environ.get("MEGABAKE_COUNTED_GEMM", os.environ.get("MEGABAKE_COUNTED", "1")) == "1"


def counted_gemv_enabled() -> bool:
    """A decode GEMV whose activation is exactly one producer's output (a
    GEMM or decode attention) joins the producer's interval and waits per K
    block on the producer's tile or head counters (MEGABAKE_COUNTED=0 or
    MEGABAKE_COUNTED_GEMV=0: a grid barrier)."""
    import os

    return os.environ.get("MEGABAKE_COUNTED_GEMV", os.environ.get("MEGABAKE_COUNTED", "1")) == "1"


def _preloads_across_barrier(phases: Sequence[ScheduledPhase]) -> bool:
    """Whether a body preloads its operands across the grid barrier in front
    of its interval (weight streaming); then no counted edge drops a barrier,
    and the launch has no producer ring for counted GEMMs to wait in."""
    return any(phase.body.staging.preloads_across_barrier for phase in phases)


def counted_batch_enabled() -> bool:
    """Counted GEMM -> GEMM edges at more than one token row, into split-K
    consumers too (MEGABAKE_COUNTED_BATCH=0: one token row, unsplit
    consumers only). The producer's token tile must hold every row, so one
    counter per 64 output columns still means the whole column block."""
    import os

    return os.environ.get("MEGABAKE_COUNTED_BATCH", "1") == "1"


def fold_consumers(phases, folded_region: str) -> tuple[ScheduledPhase, ...]:
    """The GEMM phases that read a folded norm's output."""
    return tuple(phase for phase in phases if folded_region in phase.dependencies)


def _region_semantics(graph, cls) -> dict:
    found = {}
    for region in getattr(graph, "regions", ()) or ():
        for candidate in (region, *region.fusion_candidates):
            if isinstance(candidate.semantics, cls):
                found[candidate.id] = candidate.semantics
    return found


def norm_semantics(graph) -> dict:
    """RMSNorm descriptors of the graph's regions, by region id."""
    from .ops.norm import RMSNorm

    return _region_semantics(graph, RMSNorm)


def attention_semantics(graph) -> dict:
    """Attention descriptors of the graph's regions, by region id."""
    from .ops.attention import Attention

    return _region_semantics(graph, Attention)


def _fold_norms(
    phases: list[ScheduledPhase],
    dependencies: DependencyPlan,
    selected_by_region,
    *,
    ring: bool,
    norms,
) -> list[ScheduledPhase]:
    """RMSNorm(h) * w between a producer GEMM P (which writes h) and
    consumer GEMMs C, alone in its barrier interval, folds into P and C
    (docs/decode-dataflow-plan.md, step 3, Fact 2):

        rms_norm(h) * w @ W = rsqrt(mean(h ** 2) + eps) * ((h * w) @ W)

    - P's epilogue also stores BF16(h * w) where the norm's output was, and
      for each token its sum of h ** 2 over the tile's 64 features, in
      feature order, into one FP32 slot per (token, tile) (a spread split
      takes whole tokens of the tile, cutlass_gemm._spread_tokens);
    - each C sums a token's slots in tile order (so reruns are bit-exact),
      and scales its accumulator rows by rsqrt(sum / width + eps) before its
      epilogue rounds;
    - the norm phase moves into P's interval and runs no tiles, so the
      barrier between P and the norm goes away and the norm's work with it.

    The consumers read BF16(h * w) where PyTorch reads BF16(w *
    BF16(h * r)): one rounding of each B element differs, so results are
    no longer bit-exact with eager (they stay within the teacher-forced
    check's tolerance). Only decode steps (a stateful attention) fold;
    prefill keeps eager's rounding. Only swapAB GEMMs on the producer ring
    take part, and every token row in one token tile."""
    from .ops.norm import RMSNorm

    if not selected_by_region:
        return phases
    if not any(phase.body.norm_fold.can_consume for phase in phases):
        return phases
    if not ring and any(phase.body.staging.supports_producer_ring for phase in phases):
        return phases
    if not any(_decode_attention(selected.program) for selected in selected_by_region.values()):
        return phases
    phases = list(phases)
    by_region = {phase.region_id: position for position, phase in enumerate(phases)}

    def gemm(phase: ScheduledPhase, rows: int, *, produces: bool = False) -> bool:
        fold = phase.body.norm_fold
        return (
            (fold.can_produce if produces else fold.can_consume)
            and not phase.recompute
            and not phase.folded
            and rows <= fold.max_rows
        )

    for position, phase in enumerate(phases):
        semantics = norms.get(phase.region_id)
        if (
            position == 0
            or not isinstance(semantics, RMSNorm)
            or selected_by_region[phase.region_id].program.source_target != "rms_norm"
            or semantics.weight is None
            or semantics.residual is not None
            or phase.recompute
            or phases[position - 1].barrier is None
            or phase.barrier is None
        ):
            continue
        norm = selected_by_region[phase.region_id]
        start = max(
            (index + 1 for index in range(position - 1) if phases[index].barrier is not None),
            default=0,
        )
        interval = {item.region_id for item in phases[start:position]}
        sources = [
            dependency
            for dependency in dependencies.dependencies
            if dependency.consumer_region_id == phase.region_id
        ]
        producers = {dependency.producer_region_id for dependency in sources} & interval
        if len(producers) != 1:
            continue
        (producer_region,) = producers
        producer = phases[by_region[producer_region]]
        program = selected_by_region[producer_region].program
        if len(program.store.shape) != 2:
            continue
        rows, width = program.store.shape
        if width != semantics.width or not gemm(producer, rows, produces=True):
            continue
        # The norm reads only h (the producer's output) and its weight.
        h_values = {
            dependency.value_id
            for dependency in sources
            if dependency.producer_region_id == producer_region
        }
        if {load.value_id for load in norm.program.loads} - h_values - {semantics.weight}:
            continue
        # Every reader of the norm's output is a swapAB GEMM of the next
        # interval that reads it as its activation (B), and only there.
        end = next(
            (index for index in range(position + 1, len(phases)) if phases[index].barrier is not None),
            len(phases) - 1,
        )
        readers = [
            dependency
            for dependency in dependencies.dependencies
            if dependency.producer_region_id == phase.region_id
        ]
        consumers = {dependency.consumer_region_id for dependency in readers}
        if not consumers or any(
            not position < by_region[region] <= end for region in consumers
        ):
            continue
        valid = True
        for region in consumers:
            consumer = phases[by_region[region]]
            consumer_program = selected_by_region[region].program
            read = {d.value_id for d in readers if d.consumer_region_id == region}
            if not (
                gemm(consumer, rows)
                and consumer_program.store.shape[0] == rows
                and read == {consumer_program.loads[0].value_id}
                and all(load.value_id not in read for load in consumer_program.loads[1:])
            ):
                valid = False
        if not valid:
            continue
        phases[position - 1] = replace(phases[position - 1], barrier=None)
        phases[position] = replace(phase, folded=producer_region)
    return phases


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


def _count_edges(
    phases: list[ScheduledPhase],
    dependencies: DependencyPlan,
    selected_by_region,
    *,
    ring: bool = True,
    attentions: Mapping[str, Any] | None = None,
    graph: Any = None,
) -> list[ScheduledPhase]:
    """Fold barriers where every dependency crossing the barrier is a counted
    edge (``_counted_source``) whose consumer waits per tile/head/QKV."""
    phases = list(phases)
    n = len(phases)
    if n < 2:
        return phases
    full_sync_ancestors: dict[str, set[str]] = {}
    intervals: list[tuple[int, int]] = []
    cur_start = 0
    for idx, ph in enumerate(phases):
        if ph.barrier is not None or idx == n - 1:
            intervals.append((cur_start, idx))
            cur_start = idx + 1
    prev_start, prev_end = intervals[0]
    for next_start, next_end in intervals[1:]:
        interval_map = {phases[p].region_id: phases[p] for p in range(prev_start, prev_end + 1)}
        interval_regions = set(interval_map)
        new_counted: dict[int, tuple[str, ...]] = {}
        new_ancestors: dict[str, set[str]] = {}
        can_merge = True
        for c_idx in range(next_start, next_end + 1):
            c_phase = phases[c_idx]
            needed = dependencies.prerequisites_for(c_phase.region_id) & interval_regions
            if not needed:
                new_ancestors[c_phase.region_id] = set()
                continue
            sources = _counted_source(
                c_phase, dependencies, selected_by_region, ring, attentions=attentions, graph=graph
            )
            if not sources:
                can_merge = False
                break
            src_set = set(sources)
            if not (src_set <= needed):
                can_merge = False
                break
            union_anc: set[str] = set()
            for prod_reg in sources:
                prod_phase = interval_map[prod_reg]
                if (
                    prod_phase.recompute
                    or prod_phase.folded
                    or (prod_phase.counted and not prod_phase.body.sync.supports_dual_count)
                ):
                    can_merge = False
                    break
                union_anc |= full_sync_ancestors.get(prod_reg, set())
            if not can_merge or not ((needed - src_set) <= union_anc):
                can_merge = False
                break
            new_counted[c_idx] = sources
            anc = set(union_anc)
            if (
                selected_by_region is not None
                and selected_by_region[c_phase.region_id].program.family == "reduction"
            ):
                anc |= src_set
            new_ancestors[c_phase.region_id] = anc
        if can_merge:
            phases[prev_end] = replace(phases[prev_end], barrier=None)
            for c_idx, sources in new_counted.items():
                phases[c_idx] = replace(phases[c_idx], counted=sources)
            full_sync_ancestors.update(new_ancestors)
            prev_end = next_end
        else:
            full_sync_ancestors.clear()
            prev_start, prev_end = next_start, next_end
    return phases


_count_gemm_inputs = _count_edges


def qkv_producers_and_offsets(
    phase: ScheduledPhase,
    dependencies,
    selected_by_region,
    graph: Any = None,
    *,
    attentions: Mapping[str, Any] | None = None,
) -> tuple[tuple[str, ...], tuple[int, int, int]] | None:
    """Resolve the contraction producer(s) and counter-tile offsets for an
    attention phase's Q, new_K, and new_V inputs (fused or separate GEMMs)."""
    if selected_by_region is None:
        return None
    sync = phase.body.sync
    if sync.wait_mechanism != "qkv" or not sync.supports_counted_wait:
        return None
    program = selected_by_region[phase.region_id].program
    if program.family != "attention" or not program.absorbed_scatters:
        return None
    from .ops.attention import Attention, absorbed_kv_scatters

    att = (attentions or {}).get(phase.region_id)
    if not isinstance(att, Attention):
        att = getattr(phase.body.semantic, "semantics", None)
    if not isinstance(att, Attention):
        return None
    scatters = absorbed_kv_scatters(program)
    if "attention:new_k" not in scatters or "attention:new_v" not in scatters:
        return None
    loads = {load.id: load for load in program.loads}
    dep_by_val = {
        dep.value_id: dep.producer_region_id
        for dep in dependencies.dependencies
        if dep.consumer_region_id == phase.region_id
    }

    def resolve_role(role: str) -> tuple[str, str] | None:
        if role not in att.prologues:
            load = loads.get(role)
            if load is None or load.value_id not in dep_by_val:
                return None
            return dep_by_val[load.value_id], load.value_id
        prol = att.prologues[role]
        cand_vids = [prol.operand.value_id]
        for st in prol.stages:
            for sl in st.program.loads:
                if sl.value_id not in cand_vids:
                    cand_vids.append(sl.value_id)
        matches = []
        for vid in cand_vids:
            reg = dep_by_val.get(vid)
            prod = selected_by_region.get(reg) if reg is not None else None
            if prod is not None and prod.program.family == "contraction":
                matches.append((reg, vid))
        if len(matches) != 1:
            return None
        return matches[0]

    q_res = resolve_role("attention:q")
    k_res = resolve_role("attention:new_k")
    v_res = resolve_role("attention:new_v")
    if q_res is None or k_res is None or v_res is None:
        return None
    (q_reg, q_vid), (k_reg, k_vid), (v_reg, v_vid) = q_res, k_res, v_res
    grp = att.grouping
    block = grp.head_dim
    if sync.required_wait_block and block != sync.required_wait_block:
        return None
    if len({q_reg, k_reg, v_reg}) == 3:
        for reg, feat in (
            (q_reg, grp.query_heads * grp.head_dim),
            (k_reg, grp.kv_heads * grp.head_dim),
            (v_reg, grp.kv_heads * grp.head_dim),
        ):
            prod = selected_by_region.get(reg)
            if prod is None or prod.program.family != "contraction":
                return None
            if prod.body.sync.publish_block_elements != block:
                return None
            pshape = tuple(prod.program.store.shape)
            if pshape != (grp.batch, feat) or grp.batch > prod.body.tiles.cta_shape[0]:
                return None
        return (q_reg, k_reg, v_reg), (0, 0, 0)
    if q_reg == k_reg == v_reg and graph is not None:
        prod = selected_by_region.get(q_reg)
        if prod is None or prod.program.family != "contraction":
            return None
        if prod.body.sync.publish_block_elements != block:
            return None
        pshape = tuple(prod.program.store.shape)
        if len(pshape) != 2 or pshape[0] != grp.batch or grp.batch > prod.body.tiles.cta_shape[0]:
            return None
        prod_storage = prod.program.store.value_id
        values = getattr(graph, "values", None) or {}
        offsets: list[int] = []
        for vid in (q_vid, k_vid, v_vid):
            val = values.get(vid)
            rel = getattr(val, "storage_relation", None) if val is not None else None
            off = getattr(val, "storage_offset", None) if val is not None else None
            if (
                rel is None
                or rel.storage_id != prod_storage
                or off is None
                or off % block != 0
            ):
                return None
            offsets.append(off // block)
        if len(set(offsets)) != 3:
            return None
        return (q_reg,), (offsets[0], offsets[1], offsets[2])
    return None


def _counted_source(
    phase: ScheduledPhase,
    dependencies,
    selected_by_region,
    ring: bool,
    *,
    attentions: Mapping[str, Any] | None = None,
    graph: Any = None,
) -> tuple[str, ...] | None:
    """The region(s) whose counters ``phase`` can wait on instead of a barrier."""
    if selected_by_region is None or phase.recompute:
        return None
    sync = phase.body.sync
    if not sync.supports_counted_wait:
        # Only bodies that wait on counters qualify; other phases may store
        # 0-dim values (StaticCache's per-layer length counters).
        return None
    program = selected_by_region[phase.region_id].program
    if not program.store.shape:
        return None
    if program.family == "attention":
        resolved = qkv_producers_and_offsets(
            phase, dependencies, selected_by_region, graph, attentions=attentions
        )
        return None if resolved is None else resolved[0]
    if program.family == "reduction":
        if sync.wait_mechanism != "self" or len(program.store.shape) < 2:
            return None
        rows = _numel(program.store.shape[:-1])
        width = program.store.shape[-1]
        load_ids = {load.value_id for load in program.loads}
        sources = [
            dependency
            for dependency in dependencies.dependencies
            if dependency.consumer_region_id == phase.region_id and dependency.value_id in load_ids
        ]
        if len(sources) != 1:
            return None
        producer = selected_by_region.get(sources[0].producer_region_id)
        if producer is None or producer.program.family != "contraction":
            return None
        block = producer.body.sync.publish_block_elements
        if block <= 0 or (sync.required_wait_block and block != sync.required_wait_block):
            return None
        pshape = tuple(producer.program.store.shape)
        if (
            len(pshape) < 2
            or _numel(pshape[:-1]) != rows
            or pshape[-1] != width
            or rows > producer.body.tiles.cta_shape[0]
        ):
            return None
        return (sources[0].producer_region_id,)
    if program.family != "contraction":
        return None
    rows = program.store.shape[0]
    if sync.wait_mechanism == "ring":
        if not (counted_gemm_enabled() and ring and rows <= phase.body.tiles.cta_shape[0]):
            return None
    elif sync.wait_mechanism == "table":
        if not (counted_gemm_enabled() and rows <= phase.body.tiles.cta_shape[0]):
            return None
    elif sync.wait_mechanism != "self":
        return None
    if rows != 1 and (sync.wait_mechanism not in ("ring", "table") or not counted_batch_enabled()):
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
    elif producer.program.family == "reduction":
        if len(shape) < 2 or _numel(shape[:-1]) != rows or shape[-1] != reduction:
            return None
    elif producer.program.family == "attention":
        if sync.wait_mechanism == "self" and rows == 1:
            # Per-head counters (decode attention): the flattened output is the
            # consumer's K.
            if _numel(shape) != reduction:
                return None
        elif sync.wait_mechanism == "table":
            # Batched table consumer: each head counter accumulates across the
            # ``rows`` batch items (wait target = rows). Output may be 4D
            # (batch, heads, 1, dim) or 3D (batch * heads, 1, dim).
            if (shape[0] != rows and shape[0] % rows != 0) or _numel(shape) != rows * reduction:
                return None
        else:
            return None
    else:
        return None
    return (sources[0].producer_region_id,)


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


def simulate_phase_schedule(schedule: PhaseSchedule) -> ScheduleSimulation:
    # Results become visible to other workers only at a grid barrier; phases
    # in one barrier interval may run concurrently and must be independent.
    completed: set[str] = set()
    interval: set[str] = set()
    phase_order: list[str] = []
    barrier_order: list[str] = []
    work_counts: dict[str, int] = {}
    idle_counts: dict[str, int] = {}

    # Recompute phases of the current interval, which every worker has run.
    recomputed: set[str] = set()
    for index, phase in enumerate(schedule.phases):
        if phase.recompute and interval - recomputed:
            raise InvalidSchedule(
                f"recompute phase {phase.index} follows a distributed phase of its interval"
            )
        counted = set(phase.counted) | ({phase.folded} if phase.folded else set())
        if counted - interval:
            raise InvalidSchedule(
                f"phase {phase.index} counts on {sorted(counted - interval)} outside its interval"
            )
        concurrent = schedule.prerequisites_for(phase.region_id) & (
            interval - recomputed - counted
        )
        if concurrent:
            raise InvalidSchedule(
                f"phase {phase.index} shares a barrier interval with its prerequisites "
                f"{sorted(concurrent)}"
            )
        missing = schedule.prerequisites_for(phase.region_id) - completed - recomputed - counted
        if missing:
            raise InvalidSchedule(
                f"phase {phase.index} has unfinished prerequisites {sorted(missing)}"
            )
        if phase.index != index:
            raise InvalidSchedule("phase indices are not contiguous")
        if len(phase.workers) != schedule.worker_count:
            raise InvalidSchedule(f"phase {phase.index} does not cover every worker")

        worker_ids = [worker.worker_id for worker in phase.workers]
        if worker_ids != list(range(schedule.worker_count)):
            raise InvalidSchedule(f"phase {phase.index} has invalid worker IDs")
        if phase.recompute:
            if any(worker.work_items != phase.work_items for worker in phase.workers):
                raise InvalidSchedule(
                    f"recompute phase {phase.index} does not give every worker every item"
                )
        else:
            assigned = Counter(
                work_item for worker in phase.workers for work_item in worker.work_items
            )
            if assigned != Counter(phase.work_items):
                raise InvalidSchedule(f"phase {phase.index} has invalid work assignments")
        if any(not worker.participates_in_barrier for worker in phase.workers):
            raise InvalidSchedule(f"phase {phase.index} has a worker outside its barrier")

        is_final = index + 1 == len(schedule.phases)
        if phase.barrier is not None:
            if is_final:
                raise InvalidSchedule("the final phase has an unnecessary barrier")
            if phase.barrier.kind != "grid":
                raise InvalidSchedule(f"phase {phase.index} has an invalid barrier")
            if phase.barrier.participating_workers != tuple(range(schedule.worker_count)):
                raise InvalidSchedule(f"phase {phase.index} has an incomplete barrier")
            barrier_order.append(phase.barrier.id)

        phase_order.append(phase.region_id)
        work_counts[phase.region_id] = len(phase.work_items)
        idle_counts[phase.region_id] = sum(not worker.work_items for worker in phase.workers)
        interval.add(phase.region_id)
        if phase.recompute:
            recomputed.add(phase.region_id)
        if phase.barrier is not None or is_final:
            completed |= interval
            interval = set()
            recomputed = set()

    return ScheduleSimulation(
        tuple(phase_order),
        tuple(barrier_order),
        work_counts,
        idle_counts,
    )


def make_event_schedule(
    selection: BodySelectionPlan,
    dependencies: DependencyPlan,
    *,
    worker_count: int | None = None,
) -> EventSchedule:
    if not selection.report.complete:
        raise InvalidSchedule("cannot schedule a plan with unsupported regions")
    phase_schedule = make_phase_schedule(selection, dependencies, worker_count=worker_count)
    tile_maps = {tile_map.region_id: tile_map for tile_map in make_tile_maps(selection)}
    selected_worker_count = phase_schedule.worker_count
    region_order = phase_schedule.region_ids
    task_records: list[ScheduledTask] = []
    for region_id in region_order:
        for access in tile_maps[region_id].accesses:
            order = len(task_records)
            task_records.append(
                ScheduledTask(
                    id=f"{region_id}:{access.output.origin}",
                    order=order,
                    region_id=region_id,
                    work_item=access.work_item,
                    worker_id=order % selected_worker_count,
                    wait_event_ids=(),
                    release_event_ids=(),
                )
            )
    tasks = tuple(task_records)
    if len({task.id for task in tasks}) != len(tasks):
        raise InvalidSchedule("event task IDs are not unique")

    prerequisites = _tile_prerequisites(tasks, dependencies, tile_maps)
    grouped: dict[tuple[str, ...], dict[str, list[RegionDependency]]] = {}
    for prerequisite in prerequisites:
        by_consumer = grouped.setdefault(prerequisite.producer_task_ids, {})
        by_consumer.setdefault(prerequisite.consumer_task_id, []).extend(prerequisite.dependencies)

    events: list[EventScheduleEvent] = []
    wait_events: dict[str, list[int]] = {}
    release_events: dict[str, list[int]] = {}
    for event_id, (producer_task_ids, by_consumer) in enumerate(grouped.items()):
        consumer_task_ids = tuple(sorted(by_consumer))
        members = tuple(
            TilePrerequisite(
                consumer_task_id,
                producer_task_ids,
                tuple(dict.fromkeys(by_consumer[consumer_task_id])),
            )
            for consumer_task_id in consumer_task_ids
        )
        event = EventScheduleEvent(
            event_id,
            producer_task_ids,
            consumer_task_ids,
            len(producer_task_ids),
            members,
        )
        events.append(event)
        for consumer_task_id in consumer_task_ids:
            wait_events.setdefault(consumer_task_id, []).append(event_id)
        for producer_task_id in producer_task_ids:
            release_events.setdefault(producer_task_id, []).append(event_id)

    tasks = tuple(
        replace(
            task,
            wait_event_ids=tuple(wait_events.get(task.id, ())),
            release_event_ids=tuple(release_events.get(task.id, ())),
        )
        for task in tasks
    )
    workers = tuple(
        EventWorker(
            worker_id,
            tuple(task.id for task in tasks if task.worker_id == worker_id),
        )
        for worker_id in range(selected_worker_count)
    )
    schedule = EventSchedule(
        tasks,
        tuple(events),
        workers,
        selected_worker_count,
        selection,
        dependencies,
        phase_schedule,
        tuple(prerequisites),
    )
    simulate_event_schedule(schedule)
    return schedule


def make_region_event_schedule(
    selection: BodySelectionPlan,
    dependencies: DependencyPlan,
    *,
    worker_count: int | None = None,
) -> EventSchedule:
    phase_schedule = make_phase_schedule(selection, dependencies, worker_count=worker_count)
    tasks = tuple(
        ScheduledTask(
            id=f"{phase.region_id}:{worker_id}",
            order=phase.index * phase_schedule.worker_count + worker_id,
            region_id=phase.region_id,
            work_item=(phase.workers[worker_id].work_items or phase.work_items[:1])[0],
            worker_id=worker_id,
            wait_event_ids=(),
            release_event_ids=(),
            work_items=phase.workers[worker_id].work_items or phase.work_items[:1],
        )
        for phase in phase_schedule.phases
        for worker_id in range(phase_schedule.worker_count)
    )
    task_ids_by_region = {
        region_id: tuple(task.id for task in tasks if task.region_id == region_id)
        for region_id in phase_schedule.region_ids
    }
    grouped: dict[tuple[str, ...], set[str]] = {}
    prerequisites: list[TilePrerequisite] = []
    for consumer in phase_schedule.phases:
        for producer_region_id in consumer.dependencies:
            producer_task_ids = task_ids_by_region[producer_region_id]
            grouped.setdefault(producer_task_ids, set()).update(
                task_ids_by_region[consumer.region_id]
            )
            source_dependencies = tuple(
                dependency
                for dependency in dependencies.dependencies
                if dependency.producer_region_id == producer_region_id
                and dependency.consumer_region_id == consumer.region_id
            )
            prerequisites.extend(
                TilePrerequisite(
                    task_id,
                    producer_task_ids,
                    source_dependencies,
                    True,
                )
                for task_id in task_ids_by_region[consumer.region_id]
            )

    events: list[EventScheduleEvent] = []
    wait_events: dict[str, list[int]] = {}
    release_events: dict[str, list[int]] = {}
    for event_id, (producer_task_ids, consumer_task_ids) in enumerate(grouped.items()):
        event = EventScheduleEvent(
            event_id,
            producer_task_ids,
            tuple(sorted(consumer_task_ids)),
            len(producer_task_ids),
            tuple(
                prerequisite
                for prerequisite in prerequisites
                if prerequisite.producer_task_ids == producer_task_ids
            ),
        )
        events.append(event)
        for consumer_task_id in event.consumer_task_ids:
            wait_events.setdefault(consumer_task_id, []).append(event_id)
        for producer_task_id in event.producer_task_ids:
            release_events.setdefault(producer_task_id, []).append(event_id)

    tasks = tuple(
        replace(
            task,
            wait_event_ids=tuple(wait_events.get(task.id, ())),
            release_event_ids=tuple(release_events.get(task.id, ())),
        )
        for task in tasks
    )
    workers = tuple(
        EventWorker(
            worker_id,
            tuple(task.id for task in tasks if task.worker_id == worker_id),
        )
        for worker_id in range(phase_schedule.worker_count)
    )
    schedule = EventSchedule(
        tasks,
        tuple(events),
        workers,
        phase_schedule.worker_count,
        selection,
        dependencies,
        phase_schedule,
        tuple(prerequisites),
    )
    simulate_event_schedule(schedule)
    return schedule


def simulate_event_schedule(
    schedule: EventSchedule,
    task_delays: Mapping[str, int] | None = None,
) -> EventScheduleSimulation:
    _verify_event_schedule(schedule)
    delays = task_delays or {}
    unknown_delays = set(delays) - {task.id for task in schedule.tasks}
    if unknown_delays:
        raise InvalidSchedule(f"delays name unknown tasks {sorted(unknown_delays)}")
    if any(delay < 0 for delay in delays.values()):
        raise InvalidSchedule("task delays cannot be negative")

    task_by_id = {task.id: task for task in schedule.tasks}
    duration_by_id = {
        task_id: (len(task_by_id[task_id].work_items) or 1) + delays.get(task_id, 0)
        for task_id in task_by_id
    }
    worker_cursors = [0] * schedule.worker_count
    completion_times: dict[str, int] = {}
    event_counts = {event.id: 0 for event in schedule.events}
    event_completion_times: dict[int, int] = {}
    completed_order: list[str] = []
    event_order: list[int] = []
    idle_ticks = dict.fromkeys(range(schedule.worker_count), 0)
    running_tasks: dict[int, str] = {}
    phase_finish_time = _phase_finish_time(schedule, duration_by_id)
    time = 0

    while len(completed_order) < len(schedule.tasks):
        finished = sorted(
            task_id
            for task_id, completion_time in completion_times.items()
            if completion_time == time
        )
        for task_id in finished:
            completed_order.append(task_id)
            running_worker_id = next(
                worker_id
                for worker_id, running_task_id in running_tasks.items()
                if running_task_id == task_id
            )
            del running_tasks[running_worker_id]
            for event_id in task_by_id[task_id].release_event_ids:
                event_counts[event_id] += 1
                event = schedule.event_for(event_id)
                if event_counts[event_id] == event.trigger_count:
                    event_completion_times[event_id] = time
                    event_order.append(event_id)

        started: list[str] = []
        all_tasks_complete = len(completed_order) == len(schedule.tasks)
        for worker in schedule.workers:
            if worker.worker_id in running_tasks:
                continue
            if all_tasks_complete:
                continue
            cursor = worker_cursors[worker.worker_id]
            if cursor >= len(worker.task_ids):
                if time < phase_finish_time:
                    idle_ticks[worker.worker_id] += 1
                continue
            task_id = worker.task_ids[cursor]
            task = task_by_id[task_id]
            ready = all(
                event_completion_times.get(event_id, time + 1) <= time
                for event_id in task.wait_event_ids
            )
            if not ready:
                idle_ticks[worker.worker_id] += 1
                continue
            completion_times[task_id] = time + duration_by_id[task_id]
            worker_cursors[worker.worker_id] += 1
            running_tasks[worker.worker_id] = task_id
            started.append(task_id)

        if not finished and not started:
            future = [completion for completion in completion_times.values() if completion > time]
            if not future:
                raise InvalidSchedule("event schedule cannot make progress")
            time += 1
            continue
        time += 1

    finish_time = max(completion_times.values(), default=0)
    output_tiles = {
        region_id: tuple(
            dict.fromkeys(
                work_item.output_tile
                for task in schedule.tasks
                if task.region_id == region_id
                for work_item in (task.work_items or (task.work_item,))
            )
        )
        for region_id in schedule.phase_schedule.region_ids
    }
    phase_output_tiles = {
        region_id: tuple(
            work_item.output_tile
            for phase in schedule.phase_schedule.phases
            if phase.region_id == region_id
            for work_item in phase.work_items
        )
        for region_id in schedule.phase_schedule.region_ids
    }
    return EventScheduleSimulation(
        tuple(completed_order),
        tuple(event_order),
        finish_time,
        phase_finish_time,
        tuple(sorted(task_by_id, key=lambda task_id: task_by_id[task_id].order)),
        event_completion_times,
        idle_ticks,
        output_tiles,
        all(
            set(output_tiles[region_id]) == set(phase_output_tiles[region_id])
            for region_id in output_tiles
        ),
    )


def _tile_prerequisites(
    tasks: tuple[ScheduledTask, ...],
    dependencies: DependencyPlan,
    tile_maps: Mapping[str, TileMap],
) -> tuple[TilePrerequisite, ...]:
    tasks_by_region: dict[str, dict[tuple[int, ...], ScheduledTask]] = {}
    accesses_by_region: dict[str, dict[tuple[int, ...], object]] = {}
    for task in tasks:
        tasks_by_region.setdefault(task.region_id, {})[task.work_item.output_tile] = task
        accesses_by_region.setdefault(task.region_id, {})[task.work_item.output_tile] = next(
            access
            for access in tile_maps[task.region_id].accesses
            if access.output.origin == task.work_item.output_tile
        )

    grouped: dict[
        tuple[str, tuple[str, ...]],
        tuple[tuple[RegionDependency, ...], bool],
    ] = {}
    for dependency in dependencies.dependencies:
        producer_tasks = tasks_by_region[dependency.producer_region_id]
        consumer_tasks = tasks_by_region[dependency.consumer_region_id]
        producer_ids = tuple(sorted(task.id for task in producer_tasks.values()))
        for consumer_task in consumer_tasks.values():
            consumer_task_id = consumer_task.id
            producer_ids_for_consumer = producer_ids
            analysis_conservative = dependency.conservative
            if not dependency.conservative:
                access = accesses_by_region[dependency.consumer_region_id][
                    consumer_task.work_item.output_tile
                ]
                input_tile = next(
                    input_tile
                    for input_tile in access.inputs
                    if input_tile.value_id == dependency.value_id
                )
                exact_ids: list[str] = []
                exact = True
                for producer_task in producer_tasks.values():
                    producer_task_id = producer_task.id
                    producer_access = accesses_by_region[dependency.producer_region_id][
                        producer_task.work_item.output_tile
                    ]
                    overlaps, is_exact = _logical_tiles_overlap(
                        producer_access.output,
                        input_tile,
                    )
                    exact = exact and is_exact
                    if overlaps:
                        exact_ids.append(producer_task_id)
                analysis_conservative = analysis_conservative or not exact
                if exact and not exact_ids:
                    raise InvalidSchedule(
                        f"{consumer_task_id} reads no producer tile for {dependency.value_id}"
                    )
                if exact:
                    producer_ids_for_consumer = tuple(sorted(exact_ids))
            key = (consumer_task_id, producer_ids_for_consumer)
            dependencies_record, conservative_record = grouped.get(
                key,
                ((), False),
            )
            grouped[key] = (
                tuple(dependency for existing in dependencies_record if existing != dependency)
                + (dependency,),
                conservative_record or analysis_conservative,
            )

    return tuple(
        TilePrerequisite(
            consumer_task_id,
            producer_ids,
            dependencies_record,
            conservative_record,
        )
        for (
            (consumer_task_id, producer_ids),
            (dependencies_record, conservative_record),
        ) in grouped.items()
    )


def _verify_event_schedule(schedule: EventSchedule) -> None:
    task_ids = {task.id for task in schedule.tasks}
    if [task.order for task in schedule.tasks] != list(range(len(schedule.tasks))):
        raise InvalidSchedule("event tasks do not use a common topological order")
    for worker in schedule.workers:
        worker_tasks = [schedule.task_for(task_id) for task_id in worker.task_ids]
        if [task.order for task in worker_tasks] != sorted(task.order for task in worker_tasks):
            raise InvalidSchedule(f"worker {worker.worker_id} task order is not topological")
    for event in schedule.events:
        if not event.producer_task_ids or not event.consumer_task_ids:
            raise InvalidSchedule(f"event {event.id} has no producers or consumers")
        if event.trigger_count != len(set(event.producer_task_ids)):
            raise InvalidSchedule(f"event {event.id} trigger count is not unique")
        if any(producer_task_id not in task_ids for producer_task_id in event.producer_task_ids):
            raise InvalidSchedule(f"event {event.id} names an unknown producer")
        if any(consumer_task_id not in task_ids for consumer_task_id in event.consumer_task_ids):
            raise InvalidSchedule(f"event {event.id} names an unknown consumer")

    expected_waits: dict[str, set[int]] = {task.id: set() for task in schedule.tasks}
    expected_releases: dict[str, set[int]] = {task.id: set() for task in schedule.tasks}
    for event in schedule.events:
        for consumer_task_id in event.consumer_task_ids:
            expected_waits[consumer_task_id].add(event.id)
        for producer_task_id in event.producer_task_ids:
            expected_releases[producer_task_id].add(event.id)
    for task in schedule.tasks:
        if set(task.wait_event_ids) != expected_waits[task.id]:
            raise InvalidSchedule(f"{task.id} has incomplete event waits")
        if set(task.release_event_ids) != expected_releases[task.id]:
            raise InvalidSchedule(f"{task.id} has incomplete event releases")

    task_order = {task.id: task.order for task in schedule.tasks}
    for event in schedule.events:
        producer_orders = [task_order[task_id] for task_id in event.producer_task_ids]
        consumer_orders = [task_order[task_id] for task_id in event.consumer_task_ids]
        if max(producer_orders, default=-1) >= min(consumer_orders, default=0):
            raise InvalidSchedule(f"event {event.id} violates the common task order")

    expected_groups: dict[tuple[str, ...], set[str]] = {}
    for prerequisite in schedule.prerequisites:
        expected_groups.setdefault(prerequisite.producer_task_ids, set()).add(
            prerequisite.consumer_task_id
        )
    actual_groups = {
        event.producer_task_ids: set(event.consumer_task_ids) for event in schedule.events
    }
    if actual_groups != expected_groups:
        raise InvalidSchedule("compressed events do not match concrete prerequisites")


def _phase_finish_time(schedule: EventSchedule, duration_by_id: Mapping[str, int]) -> int:
    finish_time = 0
    for phase in schedule.phase_schedule.phases:
        phase_duration = max(
            (
                sum(
                    duration_by_id[task.id]
                    for task in schedule.tasks
                    if task.region_id == phase.region_id and task.worker_id == worker.worker_id
                )
                for worker in phase.workers
            ),
            default=0,
        )
        finish_time += phase_duration
    return finish_time


def _tile_dependency(
    producer_region_id: str,
    consumer_region_id: str,
    value_id: str,
    producer_map: TileMap,
    consumer_map: TileMap,
) -> RegionDependency:
    producer_output_tiles = tuple(access.output for access in producer_map.accesses)
    consumer_accesses = tuple(
        access
        for access in consumer_map.accesses
        if any(input_tile.value_id == value_id for input_tile in access.inputs)
    )
    if not consumer_accesses:
        raise InvalidSchedule(f"{consumer_region_id} has no mapped access to {value_id}")
    if all(not tile.origin for tile in producer_output_tiles):
        return RegionDependency(
            producer_region_id,
            consumer_region_id,
            value_id,
            DependencyKind.PRODUCER_TO_CONSUMER,
            ((),),
            tuple(sorted(access.output.origin for access in consumer_accesses)),
        )

    producer_origins: set[tuple[int, ...]] = set()
    consumer_tiles: set[tuple[int, ...]] = set()
    exact = True
    # Index producer tiles along the axis that separates them most. Indexing
    # the first axis alone was quadratic for [1, heads, rows, columns] state,
    # where every tile starts at batch 0.
    rank = len(producer_output_tiles[0].origin)
    axis = max(
        range(rank),
        key=lambda position: len({tile.origin[position] for tile in producer_output_tiles}),
    )
    producer_by_origin: dict[int, list[object]] = {}
    for tile in producer_output_tiles:
        producer_by_origin.setdefault(tile.origin[axis], []).append(tile)
    origins = tuple(sorted(producer_by_origin))
    maximum_extent = max(tile.shape[axis] for tile in producer_output_tiles)
    # A consumer tile that reads the producer's whole value (a GEMM reading
    # its activation, a norm its row) depends on every producer tile; one
    # overlap check settles exactness instead of one per producer tile.
    extent = tuple(
        max(tile.origin[position] + tile.shape[position] for tile in producer_output_tiles)
        for position in range(rank)
    )
    all_origins = {tile.origin for tile in producer_output_tiles}
    for access in consumer_accesses:
        input_tile = next(
            input_tile for input_tile in access.inputs if input_tile.value_id == value_id
        )
        if (
            len(input_tile.origin) == rank
            and all(origin == 0 for origin in input_tile.origin)
            and all(size >= end for size, end in zip(input_tile.shape, extent, strict=True))
        ):
            overlaps, is_exact = _logical_tiles_overlap(producer_output_tiles[0], input_tile)
            if is_exact and overlaps:
                producer_origins |= all_origins
                consumer_tiles.add(access.output.origin)
                continue
        matched = False
        if len(input_tile.origin) != rank:
            # Mismatched ranks are never exact; the overlap check reports it.
            candidates = iter(producer_output_tiles)
        else:
            consumer_begin = input_tile.origin[axis]
            consumer_end = consumer_begin + input_tile.shape[axis]
            lower = bisect_left(origins, consumer_begin - maximum_extent + 1)
            upper = bisect_right(origins, consumer_end - 1)
            candidates = (
                output_tile
                for origin in origins[lower:upper]
                for output_tile in producer_by_origin[origin]
            )
        for output_tile in candidates:
            overlaps, is_exact = _logical_tiles_overlap(output_tile, input_tile)
            exact = exact and is_exact
            if not is_exact:
                break
            if overlaps:
                producer_origins.add(output_tile.origin)
                consumer_tiles.add(access.output.origin)
                matched = True
        if exact and not matched:
            raise InvalidSchedule(f"{consumer_region_id} reads no producer tile for {value_id}")

    if not exact:
        return RegionDependency(
            producer_region_id,
            consumer_region_id,
            value_id,
            DependencyKind.PRODUCER_TO_CONSUMER,
            _output_tiles(producer_map),
            tuple(access.output.origin for access in consumer_accesses),
            True,
            "input axes do not permit exact tile-overlap analysis",
        )
    return RegionDependency(
        producer_region_id,
        consumer_region_id,
        value_id,
        DependencyKind.PRODUCER_TO_CONSUMER,
        tuple(sorted(producer_origins)),
        tuple(sorted(consumer_tiles)),
    )


def _logical_tiles_overlap(producer_tile: object, consumer_tile: object) -> tuple[bool, bool]:
    if (
        len(producer_tile.origin) != len(consumer_tile.origin)
        or producer_tile.layout.shape != consumer_tile.layout.shape
    ):
        return False, False
    for producer_origin, consumer_origin, producer_extent, consumer_extent in zip(
        producer_tile.origin,
        consumer_tile.origin,
        producer_tile.shape,
        consumer_tile.shape,
        strict=True,
    ):
        producer_end = producer_origin + producer_extent
        consumer_end = consumer_origin + consumer_extent
        if max(producer_origin, consumer_origin) >= min(producer_end, consumer_end):
            return False, True
    return True, True


def _output_tiles(tile_map: TileMap) -> tuple[tuple[int, ...], ...]:
    return tuple(sorted(access.output.origin for access in tile_map.accesses))


def _consumer_tiles(tile_map: TileMap, value_id: str) -> tuple[tuple[int, ...], ...]:
    return tuple(
        sorted(
            access.output.origin
            for access in tile_map.accesses
            if any(input_tile.value_id == value_id for input_tile in access.inputs)
        )
    )


def _storage_order_dependencies(
    selection: BodySelectionPlan, tile_maps: Mapping[str, TileMap]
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
                # Only what the op writes: an index_put_'s index and values
                # (the cache position, the new rows) stay plain reads.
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
                    _storage_dependency(
                        earlier,
                        later,
                        DependencyKind.WRITE_AFTER_WRITE,
                        write_after_write,
                        "regions write the same storage",
                        tile_maps[earlier.region_id],
                        tile_maps[later.region_id],
                    )
                )
            write_after_read = writes[later.region_id] & reads[earlier.region_id]
            if write_after_read:
                dependencies.append(
                    _storage_dependency(
                        earlier,
                        later,
                        DependencyKind.WRITE_AFTER_READ,
                        write_after_read,
                        "later write overlaps an earlier read",
                        tile_maps[earlier.region_id],
                        tile_maps[later.region_id],
                    )
                )
    return tuple(dependencies)


def _storage_dependency(
    earlier: SelectedBody,
    later: SelectedBody,
    kind: DependencyKind,
    storage_ids: frozenset[str],
    reason: str,
    producer_map: TileMap,
    consumer_map: TileMap,
) -> RegionDependency:
    return RegionDependency(
        earlier.region_id,
        later.region_id,
        ",".join(sorted(storage_ids)),
        kind,
        _output_tiles(producer_map),
        _output_tiles(consumer_map),
        True,
        reason,
    )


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


def _worker_count(selection: BodySelectionPlan, tile_maps: Mapping[str, TileMap]) -> int:
    maximum_work = max((len(tile_map.accesses) for tile_map in tile_maps.values()), default=0)
    if maximum_work == 0:
        return 1
    if selection.target is None:
        return maximum_work
    active_blocks = min(
        selected.resources.maximum_active_blocks or 1 for selected in selection.selections
    )
    return min(maximum_work, selection.target.multiprocessor_count * active_blocks)


# Limits on what folds into a later interval: a folded producer runs on every
# worker by itself, so it must be a few rounds of memory latency for one CTA.
_FOLD_FAMILIES = frozenset({"elementwise", "copy", "reduction", "gather", "concat"})
_FOLD_MAX_ROUNDS_PER_PHASE = 2
_FOLD_MAX_ROUNDS = 6
_FOLD_MAX_PHASES = 6


def _fold_round_limits(device: Any, worker_count: int | None) -> tuple[int, int]:
    """Max rounds per folded phase and total rounds per interval, priced on ``device``."""
    if device is None or os.environ.get("MEGABAKE_FOLD_PRICED", "1") == "0":
        return _FOLD_MAX_ROUNDS_PER_PHASE, _FOLD_MAX_ROUNDS
    generic = device.bodies.get("generic", {})
    round_s = float(generic.get("round_s", 0.0))
    start_s = float(generic.get("start_s", 0.0))
    if round_s <= 0.0:
        return _FOLD_MAX_ROUNDS_PER_PHASE, _FOLD_MAX_ROUNDS
    overhead_s = device.barrier_s(worker_count) + device.sync.interval_skew_s + start_s
    per_phase = max(_FOLD_MAX_ROUNDS_PER_PHASE, min(4, int(overhead_s / round_s)))
    total = max(_FOLD_MAX_ROUNDS, per_phase * 2)
    return per_phase, total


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
    max_per_phase, max_total = _fold_round_limits(device, worker_count)
    graph = selection.graph
    threads = max(
        (selected.participants.participating_threads for selected in selection.selections),
        default=128,
    )
    converted = {
        region_id
        for conversion in selection.conversions
        for region_id in (conversion.source_region_id, conversion.target_region_id)
    }

    foldable = _norms_between_gemms(selection, selected_by_region)

    def rounds(region_id: str) -> int | None:
        selected = selected_by_region[region_id]
        program = selected.program
        if (
            not selected.body.recompute.allow_worker_recompute
            or program.family not in _FOLD_FAMILIES
            or program.absorbed_scatters
            # An absorbed norm's rstd reduction reads the whole hidden row;
            # recomputing it in every CTA is the L2-thrashing case the
            # absorption exists to avoid.
            or program.source_target == "rstd"
            or region_id in converted
            # Folded into its GEMMs instead (_fold_norms), which drops the
            # norm's work too.
            or region_id in foldable
        ):
            return None
        count = worker_rounds(program, threads, selected.body.recompute.elements_per_thread)
        return count if count <= max_per_phase else None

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
                    pending_rounds + sum(costs) <= max_total  # noqa: B023  # Called immediately; intentionally reads current pending state after flush().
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


def _norms_between_gemms(selection: BodySelectionPlan, selected_by_region) -> frozenset[str]:
    """Decode RMSNorms whose producers and readers are all swapAB GEMMs (the
    candidates of _fold_norms, which checks the rest on the schedule)."""
    norms = norm_semantics(selection.graph)
    if not norms or not any(
        _decode_attention(selected.program) for selected in selected_by_region.values()
    ):
        return frozenset()

    def gemm(region_id: str, *, produces: bool = False) -> bool:
        fold = selected_by_region[region_id].body.norm_fold
        return fold.can_produce if produces else fold.can_consume

    readers: dict[str, list[str]] = {}
    for selected in selection.selections:
        for producer in selected.dependencies:
            readers.setdefault(producer, []).append(selected.region_id)
    found = set()
    for region_id, semantics in norms.items():
        selected = selected_by_region.get(region_id)
        if selected is None or semantics.weight is None or semantics.residual is not None:
            continue
        producers = [r for r in selected.dependencies if r in selected_by_region]
        consumers = readers.get(region_id, [])
        if (
            len(producers) == 1
            and gemm(producers[0], produces=True)
            and consumers
            and all(gemm(consumer) for consumer in consumers)
        ):
            found.add(region_id)
    return frozenset(found)


def _recompute_assignments(
    region_id: str, work_items: tuple[WorkItem, ...], worker_count: int
) -> tuple[WorkerAssignment, ...]:
    return tuple(
        WorkerAssignment(worker_id, region_id, work_items) for worker_id in range(worker_count)
    )


def _worker_assignments(
    region_id: str, work_items: tuple[WorkItem, ...], worker_count: int
) -> tuple[WorkerAssignment, ...]:
    quotient, remainder = divmod(len(work_items), worker_count)
    start = 0
    assignments: list[WorkerAssignment] = []
    for worker_id in range(worker_count):
        count = quotient + (1 if worker_id < remainder else 0)
        assignments.append(
            WorkerAssignment(
                worker_id,
                region_id,
                work_items[start : start + count],
            )
        )
        start += count
    return tuple(assignments)
