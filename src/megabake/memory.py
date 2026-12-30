"""Multi-space O(W log W) sweep-line storage allocation, launch requirement
derivation, and core plan/barrier-elision verification."""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .backends.interface import TargetSpec
from .graph import (
    DTYPE_BYTES,
    ComputeGraph,
    op_written_values,
    root_storage_id,
    storage_roots,
)
from .ir import Accumulator, Binary, Cast, Load
from .plan import (
    BodySelectionPlan,
    KernelPlan,
    TensorBufferLayout,
)
from .planner import region_layouts
from .safety import barrier_intervals, verify_barrier_elisions
from .schedule import PhaseSchedule, ScheduledPhase


class InvalidStorage(ValueError):
    pass


@dataclass(frozen=True)
class StorageLifetime:
    start_phase: int
    end_phase: int
    reader_region_ids: tuple[str, ...]


@dataclass(frozen=True)
class GlobalStorageAssignment:
    storage_id: str
    value_id: str
    producer_region_id: str
    offset_bytes: int
    size_bytes: int
    required_bytes: int
    alignment_bytes: int
    layout: TensorBufferLayout
    lifetime: StorageLifetime
    memory_space: str = "hbm"


@dataclass(frozen=True)
class TensorBinding:
    value_id: str
    storage_id: str
    kind: str
    layout: TensorBufferLayout | None
    region_ids: tuple[str, ...] = ()
    binding_name: str | None = None
    aliases: tuple[str, ...] = ()
    memory_space: str = "hbm"

    @property
    def boundary(self) -> bool:
        return self.kind in {"input", "parameter", "output", "state", "alias"}


@dataclass(frozen=True)
class WorkerScratchPhase:
    region_id: str
    phase_index: int
    size_bytes: int
    alignment_bytes: int
    body_data_offset_bytes: int
    barrier_offsets: Mapping[str, int]
    descriptor_offsets: Mapping[str, int]
    lifetime: StorageLifetime


@dataclass(frozen=True)
class WorkerScratchPlan:
    offset_bytes: int
    size_bytes: int
    alignment_bytes: int
    phases: tuple[WorkerScratchPhase, ...]


@dataclass(frozen=True)
class StoragePlan:
    workspace: tuple[GlobalStorageAssignment, ...]
    bindings: tuple[TensorBinding, ...]
    worker_scratch: WorkerScratchPlan

    @property
    def workspace_bytes(self) -> int:
        return self.bytes_for_space("hbm")

    def bytes_for_space(self, space: str) -> int:
        return max(
            (
                assignment.offset_bytes + assignment.size_bytes
                for assignment in self.workspace
                if assignment.memory_space == space
            ),
            default=0,
        )

    @property
    def spaces(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(assignment.memory_space for assignment in self.workspace))

    @property
    def worker_scratch_bytes(self) -> int:
        return self.worker_scratch.size_bytes

    def peak_live_bytes_for_space(self, memory_space: str | None) -> int:
        deltas: dict[int, int] = {}
        for assignment in self.workspace:
            if memory_space is not None and assignment.memory_space != memory_space:
                continue
            start = assignment.lifetime.start_phase
            end = assignment.lifetime.end_phase
            if start < end and assignment.size_bytes:
                deltas[start] = deltas.get(start, 0) + assignment.size_bytes
                deltas[end] = deltas.get(end, 0) - assignment.size_bytes
        live = 0
        peak = 0
        for phase in sorted(deltas):
            live += deltas[phase]
            peak = max(peak, live)
        return peak

    @property
    def peak_live_workspace_bytes(self) -> int:
        return self.peak_live_bytes_for_space(None)


@dataclass(frozen=True)
class LaunchRequirements:
    worker_count: int
    threads_per_worker: int
    cooperative: bool
    dynamic_scratch_bytes: int
    private_state_per_thread: int
    architecture: str
    required_active_workers: int
    max_active_workers_per_unit: int | None
    required_scratch_bytes: int
    required_workspace_bytes: int


def assign_storage(plan: PhaseSchedule, *, reuse_workspace: bool = True) -> KernelPlan:
    """Assign multi-space storage to every value in O(W log W).

    ``reuse_workspace=False`` keeps each intermediate in its own slice so
    diagnostics can inspect every value after execution. Does not invoke
    target execution planning; targets populate ``plan.target_execution`` and
    ``plan.barrier_elisions`` once via ``TargetBackend``.
    """
    if not isinstance(plan, PhaseSchedule):
        raise InvalidStorage("assign_storage expects a PhaseSchedule")
    if plan.selection is None:
        raise InvalidStorage("phase schedule is missing its body selection")
    selection = plan.selection
    if not selection.report.complete:
        raise InvalidStorage("cannot assign storage to unsupported regions")
    if selection.target is None:
        raise InvalidStorage("body selection is missing target facts")
    if selection.graph is None:
        raise InvalidStorage("body selection is missing its source graph")
    if plan.dependency_plan is None:
        raise InvalidStorage("phase schedule is missing its dependency plan")

    layouts = {selected.region_id: region_layouts(selected) for selected in selection.selections}
    min_alignment = selection.target.min_buffer_alignment_bytes
    workspace_requests: list[_WorkspaceRequest] = []
    bindings: list[TensorBinding] = []

    consumers = _build_consumers(selection)
    output_roots = _output_storage_roots(selection.graph)
    boundary_ids = _direct_boundary_ids(selection.graph)
    alias_pairs = _residual_alias_pairs(
        selection,
        boundary_ids,
        phases=plan.phases,
        consumers=consumers,
        output_roots=output_roots,
    )

    def alias_root(value_id: str) -> str:
        seen: set[str] = set()
        while value_id in alias_pairs and value_id not in seen:
            seen.add(value_id)
            value_id = alias_pairs[value_id]
        return value_id

    alias_roots = {output: alias_root(output) for output in alias_pairs}
    alias_readers: dict[str, list[str]] = {}
    for output, root in alias_roots.items():
        alias_readers.setdefault(root, []).extend(consumers.get(output, ()))
    phase_by_region = {phase.region_id: phase for phase in plan.phases}
    interval_end_by_phase = {
        phase.index: iv.end_pos + 1
        for iv in barrier_intervals(plan.phases)
        for phase in iv.phases
    }
    persistent_spaces = {
        space.name: space for space in selection.target.persistent_on_chip_spaces()
    }

    for selected in selection.selections:
        for value_id in selected.outputs:
            out_contract = selected.body.layouts.outputs.get(value_id)
            out_base_layout = (
                TensorBufferLayout.from_contract(out_contract)
                if out_contract is not None
                else layouts[selected.region_id][0]
            )
            if value_id in selection.graph.outputs or _aliases_boundary(
                value_id, selection.graph, boundary_ids
            ):
                continue
            if value_id in output_roots:
                bindings.append(
                    TensorBinding(
                        value_id=value_id,
                        storage_id=value_id,
                        kind="output",
                        layout=_value_shaped(out_base_layout, selection.graph.values[value_id]),
                        region_ids=(selected.region_id, *consumers.get(value_id, ())),
                    )
                )
                continue
            if value_id in alias_roots:
                bindings.append(
                    TensorBinding(
                        value_id=value_id,
                        storage_id=alias_roots[value_id],
                        kind="workspace",
                        layout=_value_shaped(out_base_layout, selection.graph.values[value_id]),
                        region_ids=(selected.region_id, *consumers.get(value_id, ())),
                    )
                )
                continue

            source_layout = _value_shaped(out_base_layout, selection.graph.values[value_id])
            aliased_values = tuple(
                vid for vid, root_id in alias_roots.items() if root_id == value_id
            )
            consumer_layouts = tuple(
                layout
                for vid in (value_id, *aliased_values)
                for region_id in consumers.get(vid, ())
                for candidate_id, layout in layouts[region_id][1]
                if candidate_id == vid
            )
            preferred_space = selected.body.memory.preferred_output_space
            target_space = preferred_space if preferred_space in persistent_spaces else "hbm"
            space_align = (
                persistent_spaces[target_space].alignment_bytes
                if target_space in persistent_spaces
                else min_alignment
            )
            readers = (*consumers.get(value_id, ()), *alias_readers.get(value_id, ()))
            workspace_requests.append(
                _make_workspace_request(
                    value_id,
                    value_id,
                    selected.region_id,
                    (source_layout, *consumer_layouts),
                    readers,
                    plan.phases,
                    space_align,
                    memory_space=target_space,
                    phase_by_region=phase_by_region,
                    interval_end_by_phase=interval_end_by_phase,
                )
            )
            bindings.append(
                TensorBinding(
                    value_id=value_id,
                    storage_id=value_id,
                    kind="workspace",
                    layout=source_layout,
                    region_ids=(selected.region_id, *consumers.get(value_id, ())),
                    memory_space=target_space,
                )
            )

    bindings.extend(_boundary_bindings(selection, layouts, consumers_map=consumers))
    bindings = _deduplicate_bindings(bindings)
    worker_scratch = _worker_scratch(plan)
    scratch_by_space = _worker_scratch_bytes_by_space(plan.phases, worker_scratch)
    persistent_limits = {
        space.name: (
            max(0, space.capacity_bytes - scratch_by_space.get(space.name, 0))
            if space.capacity_bytes is not None
            else None
        )
        for space in selection.target.persistent_on_chip_spaces()
    }
    offsets, assigned_spaces = _allocate_multi_space_workspace(
        workspace_requests,
        min_alignment=min_alignment,
        reuse_workspace=reuse_workspace,
        space_capacities=persistent_limits,
    )
    bindings = [
        replace(binding, memory_space=assigned_spaces.get(binding.storage_id, binding.memory_space))
        for binding in bindings
    ]
    workspace = tuple(
        GlobalStorageAssignment(
            request.storage_id,
            request.value_id,
            request.producer_region_id,
            offsets[request.storage_id],
            request.size_bytes,
            request.required_bytes,
            request.alignment_bytes,
            request.layout,
            request.lifetime,
            assigned_spaces[request.storage_id],
        )
        for request in workspace_requests
    )
    storage = StoragePlan(workspace, tuple(bindings), worker_scratch)
    launch = _launch_requirements(plan, selection.target, storage)
    return KernelPlan(
        selection=selection,
        dependencies=plan.dependency_plan,
        phases=plan.phases,
        storage=storage,
        launch=launch,
    )


def _worker_scratch_bytes_by_space(
    phases: Sequence[ScheduledPhase],
    worker_scratch: WorkerScratchPlan,
) -> dict[str, int]:
    """Peak worker-scratch bytes per memory space across all scheduled phases."""
    scratch_by_space: dict[str, int] = {}
    for phase_layout, phase in zip(worker_scratch.phases, phases, strict=True):
        space_name = phase.body.scratch.memory_space
        if phase_layout.size_bytes > scratch_by_space.get(space_name, 0):
            scratch_by_space[space_name] = phase_layout.size_bytes
    return scratch_by_space


def distinct_workspace(plan: KernelPlan) -> KernelPlan:
    """The same plan with every workspace value in its own slice per memory space."""
    target = plan.selection.target
    min_alignment = target.min_buffer_alignment_bytes if target is not None else 128
    scratch_by_space = _worker_scratch_bytes_by_space(plan.phases, plan.storage.worker_scratch)
    space_caps = (
        {
            space.name: max(0, space.capacity_bytes - scratch_by_space.get(space.name, 0))
            for space in target.persistent_on_chip_spaces()
            if space.capacity_bytes is not None
        }
        if target is not None
        else {}
    )
    workspace = []
    assigned_spaces: dict[str, str] = {}
    ends: dict[str, int] = {}
    for assignment in plan.storage.workspace:
        space_name = assignment.memory_space
        align = max(min_alignment, assignment.alignment_bytes)
        end = ends.get(space_name, 0)
        offset = _round_up(end, align)
        cap = space_caps.get(space_name)
        if cap is not None and offset + assignment.size_bytes > cap:
            space_name = "hbm"
            end = ends.get(space_name, 0)
            offset = _round_up(end, align)
        assigned_spaces[assignment.storage_id] = space_name
        workspace.append(
            replace(
                assignment,
                offset_bytes=offset,
                alignment_bytes=align,
                memory_space=space_name,
            )
        )
        ends[space_name] = offset + assignment.size_bytes
    bindings = tuple(
        replace(binding, memory_space=assigned_spaces.get(binding.storage_id, binding.memory_space))
        for binding in plan.storage.bindings
    )
    new_storage = replace(plan.storage, workspace=tuple(workspace), bindings=bindings)
    distinct = replace(
        plan,
        storage=new_storage,
        launch=replace(plan.launch, required_workspace_bytes=new_storage.workspace_bytes),
    )
    verify_plan(distinct)
    return distinct


def verify_plan(plan: KernelPlan) -> None:
    if not isinstance(plan, KernelPlan):
        raise InvalidStorage("verify_plan expects a KernelPlan")
    if not plan.selection.report.complete:
        raise InvalidStorage("kernel plan contains unsupported regions")
    if plan.selection.target is None or plan.selection.graph is None:
        raise InvalidStorage("kernel plan is missing target or source graph")

    phase_regions = tuple(phase.region_id for phase in plan.phases)
    selected_regions = tuple(selected.region_id for selected in plan.selection.selections)
    if phase_regions != selected_regions:
        raise InvalidStorage("scheduled phases do not cover the selected bodies")
    if plan.dependencies is None:
        raise InvalidStorage("kernel plan is missing its dependency plan")

    output_binding_ids = {
        binding.value_id for binding in plan.storage.bindings if binding.kind == "output"
    }
    for value_id in plan.selection.graph.outputs:
        if value_id not in output_binding_ids:
            raise InvalidStorage(f"missing output binding for {value_id}")

    completed_before_barrier: set[str] = set()
    completed_in_interval: set[str] = set()
    phase_by_region = {phase.region_id: phase for phase in plan.phases}
    for phase in plan.phases:
        expected = tuple(sorted(plan.dependencies.prerequisites_for(phase.region_id)))
        if phase.dependencies != expected:
            raise InvalidStorage(f"{phase.region_id} phase dependencies are inconsistent")
        for prerequisite in phase.dependencies:
            if prerequisite in completed_before_barrier:
                continue
            if prerequisite in completed_in_interval:
                if prerequisite in phase.counted or phase_by_region[prerequisite].recompute:
                    continue
                raise InvalidStorage(
                    f"{phase.region_id} depends on same-interval phase {prerequisite} "
                    "without a barrier, recompute, or counted wait"
                )
            raise InvalidStorage(f"{phase.region_id} has a prerequisite in a later phase")
        completed_in_interval.add(phase.region_id)
        if phase.barrier is not None:
            completed_before_barrier.update(completed_in_interval)
            completed_in_interval.clear()

    binding_by_region_value = {
        (region_id, binding.value_id): binding
        for binding in plan.storage.bindings
        for region_id in binding.region_ids
    }
    selected_by_region = {selected.region_id: selected for selected in plan.selection.selections}
    for phase in plan.phases:
        for value_id in _phase_values(phase, plan.selection, selected_by_region):
            if (phase.region_id, value_id) not in binding_by_region_value:
                raise InvalidStorage(f"{phase.region_id} has no storage binding for {value_id}")

    workspace_ids = {assignment.storage_id for assignment in plan.storage.workspace}
    boundary_storage_ids = {
        binding.storage_id for binding in plan.storage.bindings if binding.boundary
    }
    for binding in plan.storage.bindings:
        if binding.boundary and binding.storage_id in workspace_ids:
            raise InvalidStorage(f"boundary binding {binding.value_id} uses workspace storage")

    space_sizes: dict[str, int] = {}
    workspace_space_by_id: dict[str, str] = {}
    for assignment in plan.storage.workspace:
        workspace_space_by_id[assignment.storage_id] = assignment.memory_space
        end_byte = assignment.offset_bytes + assignment.size_bytes
        if end_byte > space_sizes.get(assignment.memory_space, 0):
            space_sizes[assignment.memory_space] = end_byte

    scratch_by_space = _worker_scratch_bytes_by_space(plan.phases, plan.storage.worker_scratch)
    for space in plan.selection.target.persistent_on_chip_spaces():
        used = space_sizes.get(space.name, 0) + scratch_by_space.get(space.name, 0)
        if space.capacity_bytes is not None and used > space.capacity_bytes:
            raise InvalidStorage(
                f"workspace space {space.name!r} uses {used} bytes "
                f"(workspace {space_sizes.get(space.name, 0)} + scratch "
                f"{scratch_by_space.get(space.name, 0)}), exceeding capacity {space.capacity_bytes}"
            )

    for assignment in plan.storage.workspace:
        if assignment.offset_bytes % assignment.alignment_bytes:
            raise InvalidStorage(f"workspace slice {assignment.storage_id} is misaligned")
        if assignment.size_bytes < assignment.required_bytes:
            raise InvalidStorage(f"workspace slice {assignment.storage_id} is undersized")

        lifetime = assignment.lifetime
        if lifetime.start_phase < 0 or lifetime.end_phase > len(plan.phases):
            raise InvalidStorage(f"workspace slice {assignment.storage_id} has an invalid lifetime")
        if lifetime.start_phase >= lifetime.end_phase:
            raise InvalidStorage(f"workspace slice {assignment.storage_id} has an empty lifetime")
        producer = phase_by_region.get(assignment.producer_region_id)
        if producer is None or producer.index != lifetime.start_phase:
            raise InvalidStorage(f"workspace slice {assignment.storage_id} has an invalid producer")
        for region_id in lifetime.reader_region_ids:
            reader = phase_by_region.get(region_id)
            if reader is None or not lifetime.start_phase <= reader.index < lifetime.end_phase:
                raise InvalidStorage(
                    f"workspace slice {assignment.storage_id} has an invalid reader"
                )

    for binding in plan.storage.bindings:
        if (
            not binding.boundary
            and binding.storage_id not in workspace_ids
            and binding.storage_id not in boundary_storage_ids
        ):
            raise InvalidStorage(
                f"internal binding {binding.value_id} references unknown storage {binding.storage_id}"
            )
        assigned_space = workspace_space_by_id.get(binding.storage_id)
        if assigned_space is not None and binding.memory_space != assigned_space:
            raise InvalidStorage(
                f"binding {binding.value_id} targets memory_space {binding.memory_space!r} "
                f"but storage {binding.storage_id} lives in {assigned_space!r}"
            )

    _verify_workspace_non_overlap(plan.storage.workspace)
    _verify_worker_scratch(plan)
    _verify_launch(plan)
    _verify_collective_participation(plan)
    _verify_state_bindings(plan)
    verify_barrier_elisions(plan, plan.barrier_elisions)


def _verify_workspace_non_overlap(workspace: Sequence[GlobalStorageAssignment]) -> None:
    """O(W log W) sweep-line verification that no two workspace slices in the
    same memory space overlap in both lifetime and byte range."""
    by_space: dict[str, list[GlobalStorageAssignment]] = {}
    for assignment in workspace:
        if assignment.size_bytes > 0:
            by_space.setdefault(assignment.memory_space, []).append(assignment)
    for assignments in by_space.values():
        if len(assignments) < 2:
            continue
        events: list[tuple[int, int, int, int, str]] = []
        for a in assignments:
            end_byte = a.offset_bytes + a.size_bytes
            events.append((a.lifetime.start_phase, 1, a.offset_bytes, end_byte, a.storage_id))
            events.append((a.lifetime.end_phase, 0, a.offset_bytes, end_byte, a.storage_id))
        events.sort()
        active: list[tuple[int, int, str]] = []
        for _, kind, offset, end_byte, storage_id in events:
            item = (offset, end_byte, storage_id)
            if kind == 0:
                pos = bisect.bisect_left(active, item)
                if pos < len(active) and active[pos] == item:
                    active.pop(pos)
                continue
            pos = bisect.bisect_left(active, item)
            if pos > 0 and active[pos - 1][1] > offset:
                raise InvalidStorage(f"workspace slice {active[pos - 1][2]} overlaps {storage_id}")
            if pos < len(active) and active[pos][0] < end_byte:
                raise InvalidStorage(f"workspace slice {storage_id} overlaps {active[pos][2]}")
            active.insert(pos, item)


def _build_consumers(selection: BodySelectionPlan) -> dict[str, tuple[str, ...]]:
    consumers: dict[str, list[str]] = {}
    graph = selection.graph
    assert graph is not None
    for selected in selection.selections:
        for value_id in selected.inputs:
            related = {value_id, *storage_roots(graph.values, value_id)}
            # Walk direct alias chains so intermediate alias value IDs also record consumers.
            pending = [value_id]
            seen = {value_id}
            while pending:
                cur = pending.pop()
                val = graph.values.get(cur)
                if val is None:
                    continue
                for nxt in (val.storage_relation.storage_id, *val.storage_relation.aliases):
                    if nxt is not None and nxt not in seen:
                        seen.add(nxt)
                        related.add(nxt)
                        pending.append(nxt)
            for consumer_id in related:
                consumers.setdefault(consumer_id, []).append(selected.region_id)
    return {value_id: tuple(dict.fromkeys(rids)) for value_id, rids in consumers.items()}


def _output_storage_roots(graph: ComputeGraph) -> frozenset[str]:
    roots: set[str] = set()
    for out_id in graph.outputs:
        for root_id in storage_roots(graph.values, out_id):
            if root_id != out_id:
                roots.add(root_id)
        pending = [out_id]
        seen = {out_id}
        while pending:
            val = graph.values.get(pending.pop())
            if val is None:
                continue
            for rel in (*val.storage_relation.aliases, val.storage_relation.storage_id):
                if rel is not None and rel != out_id and rel not in seen:
                    seen.add(rel)
                    roots.add(rel)
                    pending.append(rel)
    return frozenset(roots)


def _direct_boundary_ids(graph: ComputeGraph) -> frozenset[str]:
    parameter_names = set(getattr(graph.runtime_context, "parameter_names", None) or ())
    return frozenset(
        value_id for value_id in (*graph.inputs, *graph.outputs) if value_id in graph.values
    ) | frozenset(
        value_id
        for value_id, value in graph.values.items()
        if value.binding_name in parameter_names
    )


def _aliases_boundary(
    value_id: str, graph: ComputeGraph, boundary_ids: frozenset[str]
) -> bool:
    if value_id in boundary_ids:
        return True
    if storage_roots(graph.values, value_id) & boundary_ids:
        return True
    pending = [value_id]
    seen = {value_id}
    while pending:
        val = graph.values.get(pending.pop())
        if val is None:
            continue
        for alias in val.storage_relation.aliases:
            if alias in boundary_ids:
                return True
            if alias not in seen:
                seen.add(alias)
                pending.append(alias)
    return False


def _pure_residual_add_load(program: Any) -> tuple[str, str] | None:
    """``(load_id, value_id)`` of a ``residual + acc`` post expression, else None."""
    post = getattr(program, "post", None)
    if isinstance(post, Cast):
        post = post.operand
    if not isinstance(post, Binary) or post.operator != "add":
        return None

    def accumulator(expr: Any) -> bool:
        return isinstance(expr, Accumulator) or (
            isinstance(expr, Cast) and isinstance(expr.operand, Accumulator)
        )

    def load_id_of(expr: Any) -> str | None:
        if isinstance(expr, Load):
            return expr.load_id
        if isinstance(expr, Cast) and isinstance(expr.operand, Load):
            return expr.operand.load_id
        return None

    if accumulator(post.lhs) and load_id_of(post.rhs) is not None:
        load_id = load_id_of(post.rhs)
    elif accumulator(post.rhs) and load_id_of(post.lhs) is not None:
        load_id = load_id_of(post.lhs)
    else:
        return None
    for load in program.loads:
        if load.id == load_id:
            return (load.id, load.value_id)
    return None


def _residual_alias_pairs(
    selection: BodySelectionPlan,
    boundary_ids: frozenset[str],
    *,
    phases: Sequence[ScheduledPhase] = (),
    consumers: Mapping[str, tuple[str, ...]] | None = None,
    output_roots: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """{contraction output -> residual workspace} for an in-place residual-add
    epilogue when ``MemoryContract.inplace_output_accumulation`` is enabled."""
    graph = selection.graph
    assert graph is not None
    if consumers is None:
        consumers = _build_consumers(selection)
    interval_by_region = {
        phase.region_id: iv.index
        for iv in barrier_intervals(phases)
        for phase in iv.phases
    }
    consumers_by_root: dict[str, set[str]] = {}
    for value_id, rids in consumers.items():
        consumers_by_root.setdefault(root_storage_id(graph.values, value_id), set()).update(rids)
    producers_by_root: dict[str, set[str]] = {}
    for selected in selection.selections:
        for output_id in selected.outputs:
            producers_by_root.setdefault(root_storage_id(graph.values, output_id), set()).add(
                selected.region_id
            )

    pairs: dict[str, str] = {}
    claimed_roots: set[str] = set()
    for selected in selection.selections:
        program = selected.program
        if program.family != "contraction" or not selected.body.memory.inplace_output_accumulation:
            continue
        output = program.store.value_id
        res_info = _pure_residual_add_load(program)
        if res_info is None:
            continue
        res_load_id, residual = res_info
        res_root = root_storage_id(graph.values, residual)
        if any(
            load.id != res_load_id and root_storage_id(graph.values, load.value_id) == res_root
            for load in program.loads
        ):
            continue
        if (
            res_root in claimed_roots
            or output in graph.outputs
            or residual in graph.outputs
            or res_root in graph.outputs
            or output in output_roots
            or residual in output_roots
            or res_root in output_roots
        ):
            continue
        if output in boundary_ids or _aliases_boundary(output, graph, boundary_ids):
            continue
        if res_root in boundary_ids or _aliases_boundary(residual, graph, boundary_ids):
            continue
        out_val = graph.values.get(output)
        res_val = graph.values.get(residual)
        if (
            out_val is None
            or res_val is None
            or out_val.dtype != res_val.dtype
            or out_val.shape is None
            or res_val.shape is None
            or out_val.strides is None
            or res_val.strides is None
        ):
            continue
        out_layout = TensorBufferLayout(out_val.dtype, tuple(out_val.shape), tuple(out_val.strides), 1)
        res_layout = TensorBufferLayout(res_val.dtype, tuple(res_val.shape), tuple(res_val.strides), 1)
        if not out_layout.same_dense_memory(res_layout):
            continue
        if interval_by_region:
            my_iv = interval_by_region.get(selected.region_id)
            if my_iv is None:
                continue
            other_consumers = [
                rid for rid in consumers_by_root.get(res_root, ()) if rid != selected.region_id
            ]
            if any(interval_by_region.get(rid, my_iv) >= my_iv for rid in other_consumers):
                continue
            other_producers = [
                rid for rid in producers_by_root.get(res_root, ()) if rid != selected.region_id
            ]
            if any(interval_by_region.get(rid, my_iv) >= my_iv for rid in other_producers):
                continue
        pairs[output] = res_root
        claimed_roots.add(res_root)
    return pairs


@dataclass(frozen=True)
class _WorkspaceRequest:
    storage_id: str
    value_id: str
    producer_region_id: str
    size_bytes: int
    required_bytes: int
    alignment_bytes: int
    layout: TensorBufferLayout
    lifetime: StorageLifetime
    memory_space: str = "hbm"


def _make_workspace_request(
    storage_id: str,
    value_id: str,
    producer_region_id: str,
    layouts: tuple[TensorBufferLayout, ...],
    reader_region_ids: tuple[str, ...],
    phases: tuple[ScheduledPhase, ...],
    min_alignment: int = 128,
    *,
    memory_space: str = "hbm",
    phase_by_region: Mapping[str, ScheduledPhase] | None = None,
    interval_end_by_phase: Mapping[int, int] | None = None,
) -> _WorkspaceRequest:
    if not layouts:
        raise InvalidStorage(f"workspace value {value_id} has no layout")
    required_bytes = max(_layout_size_bytes(layout) for layout in layouts)
    alignment_bytes = max(min_alignment, *(layout.alignment_bytes for layout in layouts))
    size = _round_up(required_bytes, min_alignment)
    if phase_by_region is None:
        phase_by_region = {phase.region_id: phase for phase in phases}
    producer = phase_by_region.get(producer_region_id)
    if producer is None:
        raise InvalidStorage(f"workspace value {value_id} has no producer phase")
    readers = tuple(
        sorted(
            (phase_by_region[region_id] for region_id in reader_region_ids),
            key=lambda phase: phase.index,
        )
    )
    last_use = max((reader.index for reader in readers), default=producer.index)
    last_use = max(last_use, producer.index)
    if interval_end_by_phase is not None and last_use in interval_end_by_phase:
        end_phase = interval_end_by_phase[last_use]
    else:
        end_phase = next(
            (iv.end_pos + 1 for iv in barrier_intervals(phases) if iv.start_pos <= last_use <= iv.end_pos),
            last_use + 1,
        )
    return _WorkspaceRequest(
        storage_id,
        value_id,
        producer_region_id,
        size,
        required_bytes,
        alignment_bytes,
        layouts[0],
        StorageLifetime(
            producer.index,
            end_phase,
            tuple(dict.fromkeys(reader_region_ids)),
        ),
        memory_space,
    )


def _allocate_multi_space_workspace(
    requests: Sequence[_WorkspaceRequest],
    *,
    min_alignment: int = 128,
    reuse_workspace: bool = True,
    space_capacities: Mapping[str, int | None] = (),
    spill_space: str = "hbm",
) -> tuple[dict[str, int], dict[str, str]]:
    """Allocate each memory space independently in O(W log W); spill on-chip
    persistent allocations to ``spill_space`` when a space exceeds its capacity."""
    by_space: dict[str, list[_WorkspaceRequest]] = {}
    for req in requests:
        by_space.setdefault(req.memory_space, []).append(req)
    offsets: dict[str, int] = {}
    assigned_spaces: dict[str, str] = {}
    spilled: list[_WorkspaceRequest] = []
    caps = dict(space_capacities)
    for space, space_reqs in list(by_space.items()):
        if space == spill_space:
            continue
        kept_offsets, _, space_spilled = _allocate_space_workspace(
            space_reqs,
            capacity=caps.get(space),
            min_alignment=min_alignment,
            reuse_workspace=reuse_workspace,
        )
        for sid, off in kept_offsets.items():
            offsets[sid] = off
            assigned_spaces[sid] = space
        for req in space_spilled:
            spilled.append(replace(req, memory_space=spill_space))
    backing_reqs = [*by_space.get(spill_space, ()), *spilled]
    if backing_reqs:
        backing_offsets, _, _ = _allocate_space_workspace(
            backing_reqs,
            capacity=None,
            min_alignment=min_alignment,
            reuse_workspace=reuse_workspace,
        )
        for req in backing_reqs:
            offsets[req.storage_id] = backing_offsets[req.storage_id]
            assigned_spaces[req.storage_id] = spill_space
    return offsets, assigned_spaces


def _allocate_space_workspace(
    requests: Sequence[_WorkspaceRequest],
    *,
    capacity: int | None = None,
    min_alignment: int = 128,
    reuse_workspace: bool = True,
) -> tuple[dict[str, int], int, list[_WorkspaceRequest]]:
    """O(W log W) sweep-line interval allocator with optional ``capacity`` cap."""
    if not reuse_workspace:
        offsets: dict[str, int] = {}
        spilled: list[_WorkspaceRequest] = []
        end = 0
        for request in requests:
            align = max(min_alignment, request.alignment_bytes)
            start = _round_up(end, align)
            if capacity is not None and start + request.size_bytes > capacity:
                spilled.append(request)
                continue
            offsets[request.storage_id] = start
            end = start + request.size_bytes
        return offsets, _round_up(end, min_alignment), spilled

    request_by_id = {request.storage_id: request for request in requests}
    events: list[tuple[int, int, int, str]] = []
    for request in requests:
        events.append((request.lifetime.start_phase, 1, -request.size_bytes, request.storage_id))
        events.append((request.lifetime.end_phase, 0, 0, request.storage_id))
    events.sort()

    offsets = {}
    spilled = []
    free_ranges: list[tuple[int, int]] = []
    peak = 0
    for _, event_kind, _, storage_id in events:
        request = request_by_id[storage_id]
        if event_kind == 0:
            if storage_id not in offsets:
                continue
            start = offsets[storage_id]
            end = start + request.size_bytes
            pos = bisect.bisect_left(free_ranges, (start, end))
            if pos > 0 and free_ranges[pos - 1][1] >= start:
                pos -= 1
                start = free_ranges[pos][0]
                end = max(free_ranges[pos][1], end)
                free_ranges[pos] = (start, end)
            else:
                free_ranges.insert(pos, (start, end))
            while pos + 1 < len(free_ranges) and free_ranges[pos + 1][0] <= end:
                end = max(end, free_ranges[pos + 1][1])
                free_ranges[pos] = (start, end)
                free_ranges.pop(pos + 1)
            continue

        align = max(min_alignment, request.alignment_bytes)
        best_waste = -1
        best_offset = 0
        best_index = -1
        for range_index, (start, end) in enumerate(free_ranges):
            offset = _round_up(start, align)
            rem = end - offset - request.size_bytes
            if rem >= 0 and (
                best_index < 0 or rem < best_waste or (rem == best_waste and offset < best_offset)
            ):
                best_waste = rem
                best_offset = offset
                best_index = range_index
        if best_index >= 0:
            start, end = free_ranges.pop(best_index)
            offset = best_offset
            insert_at = best_index
            if start < offset:
                free_ranges.insert(insert_at, (start, offset))
                insert_at += 1
            if offset + request.size_bytes < end:
                free_ranges.insert(insert_at, (offset + request.size_bytes, end))
        else:
            offset = _round_up(peak, align)
            if capacity is not None and offset + request.size_bytes > capacity:
                spilled.append(request)
                continue
            peak = offset + request.size_bytes
        offsets[storage_id] = offset
    return offsets, _round_up(peak, min_alignment), spilled


def _boundary_bindings(
    selection: BodySelectionPlan,
    layouts: Mapping[str, tuple[TensorBufferLayout, tuple[tuple[str, TensorBufferLayout], ...]]],
    *,
    consumers_map: Mapping[str, tuple[str, ...]] | None = None,
) -> list[TensorBinding]:
    graph = selection.graph
    assert graph is not None
    parameter_names = set(getattr(graph.runtime_context, "parameter_names", None) or ())
    state_value_ids = _state_value_ids(graph)
    if consumers_map is None:
        consumers_map = _build_consumers(selection)
    first_input_layout: dict[str, TensorBufferLayout] = {}
    output_regions_by_value: dict[str, list[str]] = {}
    for selected in selection.selections:
        for candidate_id, candidate_layout in layouts[selected.region_id][1]:
            first_input_layout.setdefault(candidate_id, candidate_layout)
        for output_id in selected.outputs:
            output_regions_by_value.setdefault(output_id, []).append(selected.region_id)

    bindings: list[TensorBinding] = []
    bound: set[str] = set()

    def add_binding(value_id: str, kind: str) -> None:
        bindings.append(
            _make_boundary_binding(
                value_id,
                selection,
                layouts,
                kind,
                first_input_layout=first_input_layout,
                output_regions_by_value=output_regions_by_value,
                consumers_map=consumers_map,
            )
        )
        bound.add(value_id)

    for value_id in graph.inputs:
        value = graph.values[value_id]
        if value.binding_name in parameter_names:
            kind = "parameter"
        elif value_id in state_value_ids:
            kind = "state"
        else:
            kind = "input"
        add_binding(value_id, kind)

    bound_param_ids = {binding.value_id for binding in bindings if binding.kind == "parameter"}
    for value_id, value in graph.values.items():
        if value.binding_name in parameter_names and value_id not in bound_param_ids:
            add_binding(value_id, "parameter")

    for value_id in graph.outputs:
        add_binding(value_id, "output")

    selected_outputs = set(output_regions_by_value)
    for selected in selection.selections:
        for value_id in selected.inputs:
            if value_id not in selected_outputs and value_id not in bound:
                add_binding(value_id, "state" if value_id in state_value_ids else "alias")
    direct_boundary_ids = _direct_boundary_ids(graph)
    for selected in selection.selections:
        for value_id in selected.outputs:
            if value_id not in bound and _aliases_boundary(value_id, graph, direct_boundary_ids):
                add_binding(value_id, "alias")
    return bindings


def _state_value_ids(graph: ComputeGraph) -> frozenset[str]:
    graph_inputs = set(graph.inputs)
    state_ids: set[str] = set()
    for operation in graph.ops.values():
        if not (operation.effects.mutates_inputs or operation.effects.may_mutate_inputs):
            continue
        for value_id in op_written_values(operation):
            if value_id in graph_inputs:
                state_ids.add(value_id)
            state_ids.update(storage_roots(graph.values, value_id) & graph_inputs)
    return frozenset(state_ids)


def _verify_state_bindings(plan: KernelPlan) -> None:
    """Every input a region writes in place is a state binding, never workspace."""
    workspace_ids = {assignment.storage_id for assignment in plan.storage.workspace}
    kinds = {binding.value_id: binding.kind for binding in plan.storage.bindings}
    for selected in plan.selection.selections:
        for scatter in getattr(selected.program, "absorbed_scatters", ()):
            if scatter.target_value_id in workspace_ids or kinds.get(scatter.target_value_id) != "state":
                raise InvalidStorage(
                    f"scatter target {scatter.target_value_id} is not a state binding"
                )
        for _alias_id, target_id in getattr(selected.program, "inplace_targets", ()):
            if target_id in workspace_ids:
                raise InvalidStorage(
                    f"in-place target {target_id} cannot live in reusable workspace"
                )


def _make_boundary_binding(
    value_id: str,
    selection: BodySelectionPlan,
    layouts: Mapping[str, tuple[TensorBufferLayout, tuple[tuple[str, TensorBufferLayout], ...]]],
    kind: str,
    *,
    first_input_layout: Mapping[str, TensorBufferLayout] | None = None,
    output_regions_by_value: Mapping[str, Sequence[str]] | None = None,
    consumers_map: Mapping[str, tuple[str, ...]] | None = None,
) -> TensorBinding:
    graph = selection.graph
    assert graph is not None
    value = graph.values[value_id]
    if first_input_layout is not None:
        layout = first_input_layout.get(value_id)
    else:
        layout = None
        for selected in selection.selections:
            if value_id not in selected.inputs:
                continue
            for candidate_id, candidate_layout in layouts[selected.region_id][1]:
                if candidate_id == value_id:
                    layout = candidate_layout
                    break
            if layout is not None:
                break
    if layout is None and value.shape is not None and value.strides is not None:
        layout = TensorBufferLayout(
            dtype=value.dtype or "unknown",
            shape=value.shape,
            strides=value.strides,
            alignment_bytes=DTYPE_BYTES.get(value.dtype or "", 1),
        )
    consumers = consumers_map if consumers_map is not None else _build_consumers(selection)
    output_regions = (
        output_regions_by_value.get(value_id, ())
        if output_regions_by_value is not None
        else tuple(
            selected.region_id
            for selected in selection.selections
            if value_id in selected.outputs
        )
    )
    return TensorBinding(
        value_id=value_id,
        storage_id=value_id,
        kind=kind,
        layout=layout,
        region_ids=tuple(dict.fromkeys((*consumers.get(value_id, ()), *output_regions))),
        binding_name=value.binding_name,
        aliases=value.storage_relation.aliases,
    )


def _value_shaped(layout: TensorBufferLayout, value: Any) -> TensorBufferLayout:
    if value.shape is None or value.strides is None or tuple(value.shape) == layout.shape:
        return layout
    shaped = TensorBufferLayout(
        layout.dtype, tuple(value.shape), tuple(value.strides), layout.alignment_bytes
    )
    return shaped if layout.same_dense_memory(shaped) else layout


def _deduplicate_bindings(bindings: list[TensorBinding]) -> list[TensorBinding]:
    unique: dict[tuple[str, str, str], TensorBinding] = {}
    for binding in bindings:
        key = (binding.value_id, binding.storage_id, binding.kind)
        existing = unique.get(key)
        if existing is None:
            unique[key] = binding
            continue
        unique[key] = replace(
            existing,
            region_ids=tuple(dict.fromkeys((*existing.region_ids, *binding.region_ids))),
        )
    return list(unique.values())


def _worker_scratch(schedule: PhaseSchedule) -> WorkerScratchPlan:
    phase_layouts = tuple(_scratch_phase(phase) for phase in schedule.phases)
    size = max((phase.size_bytes for phase in phase_layouts), default=0)
    alignment = max((phase.alignment_bytes for phase in phase_layouts), default=1)
    return WorkerScratchPlan(0, size, alignment, phase_layouts)


def _scratch_phase(phase: ScheduledPhase) -> WorkerScratchPhase:
    body = phase.body
    offset = 0
    barrier_offsets: dict[str, int] = {}
    barrier_bytes = body.pipeline.barrier_size_bytes
    for barrier_name in body.pipeline.barriers:
        barrier_offsets[barrier_name] = _round_up(offset, barrier_bytes)
        offset = barrier_offsets[barrier_name] + barrier_bytes

    descriptor_offsets: dict[str, int] = {}
    descriptor_bytes = body.pipeline.descriptor_size_bytes
    for descriptor_name in body.pipeline.descriptors:
        descriptor_offsets[descriptor_name] = _round_up(offset, descriptor_bytes)
        offset = descriptor_offsets[descriptor_name] + descriptor_bytes

    alignment = max(1, body.scratch.alignment_bytes)
    body_offset = _round_up(offset, alignment)
    size = _round_up(body_offset + body.scratch.size_bytes, alignment)
    return WorkerScratchPhase(
        region_id=phase.region_id,
        phase_index=phase.index,
        size_bytes=size,
        alignment_bytes=alignment,
        body_data_offset_bytes=body_offset,
        barrier_offsets=barrier_offsets,
        descriptor_offsets=descriptor_offsets,
        lifetime=StorageLifetime(phase.index, phase.index + 1, ()),
    )


def _launch_requirements(
    schedule: PhaseSchedule, target: TargetSpec, storage: StoragePlan
) -> LaunchRequirements:
    threads = max(
        (phase.participants.participating_threads for phase in schedule.phases), default=1
    )
    private_state = max(
        (phase.participants.private_state_per_thread for phase in schedule.phases), default=0
    )
    active_workers = min(
        (
            limit
            for limit in (phase.resources.maximum_active_workers for phase in schedule.phases)
            if limit is not None
        ),
        default=None,
    )
    return LaunchRequirements(
        worker_count=schedule.worker_count,
        threads_per_worker=threads,
        cooperative=True,
        dynamic_scratch_bytes=storage.worker_scratch_bytes,
        private_state_per_thread=private_state,
        architecture=target.architecture,
        required_active_workers=schedule.worker_count,
        max_active_workers_per_unit=active_workers,
        required_scratch_bytes=storage.worker_scratch_bytes,
        required_workspace_bytes=storage.workspace_bytes,
    )


def _verify_worker_scratch(plan: KernelPlan) -> None:
    target = plan.selection.target
    worker = plan.storage.worker_scratch
    if worker.offset_bytes != 0:
        raise InvalidStorage("worker scratch is not worker-local")
    if len(worker.phases) != len(plan.phases):
        raise InvalidStorage("worker scratch lacks a phase scratch layout")
    for phase_layout, phase in zip(worker.phases, plan.phases, strict=True):
        if phase_layout.region_id != phase.region_id:
            raise InvalidStorage("worker scratch phase order is invalid")
        if worker.size_bytes < phase_layout.size_bytes:
            raise InvalidStorage("worker scratch is undersized")
        if worker.alignment_bytes % phase_layout.alignment_bytes:
            raise InvalidStorage("worker scratch alignment is incompatible")
        if tuple(phase_layout.barrier_offsets) != phase.body.pipeline.barriers:
            raise InvalidStorage(
                f"{phase.region_id} scratch barrier assignment is incompatible"
            )
        if tuple(phase_layout.descriptor_offsets) != tuple(phase.body.pipeline.descriptors):
            raise InvalidStorage(
                f"{phase.region_id} scratch descriptor assignment is incompatible"
            )
        lifetime = phase_layout.lifetime
        if (
            lifetime.start_phase != phase.index
            or lifetime.end_phase != phase.index + 1
            or lifetime.reader_region_ids
        ):
            raise InvalidStorage(f"{phase.region_id} scratch lifetime is invalid")
    if target is not None and target.leaf_capacity_bytes and worker.size_bytes > target.leaf_capacity_bytes:
        raise InvalidStorage("worker scratch exceeds on-chip memory capacity")


def _verify_launch(plan: KernelPlan) -> None:
    target = plan.selection.target
    launch = plan.launch
    if target is None:
        return
    if launch.architecture != target.architecture or not launch.cooperative:
        raise InvalidStorage("launch requirements do not match the target")
    if launch.threads_per_worker > target.max_threads_per_worker:
        raise InvalidStorage("launch requires too many threads per worker")
    target_validator = getattr(target, "validate_launch", None)
    if target_validator is not None:
        target_validator(launch)
    if launch.dynamic_scratch_bytes != plan.storage.worker_scratch_bytes:
        raise InvalidStorage("launch scratch size does not match worker scratch")
    if target.leaf_capacity_bytes and launch.dynamic_scratch_bytes > target.leaf_capacity_bytes:
        raise InvalidStorage("launch scratch size exceeds target capacity")
    capacity = launch.max_active_workers_per_unit
    if capacity is not None and launch.required_active_workers > capacity * target.worker_count:
        raise InvalidStorage("launch cannot sustain the required resident workers")


def _verify_collective_participation(plan: KernelPlan) -> None:
    all_workers = tuple(range(plan.launch.worker_count))
    for phase in plan.phases:
        if phase.barrier is not None and phase.barrier.participating_workers != all_workers:
            raise InvalidStorage(f"{phase.region_id} barrier does not include every worker")
        if (
            phase.participants.waiting_threads < 0
            or phase.participants.waiting_threads > phase.participants.participating_threads
        ):
            raise InvalidStorage(f"{phase.region_id} has invalid thread participation")


def _phase_values(
    phase: ScheduledPhase,
    selection: BodySelectionPlan,
    selected_by_region: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    if selected_by_region is not None:
        selected = selected_by_region[phase.region_id]
    else:
        selected = next(
            selected for selected in selection.selections if selected.region_id == phase.region_id
        )
    return tuple(dict.fromkeys((*selected.inputs, *selected.outputs)))


def _layout_size_bytes(layout: TensorBufferLayout) -> int:
    element_count = 1 + sum(
        (dimension - 1) * stride
        for dimension, stride in zip(layout.shape, layout.strides, strict=True)
    )
    return element_count * DTYPE_BYTES.get(layout.dtype, 0)


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment
