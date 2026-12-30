"""Target-agnostic barrier-interval partitioning and physical workspace safety
verification.

Core compiler modules NEVER own target-specific scheduling heuristics (such as
CUDA persistent-CTA turnstiles, warp-row norm folds, or CTA rotations). Instead,
any target backend that elides inter-phase barriers submits a
``BarrierElisionSpec`` here so ``verify_barrier_elisions`` proves physical
byte-range WAR, RAW, and WAW safety across every ``MemorySpace``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .graph import storage_roots
from .ir import TensorProgram

if TYPE_CHECKING:
    from .plan import KernelPlan, SelectedBody
    from .schedule import ScheduledPhase


class InvalidBarrierElision(ValueError):
    """Raised when a target backend's barrier elision violates memory safety."""


@dataclass(frozen=True)
class BarrierInterval:
    """Contiguous slice of ``plan.phases`` terminated by a barrier (or schedule end)."""

    index: int
    start_pos: int
    end_pos: int
    phases: tuple[ScheduledPhase, ...]

    def __iter__(self) -> Iterator[ScheduledPhase]:
        return iter(self.phases)

    def __len__(self) -> int:
        return len(self.phases)


@dataclass(frozen=True)
class SyncEdge:
    """One fine-grained producer-to-waiter synchronization edge."""

    ordinal: int
    signal_pos: int
    waiter_phases: tuple[int, ...]


@dataclass(frozen=True)
class BarrierElisionSpec:
    """Target-neutral description of barriers elided by a target backend,
    verified by ``verify_barrier_elisions``."""

    cleared_barriers: frozenset[int] = frozenset()
    sync_edges: tuple[SyncEdge, ...] = ()
    waiter_phases: frozenset[int] = frozenset()
    active_units: Mapping[int, int] = field(default_factory=dict)
    selected: Mapping[str, SelectedBody] | None = None
    sibling_leader_maps: tuple[Mapping[int, Sequence[int]], ...] = ()


def barrier_intervals(phases: Sequence[ScheduledPhase]) -> list[BarrierInterval]:
    """Split ``phases`` into barrier-delimited execution intervals."""
    intervals: list[BarrierInterval] = []
    start = 0
    for pos, phase in enumerate(phases):
        if phase.barrier is not None or pos + 1 == len(phases):
            intervals.append(
                BarrierInterval(
                    index=len(intervals),
                    start_pos=start,
                    end_pos=pos,
                    phases=tuple(phases[start : pos + 1]),
                )
            )
            start = pos + 1
    return intervals


class PhysicalWorkspaceAnalyzer:
    """Space-aware physical workspace byte-range overlap and in-place mutation
    hazard verifier across barrier elisions."""

    def __init__(
        self,
        plan: KernelPlan,
        selected: Mapping[str, SelectedBody],
        *sibling_leader_maps: Mapping[int, Sequence[int]],
    ) -> None:
        self._plan = plan
        self._phase_by_index = {phase.index: phase for phase in plan.phases}
        self._selected = selected
        self._sibling_leader_maps = sibling_leader_maps
        self._graph_vals = plan.graph.values if plan.graph is not None else {}
        self._ws_by_storage_id: dict[str, tuple[str, int, int]] = {
            a.storage_id: (a.memory_space, a.offset_bytes, a.offset_bytes + a.size_bytes)
            for a in plan.storage.workspace
        }
        binding_ws: dict[str, set[str]] = {}
        all_binding: dict[str, set[str]] = {}
        ws_alias_by_value: dict[str, set[str]] = {}
        for bnd in plan.storage.bindings:
            all_binding.setdefault(bnd.value_id, set()).add(bnd.storage_id)
            if bnd.storage_id in self._ws_by_storage_id:
                binding_ws.setdefault(bnd.value_id, set()).add(bnd.storage_id)
            if bnd.kind == "workspace" and bnd.storage_id != bnd.value_id:
                ws_alias_by_value.setdefault(bnd.value_id, set()).add(bnd.storage_id)
        self._binding_ws_by_value = binding_ws
        self._all_storage_by_value = all_binding
        self._ws_alias_by_value = ws_alias_by_value
        self._interval_start_for_end: dict[int, int] = {
            iv.end_pos: iv.start_pos for iv in barrier_intervals(plan.phases)
        }

    def _storage_identities(self, value_id: str) -> set[str]:
        ids = {value_id}
        ids.update(self._all_storage_by_value.get(value_id, ()))
        if self._graph_vals:
            ids.update(storage_roots(self._graph_vals, value_id))
        return ids

    def expand_grouped_phases(self, phase_indices: set[int]) -> set[int]:
        expanded = set(phase_indices)
        for p_idx in phase_indices:
            for leader_map in self._sibling_leader_maps:
                if p_idx in leader_map:
                    expanded.update(leader_map[p_idx])
        return expanded

    def physical_ranges_for_values(self, value_ids: Sequence[str]) -> list[tuple[str, int, int]]:
        ranges: list[tuple[str, int, int]] = []
        for vid in value_ids:
            for sid in self._binding_ws_by_value.get(vid, ()):
                ranges.append(self._ws_by_storage_id[sid])
            if self._graph_vals:
                for root in storage_roots(self._graph_vals, vid):
                    if root in self._ws_by_storage_id:
                        ranges.append(self._ws_by_storage_id[root])
        return ranges

    def physical_write_ranges(self, phase_indices: set[int]) -> list[tuple[str, int, int]]:
        expanded = self.expand_grouped_phases(phase_indices)
        written = [
            (a.memory_space, a.offset_bytes, a.offset_bytes + a.size_bytes)
            for a in self._plan.storage.workspace
            if a.lifetime.start_phase in expanded
        ]
        for p_idx in expanded:
            phase = self._phase_by_index.get(p_idx)
            if phase is not None:
                written.extend(self.physical_ranges_for_values(self._selected[phase.region_id].outputs))
        return written

    @staticmethod
    def ranges_overlap(
        left: Sequence[tuple[str, int, int]], right: Sequence[tuple[str, int, int]]
    ) -> bool:
        return any(
            l_sp == r_sp and l_s < r_e and r_s < l_e
            for l_sp, l_s, l_e in left
            for r_sp, r_s, r_e in right
        )

    def _phase_mutated_storages(self, sel: SelectedBody) -> set[str]:
        prog = sel.program
        mutated: set[str] = set()
        for _, dst_id in getattr(prog, "inplace_targets", ()):
            mutated.update(self._storage_identities(dst_id))
        for scatter in getattr(prog, "absorbed_scatters", ()):
            mutated.update(self._storage_identities(scatter.target_value_id))
        if isinstance(prog, TensorProgram) and not prog.store.owns_storage:
            mutated.update(self._storage_identities(prog.store.value_id))
        for vid in sel.outputs:
            for sid in self._ws_alias_by_value.get(vid, ()):
                mutated.update(self._storage_identities(sid))
        return mutated

    def has_physical_war_hazard(
        self,
        cur_end_index: int,
        non_waiting_phase_indices: set[int],
        *,
        cur_start_index: int | None = None,
    ) -> bool:
        if not non_waiting_phase_indices:
            return False
        cur_start = (
            self._interval_start_for_end.get(cur_end_index, cur_end_index)
            if cur_start_index is None
            else cur_start_index
        )
        released = [
            (a.memory_space, a.offset_bytes, a.offset_bytes + a.size_bytes)
            for a in self._plan.storage.workspace
            if cur_start < a.lifetime.end_phase <= cur_end_index + 1
        ]
        if released and self.ranges_overlap(
            released, self.physical_write_ranges(non_waiting_phase_indices)
        ):
            return True
        cur_live_storages: set[str] | None = None
        for p_idx in self.expand_grouped_phases(non_waiting_phase_indices):
            phase = self._phase_by_index.get(p_idx)
            if phase is None:
                continue
            mutated = self._phase_mutated_storages(self._selected[phase.region_id])
            if mutated:
                if cur_live_storages is None:
                    cur_live_storages = set()
                    for p_cur in range(cur_start, cur_end_index + 1):
                        cur_sel = self._selected[self._plan.phases[p_cur].region_id]
                        for vid in (*cur_sel.inputs, *cur_sel.outputs):
                            cur_live_storages.update(self._storage_identities(vid))
                if mutated & cur_live_storages:
                    return True
        return False

    def has_physical_raw_or_waw_hazard(
        self,
        cur_end_index: int,
        non_waiting_phase_indices: set[int],
        *,
        cur_start_index: int | None = None,
    ) -> bool:
        if not non_waiting_phase_indices:
            return False
        cur_start = (
            self._interval_start_for_end.get(cur_end_index, cur_end_index)
            if cur_start_index is None
            else cur_start_index
        )
        prod_phases = {
            self._plan.phases[pos].index
            for pos in range(cur_start, cur_end_index + 1)
        }
        if not prod_phases:
            return False
        expanded_prod = self.expand_grouped_phases(prod_phases)
        prod_write_storages: set[str] = set()
        for p_idx in expanded_prod:
            phase = self._phase_by_index.get(p_idx)
            if phase is None:
                continue
            sel_p = self._selected[phase.region_id]
            for vid in sel_p.outputs:
                prod_write_storages.update(self._storage_identities(vid))
            prod_write_storages.update(self._phase_mutated_storages(sel_p))
        prod_write_ranges = self.physical_write_ranges(expanded_prod)
        for p_idx in self.expand_grouped_phases(non_waiting_phase_indices):
            phase = self._phase_by_index.get(p_idx)
            if phase is None:
                continue
            sel_nw = self._selected[phase.region_id]
            nw_values = (*sel_nw.inputs, *sel_nw.outputs)
            nw_storages = set(self._phase_mutated_storages(sel_nw))
            for vid in nw_values:
                nw_storages.update(self._storage_identities(vid))
            if nw_storages & prod_write_storages:
                return True
            if prod_write_ranges and self.ranges_overlap(
                prod_write_ranges,
                self.physical_ranges_for_values(nw_values) + self.physical_write_ranges({p_idx}),
            ):
                return True
        return False


def verify_barrier_elisions(plan: KernelPlan, spec: BarrierElisionSpec | None) -> None:
    """Verify monotonic sync-edge ordering and physical workspace WAR/RAW/WAW
    safety across every elided barrier in ``spec``."""
    if spec is None:
        return
    workers = plan.launch.worker_count
    pos_by_phase = {phase.index: pos for pos, phase in enumerate(plan.phases)}
    edge_waiters: dict[int, set[int]] = {}
    last_signal_pos = -1
    for expected_ord, edge in enumerate(spec.sync_edges, start=1):
        if edge.ordinal != expected_ord:
            raise InvalidBarrierElision(
                f"non-monotonic sync ordinal {edge.ordinal} (expected {expected_ord})"
            )
        if edge.signal_pos < last_signal_pos:
            raise InvalidBarrierElision(
                f"sync signal at phase pos {edge.signal_pos} precedes prior signal {last_signal_pos}"
            )
        last_signal_pos = edge.signal_pos
        for waiter_idx in edge.waiter_phases:
            waiter_pos = pos_by_phase.get(waiter_idx)
            if waiter_pos is None or waiter_pos <= edge.signal_pos:
                raise InvalidBarrierElision(
                    f"sync edge {edge.ordinal} waiter phase {waiter_idx} does not follow signal {edge.signal_pos}"
                )
            edge_waiters.setdefault(waiter_idx, set()).add(edge.signal_pos)

    missing_waiters = sorted(spec.waiter_phases - set(edge_waiters))
    if missing_waiters:
        raise InvalidBarrierElision(
            f"waiter phases {missing_waiters} lack covering sync edges"
        )

    if not spec.cleared_barriers:
        return
    selected = (
        spec.selected
        if spec.selected is not None
        else {sel.region_id: sel for sel in plan.selection.selections}
    )
    analyzer = PhysicalWorkspaceAnalyzer(plan, selected, *spec.sibling_leader_maps)
    intervals = barrier_intervals(plan.phases)
    open_cleared_bounds: list[tuple[int, int]] = []
    for b_idx, iv in enumerate(intervals):
        if iv.end_pos not in spec.cleared_barriers:
            open_cleared_bounds.clear()
            continue
        if b_idx + 1 >= len(intervals):
            continue
        next_iv = intervals[b_idx + 1]
        active_nxt = [
            p
            for p in next_iv.phases
            if spec.active_units.get(p.index, p.work_item_count) > 0
        ]
        full_grid_waiter_phases = [
            p
            for p in active_nxt
            if p.index in spec.waiter_phases
            and spec.active_units.get(p.index, p.work_item_count) >= workers
        ]
        full_grid_waiters = {p.region_id for p in full_grid_waiter_phases}
        direct_iv_waiters = {
            p.region_id
            for p in active_nxt
            if p.index in spec.waiter_phases
            and any(iv.start_pos <= sig_pos <= iv.end_pos for sig_pos in edge_waiters[p.index])
        }
        non_waiting_open = {
            p.index
            for p in active_nxt
            if p.index not in spec.waiter_phases
            and not any(dep in full_grid_waiters for dep in p.counted)
        }
        non_waiting_cur = {
            p.index
            for p in active_nxt
            if p.index not in spec.waiter_phases
            and not any(dep in full_grid_waiters or dep in direct_iv_waiters for dep in p.counted)
        }
        for open_s, end_pos in open_cleared_bounds:
            if analyzer.has_physical_war_hazard(end_pos, non_waiting_open, cur_start_index=open_s):
                raise InvalidBarrierElision(
                    f"elided barrier at phase pos {end_pos} introduces a physical workspace "
                    f"WAR hazard with non-waiting phases {sorted(non_waiting_open)}"
                )
            if analyzer.has_physical_raw_or_waw_hazard(
                end_pos, non_waiting_open, cur_start_index=open_s
            ):
                raise InvalidBarrierElision(
                    f"elided barrier at phase pos {end_pos} introduces a physical workspace "
                    f"RAW/WAW hazard with non-waiting phases {sorted(non_waiting_open)}"
                )
        if analyzer.has_physical_war_hazard(
            iv.end_pos, non_waiting_cur, cur_start_index=iv.start_pos
        ):
            raise InvalidBarrierElision(
                f"elided barrier at phase pos {iv.end_pos} introduces a physical workspace "
                f"WAR hazard with non-waiting phases {sorted(non_waiting_cur)}"
            )
        if analyzer.has_physical_raw_or_waw_hazard(
            iv.end_pos, non_waiting_cur, cur_start_index=iv.start_pos
        ):
            raise InvalidBarrierElision(
                f"elided barrier at phase pos {iv.end_pos} introduces a physical workspace "
                f"RAW/WAW hazard with non-waiting phases {sorted(non_waiting_cur)}"
            )
        covers_current_iv = any(
            iv.start_pos <= sig_pos <= iv.end_pos
            for p in full_grid_waiter_phases
            for sig_pos in edge_waiters[p.index]
        )
        if covers_current_iv and not non_waiting_open:
            open_cleared_bounds.clear()
        else:
            open_cleared_bounds.append((iv.start_pos, iv.end_pos))


__all__ = [
    "BarrierElisionSpec",
    "BarrierInterval",
    "InvalidBarrierElision",
    "PhysicalWorkspaceAnalyzer",
    "SyncEdge",
    "barrier_intervals",
    "verify_barrier_elisions",
]

