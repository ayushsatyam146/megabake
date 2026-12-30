"""L0 cross-barrier atomic turnstile planning and folded-barrier elision.

Unifies physical workspace hazard tracking across both table-GEMM (Quack)
norm->GEMM turnstiles and warp-row / TileBlock / attention turnstiles.
Every elided barrier is backed by ``PhysicalWorkspaceAnalyzer`` and verified
by core ``safety.verify_barrier_elisions``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ....graph import root_storage_id
from ....plan import KernelPlan, SelectedBody
from ....safety import (
    BarrierInterval,
    PhysicalWorkspaceAnalyzer,
    SyncEdge,
    barrier_intervals,
)
from ....schedule import ScheduledPhase
from ..bodies.contraction.provider import is_warp_row_body
from ..runtime.state import cta_timer_enabled
from .execution_ir import (
    AttentionPhaseDecision,
    CountedSyncPlan,
    GemmPhaseDecision,
    SiblingGroup,
    TurnstileSyncPlan,
    WarpRowPhaseDecision,
)
from .folds import binding_layout, resolve_binding, storage_offset_of


def _has_open_hazard(
    analyzer: PhysicalWorkspaceAnalyzer,
    open_cleared_ends: Sequence[int],
    cur_end: int,
    non_waiting: set[int],
) -> bool:
    """True if any non-waiting phase collides physically with an open elided boundary."""
    if not non_waiting:
        return False
    return any(
        analyzer.has_physical_war_hazard(end_pos, non_waiting)
        or analyzer.has_physical_raw_or_waw_hazard(end_pos, non_waiting)
        for end_pos in (*open_cleared_ends, cur_end)
    )


def _binding_root(graph_vals: Mapping[str, Any], bnd: Any) -> str:
    val = graph_vals.get(bnd.value_id)
    if val is not None and val.storage_relation.storage_id:
        return val.storage_relation.storage_id
    return bnd.storage_id


def plan_quack_turnstiles(
    plan: KernelPlan,
    selected: Mapping[str, SelectedBody],
    phase_units: Mapping[int, int],
    gemm_decisions: Mapping[int, GemmPhaseDecision],
    bindings_by_value: Mapping[str, Sequence[Any]],
    partitions: dict[int, tuple[int, int]],
    rotations: dict[int, int],
    analyzer: PhysicalWorkspaceAnalyzer,
) -> TurnstileSyncPlan:
    """Elide barriers between sole row-reduction (RMSNorm) intervals and reading
    table-GEMM intervals using L0 atomic turnstiles."""
    graph_vals = plan.graph.values if plan.graph is not None else {}
    workers = plan.launch.worker_count

    edges: list[SyncEdge] = []
    signals: dict[int, int] = {}
    waits: dict[int, int] = {}
    cleared: set[int] = set()
    num_ts = 0
    open_cleared_ends: list[int] = []

    for i, phase_i in enumerate(plan.phases):
        if i + 1 >= len(plan.phases):
            continue
        is_sole = (i == 0 or plan.phases[i - 1].barrier is not None) and (
            phase_i.barrier is not None
        )
        if not is_sole:
            if phase_i.barrier is not None:
                open_cleared_ends.clear()
            continue
        units_i = phase_units.get(phase_i.index, 0)
        if (
            phase_i.recompute
            or phase_i.counted
            or phase_i.body.provider != "generic"
            or selected[phase_i.region_id].program.family != "reduction"
            or not (0 < units_i <= workers)
            or phase_i.index in partitions
        ):
            open_cleared_ends.clear()
            continue
        norm_out_vid = selected[phase_i.region_id].outputs[0]
        norm_bnd = resolve_binding(bindings_by_value, norm_out_vid, phase_i.region_id, "output")
        if norm_bnd is None:
            open_cleared_ends.clear()
            continue
        norm_storage = _binding_root(graph_vals, norm_bnd)
        norm_layout = binding_layout(plan, norm_bnd)
        norm_elems = math.prod(norm_layout.shape) if norm_layout is not None else -1
        norm_off = storage_offset_of(graph_vals, norm_bnd)

        j = i + 1
        while j < len(plan.phases) and plan.phases[j].barrier is None:
            j += 1
        active_next = [p for p in plan.phases[i + 1 : j + 1] if phase_units.get(p.index, 0) > 0]
        if not active_next:
            open_cleared_ends.clear()
            continue

        gemm_readers: list[ScheduledPhase] = []
        non_readers: list[ScheduledPhase] = []
        for p in active_next:
            dec_p = gemm_decisions.get(p.index)
            if dec_p is not None and not p.recompute and p.index not in partitions:
                prog_p = selected[p.region_id].program
                a_vid = prog_p.loads[1].value_id if dec_p.swap_ab else prog_p.loads[0].value_id
                b_vid = prog_p.loads[0].value_id if dec_p.swap_ab else prog_p.loads[1].value_id
                c_vid = selected[p.region_id].outputs[0]
                a_bnd = resolve_binding(bindings_by_value, a_vid, p.region_id, "input")
                b_bnd = resolve_binding(bindings_by_value, b_vid, p.region_id, "input")
                c_bnd = resolve_binding(bindings_by_value, c_vid, p.region_id, "output")
                b_layout = binding_layout(plan, b_bnd)
                if (
                    b_bnd is not None
                    and a_bnd is not None
                    and c_bnd is not None
                    and _binding_root(graph_vals, b_bnd) == norm_storage
                    and storage_offset_of(graph_vals, b_bnd) == norm_off
                    and b_layout is not None
                    and math.prod(b_layout.shape) == norm_elems
                    and _binding_root(graph_vals, a_bnd) != norm_storage
                    and _binding_root(graph_vals, c_bnd) != norm_storage
                ):
                    gemm_readers.append(p)
                    continue
            non_readers.append(p)
        if not gemm_readers:
            open_cleared_ends.clear()
            continue

        independent_ok = all(
            not any(
                root_storage_id(graph_vals, v) == norm_storage
                for v in (*selected[p.region_id].inputs, *selected[p.region_id].outputs)
            )
            for p in non_readers
        )
        non_reader_indices = {p.index for p in non_readers}
        if not independent_ok or _has_open_hazard(analyzer, open_cleared_ends, i, non_reader_indices):
            open_cleared_ends.clear()
            continue

        num_ts += 1
        signals[i] = num_ts
        for p in gemm_readers:
            waits[p.index] = num_ts
        cleared.add(i)
        edges.append(
            SyncEdge(
                ordinal=num_ts,
                signal_pos=i,
                waiter_phases=tuple(p.index for p in gemm_readers),
            )
        )
        gemm_units_sum = sum(phase_units.get(p.index, 0) for p in gemm_readers)
        free_ctas = workers - gemm_units_sum
        if (
            not non_readers
            and 0 < gemm_units_sum
            and free_ctas > 0
            and -(-units_i // min(units_i, free_ctas)) <= 1
        ):
            cap_ctas = min(units_i, free_ctas)
            partitions[phase_i.index] = (cap_ctas, gemm_units_sum)
            rotations[i] = gemm_units_sum % workers
        elif (
            len(gemm_readers) == 1
            and gemm_units_sum > workers
            and (gemm_units_sum % workers) > 0
            and units_i <= workers - (gemm_units_sum % workers)
        ):
            rotations[i] = gemm_units_sum % workers

        if (
            not non_readers
            and any(phase_units.get(p.index, 0) >= workers for p in gemm_readers)
        ):
            open_cleared_ends.clear()
        else:
            open_cleared_ends.append(i)

    return TurnstileSyncPlan(
        edges=tuple(edges),
        signals=signals,
        waits=waits,
        cleared_barriers=frozenset(cleared),
        pre_body_wait_phases=frozenset(),
        count=num_ts,
    )


def plan_warp_row_turnstiles(
    plan: KernelPlan,
    selected: Mapping[str, SelectedBody],
    phase_units: Mapping[int, int],
    partitions: Mapping[int, tuple[int, int]],
    sibling_groups: Sequence[SiblingGroup],
    counted: CountedSyncPlan,
    warp_row_decisions: Mapping[int, WarpRowPhaseDecision],
    attention_decisions: Mapping[int, AttentionPhaseDecision],
    batchable_u1_phases: frozenset[int],
    analyzer: PhysicalWorkspaceAnalyzer,
) -> TurnstileSyncPlan:
    """Elide barriers after warp-row / TileBlock intervals using L0 atomic turnstiles."""
    graph_vals = plan.graph.values if plan.graph is not None else {}
    workers = plan.launch.worker_count
    wr_leaders = {
        g.leader_phase: [p for p in plan.phases if p.index in set(g.member_phases)]
        for g in sibling_groups
        if g.kind == "warp_row"
    }

    def _phase_storages(p_obj: ScheduledPhase) -> set[str]:
        sel_p = selected[p_obj.region_id]
        out = {root_storage_id(graph_vals, v) for v in (*sel_p.inputs, *sel_p.outputs)}
        if p_obj.index in wr_leaders:
            for gp in wr_leaders[p_obj.index]:
                sel_g = selected[gp.region_id]
                out.update(root_storage_id(graph_vals, v) for v in (*sel_g.inputs, *sel_g.outputs))
        return out

    def _phase_output_storages(p_obj: ScheduledPhase) -> set[str]:
        outs: set[str] = set()
        for target_p in wr_leaders.get(p_obj.index) or (p_obj,):
            for vid in selected[target_p.region_id].outputs:
                outs.add(root_storage_id(graph_vals, vid))
        return outs

    def _non_recompute_outputs_since(start_pos: int, end_pos: int) -> set[str]:
        outs: set[str] = set()
        for pos_k in range(max(0, start_pos), end_pos + 1):
            ph_k = plan.phases[pos_k]
            if ph_k.recompute or phase_units.get(ph_k.index, 0) <= 0:
                continue
            outs.update(_phase_output_storages(ph_k))
        return outs

    edges: list[SyncEdge] = []
    signals: dict[int, int] = {}
    waits: dict[int, int] = {}
    cleared: set[int] = set()
    pre_body_wait: set[int] = set()
    num_ts = 0
    open_cleared_ends: list[int] = []
    last_real_barrier_pos = -1

    intervals = barrier_intervals(plan.phases)
    for b_idx, cur_iv in enumerate(intervals):
        cur_s, cur_e = cur_iv.start_pos, cur_iv.end_pos
        active_cur = [
            (pos_k, plan.phases[pos_k])
            for pos_k in range(cur_s, cur_e + 1)
            if phase_units.get(plan.phases[pos_k].index, 0) > 0
        ]
        for pos_k, ph_k in active_cur:
            cons_idx = counted.sync_pair_overrides.get(ph_k.index)
            if cons_idx is not None and phase_units.get(cons_idx, 0) > 0:
                num_ts += 1
                signals[pos_k] = num_ts
                waits[cons_idx] = num_ts
                edges.append(
                    SyncEdge(ordinal=num_ts, signal_pos=pos_k, waiter_phases=(cons_idx,))
                )
        if b_idx + 1 >= len(intervals) or plan.phases[cur_e].barrier is None:
            continue
        nxt_iv = intervals[b_idx + 1]
        active_nxt = [
            (pos_k, plan.phases[pos_k])
            for pos_k in range(nxt_iv.start_pos, nxt_iv.end_pos + 1)
            if phase_units.get(plan.phases[pos_k].index, 0) > 0
        ]
        if not active_cur or not active_nxt:
            open_cleared_ends.clear()
            last_real_barrier_pos = cur_e
            continue

        sig_pos, p_sig = active_cur[-1]
        sig_units = phase_units.get(p_sig.index, 0)
        sig_is_wr = is_warp_row_body(p_sig.body) and p_sig.body.provider == "contraction"
        sig_is_tb = p_sig.body.provider == "tile_block"
        if (
            p_sig.recompute
            or not (sig_is_wr or sig_is_tb)
            or p_sig.index in partitions
            or sig_units <= 0
        ):
            open_cleared_ends.clear()
            last_real_barrier_pos = cur_e
            continue

        has_recompute_prev = any(p_prev.recompute for _, p_prev in active_cur[:-1])
        sig_wr_dec = warp_row_decisions.get(p_sig.index)
        free_prod = int(sig_wr_dec.free_attn_producer_ctas or 0) if sig_wr_dec is not None else 0
        recompute_covered = sig_units >= workers or (
            free_prod > 0 and sig_units + free_prod >= workers
        )
        if (has_recompute_prev and not recompute_covered) or any(
            (not p_prev.recompute) and p_prev.region_id not in p_sig.counted
            for _, p_prev in active_cur[:-1]
        ):
            open_cleared_ends.clear()
            last_real_barrier_pos = cur_e
            continue
        if any(p.index in partitions for _, p in active_nxt):
            open_cleared_ends.clear()
            last_real_barrier_pos = cur_e
            continue

        prod_outs = _non_recompute_outputs_since(last_real_barrier_pos + 1, cur_e)
        _first_pos, p_first = active_nxt[0]
        rest_nxt = active_nxt[1:]
        cleared_this = False

        if (
            not p_first.recompute
            and not p_first.counted
            and is_warp_row_body(p_first.body)
            and p_first.body.provider == "contraction"
        ):
            ok = True
            first_wr_dec = warp_row_decisions.get(p_first.index)
            if first_wr_dec is not None and first_wr_dec.epilogue_only_turnstile:
                p_first_prog = selected[p_first.region_id].program
                kw_vids = (p_first_prog.loads[0].value_id, p_first_prog.loads[1].value_id)
                kw_st = {root_storage_id(graph_vals, v) for v in kw_vids}
                prior_active = {
                    plan.phases[pos_k].index
                    for pos_k in range(max(0, last_real_barrier_pos + 1), cur_e + 1)
                    if not plan.phases[pos_k].recompute
                    and phase_units.get(plan.phases[pos_k].index, 0) > 0
                }
                if kw_st & prod_outs or analyzer.ranges_overlap(
                    analyzer.physical_ranges_for_values(kw_vids),
                    analyzer.physical_write_ranges(prior_active),
                ):
                    ok = False
            for _, p_other in rest_nxt:
                if p_first.region_id in p_other.counted:
                    if phase_units.get(p_first.index, 0) < workers:
                        ok = False
                        break
                elif _phase_storages(p_other) & prod_outs:
                    ok = False
                    break
            non_waiters = {
                p_other.index
                for _, p_other in rest_nxt
                if p_first.region_id not in p_other.counted
            }
            if ok and not _has_open_hazard(analyzer, open_cleared_ends, cur_e, non_waiters):
                num_ts += 1
                signals[sig_pos] = num_ts
                waits[p_first.index] = num_ts
                cleared.add(cur_e)
                edges.append(
                    SyncEdge(ordinal=num_ts, signal_pos=sig_pos, waiter_phases=(p_first.index,))
                )
                cleared_this = True
        elif not p_first.recompute and p_first.body.provider in {
            "flash_decode",
            "attention",
            "tile_block",
        }:
            ok = all(
                p_first.region_id in p_other.counted
                and not (_phase_storages(p_other) & prod_outs)
                for _, p_other in rest_nxt
            )
            open_non_waiters = (
                {p_other.index for _, p_other in rest_nxt}
                if phase_units.get(p_first.index, 0) < workers
                else set()
            )
            has_open_hazard = bool(open_non_waiters) and any(
                analyzer.has_physical_war_hazard(end_pos, open_non_waiters)
                or analyzer.has_physical_raw_or_waw_hazard(end_pos, open_non_waiters)
                for end_pos in open_cleared_ends
            )
            if ok and not has_open_hazard:
                num_ts += 1
                signals[sig_pos] = num_ts
                waits[p_first.index] = num_ts
                cleared.add(cur_e)
                attn_dec = attention_decisions.get(p_first.index)
                if attn_dec is None or not attn_dec.internal_turnstile:
                    pre_body_wait.add(p_first.index)
                edges.append(
                    SyncEdge(ordinal=num_ts, signal_pos=sig_pos, waiter_phases=(p_first.index,))
                )
                cleared_this = True
        elif all(
            not p_g.recompute
            and not p_g.counted
            and p_g.body.provider == "generic"
            and p_g.index not in batchable_u1_phases
            for _, p_g in active_nxt
        ):
            num_ts += 1
            signals[sig_pos] = num_ts
            for _, p_g in active_nxt:
                waits[p_g.index] = num_ts
                pre_body_wait.add(p_g.index)
            cleared.add(cur_e)
            edges.append(
                SyncEdge(
                    ordinal=num_ts,
                    signal_pos=sig_pos,
                    waiter_phases=tuple(p_g.index for _, p_g in active_nxt),
                )
            )
            cleared_this = True

        if cleared_this:
            all_ctas_wait = (
                p_first.index in waits
                and phase_units.get(p_first.index, 0) >= workers
                and not any(
                    p_other.index not in waits and p_first.region_id not in p_other.counted
                    for _, p_other in rest_nxt
                )
            )
            if all_ctas_wait:
                open_cleared_ends.clear()
                last_real_barrier_pos = cur_e
            else:
                open_cleared_ends.append(cur_e)
        else:
            open_cleared_ends.clear()
            last_real_barrier_pos = cur_e

    return TurnstileSyncPlan(
        edges=tuple(edges),
        signals=signals,
        waits=waits,
        cleared_barriers=frozenset(cleared),
        pre_body_wait_phases=frozenset(pre_body_wait),
        count=num_ts,
    )


def elide_folded_barriers(
    plan: KernelPlan,
    argmax_folds: Mapping[int, int],
    phase_units: Mapping[int, int],
    already_cleared: frozenset[int],
    analyzer: PhysicalWorkspaceAnalyzer,
    *,
    sync: TurnstileSyncPlan | None = None,
) -> frozenset[int]:
    """Return trailing barriers safely elidable after folding ``argmax`` into ``lm_head``."""
    if not argmax_folds or cta_timer_enabled():
        return frozenset()
    workers = plan.launch.worker_count
    intervals = barrier_intervals(plan.phases)
    interval_after_end: dict[int, BarrierInterval] = {
        intervals[i].end_pos: intervals[i + 1] for i in range(len(intervals) - 1)
    }
    interval_by_end: dict[int, BarrierInterval] = {iv.end_pos: iv for iv in intervals}
    edge_waiters: dict[int, set[int]] = {}
    waiter_phases: frozenset[int] = frozenset()
    if sync is not None:
        waiter_phases = frozenset(sync.waits)
        for edge in sync.edges:
            for w_idx in edge.waiter_phases:
                edge_waiters.setdefault(w_idx, set()).add(edge.signal_pos)

    open_cleared_bounds_at: dict[int, list[tuple[int, int]]] = {}
    open_bounds: list[tuple[int, int]] = []
    for b_idx, iv in enumerate(intervals):
        open_cleared_bounds_at[iv.end_pos] = list(open_bounds)
        if iv.end_pos not in already_cleared:
            open_bounds.clear()
            continue
        if b_idx + 1 >= len(intervals):
            continue
        next_iv = intervals[b_idx + 1]
        active_nxt = [p for p in next_iv.phases if phase_units.get(p.index, 0) > 0]
        full_grid_waiter_phases = [
            p
            for p in active_nxt
            if p.index in waiter_phases and phase_units.get(p.index, 0) >= workers
        ]
        full_grid_waiters = {p.region_id for p in full_grid_waiter_phases}
        non_waiting = {
            p.index
            for p in active_nxt
            if p.index not in waiter_phases
            and not any(dep in full_grid_waiters for dep in p.counted)
        }
        covers_current_iv = any(
            iv.start_pos <= sig_pos <= iv.end_pos
            for p in full_grid_waiter_phases
            for sig_pos in edge_waiters.get(p.index, ())
        )
        if covers_current_iv and not non_waiting:
            open_bounds.clear()
        else:
            open_bounds.append((iv.start_pos, iv.end_pos))

    pos_by_index = {phase.index: pos for pos, phase in enumerate(plan.phases)}
    elidable: set[int] = set()
    for c_idx, a_idx in argmax_folds.items():
        c_pos = pos_by_index.get(c_idx)
        if c_pos is None or plan.phases[c_pos].barrier is None or c_pos in already_cleared:
            continue
        iv_c = interval_by_end.get(c_pos)
        next_iv = interval_after_end.get(c_pos)
        active_after = (
            [p for p in next_iv.phases if phase_units.get(p.index, 0) > 0]
            if next_iv is not None
            else []
        )
        c_reg = plan.phases[c_pos].region_id
        a_reg = plan.phases[pos_by_index[a_idx]].region_id
        after_indices = {p.index for p in active_after}
        cur_start = iv_c.start_pos if iv_c is not None else c_pos
        bounds_to_check = (*open_cleared_bounds_at.get(c_pos, ()), (cur_start, c_pos))
        if not any(c_reg in p.dependencies or a_reg in p.dependencies for p in active_after) and all(
            not analyzer.has_physical_war_hazard(open_e, after_indices, cur_start_index=open_s)
            and not analyzer.has_physical_raw_or_waw_hazard(
                open_e, after_indices, cur_start_index=open_s
            )
            for open_s, open_e in bounds_to_check
        ):
            elidable.add(c_pos)
    return frozenset(elidable)


__all__ = [
    "elide_folded_barriers",
    "plan_quack_turnstiles",
    "plan_warp_row_turnstiles",
]
