"""Structural folding, horizontal sibling grouping, and binding-lookup helpers
shared across the CUDA persistent-CTA scheduler, autotuner, and lowering."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ....graph import DTYPE_BYTES, root_storage_id
from ....plan import KernelPlan, SelectedBody, TensorBufferLayout
from ....safety import BarrierInterval, barrier_intervals
from ....schedule import ScheduledPhase
from ..bodies.contraction.provider import (
    fusable_norm,
    is_warp_row_body,
    norm_staging_enabled,
    reduction_size,
    warp_row_single_chunk_max,
)
from ..bodies.contraction.provider import paired as contraction_paired
from ..bodies.expr_emit import ordered_reduction_operator
from ..interface import as_cuda_tuning_options


def is_self_publishing(body: Any) -> bool:
    """True when ``body`` self-publishes tile counters directly from its own warps."""
    return body.sync.wait_mechanism == "self" and body.sync.publish_block_elements > 0


def counter_block(producer: SelectedBody) -> int:
    """Consumer reduction elements covered by one producer counter."""
    return producer.body.sync.publish_block_elements


def counted_attention_producer(producer: SelectedBody) -> bool:
    """Whether ``producer`` is a counted attention producer."""
    return (
        producer.program.family == "attention"
        and producer.body.sync.publish_block_elements > 0
    )


def resolve_binding(
    bindings_by_value: Mapping[str, Sequence[Any]],
    value_id: str,
    region_id: str,
    role: str,
) -> Any | None:
    """Pick the storage binding or ``TensorArgument`` matching ``(value_id, region_id, role)``."""
    matches = bindings_by_value.get(value_id)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    if role == "output":
        for kind in ("output", "alias", "workspace", "state"):
            for item in matches:
                if item.kind == kind and region_id in item.region_ids:
                    return item
    for item in matches:
        if region_id in item.region_ids:
            return item
    return matches[0]


def binding_layout(plan: KernelPlan, binding: Any | None) -> TensorBufferLayout | None:
    """Static ``TensorBufferLayout`` for a storage binding (falling back to graph metadata)."""
    if binding is None:
        return None
    if binding.layout is not None:
        return binding.layout
    if plan.graph is None:
        return None
    value = plan.graph.values.get(binding.value_id)
    if value is None or value.shape is None or value.strides is None or value.dtype is None:
        return None
    return TensorBufferLayout(value.dtype, value.shape, value.strides, DTYPE_BYTES[value.dtype])


def storage_offset_of(graph_vals: Mapping[str, Any], binding: Any | None) -> int:
    if binding is None:
        return 0
    val = graph_vals.get(binding.value_id)
    return int(getattr(val, "storage_offset", 0) or 0) if val is not None else 0


def allows_strided_placement(units: int, workers: int) -> bool:
    """True when strided CTA placement spreads ``units`` evenly with >=2x headroom."""
    return 0 < units and units * 2 < workers


def prev_interval_outputs(
    plan: KernelPlan, selected: Mapping[str, SelectedBody]
) -> dict[int, set[str]]:
    """Map each phase index to storage roots written by non-recompute phases in
    the immediately preceding barrier interval."""
    graph_vals = plan.graph.values if plan.graph is not None else {}
    result: dict[int, set[str]] = {}
    prev_outs: set[str] = set()
    for iv in barrier_intervals(plan.phases):
        for phase in iv.phases:
            result[phase.index] = prev_outs
        cur_outs: set[str] = set()
        for phase in iv.phases:
            if not phase.recompute:
                for vid in selected[phase.region_id].outputs:
                    cur_outs.add(root_storage_id(graph_vals, vid))
        prev_outs = cur_outs
    return result


def find_horizontal_sibling_groups(
    intervals: Sequence[BarrierInterval | Sequence[ScheduledPhase]],
    *,
    key_of: Callable[[ScheduledPhase], tuple[Any, ...] | None],
    contiguous_only: bool = False,
    skippable: Callable[[ScheduledPhase], bool] | None = None,
    compatible: Callable[[tuple[Any, ...], tuple[Any, ...]], bool] | None = None,
) -> list[list[ScheduledPhase]]:
    """Generic horizontal sibling-phase grouping across barrier intervals."""
    groups: list[list[ScheduledPhase]] = []
    for iv in intervals:
        phases = iv.phases if isinstance(iv, BarrierInterval) else iv
        if contiguous_only:
            idx = 0
            count = len(phases)
            while idx < count:
                first_key = key_of(phases[idx])
                if first_key is None:
                    idx += 1
                    continue
                group = [phases[idx]]
                prev_key = first_key
                j = idx + 1
                while j < count:
                    cand = phases[j]
                    cand_key = key_of(cand)
                    if cand_key is not None and (
                        compatible(prev_key, cand_key)
                        if compatible is not None
                        else cand_key == prev_key
                    ):
                        group.append(cand)
                        prev_key = cand_key
                        j += 1
                    elif skippable is not None and skippable(cand):
                        j += 1
                    else:
                        break
                if len(group) >= 2:
                    groups.append(group)
                    idx = j
                else:
                    idx += 1
        else:
            buckets: dict[tuple[Any, ...], list[ScheduledPhase]] = {}
            for cand in phases:
                key = key_of(cand)
                if key is not None:
                    buckets.setdefault(key, []).append(cand)
            for grp in buckets.values():
                if len(grp) >= 2:
                    groups.append(grp)
    return groups


def find_warp_row_sibling_groups(
    intervals: Sequence[BarrierInterval | Sequence[ScheduledPhase]],
    selected: Mapping[str, SelectedBody],
    key_of: Callable[[ScheduledPhase, Any], tuple[Any, ...] | None],
    *,
    excluded_phases: frozenset[int] = frozenset(),
    excluded_regions: frozenset[str] = frozenset(),
    check_single_chunk: bool = True,
    target: Any = None,
) -> list[list[ScheduledPhase]]:
    """Horizontal sibling grouping for warp-row contractions sharing an activation."""

    def _key(cand: ScheduledPhase) -> tuple[Any, ...] | None:
        if (
            cand.body.provider != "contraction"
            or not is_warp_row_body(cand.body)
            or cand.recompute
            or cand.counted
            or cand.index in excluded_phases
            or cand.region_id in excluded_regions
        ):
            return None
        prog = selected[cand.region_id].program
        if contraction_paired(prog) or len(prog.store.shape) != 2:
            return None
        if check_single_chunk:
            if len(prog.loads) != 2:
                return None
            red = reduction_size(prog)
            if red > warp_row_single_chunk_max(target) or red % 8:
                return None
        return key_of(cand, prog)

    return find_horizontal_sibling_groups(intervals, key_of=_key, contiguous_only=False)


def find_table_gemm_sibling_groups(
    intervals: Sequence[BarrierInterval | Sequence[ScheduledPhase]],
    selected: Mapping[str, SelectedBody],
    storage_of: Callable[[str], str],
    *,
    is_table_gemm_provider: Callable[[str], bool] | None = None,
    exclude_residual: Callable[[Any], bool] | None = None,
    phase_info: Callable[[ScheduledPhase], tuple[Any, ...] | None] | None = None,
    skippable_phase: Callable[[ScheduledPhase], bool] | None = None,
    compatible: Callable[[tuple[Any, ...], tuple[Any, ...]], bool] | None = None,
) -> list[list[ScheduledPhase]]:
    """Horizontal sibling grouping for table-launched GEMM phases (e.g. ``[Q, K, V]``)."""

    def _default_info(phase: ScheduledPhase) -> tuple[Any, ...] | None:
        if phase.recompute or phase.counted:
            return None
        if is_table_gemm_provider is not None:
            if not is_table_gemm_provider(phase.body.provider):
                return None
        elif phase.body.scratch.pool != "table_gemm":
            return None
        prog = selected[phase.region_id].program
        if (
            prog.family != "contraction"
            or len(prog.store.shape) != 2
            or prog.store.shape[0] <= 1
            or contraction_paired(prog)
            or (exclude_residual is not None and exclude_residual(prog))
        ):
            return None
        k_val = reduction_size(prog)
        if prog.store.shape[1] % 64 or k_val % 64:
            return None
        return (storage_of(prog.loads[0].value_id), k_val, prog.store.shape[0])

    def _default_skippable(phase: ScheduledPhase) -> bool:
        return (
            phase.body.provider == "generic"
            and not phase.recompute
            and phase.work_item_count <= 1
        )

    return find_horizontal_sibling_groups(
        intervals,
        key_of=phase_info or _default_info,
        contiguous_only=True,
        skippable=skippable_phase or _default_skippable,
        compatible=compatible,
    )


def find_norm_folds(
    plan: KernelPlan,
    selected: Mapping[str, SelectedBody],
    *,
    target_options: Any = None,
) -> tuple[dict[int, str], frozenset[int]]:
    """Fold recomputed row-reduction (RMSNorm) phases into same-interval
    warp-row contraction readers' activation staging."""
    tuning = as_cuda_tuning_options(target_options)
    override = None
    if tuning is not None and tuning.warp_row_choices:
        override = any(choice.norm_staging for _, choice in tuning.warp_row_choices)
    if not norm_staging_enabled(override=override):
        return {}, frozenset()

    outputs = set(plan.graph.outputs) if plan.graph is not None else set()
    values = plan.graph.values if plan.graph is not None else {}
    copies: dict[str, list[ScheduledPhase]] = {}
    interval_of: dict[int, int] = {}
    for iv in barrier_intervals(plan.phases):
        for phase in iv.phases:
            interval_of[phase.index] = iv.index
            if phase.recompute:
                copies.setdefault(phase.region_id, []).append(phase)

    def _allow_readers(readers: list[ScheduledPhase]) -> bool:
        if tuning is None:
            return True
        if len(readers) >= 2:
            tot_cols = sum(selected[r.region_id].program.store.shape[1] for r in readers)
            k_val = reduction_size(selected[readers[0].region_id].program)
            wc = tuning.warp_row_choice_for(("sibling_group", tot_cols, k_val))
        else:
            r0 = selected[readers[0].region_id].program
            wc = None
            for cand_p in plan.phases:
                if cand_p.counted == (readers[0].region_id,) and is_warp_row_body(cand_p.body):
                    cs = selected[cand_p.region_id].program
                    wc = tuning.warp_row_choice_for(
                        (
                            "counted_pair",
                            r0.store.shape[1],
                            reduction_size(r0),
                            cs.store.shape[1],
                            reduction_size(cs),
                        )
                    )
                    break
            if wc is None:
                wc = tuning.warp_row_choice_for(
                    ("single", r0.store.shape[1], reduction_size(r0), contraction_paired(r0))
                )
        return wc is None or bool(wc.norm_staging)

    folds: dict[int, str] = {}
    skipped: set[int] = set()
    for region, norm_phases in copies.items():
        norm = selected[region].program
        if norm.family != "reduction" or norm.store.value_id in outputs:
            continue
        normed = root_storage_id(values, norm.store.value_id)
        readers = [phase for phase in plan.phases if region in phase.dependencies]
        own_intervals = {interval_of[phase.index] for phase in norm_phases}
        if not readers or any(
            phase.recompute
            or phase.counted
            or interval_of[phase.index] not in own_intervals
            or root_storage_id(values, selected[phase.region_id].program.loads[0].value_id) != normed
            or any(
                root_storage_id(values, load.value_id) == normed
                for load in selected[phase.region_id].program.loads[1:]
            )
            or not (
                is_warp_row_body(phase.body)
                and phase.body.provider == "contraction"
                and fusable_norm(norm, selected[phase.region_id].program) is None
            )
            for phase in readers
        ):
            continue
        if not _allow_readers(readers):
            continue
        folds.update((phase.index, region) for phase in readers)
        skipped.update(phase.index for phase in norm_phases)
    return folds, frozenset(skipped)


def find_argmax_folds(
    plan: KernelPlan,
    selected: Mapping[str, SelectedBody],
    *,
    excluded: frozenset[int] | set[int] = frozenset(),
) -> tuple[dict[int, int], frozenset[int]]:
    """Fold terminal single-row ``argmax`` reductions into their producing
    warp-row contraction (e.g. ``lm_head -> argmax``)."""
    values = plan.graph.values if plan.graph is not None else {}
    output_storages = {
        root_storage_id(values, v) for v in (plan.graph.outputs if plan.graph is not None else ())
    }
    folds: dict[int, int] = {}
    skipped: set[int] = set()
    for phase_c in plan.phases:
        if phase_c.index in excluded or phase_c.recompute or phase_c.counted:
            continue
        prog_c = selected[phase_c.region_id].program
        if not (
            is_warp_row_body(phase_c.body)
            and phase_c.body.provider == "contraction"
            and not contraction_paired(prog_c)
        ):
            continue
        if len(prog_c.store.shape) != 2 or prog_c.store.shape[0] != 1:
            continue
        columns = prog_c.store.shape[1]
        if columns <= 0 or columns > 0x7FFFFFFF:
            continue
        logits_storage = root_storage_id(values, prog_c.store.value_id)
        if logits_storage in output_storages:
            continue
        readers = [
            p
            for p in plan.phases
            if p.index != phase_c.index
            and (
                phase_c.region_id in p.dependencies
                or any(
                    root_storage_id(values, ld.value_id) == logits_storage
                    for ld in selected[p.region_id].program.loads
                )
            )
        ]
        if len(readers) != 1:
            continue
        phase_a = readers[0]
        if (
            phase_a.index in excluded
            or phase_a.index in skipped
            or phase_a.recompute
            or phase_a.counted
            or set(phase_a.dependencies) != {phase_c.region_id}
        ):
            continue
        prog_a = selected[phase_a.region_id].program
        if (
            phase_a.body.provider != "generic"
            or prog_a.family != "reduction"
            or ordered_reduction_operator(prog_a.combine) != "argmax"
            or len(prog_a.loads) != 1
            or prog_a.store.dtype != "torch.int64"
            or math.prod(prog_a.store.shape) != 1
            or len(prog_a.reduction_axes) != 1
        ):
            continue
        load_a = prog_a.loads[0]
        (red_axis,) = prog_a.reduction_axes
        red_domain = next((d for d in prog_a.iteration_domains if d.axis == red_axis), None)
        if (
            red_domain is None
            or red_domain.size != columns
            or root_storage_id(values, load_a.value_id) != logits_storage
            or load_a.dtype != prog_c.store.dtype
            or not load_a.strides
            or load_a.strides[-1] != 1
            or load_a.axes[-1] != red_axis
            or any(d.size != 1 for d in prog_a.iteration_domains if d.axis != red_axis)
        ):
            continue
        folds[phase_c.index] = phase_a.index
        skipped.add(phase_a.index)
    return folds, frozenset(skipped)


__all__ = [
    "allows_strided_placement",
    "binding_layout",
    "counted_attention_producer",
    "counter_block",
    "find_argmax_folds",
    "find_horizontal_sibling_groups",
    "find_norm_folds",
    "find_table_gemm_sibling_groups",
    "find_warp_row_sibling_groups",
    "is_self_publishing",
    "prev_interval_outputs",
    "resolve_binding",
    "storage_offset_of",
]
