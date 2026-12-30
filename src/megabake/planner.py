"""Target-agnostic body selection, structural region memoization, and exact
O(|R| + |C|) weighted DAG cover planning."""

from __future__ import annotations

import dataclasses
import heapq
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import prod
from typing import Any

from .backends.interface import (
    BodyConfig,
    LayoutContract,
    SelectionPolicy,
    TargetSpec,
)
from .backends.registry import backend_for_target, get_candidates
from .graph import DTYPE_BYTES, ComputeGraph, Region, root_storage_id, storage_roots
from .ir import RegionProgram, TensorProgram, TileBlockProgram, reduced_row_axes
from .ops import Attention, ScalarChain
from .plan import (
    BodySelectionPlan,
    InvalidTileMap,
    RejectionRecord,
    ResourceRequirements,
    SelectedBody,
    TensorBufferLayout,
    TileGrid,
    UnsupportedRegion,
    WeakMemoCache,
)

_SELECTION_CACHE = WeakMemoCache()


def select_bodies(
    graph: ComputeGraph,
    target: TargetSpec,
    policy: SelectionPolicy | None = None,
) -> BodySelectionPlan:
    policy = _validated_policy(graph, policy)
    selections, rejections, unsupported = _enumerate_body_selections(
        graph, target, policy, max_plans=1
    )
    if not selections:
        return BodySelectionPlan(
            (),
            tuple(rejections),
            tuple(unsupported),
            graph,
            target,
            policy.target_options,
        )
    return selections[0]


def enumerate_body_selections(
    graph: ComputeGraph,
    target: TargetSpec,
    policy: SelectionPolicy | None = None,
    max_plans: int = 8,
) -> tuple[BodySelectionPlan, ...]:
    if max_plans < 1:
        raise ValueError("max_plans must be positive")
    policy = _validated_policy(graph, policy)
    key = (target, policy, max_plans)
    try:
        hash(key)
    except TypeError:
        return _enumerate_body_selections(graph, target, policy, max_plans=max_plans)[0]
    hit, cached = _SELECTION_CACHE.get(graph, key)
    if hit:
        return cached
    selections = _enumerate_body_selections(graph, target, policy, max_plans=max_plans)[0]
    _SELECTION_CACHE.put(graph, key, selections)
    return selections


def _validated_policy(graph: ComputeGraph, policy: SelectionPolicy | None) -> SelectionPolicy:
    selected_policy = policy or SelectionPolicy()
    if selected_policy.mode not in {"prefill", "decode"}:
        raise ValueError(f"selection mode {selected_policy.mode!r} must be 'prefill' or 'decode'")
    stateful = any(
        isinstance(semantics, Attention) and semantics.cache.policy == "stateful"
        for region in graph.regions
        for semantics in (
            region.semantics,
            *(candidate.semantics for candidate in region.fusion_candidates),
        )
    )
    if stateful and selected_policy.mode != "decode":
        raise ValueError("prefill mode cannot compile a stateful KV cache update")
    return selected_policy


def _value_bytes(value_id: str, graph: ComputeGraph) -> int:
    value = graph.values.get(value_id)
    if value is None or value.shape is None or value.dtype is None:
        return 0
    return prod(value.shape) * DTYPE_BYTES.get(value.dtype, 0)


def _enumerate_body_selections(
    graph: ComputeGraph,
    target: TargetSpec,
    selected_policy: SelectionPolicy,
    max_plans: int,
) -> tuple[tuple[BodySelectionPlan, ...], list[RejectionRecord], list[UnsupportedRegion]]:
    type Option = tuple[Region, RegionProgram, BodyConfig] | None
    options_by_region: list[list[Option]] = []
    rejections: list[RejectionRecord] = []
    unsupported: list[UnsupportedRegion] = []
    covered_by_candidates = {
        operation_id
        for region in graph.regions
        for candidate in region.fusion_candidates
        if candidate.executable
        for operation_id in candidate.source_op_ids
    }
    covered_empty_regions: list[int] = []
    structural_cache: dict[
        Any, tuple[tuple[str, ...], tuple[BodyConfig, ...], tuple[tuple[str, str], ...]]
    ] = {}
    backend = backend_for_target(target)

    for region in graph.regions:
        options: list[Option] = []
        for candidate in region.fusion_candidates:
            if not candidate.executable:
                rejections.append(
                    RejectionRecord(
                        candidate.id,
                        "fusion",
                        "; ".join(candidate.rejections) or "candidate has no tensor program",
                    )
                )
                continue
            assert candidate.tensor_program is not None
            candidate_region = Region(
                id=candidate.id,
                source_op_ids=candidate.source_op_ids,
                external_inputs=candidate.external_inputs,
                live_outputs=candidate.live_outputs,
                semantics=candidate.semantics,
                tensor_programs=(candidate.tensor_program,),
            )
            options.extend(
                _body_options(
                    candidate_region,
                    candidate.tensor_program,
                    target,
                    selected_policy,
                    backend,
                    rejections,
                    structural_cache=structural_cache,
                )
            )

        if all(
            isinstance(program, TensorProgram) and program.family == "view"
            for program in region.tensor_programs
        ):
            options.append(None)
            options_by_region.append(options)
            continue
        if region.tensor_programs:
            program = region.tensor_programs[0]
            if isinstance(program, RegionProgram):
                options.extend(
                    _body_options(
                        region,
                        program,
                        target,
                        selected_policy,
                        backend,
                        rejections,
                        structural_cache=structural_cache,
                    )
                )
            elif not all(op_id in covered_by_candidates for op_id in region.source_op_ids):
                unsupported.append(UnsupportedRegion(region.id, "tensor program is unknown"))
        elif not all(op_id in covered_by_candidates for op_id in region.source_op_ids):
            unsupported.append(UnsupportedRegion(region.id, "region has no tensor program"))
        if not options:
            if all(operation_id in covered_by_candidates for operation_id in region.source_op_ids):
                covered_empty_regions.append(len(options_by_region))
                options_by_region.append([None])
                continue
            if not any(u.region_id == region.id for u in unsupported):
                unsupported.append(UnsupportedRegion(region.id, "no valid provider candidate"))
        options_by_region.append(options)

    selections: list[BodySelectionPlan] = []
    required_ops = frozenset(
        op_id
        for region in graph.regions
        if not all(
            isinstance(program, TensorProgram) and program.family == "view"
            for program in region.tensor_programs
        )
        for op_id in region.source_op_ids
    )
    must_cover_empty_ops = frozenset(
        op_id
        for index in covered_empty_regions
        for op_id in graph.regions[index].source_op_ids
    )
    options_by_opset: dict[frozenset[str], list[tuple[Region, RegionProgram, BodyConfig]]] = {}
    for options in options_by_region:
        for option in options:
            if option is None:
                continue
            opset = frozenset(option[0].source_op_ids)
            options_by_opset.setdefault(opset, []).append(option)
    for bucket in options_by_opset.values():
        bucket.sort(
            key=lambda opt: (
                0 if not isinstance(opt[0].semantics, ScalarChain) else 1,
                tuple(-x for x in _candidate_cover_weight(opt, graph)),
            )
        )

    coverable_ops = frozenset(op_id for ops in options_by_opset for op_id in ops)
    if not must_cover_empty_ops <= coverable_ops:
        return (), rejections, unsupported
    cover_plans = _solve_weighted_dag_covers(
        options_by_opset, required_ops & coverable_ops, graph, max_plans=max_plans
    )
    seen_signatures: set[tuple[tuple[str, str, str], ...]] = set()
    for chosen in cover_plans:
        if not chosen:
            continue
        selected_bodies: list[SelectedBody] = [_selected_body(*option) for option in chosen]
        region_ids_by_operation = {
            operation_id: selected.region_id
            for selected in selected_bodies
            for operation_id in selected.source_op_ids
        }
        producer_regions_by_value = {
            value_id: region_ids_by_operation[graph.values[value_id].producer]
            for value_id in graph.values
            if graph.values[value_id].producer in region_ids_by_operation
        }
        for value in graph.values.values():
            if value.id in producer_regions_by_value:
                continue
            root = root_storage_id(graph.values, value.id)
            if root in producer_regions_by_value:
                producer_regions_by_value[value.id] = producer_regions_by_value[root]
                continue
            for alt_root in storage_roots(graph.values, value.id):
                if alt_root in producer_regions_by_value:
                    producer_regions_by_value[value.id] = producer_regions_by_value[alt_root]
                    break
        selected_bodies = [
            replace(
                selected,
                dependencies=tuple(
                    dict.fromkeys(
                        producer_regions_by_value[value_id]
                        for value_id in selected.inputs
                        if value_id in producer_regions_by_value
                        and producer_regions_by_value[value_id] != selected.region_id
                    )
                ),
            )
            for selected in selected_bodies
        ]
        selected_bodies = _live_bodies(graph, selected_bodies, producer_regions_by_value)
        covered_ops = {op_id for sel in selected_bodies for op_id in sel.source_op_ids}
        live_needed_values = set(graph.outputs) | {
            vid for sel in selected_bodies for vid in sel.inputs
        }
        if any(
            graph.values[vid].producer is not None
            and graph.values[vid].producer in required_ops
            and graph.values[vid].producer not in covered_ops
            and vid not in producer_regions_by_value
            for vid in live_needed_values
            if vid in graph.values
        ):
            continue
        ordered_bodies = _topological_sort_bodies(selected_bodies)
        sig = tuple((s.region_id, s.body.provider, s.body.name) for s in ordered_bodies)
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        selections.append(
            BodySelectionPlan(
                ordered_bodies,
                tuple(rejections),
                (),
                graph,
                target,
                selected_policy.target_options,
            )
        )
        if len(selections) >= max_plans:
            break
    return tuple(selections), rejections, unsupported


CoverWeight = tuple[int, int, int]
_ZERO_WEIGHT: CoverWeight = (0, 0, 0)


def _add_weight(left: CoverWeight, right: CoverWeight) -> CoverWeight:
    return (left[0] + right[0], left[1] + right[1], left[2] + right[2])


def _candidate_cover_weight(
    option: tuple[Region, RegionProgram, BodyConfig], graph: ComputeGraph
) -> CoverWeight:
    """Exact overflow-free lexicographic covering weight ``(structured_ops,
    merged_ops, saved_bytes)`` computed directly from region I/O and op traffic."""
    region = option[0]
    ops = region.source_op_ids
    if len(ops) <= 1:
        return _ZERO_WEIGHT
    live = set(region.live_outputs)
    saved_bytes = sum(
        _value_bytes(result_id, graph)
        for op_id in ops
        if op_id in graph.ops
        for result_id in graph.ops[op_id].results
        if result_id not in live
    )
    if isinstance(region.semantics, ScalarChain):
        return (0, len(ops) - 1, saved_bytes)
    return (len(ops), len(ops) - 1, saved_bytes)


def _solve_component_covers(
    comp_opsets: list[frozenset[str]],
    weights: Sequence[CoverWeight | int],
    comp_required: frozenset[str],
    max_covers: int,
) -> list[tuple[Any, tuple[int, ...]]]:
    """Exact maximum-weight non-overlapping complete cover for one connected
    component via MRV branch-and-bound."""
    scalar_mode = bool(weights) and isinstance(weights[0], int)
    norm_weights: list[CoverWeight] = [
        (0, 0, w) if isinstance(w, int) else w for w in weights
    ]
    if not comp_required:
        return [(0 if scalar_mode else _ZERO_WEIGHT, ())]
    if len(comp_opsets) == 1:
        w0 = weights[0] if scalar_mode else norm_weights[0]
        return [(w0, (0,))] if comp_required <= comp_opsets[0] else []

    by_op: dict[str, list[int]] = {op: [] for op in comp_required}
    for idx, ops in enumerate(comp_opsets):
        for op in ops:
            if op in by_op:
                by_op[op].append(idx)
    if any(not cands for cands in by_op.values()):
        return []
    for cands in by_op.values():
        cands.sort(key=lambda idx: (norm_weights[idx], len(comp_opsets[idx])), reverse=True)

    max_op_density: dict[str, tuple[float, float, float]] = {}
    for op, cands in by_op.items():
        densities = [
            (
                norm_weights[idx][0] / max(1, len(comp_opsets[idx] & comp_required)),
                norm_weights[idx][1] / max(1, len(comp_opsets[idx] & comp_required)),
                norm_weights[idx][2] / max(1, len(comp_opsets[idx] & comp_required)),
            )
            for idx in cands
        ]
        max_op_density[op] = (
            max(d[0] for d in densities),
            max(d[1] for d in densities),
            max(d[2] for d in densities),
        )

    best_covers: list[tuple[CoverWeight, tuple[int, ...]]] = []
    nodes_visited = 0
    node_budget = 4096

    def _search(
        uncovered: frozenset[str],
        used_ops: frozenset[str],
        chosen: list[int],
        weight: CoverWeight,
    ) -> None:
        nonlocal nodes_visited
        if not uncovered:
            best_covers.append((weight, tuple(chosen)))
            best_covers.sort(key=lambda item: item[0], reverse=True)
            if len(best_covers) > max_covers:
                del best_covers[max_covers:]
            return
        nodes_visited += 1
        if nodes_visited > node_budget and best_covers:
            return
        if len(best_covers) >= max_covers:
            eps = 1e-9
            optimistic = (
                weight[0] + sum(max_op_density[op][0] for op in uncovered) + eps,
                weight[1] + sum(max_op_density[op][1] for op in uncovered) + eps,
                weight[2] + sum(max_op_density[op][2] for op in uncovered) + eps,
            )
            if optimistic < best_covers[-1][0]:
                return

        pivot_op: str | None = None
        pivot_cands: list[int] = []
        for op in uncovered:
            compat = [idx for idx in by_op[op] if comp_opsets[idx].isdisjoint(used_ops)]
            if not compat:
                return
            if pivot_op is None or len(compat) < len(pivot_cands):
                pivot_op = op
                pivot_cands = compat
                if len(pivot_cands) == 1:
                    break

        for idx in pivot_cands:
            ops = comp_opsets[idx]
            chosen.append(idx)
            _search(
                uncovered - ops,
                used_ops | ops,
                chosen,
                _add_weight(weight, norm_weights[idx]),
            )
            chosen.pop()

    _search(comp_required, frozenset(), [], _ZERO_WEIGHT)
    if scalar_mode:
        return [(w[2], choice) for w, choice in best_covers]
    return best_covers


def _solve_weighted_dag_covers(
    options_by_opset: dict[frozenset[str], list[tuple[Region, RegionProgram, BodyConfig]]],
    required_ops: frozenset[str],
    graph: ComputeGraph,
    *,
    max_plans: int,
) -> list[list[tuple[Region, RegionProgram, BodyConfig]]]:
    """Decompose the candidate overlap graph into independent connected
    components, solve exact maximum-weight non-overlapping covering per
    component in O(|R| + |C|), and expand up to ``max_plans`` distinct plans."""
    opsets = list(options_by_opset)
    if not opsets:
        return []
    weights = [_candidate_cover_weight(options_by_opset[ops][0], graph) for ops in opsets]

    cands_by_op: dict[str, list[int]] = {}
    for idx, ops in enumerate(opsets):
        for op in ops:
            cands_by_op.setdefault(op, []).append(idx)

    if any(op not in cands_by_op for op in required_ops):
        return []

    visited: set[int] = set()
    component_solutions: list[
        tuple[list[frozenset[str]], list[tuple[CoverWeight, tuple[int, ...]]]]
    ] = []
    for start in range(len(opsets)):
        if start in visited:
            continue
        queue = deque([start])
        visited.add(start)
        comp_indices: list[int] = []
        comp_ops: set[str] = set()
        while queue:
            cur = queue.popleft()
            comp_indices.append(cur)
            for op in opsets[cur]:
                comp_ops.add(op)
                for nbr in cands_by_op[op]:
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)
        comp_req = frozenset(comp_ops) & required_ops
        if not comp_req:
            continue
        comp_opsets = [opsets[i] for i in comp_indices]
        comp_weights = [weights[i] for i in comp_indices]
        sols = _solve_component_covers(
            comp_opsets, comp_weights, comp_req, max_covers=max(1, max_plans)
        )
        if not sols:
            return []
        component_solutions.append((comp_opsets, sols))

    best_opsets = [
        comp_opsets[idx]
        for comp_opsets, sols in component_solutions
        for idx in sols[0][1]
    ]
    plans: list[list[tuple[Region, RegionProgram, BodyConfig]]] = [
        [options_by_opset[ops][0] for ops in best_opsets]
    ]
    if max_plans <= 1:
        return plans

    for pos, ops in enumerate(best_opsets):
        alts = options_by_opset[ops]
        for alt in alts[1:]:
            if len(plans) >= max_plans:
                return plans
            variant = list(plans[0])
            variant[pos] = alt
            plans.append(variant)

    alt_deltas: list[tuple[CoverWeight, int, tuple[int, ...]]] = []
    for comp_idx, (_comp_opsets, sols) in enumerate(component_solutions):
        best_w = sols[0][0]
        for alt_w, alt_choice in sols[1:]:
            delta = (best_w[0] - alt_w[0], best_w[1] - alt_w[1], best_w[2] - alt_w[2])
            alt_deltas.append((delta, comp_idx, alt_choice))
    alt_deltas.sort(key=lambda item: item[0])
    for _delta, comp_idx, alt_choice in alt_deltas:
        if len(plans) >= max_plans:
            break
        chosen_ops: list[frozenset[str]] = []
        for idx_c, (comp_opsets, sols) in enumerate(component_solutions):
            picked = alt_choice if idx_c == comp_idx else sols[0][1]
            chosen_ops.extend(comp_opsets[i] for i in picked)
        plans.append([options_by_opset[ops][0] for ops in chosen_ops])
    return plans


def _canon_semantics(
    obj: Any,
    val_to_slot: dict[str, str],
    extra_id_to_slot: dict[str, str],
    slot_values: list[str] | None = None,
) -> Any:
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        if obj in val_to_slot:
            return val_to_slot[obj]
        if slot_values is not None and obj.startswith("value:"):
            slot = f"$v{len(slot_values)}"
            val_to_slot[obj] = slot
            slot_values.append(obj)
            return slot
        if obj.startswith(("op:", "value:", "region:")):
            slot = extra_id_to_slot.get(obj)
            if slot is None:
                prefix = obj.split(":", 1)[0]
                slot = f"${prefix}{len(extra_id_to_slot)}"
                extra_id_to_slot[obj] = slot
            return slot
        return obj
    if isinstance(obj, tuple):
        return tuple(
            _canon_semantics(item, val_to_slot, extra_id_to_slot, slot_values) for item in obj
        )
    if isinstance(obj, frozenset):
        return frozenset(
            _canon_semantics(item, val_to_slot, extra_id_to_slot, slot_values) for item in obj
        )
    if isinstance(obj, Mapping):
        return tuple(
            sorted(
                (
                    _canon_semantics(k, val_to_slot, extra_id_to_slot, slot_values),
                    _canon_semantics(v, val_to_slot, extra_id_to_slot, slot_values),
                )
                for k, v in obj.items()
            )
        )
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return (
            type(obj),
            tuple(
                _canon_semantics(getattr(obj, f.name), val_to_slot, extra_id_to_slot, slot_values)
                for f in dataclasses.fields(obj)
                if f.name not in {"source_op_ids", "source_target", "decomposition"}
            ),
        )
    return obj


def _region_structural_signature(
    region: Region, program: RegionProgram
) -> tuple[Any, tuple[str, ...]] | None:
    """Value-ID-agnostic structural key and ordered value-ID tuple for
    memoizing ``get_candidates`` across structurally identical layers."""
    if not isinstance(program, (TensorProgram, TileBlockProgram)):
        return None
    val_to_slot: dict[str, str] = {}
    slot_values: list[str] = []
    extra: dict[str, str] = {}
    prog_key = _canon_semantics(program, val_to_slot, extra, slot_values)
    ext_in_key = _canon_semantics(region.external_inputs, val_to_slot, extra, slot_values)
    live_out_key = _canon_semantics(region.live_outputs, val_to_slot, extra, slot_values)
    sem_key = _canon_semantics(region.semantics, val_to_slot, {})
    key = (prog_key, ext_in_key, live_out_key, sem_key)
    try:
        hash(key)
    except TypeError:
        return None
    return key, tuple(slot_values)


def _rebind_body_config(
    template: BodyConfig,
    template_values: tuple[str, ...],
    target_values: tuple[str, ...],
    region: Region,
) -> BodyConfig:
    value_map = dict(zip(template_values, target_values, strict=True))
    layouts = LayoutContract(
        inputs={
            value_map.get(vid, vid): layout for vid, layout in template.layouts.inputs.items()
        },
        outputs={
            value_map.get(vid, vid): layout for vid, layout in template.layouts.outputs.items()
        },
    )
    semantic = replace(
        template.semantic,
        source_op_ids=region.source_op_ids,
        semantics=region.semantics if template.semantic.semantics is not None else None,
    )
    return replace(template, semantic=semantic, layouts=layouts)


def _body_options(
    region: Region,
    program: RegionProgram,
    target: TargetSpec,
    policy: SelectionPolicy,
    backend: Any,
    rejections: list[RejectionRecord],
    *,
    structural_cache: dict[
        Any, tuple[tuple[str, ...], tuple[BodyConfig, ...], tuple[tuple[str, str], ...]]
    ]
    | None = None,
) -> list[tuple[Region, RegionProgram, BodyConfig]]:
    sig = _region_structural_signature(region, program) if structural_cache is not None else None
    if sig is not None and structural_cache is not None:
        key, target_values = sig
        cached = structural_cache.get(key)
        if cached is not None:
            template_values, cached_configs, cached_rejections = cached
            rejections.extend(
                RejectionRecord(region.id, provider_name, reason)
                for provider_name, reason in cached_rejections
            )
            return [
                (
                    region,
                    program,
                    _rebind_body_config(body, template_values, target_values, region),
                )
                for body in cached_configs
            ]

    candidates = get_candidates(region, target, policy)
    rejections.extend(
        RejectionRecord(region.id, rejection.provider, rejection.reason)
        for rejection in candidates.rejections
    )
    ordered_configs = tuple(
        sorted(
            candidates.configurations,
            key=lambda body: backend.rank_body_config(program, body, target, policy),
        )
    )
    if sig is not None and structural_cache is not None:
        key, target_values = sig
        structural_cache[key] = (
            target_values,
            ordered_configs,
            tuple((rejection.provider, rejection.reason) for rejection in candidates.rejections),
        )
    return [(region, program, body) for body in ordered_configs]


def _selected_body(region: Region, program: RegionProgram, body: BodyConfig) -> SelectedBody:
    return SelectedBody(
        region_id=region.id,
        source_op_ids=region.source_op_ids,
        body=body,
        program=program,
        inputs=tuple(load.value_id for load in program.loads),
        outputs=tuple(store.value_id for store in program.all_stores),
        dependencies=(),
        participants=body.participants,
        resources=_resource_requirements(body),
    )


def _has_side_effects(graph: ComputeGraph, selected: SelectedBody) -> bool:
    """Whether ``selected`` writes anything besides its own fresh output."""
    if selected.program.has_side_effects:
        return True
    return any(
        graph.ops[operation_id].effects.has_side_effects
        for operation_id in selected.source_op_ids
        if operation_id in graph.ops
    )


def _live_bodies(
    graph: ComputeGraph,
    bodies: Sequence[SelectedBody],
    producer_regions_by_value: Mapping[str, str],
) -> list[SelectedBody]:
    """``bodies`` less pure bodies nothing live reads."""
    by_region = {body.region_id: body for body in bodies}
    live: set[str] = set()
    pending: list[str] = []

    def mark(region_id: str | None) -> None:
        if region_id is not None and region_id in by_region and region_id not in live:
            live.add(region_id)
            pending.append(region_id)

    for value_id in graph.outputs:
        mark(producer_regions_by_value.get(value_id))
        for root_id in storage_roots(graph.values, value_id):
            mark(producer_regions_by_value.get(root_id))
    for body in bodies:
        if _has_side_effects(graph, body):
            mark(body.region_id)
    while pending:
        for dependency in by_region[pending.pop()].dependencies:
            mark(dependency)
    if len(live) == len(bodies) or not live:
        return list(bodies)
    return [body for body in bodies if body.region_id in live]


def topological_sort_ids(
    ids: Sequence[str],
    edges: Sequence[tuple[str, str]],
) -> tuple[str, ...]:
    """Deterministic Kahn's topological sort preserving input order on ties."""
    positions = {item_id: position for position, item_id in enumerate(ids)}
    consumers: dict[str, list[str]] = {item_id: [] for item_id in positions}
    indegree = {item_id: 0 for item_id in positions}
    for producer, consumer in edges:
        consumers[producer].append(consumer)
        indegree[consumer] += 1
    ready = [positions[item_id] for item_id, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        position = heapq.heappop(ready)
        item_id = ids[position]
        order.append(item_id)
        for consumer in consumers[item_id]:
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                heapq.heappush(ready, positions[consumer])
    if len(order) != len(ids):
        raise ValueError("dependency graph contains a cycle")
    return tuple(order)


def _topological_sort_bodies(bodies: Sequence[SelectedBody]) -> tuple[SelectedBody, ...]:
    by_id = {body.region_id: body for body in bodies}
    edges = [
        (producer_id, body.region_id)
        for body in bodies
        for producer_id in body.dependencies
        if producer_id in by_id
    ]
    ordered_ids = topological_sort_ids([body.region_id for body in bodies], edges)
    return tuple(by_id[region_id] for region_id in ordered_ids)


def region_tile_count(selected: SelectedBody) -> int:
    """Number of output tiles for ``selected`` without enumerating them."""
    program = selected.program
    if isinstance(program, TileBlockProgram):
        outer_count = prod(d.size for d in program.outer_domains) if program.outer_domains else 1
        v_size = program.tile_domains[-1].size
        tile_v = (
            selected.body.tiles.worker_tile_shape[-1]
            if selected.body.tiles.worker_tile_shape
            else v_size
        )
        return outer_count * -(-v_size // max(1, tile_v))
    if not program.store.shape:
        return 1
    grid = TileGrid(program.store.shape, _output_tile_shape(program, selected.body))
    return prod(grid.counts)


def region_layouts(
    selected: SelectedBody,
) -> tuple[TensorBufferLayout, tuple[tuple[str, TensorBufferLayout], ...]]:
    """Validate and return ``(output_layout, input_layouts)`` for ``selected``."""
    program = selected.program
    body = selected.body
    output_contract = body.layouts.outputs.get(program.store.value_id)
    if output_contract is None:
        raise InvalidTileMap(f"{selected.region_id} has no output layout")
    output_layout = TensorBufferLayout.from_contract(output_contract)
    if not isinstance(program, TileBlockProgram):
        output_axes = tuple(
            domain.axis
            for domain in program.iteration_domains
            if domain.axis not in program.reduction_axes
        )
        if program.store.axes is None and tuple(output_contract.axes) != output_axes:
            raise InvalidTileMap(f"{selected.region_id} output axes do not match its domains")
    else:
        for store in program.stores:
            if store.value_id not in body.layouts.outputs:
                raise InvalidTileMap(
                    f"{selected.region_id} has no output layout for {store.value_id}"
                )

    input_layouts: list[tuple[str, TensorBufferLayout]] = []
    domain_sizes = {domain.axis: domain.size for domain in program.iteration_domains}
    for load in program.loads:
        contract = body.layouts.inputs.get(load.value_id)
        if contract is None:
            raise InvalidTileMap(f"{selected.region_id} has no layout for {load.value_id}")
        if contract.dtype != load.dtype or tuple(contract.strides) != tuple(load.strides):
            raise InvalidTileMap(
                f"{selected.region_id} input layout does not match {load.value_id}"
            )
        base_layout = TensorBufferLayout.from_contract(contract)
        if tuple(contract.axes) == tuple(load.axes):
            layout = base_layout
        else:
            shape = load.source_shape or tuple(
                1 if isinstance(axis, int) else domain_sizes[axis] for axis in load.axes
            )
            layout = TensorBufferLayout(
                load.dtype,
                shape,
                base_layout.strides,
                contract.alignment_bytes,
            )
        input_layouts.append((load.value_id, layout))
    return output_layout, tuple(input_layouts)


def _resource_requirements(config: BodyConfig) -> ResourceRequirements:
    raw_active = config.evidence.resources.get("max_active_workers_per_unit")
    if not isinstance(raw_active, int):
        raw_active = config.evidence.resources.get("active_workers_per_unit")
    if not isinstance(raw_active, int):
        raw_active = config.evidence.resources.get("active_blocks_per_unit")
    return ResourceRequirements(
        scratch_bytes=config.scratch.size_bytes,
        private_state_per_thread=config.participants.private_state_per_thread,
        maximum_active_workers=raw_active if isinstance(raw_active, int) else None,
    )


def _output_tile_shape(program: RegionProgram, body: BodyConfig) -> tuple[int, ...]:
    output_shape = program.store.shape
    if program.family == "reduction" and isinstance(program, TensorProgram):
        row_axes = reduced_row_axes(program)
        output_axes = [
            domain.axis
            for domain in program.iteration_domains
            if domain.axis not in program.reduction_axes
        ]
        return tuple(
            1 if row_axes is None or axis in row_axes else size
            for axis, size in zip(output_axes, output_shape, strict=True)
        )
    if body.tiles.work_partition == "one output element per thread":
        return _row_major_tile_shape(output_shape, body.participants.participating_threads)
    if len(body.tiles.worker_tile_shape) != len(output_shape):
        raise InvalidTileMap("worker tile rank does not match the output rank")
    return body.tiles.worker_tile_shape


def _row_major_tile_shape(shape: Sequence[int], element_limit: int) -> tuple[int, ...]:
    tile_shape = [1] * len(shape)
    remaining = max(1, element_limit)
    for dimension in reversed(range(len(shape))):
        extent = min(shape[dimension], remaining)
        tile_shape[dimension] = extent
        remaining //= extent
        if extent < shape[dimension]:
            break
    return tuple(tile_shape)
