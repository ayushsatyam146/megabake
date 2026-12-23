from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import chain, product
from math import prod
from typing import Any

from .bodies.catalog import get_candidates
from .bodies.interface import BodyConfig, SelectionPolicy, StagingContract, TargetFacts
from .graph import ComputeGraph, Region
from .ir import TensorProgram, reduced_row_axes
from .ops import Attention
from .plan import (
    BodySelectionPlan,
    InvalidTileMap,
    RejectionRecord,
    ResourceRequirements,
    SelectedBody,
    TensorBufferLayout,
    TileGrid,
    UnsupportedRegion,
)


def select_bodies(
    graph: ComputeGraph,
    target: TargetFacts,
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
    target: TargetFacts,
    policy: SelectionPolicy | None = None,
    max_plans: int = 8,
) -> tuple[BodySelectionPlan, ...]:
    if max_plans < 1:
        raise ValueError("max_plans must be positive")
    policy = _validated_policy(graph, policy)
    # The preflight and the measured search enumerate the same selections;
    # sharing them lets both reuse the same cached tile maps.
    key = (id(graph), target, policy, max_plans)
    entry = _SELECTION_CACHE.get(key)
    if entry is not None and entry[0] is graph:
        return entry[1]
    selections = _enumerate_body_selections(graph, target, policy, max_plans=max_plans)[0]
    if len(_SELECTION_CACHE) >= 8:
        _SELECTION_CACHE.pop(next(iter(_SELECTION_CACHE)))
    _SELECTION_CACHE[key] = (graph, selections)
    return selections


_SELECTION_CACHE: dict[tuple[Any, ...], tuple[ComputeGraph, tuple[BodySelectionPlan, ...]]] = {}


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


def _enumerate_body_selections(
    graph: ComputeGraph,
    target: TargetFacts,
    selected_policy: SelectionPolicy,
    max_plans: int,
):
    type Option = tuple[Region, TensorProgram, BodyConfig] | None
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
                    candidate_region, candidate.tensor_program, target, selected_policy, rejections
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
            if isinstance(program, TensorProgram):
                options.extend(_body_options(region, program, target, selected_policy, rejections))
            else:
                unsupported.append(UnsupportedRegion(region.id, "tensor program is unknown"))
        else:
            unsupported.append(UnsupportedRegion(region.id, "region has no tensor program"))
        if not options:
            if all(operation_id in covered_by_candidates for operation_id in region.source_op_ids):
                covered_empty_regions.append(len(options_by_region))
                options_by_region.append([None])
                continue
            unsupported.append(UnsupportedRegion(region.id, "no valid provider candidate"))
        options_by_region.append(options)

    selections: list[BodySelectionPlan] = []
    first_combination = [None] * len(options_by_region)
    covered_operations = set()
    all_options = [
        (index, option)
        for index, options in enumerate(options_by_region)
        for option in options
        if option is not None
    ]
    all_options.sort(
        key=lambda item: len(item[1][0].source_op_ids),
        reverse=True,
    )
    for index, option in all_options:
        region_operations = set(graph.regions[index].source_op_ids)
        candidate_operations = set(option[0].source_op_ids)
        if not region_operations <= candidate_operations or covered_operations.intersection(
            candidate_operations
        ):
            continue
        first_combination[index] = option
        covered_operations.update(candidate_operations)

    seed_coverage = {
        operation_id
        for option in first_combination
        if option is not None
        for operation_id in option[0].source_op_ids
    }
    seed_is_complete = all(
        first_combination[index] is not None
        or set(graph.regions[index].source_op_ids) <= seed_coverage
        or all(
            isinstance(program, TensorProgram) and program.family == "view"
            for program in graph.regions[index].tensor_programs
        )
        for index, options in enumerate(options_by_region)
    )
    if not seed_is_complete:
        first_combination = [
            next(
                (
                    option
                    for option in options
                    if option is not None and option[0].id == graph.regions[index].id
                ),
                None,
            )
            for index, options in enumerate(options_by_region)
        ]
        operation_indices = {
            operation_id: index
            for index, option in enumerate(first_combination)
            if option is not None
            for operation_id in option[0].source_op_ids
        }
        for index, options in enumerate(options_by_region):
            if first_combination[index] is not None:
                continue
            replacement = next(
                (
                    option
                    for option in options
                    if option is not None
                    and set(graph.regions[index].source_op_ids) <= set(option[0].source_op_ids)
                ),
                None,
            )
            if replacement is None:
                continue
            replacement_operations = set(replacement[0].source_op_ids)
            replaced_indices = {
                operation_indices[operation_id] for operation_id in replacement_operations
            }
            replaced_operations = {
                operation_id
                for replaced_index in replaced_indices
                if first_combination[replaced_index] is not None
                for operation_id in first_combination[replaced_index][0].source_op_ids
            }
            if not replaced_operations <= replacement_operations:
                continue
            for replaced_index in replaced_indices:
                first_combination[replaced_index] = None
            first_combination[index] = replacement
            operation_indices.update(
                (operation_id, index) for operation_id in replacement_operations
            )

    combination_limit = max_plans * 16
    combination_count = 1
    for options in options_by_region:
        combination_count *= max(1, len(options))
        if combination_count > combination_limit:
            break
    seed = (tuple(first_combination),)
    combinations = (
        seed if combination_count > combination_limit else chain(seed, product(*options_by_region))
    )
    examined_combinations = 0
    for combination in combinations:
        examined_combinations += 1
        chosen = []
        covered_operations: set[str] = set()
        for option in sorted(
            (option for option in combination if option is not None),
            key=lambda option: -len(option[0].source_op_ids),
        ):
            if covered_operations.intersection(option[0].source_op_ids):
                continue
            chosen.append(option)
            covered_operations.update(option[0].source_op_ids)
        if any(
            not combination[index]
            and not set(graph.regions[index].source_op_ids) <= covered_operations
            for index in covered_empty_regions
        ):
            continue
        if not chosen:
            continue
        selected_bodies = [_selected_body(*option) for option in chosen]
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
            relation = value.storage_relation
            if relation.storage_id in producer_regions_by_value:
                producer_regions_by_value.setdefault(
                    value.id, producer_regions_by_value[relation.storage_id]
                )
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
        selected_bodies = _topological_sort_bodies(selected_bodies)
        selections.append(
            BodySelectionPlan(
                tuple(selected_bodies),
                tuple(rejections),
                (),
                graph,
                target,
                selected_policy.target_options,
            )
        )
        if len(selections) >= max_plans:
            break
        if examined_combinations >= max_plans * 16:
            break
    return tuple(selections), rejections, unsupported


def _body_options(
    region: Region,
    program: TensorProgram,
    target: TargetFacts,
    policy: SelectionPolicy,
    rejections: list[RejectionRecord],
) -> list[tuple[Region, TensorProgram, BodyConfig]]:
    candidates = get_candidates(region, target, policy)
    rejections.extend(
        RejectionRecord(region.id, rejection.provider, rejection.reason)
        for rejection in candidates.rejections
    )
    return [
        (region, program, body)
        for body in sorted(
            candidates.configurations,
            key=lambda body: _body_order(body, region, program, policy),
        )
    ]


def _selected_body(region: Region, program: TensorProgram, body: BodyConfig) -> SelectedBody:
    return SelectedBody(
        region_id=region.id,
        source_op_ids=region.source_op_ids,
        body=body,
        program=program,
        inputs=tuple(load.value_id for load in program.loads),
        outputs=(program.store.value_id,),
        dependencies=(),
        participants=body.participants,
        resources=_resource_requirements(body),
    )


def _has_side_effects(graph: ComputeGraph, selected: SelectedBody) -> bool:
    """Whether ``selected`` writes anything besides its own fresh output: a
    graph input in place (an in-place copy, an absorbed scatter) or storage
    an op of it may mutate."""
    program = selected.program
    if not program.store.owns_storage or program.absorbed_scatters:
        return True
    return any(
        graph.ops[operation_id].effects.get(flag)
        for operation_id in selected.source_op_ids
        if operation_id in graph.ops
        for flag in ("mutates_inputs", "may_mutate_inputs", "unknown")
    )


def _live_bodies(
    graph: ComputeGraph,
    bodies: Sequence[SelectedBody],
    producer_regions_by_value: dict[str, str],
) -> list[SelectedBody]:
    """``bodies`` less the pure ones nothing live reads.

    Backward liveness from the roots: bodies that produce a graph output
    (directly, or the storage a returned view or alias lives in) and bodies
    with side effects. A pure body none of whose outputs a live body reads
    (Hugging Face's 4-D causal mask, built for a StaticCache attention that
    masks by its valid length itself) would only cost its phase."""
    by_region = {body.region_id: body for body in bodies}
    live: set[str] = set()
    pending: list[str] = []

    def mark(region_id: str | None) -> None:
        if region_id is not None and region_id in by_region and region_id not in live:
            live.add(region_id)
            pending.append(region_id)

    for value_id in graph.outputs:
        mark(producer_regions_by_value.get(value_id))
        value = graph.values.get(value_id)
        if value is not None:
            relation = value.storage_relation
            mark(producer_regions_by_value.get(relation.storage_id))
            for alias in relation.aliases:
                mark(producer_regions_by_value.get(alias))
    for body in bodies:
        if _has_side_effects(graph, body):
            mark(body.region_id)
    while pending:
        for dependency in by_region[pending.pop()].dependencies:
            mark(dependency)
    if len(live) == len(bodies) or not live:
        return list(bodies)
    return [body for body in bodies if body.region_id in live]


def _topological_sort_bodies(
    bodies: Sequence[SelectedBody],
) -> tuple[SelectedBody, ...]:
    positions = {body.region_id: position for position, body in enumerate(bodies)}
    consumers = {region_id: [] for region_id in positions}
    indegree = {region_id: 0 for region_id in positions}
    for body in bodies:
        for producer_id in body.dependencies:
            if producer_id in consumers:
                consumers[producer_id].append(body.region_id)
                indegree[body.region_id] += 1
    import heapq

    ready = [positions[region_id] for region_id, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    order: list[int] = []
    while ready:
        position = heapq.heappop(ready)
        region_id = bodies[position].region_id
        order.append(position)
        for consumer in consumers[region_id]:
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                heapq.heappush(ready, positions[consumer])
    if len(order) != len(bodies):
        raise ValueError("body selection contains a dependency cycle")
    return tuple(bodies[position] for position in order)


def _body_order(
    config: BodyConfig,
    region: Region,
    program: TensorProgram,
    policy: SelectionPolicy,
) -> tuple[int, ...]:
    if program.family == "attention":
        return _attention_body_order(config, region, policy)
    if program.family == "contraction" and program.store.shape:
        return _contraction_body_order(config, program, policy)
    return (0 if config.evidence.measured else 1, *_body_cost(config))


def _attention_body_order(
    config: BodyConfig, region: Region, policy: SelectionPolicy
) -> tuple[int, ...]:
    loads = {load.id: load for load in region.tensor_programs[0].loads}
    grouping = region.semantics.grouping
    query_length = region.semantics.q.source_shape[1]
    kv_length = loads["attention:k"].source_shape[1]
    parallelism = grouping.batch * grouping.query_heads * query_length
    decode_work = query_length == 1 and kv_length > 0 and parallelism > 0
    mode_priority = 0 if (policy.mode == "decode") == decode_work else 1
    return (
        config.selection_priority,
        0 if (config.name == "attention_decode_rows") == decode_work else 1,
        mode_priority,
        *_body_cost(config),
    )


# The leading rank of a contraction body without a selection preference;
# BodyConfig.selection_preference moves a body below it (-2: first).
_DEFAULT_PREFERENCE_RANK = 2


def _contraction_body_order(
    config: BodyConfig, program: TensorProgram, policy: SelectionPolicy
) -> tuple[int, ...]:
    if config.selection_priority:
        return (config.selection_priority, 0, 0, 0, *_body_cost(config))
    small_m = program.store.shape[0] <= 16
    mode_priority = 0 if (policy.mode == "decode") == small_m else 1
    small_tile = config.tiles.cta_shape[-1] <= 64
    return (
        # Bodies that offer themselves only where they should win (warp-row
        # decode contractions, then GEMVs) say so with a negative preference.
        _DEFAULT_PREFERENCE_RANK + config.selection_preference,
        0 if config.evidence.measured else 1,
        0 if config.tiles.mma_family else 1,
        0 if small_tile == small_m else 1,
        mode_priority,
        *_body_cost(config),
    )


def region_tile_count(selected: SelectedBody) -> int:
    """Number of output tiles for ``selected`` without enumerating them."""
    program = selected.program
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
    output_axes = tuple(
        domain.axis for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    )
    if program.store.axes is None and tuple(output_contract.axes) != output_axes:
        raise InvalidTileMap(f"{selected.region_id} output axes do not match its domains")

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


def _body_cost(config: BodyConfig) -> tuple[int, int]:
    base_cost = (
        config.participants.participating_threads * config.participants.registers_per_thread
        + config.scratch.size_bytes
    )
    saved_bytes = config.evidence.measurements.get("fusion_saved_bytes", 0)
    return (
        max(0, base_cost - saved_bytes) if isinstance(saved_bytes, int) else base_cost,
        -len(config.evidence.measurements),
    )


def _resource_requirements(config: BodyConfig) -> ResourceRequirements:
    active_blocks = config.evidence.resources.get("active_blocks_per_sm")
    return ResourceRequirements(
        shared_memory_bytes=config.scratch.size_bytes,
        pipeline_stages=config.pipeline.stage_count,
        barriers=config.pipeline.barriers,
        maximum_active_blocks=active_blocks if isinstance(active_blocks, int) else None,
    )


def _output_tile_shape(program: TensorProgram, body: BodyConfig) -> tuple[int, ...]:
    output_shape = program.store.shape
    if program.family == "reduction":
        # One tile per reduced row, as the reduction body runs: axes that only
        # the post-reduction expression reads (a norm's feature axis) span
        # the whole tile.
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
    if len(body.tiles.cta_shape) != len(output_shape):
        raise InvalidTileMap("CTA tile rank does not match the output rank")
    return body.tiles.cta_shape


def _row_major_tile_shape(shape: Sequence[int], element_limit: int) -> tuple[int, ...]:
    tile_shape = [1] * len(shape)
    remaining = element_limit
    for dimension in reversed(range(len(shape))):
        extent = min(shape[dimension], remaining)
        tile_shape[dimension] = extent
        remaining //= extent
        if extent < shape[dimension]:
            break
    return tuple(tile_shape)


# --------------------------------------------------------------------------
# The plan's mapping on a device tree

def kernel_staging_contract(plan: Any) -> StagingContract | None:
    """The staging contract of the plan's producer ring, or None when codegen
    cannot give the plan a producer: some body blocks the ring, no body
    reads from it, its bodies need different rings, or the launch's threads
    per worker do not fit the producer (``StagingContract``)."""
    threads = plan.launch.threads_per_block
    contracts = [phase.body.staging for phase in plan.phases]
    if any(contract.blocks_producer_ring for contract in contracts):
        return None
    ring = [contract for contract in contracts if contract.supports_producer_ring]
    if not ring or len({contract.ring_group for contract in ring}) != 1:
        return None
    contract = ring[0]
    if threads % contract.body_thread_multiple or threads > contract.max_body_threads:
        return None
    return contract


def producer_possible(plan: Any) -> bool:
    """Whether codegen can give the plan a producer warpgroup."""
    return kernel_staging_contract(plan) is not None


def map_plan(plan: Any, tree: Any, kv_valid_length: int | None = None) -> Any:
    """``plan`` with its ``KernelMapping`` on ``tree``: each region's
    mapping, the formats of the values between regions, the staging the
    producer should run, and the cost model's estimate.

    Decode time depends on the cached length; the estimate is taken at
    ``kv_valid_length`` (None: every KV cache at its capacity)."""
    from dataclasses import replace as _replace

    from .costmodel import estimate, plan_intervals
    from .mapping import KernelMapping, StagePlan
    from .staging import plan_staging

    staging = StagePlan(reason="the plan's GEMMs take no producer pages")
    ring = kernel_staging_contract(plan)
    if ring is not None:
        staged = [planned.interval for planned in plan_intervals(plan, tree, kv_valid_length, staged=True)]
        staging = plan_staging(
            staged,
            tree,
            free_bytes=tree.leaf.capacity_bytes,
            page_bytes=ring.page_bytes,
            staged_bytes_per_page=ring.staged_bytes_per_page,
        )
    mapping = KernelMapping(
        staging=staging,
        device=tree.name,
        kv_valid_length=kv_valid_length,
        tree=tree,
    )
    mapped = _replace(plan, mapping=mapping)
    intervals = [planned.interval for planned in plan_intervals(mapped, tree, kv_valid_length)]
    return _replace(mapped, mapping=_replace(mapping, estimate=estimate(intervals, tree)))


def with_emitted_staging(plan: Any, producer: bool, ring_pages: int) -> Any:
    """``plan`` with its mapping's staging as codegen emitted it, and the
    estimate taken again for that staging."""
    from dataclasses import replace as _replace

    from .costmodel import estimate, plan_intervals

    mapping = plan.mapping
    ring = kernel_staging_contract(plan) if producer else None
    staging = _replace(
        mapping.staging,
        producer=producer,
        ring_pages=ring_pages,
        page_bytes=ring.page_bytes if ring is not None else 0,
    )
    mapped = _replace(plan, mapping=_replace(mapping, staging=staging))
    intervals = [
        planned.interval
        for planned in plan_intervals(mapped, mapping.tree, mapping.kv_valid_length)
    ]
    return _replace(
        mapped, mapping=_replace(mapped.mapping, estimate=estimate(intervals, mapping.tree))
    )
