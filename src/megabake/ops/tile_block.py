"""Target-agnostic multi-stage tile-block fusion: fuses connected DAGs of
elementwise maps, views, reductions, and in-place state copies that share
outer parallel domains and tileable inner ``(K, V)`` axes into one
``TileBlockProgram``.

Relies on ``canonicalize.py`` (for unit-dim ``select_scatter`` -> map folding
and dead constant-fill DCE), reads ``TensorProgram.loads[0].axes`` for view
dimension mapping, and delegates program emission + convexity/mutation-safety
verification to ``ops/tile_block_builder.py``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

from ..graph import ComputeGraph, Op, RegionCandidate
from ..ir import (
    AxisExpression,
    Binary,
    IndexedLoad,
    IterationDomain,
    Load,
    ScalarExpression,
    TensorProgram,
    TensorStore,
    TileStep,
    expression_referenced_axes,
)
from .conv1d import depthwise_window_candidates
from .matching import (
    has_illegal_effects,
    live_outputs_of,
    ordered_operations,
    substitute_loads,
)
from .tile_block_builder import (
    TILE_K_AXIS,
    TILE_V_AXIS,
    TileBlock,
    TileBlockBuilder,
    canonical_strides,
    enforce_convexity,
    has_simple_axes,
    has_unsupported_expr,
    is_inplace_copy,
    role_from_axis_map,
)

_SHAPE_ONLY_VIEW_TARGETS = frozenset(
    {
        "aten.squeeze.dim",
        "aten.squeeze.dims",
        "aten.squeeze.default",
        "aten.view.default",
        "aten.reshape.default",
        "aten._unsafe_view.default",
        "aten.expand.default",
    }
)


def _ordered_reduction_op(combine: ScalarExpression) -> str | None:
    if isinstance(combine, Binary) and combine.operator in {"add", "maximum"}:
        return combine.operator
    return None


def _is_axis_passthrough(op: Op) -> bool:
    """True for any single-load identity passthrough op (view or canonicalized
    unit-dim ``select_scatter``) whose ``load.axes`` maps output dims to source dims."""
    prog = op.tensor_program
    return (
        isinstance(prog, TensorProgram)
        and prog.family in {"view", "elementwise"}
        and not prog.reduction_axes
        and prog.post is None
        and len(prog.loads) == 1
        and isinstance(prog.combine, Load)
        and prog.combine.load_id == prog.loads[0].id
    )


def _view_axis_mapping(
    op: Op, src_shape: tuple[int, ...], out_shape: tuple[int, ...]
) -> tuple[int | None, ...] | None:
    """Derive ``out_dim -> src_dim | None`` directly from source-coordinate ``load.axes`` IR."""
    prog = op.tensor_program
    if not isinstance(prog, TensorProgram) or len(prog.loads) != 1:
        return None
    load = prog.loads[0]
    if (
        (load.source_shape == src_shape or prog.family == "elementwise")
        and len(load.axes) == len(src_shape)
        and all(isinstance(ax, (str, int)) for ax in load.axes)
    ):
        out_axis_to_idx = {d.axis: oi for oi, d in enumerate(prog.iteration_domains)}
        mapping: list[int | None] = [None] * len(out_shape)
        unmatched_src_unit: list[int] = []
        valid = True
        for si, ax in enumerate(load.axes):
            if isinstance(ax, str):
                oi = out_axis_to_idx.get(ax)
                if oi is None or mapping[oi] is not None:
                    valid = False
                    break
                mapping[oi] = si
            elif src_shape[si] == 1 and ax == 0:
                unmatched_src_unit.append(si)
            else:
                valid = False
                break
        if valid:
            unmatched_out_unit = [
                oi for oi in range(len(out_shape)) if mapping[oi] is None and out_shape[oi] == 1
            ]
            if len(unmatched_src_unit) == len(unmatched_out_unit):
                for si, oi in zip(unmatched_src_unit, unmatched_out_unit, strict=True):
                    mapping[oi] = si
            if all(mapping[oi] is not None or out_shape[oi] == 1 for oi in range(len(out_shape))):
                return tuple(mapping)

    # Shape-only reshape/view where non-unit dimensions match 1:1.
    if prog.family == "view" and load.source_shape is None:
        src_nonunit = [i for i, s in enumerate(src_shape) if s > 1]
        out_nonunit = [i for i, s in enumerate(out_shape) if s > 1]
        if [src_shape[i] for i in src_nonunit] != [out_shape[i] for i in out_nonunit]:
            return None
        res_map: list[int | None] = [None] * len(out_shape)
        for si, oi in zip(src_nonunit, out_nonunit, strict=True):
            res_map[oi] = si
        return tuple(res_map)
    return None


def _op_eligible(op: Op, graph: ComputeGraph) -> bool:
    program = op.tensor_program
    if not isinstance(program, TensorProgram):
        return False
    if program.absorbed_scatters or program.bounded_reads or program.store.axes is not None:
        return False
    if has_illegal_effects(op) and not is_inplace_copy(op, graph):
        return False
    if _is_axis_passthrough(op):
        return has_simple_axes(program.loads)
    if program.family not in {"elementwise", "copy", "view", "reduction"}:
        return False
    if not has_simple_axes(program.loads):
        return False
    if has_unsupported_expr(program.combine) or has_unsupported_expr(program.post):
        return False
    if program.family == "reduction":
        if len(program.reduction_axes) != 1:
            return False
        if _ordered_reduction_op(program.combine) is None:
            return False
        output_domains = [
            d for d in program.iteration_domains if d.axis not in program.reduction_axes
        ]
        reduced_axes = expression_referenced_axes(program.combine, program.loads)
        if reduced_axes is not None:
            reduced_axes |= expression_referenced_axes(program.init, program.loads) or set()
        if any(
            d.size > 1 and reduced_axes is not None and d.axis not in reduced_axes
            for d in output_domains
        ):
            return False
    return True


def _outer_reduction_anchors(
    graph: ComputeGraph,
) -> list[tuple[Op, tuple[IterationDomain, ...], int, int]]:
    """Find outer-reduction ops reducing axis K while preserving a contiguous
    trailing axis V (stride 1 in both matrix input and output)."""
    anchors: list[tuple[Op, tuple[IterationDomain, ...], int, int]] = []
    for op in graph.ops.values():
        if not _op_eligible(op, graph):
            continue
        program = op.tensor_program
        assert isinstance(program, TensorProgram)
        if program.family != "reduction":
            continue
        output_domains = [
            d for d in program.iteration_domains if d.axis not in program.reduction_axes
        ]
        if not output_domains:
            continue
        v_domain = output_domains[-1]
        r_domain = next(
            d for d in program.iteration_domains if d.axis == program.reduction_axes[0]
        )
        if v_domain.size < 2 or r_domain.size < 2:
            continue
        if not program.store.strides or program.store.strides[-1] != 1:
            continue
        has_mat_load = any(
            len(ld.axes) >= 2
            and ld.axes[-1] == v_domain.axis
            and ld.strides[-1] == 1
            and r_domain.axis in ld.axes[:-1]
            for ld in program.loads
        )
        if not has_mat_load:
            continue
        outer = tuple(
            IterationDomain(f"o{idx}", d.size)
            for idx, d in enumerate(d for d in output_domains[:-1] if d.size > 1)
        )
        anchors.append((op, outer, r_domain.size, v_domain.size))
    return anchors


def _infer_axes_for_op(
    op: Op,
    graph: ComputeGraph,
    value_axes: Mapping[str, tuple[str, ...]],
    outer_domains: tuple[IterationDomain, ...],
    size_k: int,
    size_v: int,
) -> dict[str, tuple[str, ...]] | None:
    """Infer consistent canonical axis maps for ``op``'s operands and result."""
    if not _op_eligible(op, graph):
        return None
    program = op.tensor_program
    assert isinstance(program, TensorProgram)
    result_id = op.results[0]
    result_val = graph.values[result_id]
    if result_val.shape is None:
        return None
    out_shape = tuple(result_val.shape)
    outer_sizes = {d.axis: d.size for d in outer_domains}
    all_sizes = {**outer_sizes, TILE_K_AXIS: size_k, TILE_V_AXIS: size_v}

    # Pure view or canonicalized unit-unsqueeze maps non-unit dims directly.
    if _is_axis_passthrough(op) and len(op.operands) == 1:
        src_id = op.operands[0]
        src_val = graph.values.get(src_id)
        if src_val is None or src_val.shape is None:
            return None
        src_shape = tuple(src_val.shape)
        mapping = _view_axis_mapping(op, src_shape, out_shape)
        if mapping is not None:
            if src_id in value_axes:
                src_map = value_axes[src_id]
                out_map = tuple("unit" if si is None else src_map[si] for si in mapping)
                if result_id in value_axes and value_axes[result_id] != out_map:
                    return None
                return {result_id: out_map}
            if result_id in value_axes:
                out_map = value_axes[result_id]
                src_map_list = ["unit"] * len(src_shape)
                for oi, si in enumerate(mapping):
                    if si is not None:
                        src_map_list[si] = out_map[oi]
                if any(
                    src_shape[i] > 1 and src_map_list[i] == "unit" for i in range(len(src_shape))
                ):
                    return None
                src_map = tuple(src_map_list)
                if src_id in value_axes and value_axes[src_id] != src_map:
                    return None
                return {src_id: src_map}
            return None
        if program.family == "view" and op.attributes.get("target") != "aten.expand.default":
            return None

    # In-place copy_ maps dst and src identically.
    if is_inplace_copy(op, graph):
        dst_id, src_id = op.operands[0], op.operands[1]
        known = value_axes.get(dst_id) or value_axes.get(src_id) or value_axes.get(result_id)
        if known is None:
            return None
        for vid in (dst_id, src_id, result_id):
            if vid in value_axes and value_axes[vid] != known:
                return None
        return {dst_id: known, src_id: known, result_id: known}

    # General TensorProgram iteration-axis binding.
    prog_axis_to_canon: dict[str, str] = {}
    output_domains = [
        d for d in program.iteration_domains if d.axis not in program.reduction_axes
    ]
    domain_size = {d.axis: d.size for d in program.iteration_domains}
    for d in program.iteration_domains:
        if d.size == 1:
            prog_axis_to_canon[d.axis] = "unit"

    def bind(prog_ax: str, canon_ax: str) -> bool:
        if domain_size[prog_ax] == 1:
            return canon_ax == "unit"
        if canon_ax == "unit":
            return False
        if all_sizes.get(canon_ax) != domain_size[prog_ax]:
            return False
        prev = prog_axis_to_canon.get(prog_ax)
        if prev is not None and prev != canon_ax:
            return False
        for other_ax, other_canon in prog_axis_to_canon.items():
            if other_ax != prog_ax and other_canon == canon_ax:
                return False
        prog_axis_to_canon[prog_ax] = canon_ax
        return True

    if result_id in value_axes:
        rmap = value_axes[result_id]
        if len(rmap) != len(output_domains):
            return None
        for d, canon in zip(output_domains, rmap, strict=True):
            if not bind(d.axis, canon):
                return None

    for load in program.loads:
        if load.value_id not in value_axes:
            continue
        lmap = value_axes[load.value_id]
        if len(lmap) != len(load.axes):
            return None
        for ax, canon in zip(load.axes, lmap, strict=True):
            if isinstance(ax, int):
                if canon != "unit":
                    return None
            elif isinstance(ax, str):
                if not bind(ax, canon):
                    return None

    if program.family == "reduction":
        r_ax = program.reduction_axes[0]
        if prog_axis_to_canon.get(r_ax) == TILE_V_AXIS:
            if TILE_K_AXIS in prog_axis_to_canon.values():
                return None
        elif not bind(r_ax, TILE_K_AXIS):
            return None

    if any(d.axis not in prog_axis_to_canon for d in program.iteration_domains):
        return None

    inferred: dict[str, tuple[str, ...]] = {}
    out_map = tuple(prog_axis_to_canon[d.axis] for d in output_domains)
    if result_id in value_axes and value_axes[result_id] != out_map:
        return None
    inferred[result_id] = out_map

    for load in program.loads:
        val = graph.values.get(load.value_id)
        if val is None or val.shape is None or len(val.shape) != len(load.axes):
            return None
        lmap_list: list[str] = []
        for dim_idx, ax in enumerate(load.axes):
            if isinstance(ax, int):
                if val.shape[dim_idx] != 1:
                    return None
                lmap_list.append("unit")
            elif isinstance(ax, str):
                lmap_list.append(prog_axis_to_canon[ax])
            else:
                return None
        lmap = tuple(lmap_list)
        if load.value_id in value_axes and value_axes[load.value_id] != lmap:
            return None
        if load.value_id in inferred and inferred[load.value_id] != lmap:
            return None
        inferred[load.value_id] = lmap

    return inferred


def _all_users_flow_into_block(
    value_id: str, block_ops: set[str], graph: ComputeGraph, max_depth: int = 5
) -> bool:
    """Return True if every consumer path from ``value_id`` terminates inside
    ``block_ops`` within ``max_depth`` eligible ops."""
    queue: deque[tuple[str, int]] = deque((uid, 1) for uid in graph.values[value_id].users)
    visited: set[str] = set()
    while queue:
        uid, depth = queue.popleft()
        if uid in block_ops or uid in visited:
            continue
        if depth > max_depth:
            return False
        visited.add(uid)
        op = graph.ops[uid]
        if not _op_eligible(op, graph):
            return False
        res_id = op.results[0]
        if res_id in graph.outputs or not graph.values[res_id].users:
            return False
        for next_uid in graph.values[res_id].users:
            queue.append((next_uid, depth + 1))
    return True


def _grow_cluster(
    anchor_op: Op,
    outer_domains: tuple[IterationDomain, ...],
    size_k: int,
    size_v: int,
    graph: ComputeGraph,
) -> tuple[set[str], dict[str, tuple[str, ...]]] | None:
    """Grow a maximal compatible multi-stage tile-block cluster around ``anchor_op``."""
    anchor_prog = anchor_op.tensor_program
    assert isinstance(anchor_prog, TensorProgram)
    output_domains = [
        d for d in anchor_prog.iteration_domains if d.axis not in anchor_prog.reduction_axes
    ]
    anchor_out_axes: list[str] = []
    outer_idx = 0
    for d in output_domains[:-1]:
        if d.size == 1:
            anchor_out_axes.append("unit")
        else:
            anchor_out_axes.append(f"o{outer_idx}")
            outer_idx += 1
    anchor_out_axes.append(TILE_V_AXIS)

    value_axes: dict[str, tuple[str, ...]] = {anchor_op.results[0]: tuple(anchor_out_axes)}
    seed_infer = _infer_axes_for_op(anchor_op, graph, value_axes, outer_domains, size_k, size_v)
    if seed_infer is None:
        return None
    value_axes.update(seed_infer)

    block_ops: set[str] = {anchor_op.id}

    changed = True
    while changed:
        changed = False
        # 1. Expand downstream and through shared mat_kv state values.
        frontier_values = {
            vid
            for op_id in block_ops
            for vid in (*graph.ops[op_id].results, *graph.ops[op_id].operands)
            if vid in value_axes
        }
        candidate_consumers: list[Op] = []
        seen_c: set[str] = set()
        for vid in frontier_values:
            role = role_from_axis_map(value_axes[vid])
            val = graph.values[vid]
            if val.producer not in block_ops and role != "mat_kv":
                continue
            for uid in val.users:
                if uid in block_ops or uid in seen_c:
                    continue
                seen_c.add(uid)
                candidate_consumers.append(graph.ops[uid])

        for op in candidate_consumers:
            if not _op_eligible(op, graph):
                continue
            inferred = _infer_axes_for_op(op, graph, value_axes, outer_domains, size_k, size_v)
            if inferred is None:
                continue
            out_role = role_from_axis_map(inferred[op.results[0]])
            consumes_internal = any(
                graph.values[operand_id].producer in block_ops for operand_id in op.operands
            )
            if out_role == "mat_kv" or consumes_internal:
                block_ops.add(op.id)
                value_axes.update(inferred)
                changed = True

        # 2. Expand upstream.
        candidate_producers: list[Op] = []
        seen_p: set[str] = set()
        for op_id in block_ops:
            for operand_id in graph.ops[op_id].operands:
                prod_id = graph.values[operand_id].producer
                if prod_id is None or prod_id in block_ops or prod_id in seen_p:
                    continue
                seen_p.add(prod_id)
                candidate_producers.append(graph.ops[prod_id])

        for op in candidate_producers:
            if not _op_eligible(op, graph):
                continue
            res_id = op.results[0]
            if res_id not in value_axes:
                continue
            role = role_from_axis_map(value_axes[res_id])
            users = set(graph.values[res_id].users)
            if role != "mat_kv":
                if res_id in graph.outputs:
                    continue
                if not users.issubset(block_ops) and not _all_users_flow_into_block(
                    res_id, block_ops, graph
                ):
                    continue
            inferred = _infer_axes_for_op(op, graph, value_axes, outer_domains, size_k, size_v)
            if inferred is None:
                continue
            block_ops.add(op.id)
            value_axes.update(inferred)
            changed = True

    block_ops = enforce_convexity(block_ops, graph)
    if anchor_op.id not in block_ops:
        return None

    # Prune branches disconnected from anchor_op after convexity pruning.
    connected: set[str] = {anchor_op.id}
    queue = [anchor_op.id]
    while queue:
        cur_id = queue.pop()
        cur = graph.ops[cur_id]
        for operand_id in cur.operands:
            prod_id = graph.values[operand_id].producer
            if prod_id in block_ops and prod_id not in connected:
                connected.add(prod_id)
                queue.append(prod_id)
        for res_id in cur.results:
            for user_id in graph.values[res_id].users:
                if user_id in block_ops and user_id not in connected:
                    connected.add(user_id)
                    queue.append(user_id)
        for operand_id in cur.operands:
            if operand_id in value_axes and role_from_axis_map(value_axes[operand_id]) == "mat_kv":
                for user_id in graph.values[operand_id].users:
                    if user_id in block_ops and user_id not in connected:
                        connected.add(user_id)
                        queue.append(user_id)
    return connected, value_axes


def _canonical_load_axes(axis_map: tuple[str, ...]) -> tuple[AxisExpression, ...]:
    return tuple(0 if canon == "unit" else canon for canon in axis_map)


def _build_tile_block_candidate(
    block_op_ids: set[str],
    value_axes: Mapping[str, tuple[str, ...]],
    outer_domains: tuple[IterationDomain, ...],
    size_k: int,
    size_v: int,
    graph: ComputeGraph,
) -> RegionCandidate | None:
    ordered_ops = ordered_operations(tuple(graph.ops[oid] for oid in block_op_ids), graph)
    if len(ordered_ops) < 2:
        return None

    mat_kv_compute = 0
    num_reductions = 0
    inplace_ops: list[Op] = []
    for op in ordered_ops:
        prog = op.tensor_program
        assert isinstance(prog, TensorProgram)
        if is_inplace_copy(op, graph):
            inplace_ops.append(op)
            continue
        if _is_axis_passthrough(op):
            continue
        if prog.family == "reduction":
            num_reductions += 1
        res_map = value_axes.get(op.results[0])
        if res_map is not None and role_from_axis_map(res_map) == "mat_kv":
            mat_kv_compute += 1

    if mat_kv_compute < 2 and num_reductions < 2 and not inplace_ops:
        return None

    inplace_targets: list[tuple[str, str]] = []
    for op in inplace_ops:
        dst_id, src_id = op.operands[0], op.operands[1]
        if value_axes.get(dst_id) != value_axes.get(src_id):
            return None
        inplace_targets.append((op.results[0], dst_id))

    live_outs = live_outputs_of(ordered_ops, graph)
    all_live_outs = tuple(dict.fromkeys((*live_outs, *(op.results[0] for op in inplace_ops))))
    if not all_live_outs:
        return None
    live_out_set = set(all_live_outs)

    alias_to: dict[str, str] = {}

    def resolve(vid: str) -> str:
        while vid in alias_to:
            vid = alias_to[vid]
        return vid

    steps: list[TileStep] = []
    produced_step_ids: set[str] = set()
    external_loads_by_vid: dict[str, IndexedLoad] = {}
    stores: list[TensorStore] = []

    def make_load(vid: str, load_id: str) -> IndexedLoad:
        rv = resolve(vid)
        val = graph.values[rv]
        assert val.shape is not None and val.dtype is not None
        amap = value_axes[rv]
        axes = _canonical_load_axes(amap)
        strides = canonical_strides(rv, graph)
        ld = IndexedLoad(
            id=load_id,
            value_id=rv,
            axes=axes,
            strides=strides,
            dtype=val.dtype,
            source_shape=tuple(val.shape),
        )
        if rv not in produced_step_ids and rv not in external_loads_by_vid:
            external_loads_by_vid[rv] = IndexedLoad(
                id=f"ext:{len(external_loads_by_vid)}",
                value_id=rv,
                axes=axes,
                strides=strides,
                dtype=val.dtype,
                source_shape=tuple(val.shape),
            )
        return ld

    for op in ordered_ops:
        res_id = op.results[0]
        if is_inplace_copy(op, graph):
            dst_id, src_id = op.operands[0], op.operands[1]
            rv_src = resolve(src_id)
            dst_val = graph.values[dst_id]
            assert dst_val.shape is not None and dst_val.dtype is not None
            store = TensorStore(
                value_id=res_id,
                shape=tuple(dst_val.shape),
                dtype=dst_val.dtype,
                strides=canonical_strides(dst_id, graph),
                owns_storage=False,
            )
            ld = make_load(rv_src, "l0")
            steps.append(
                TileStep(
                    value_id=res_id,
                    role=role_from_axis_map(value_axes[res_id]),
                    kind="map",
                    dtype=dst_val.dtype,
                    loads=(ld,),
                    init=None,
                    combine=Load("l0", dst_val.dtype),
                    post=None,
                    accumulator_dtype=None,
                    external_store=store,
                    inplace_target_id=dst_id,
                )
            )
            stores.append(store)
            produced_step_ids.add(res_id)
            continue

        prog = op.tensor_program
        assert isinstance(prog, TensorProgram)

        # Pure view, identity copy, or canonicalized unit-unsqueeze inside block.
        if (
            (prog.family == "copy" or _is_axis_passthrough(op))
            and res_id not in live_out_set
            and len(prog.loads) == 1
            and isinstance(prog.combine, Load)
        ):
            alias_to[res_id] = resolve(prog.loads[0].value_id)
            continue

        role = role_from_axis_map(value_axes[res_id])
        val = graph.values[res_id]
        assert val.shape is not None and val.dtype is not None

        step_loads: list[IndexedLoad] = []
        load_remap: dict[str, ScalarExpression] = {}
        for idx, orig_ld in enumerate(prog.loads):
            new_id = f"l{idx}"
            new_ld = make_load(orig_ld.value_id, new_id)
            step_loads.append(new_ld)
            load_remap[orig_ld.id] = Load(new_id, new_ld.dtype)

        combine = substitute_loads(prog.combine, load_remap)
        post = substitute_loads(prog.post, load_remap) if prog.post is not None else None
        ext_store: TensorStore | None = None
        if res_id in live_out_set:
            ext_store = TensorStore(
                value_id=res_id,
                shape=tuple(val.shape),
                dtype=val.dtype,
                strides=canonical_strides(res_id, graph),
                owns_storage=True,
            )
            stores.append(ext_store)

        if prog.family == "reduction":
            in_axes = value_axes.get(resolve(prog.loads[0].value_id), ())
            out_axes = value_axes[res_id]
            kind = (
                "reduce_v"
                if (TILE_V_AXIS in in_axes and TILE_V_AXIS not in out_axes)
                else "reduce_k"
            )
        else:
            kind = "map"
        is_reduce = kind in {"reduce_k", "reduce_v"}
        steps.append(
            TileStep(
                value_id=res_id,
                role=role,
                kind=kind,
                dtype=val.dtype,
                loads=tuple(step_loads),
                init=prog.init if is_reduce else None,
                combine=combine,
                post=post if is_reduce else None,
                accumulator_dtype=prog.accumulator_dtype if is_reduce else None,
                external_store=ext_store,
            )
        )
        produced_step_ids.add(res_id)

    tile_domains = (IterationDomain(TILE_K_AXIS, size_k), IterationDomain(TILE_V_AXIS, size_v))
    builder = TileBlockBuilder(outer_domains, tile_domains, graph)
    return builder.build_candidate(
        ordered_ops=ordered_ops,
        steps=steps,
        external_loads=tuple(external_loads_by_vid.values()),
        stores=stores,
        inplace_targets=inplace_targets,
        decomposition="multi-stage tile-fused map/reduction/store block",
        live_outputs=all_live_outs,
    )


def candidates(graph: ComputeGraph) -> tuple[RegionCandidate, ...]:
    """Recognize maximal multi-stage tile-block subgraphs (including depthwise
    1D sliding-window state-update blocks) in ``graph``."""
    raw_candidates: list[RegionCandidate] = depthwise_window_candidates(graph)
    anchors = _outer_reduction_anchors(graph)
    if not anchors and not raw_candidates:
        return ()

    seen_op_sets: set[frozenset[str]] = {frozenset(c.source_op_ids) for c in raw_candidates}
    for anchor_op, outer_domains, size_k, size_v in anchors:
        grown = _grow_cluster(anchor_op, outer_domains, size_k, size_v, graph)
        if grown is None:
            continue
        block_op_ids, value_axes = grown
        key = frozenset(block_op_ids)
        if key in seen_op_sets:
            continue
        seen_op_sets.add(key)
        cand = _build_tile_block_candidate(
            block_op_ids, value_axes, outer_domains, size_k, size_v, graph
        )
        if cand is not None:
            raw_candidates.append(cand)

    maximal = [
        cand
        for cand in raw_candidates
        if not any(
            set(cand.source_op_ids) < set(other.source_op_ids) for other in raw_candidates
        )
    ]
    return tuple(maximal)


__all__ = ["TILE_K_AXIS", "TILE_V_AXIS", "TileBlock", "candidates"]
