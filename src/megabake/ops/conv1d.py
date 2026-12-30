"""Target-agnostic 1D depthwise sliding-window state-update + convolve +
post-activation matcher emitting a ``TileBlockProgram``.

Delegates slice/view queries to ``ops/views.py``, post-activation DAG matching
to ``ops/elementwise.scalar_fusion_operations``, and program emission +
convexity/mutation-safety verification to ``ops/tile_block_builder.py``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from ..graph import ComputeGraph, Op, RegionCandidate
from ..ir import (
    Accumulator,
    AxisAffine,
    AxisIndex,
    AxisTerm,
    Binary,
    Cast,
    Constant,
    IndexedLoad,
    IterationDomain,
    Load,
    ScalarExpression,
    TensorProgram,
    TensorStore,
    TileStep,
    Where,
    cast_rounding,
)
from .elementwise import is_scalar_operation, scalar_fusion_operations
from .matching import (
    has_illegal_effects,
    ordered_operations,
    substitute_loads,
)
from .tile_block_builder import (
    TILE_K_AXIS,
    TILE_V_AXIS,
    TileBlockBuilder,
    canonical_strides,
    has_simple_axes,
    has_unsupported_expr,
)
from .views import slice_bounds, unwrap_views


def _unwrap_contiguous_weight(
    value_id: str, channels: int, kernel_w: int, graph: ComputeGraph
) -> tuple[str, tuple[int, ...], list[Op]] | None:
    """Follow pure shape-preserving views on a depthwise conv1d weight back to
    a tensor of shape ``(C, 1, K)`` or ``(C, K)``."""
    cur, views = unwrap_views(value_id, graph, require_single_user=True)
    val = graph.values[cur]
    if val.shape is None or val.dtype is None:
        return None
    if val.shape in {(channels, 1, kernel_w), (channels, kernel_w)}:
        return cur, tuple(val.shape), list(views)
    return None


def _match_post_activation_chain(
    conv_vid: str, shape: tuple[int, int, int], graph: ComputeGraph
) -> tuple[Op, ...]:
    """Find the longest single-output elementwise post-activation DAG over
    ``conv_vid`` using ``elementwise.scalar_fusion_operations``."""
    if conv_vid in graph.outputs or not graph.values[conv_vid].users:
        return ()

    # Collect reachable elementwise ops with matching shape as candidate tails.
    reachable_tails: list[Op] = []
    seen: set[str] = set()
    queue: deque[str] = deque(graph.values[conv_vid].users)
    while queue:
        uid = queue.popleft()
        if uid in seen:
            continue
        seen.add(uid)
        uop = graph.ops[uid]
        if (
            not is_scalar_operation(uop)
            or len(uop.results) != 1
            or has_illegal_effects(uop)
            or graph.values[uop.results[0]].shape != shape
        ):
            continue
        reachable_tails.append(uop)
        if uop.results[0] not in graph.outputs:
            for nxt in graph.values[uop.results[0]].users:
                queue.append(nxt)

    best_chain: tuple[Op, ...] = ()
    conv_users = set(graph.values[conv_vid].users)
    for cand_tail in reachable_tails:
        chain = scalar_fusion_operations(cand_tail, graph)
        if len(chain) <= len(best_chain):
            continue
        chain_ids = {op.id for op in chain}
        if not conv_users.issubset(chain_ids):
            continue
        allowed_inputs = {conv_vid, *(op.results[0] for op in chain)}
        valid = True
        for op in chain:
            prog = op.tensor_program
            if (
                not isinstance(prog, TensorProgram)
                or prog.family != "elementwise"
                or has_illegal_effects(op)
                or has_unsupported_expr(prog.combine)
                or not has_simple_axes(prog.loads)
                or not all(oid in allowed_inputs for oid in op.operands)
            ):
                valid = False
                break
        if valid:
            best_chain = chain
    return best_chain


def depthwise_window_candidates(graph: ComputeGraph) -> list[RegionCandidate]:
    """Recognize target-agnostic 1D depthwise sliding-window state-update +
    convolve + post-activation subgraphs:
    ``cat([state(B,C,K), new_x(B,C,1)], dim=-1) -> (copy_state(cat[..., 1:]),
    depthwise_conv1d(cat, w)[..., 1:2] -> post_elementwise_dag)``."""
    found: list[RegionCandidate] = []
    for conv_op in graph.ops.values():
        if conv_op.attributes.get("target") != "aten.convolution.default":
            continue
        fx_args = tuple(conv_op.attributes.get("fx_args", ()))
        if len(fx_args) != 9:
            continue
        conv_prog = conv_op.tensor_program
        if not isinstance(conv_prog, TensorProgram) or conv_prog.family != "contraction":
            continue
        cat_val_id = conv_op.operands[0]
        w_val_id = conv_op.operands[1]
        bias_val_id = conv_op.operands[2] if len(conv_op.operands) > 2 else None
        cat_val = graph.values[cat_val_id]
        w_val = graph.values[w_val_id]
        conv_out_val = graph.values[conv_op.results[0]]
        if (
            cat_val.shape is None
            or w_val.shape is None
            or conv_out_val.shape is None
            or len(cat_val.shape) != 3
            or len(w_val.shape) != 3
            or len(conv_out_val.shape) != 3
        ):
            continue
        batch, channels, cat_len = cat_val.shape
        w_out_c, w_in_per_g, kernel_w = w_val.shape
        stride, padding, dilation, transposed, out_pad, groups = fx_args[3:9]
        if (
            transposed
            or groups != channels
            or w_out_c != channels
            or w_in_per_g != 1
            or kernel_w < 2
            or cat_len != kernel_w + 1
            or tuple(stride) != (1,)
            or tuple(padding) != (0,)
            or tuple(dilation) != (1,)
            or any(out_pad)
            or conv_out_val.shape != (batch, channels, 2)
        ):
            continue
        cat_prod_id = cat_val.producer
        if cat_prod_id is None:
            continue
        cat_op = graph.ops[cat_prod_id]
        if (
            cat_op.attributes.get("target") != "aten.cat.default"
            or len(cat_op.operands) != 2
            or has_illegal_effects(cat_op)
            or cat_val_id in graph.outputs
        ):
            continue
        state_id, new_x_id = cat_op.operands
        state_val = graph.values[state_id]
        new_x_val = graph.values[new_x_id]
        if (
            state_val.shape != (batch, channels, kernel_w)
            or new_x_val.shape != (batch, channels, 1)
            or state_val.dtype != new_x_val.dtype
            or state_val.dtype != cat_val.dtype
        ):
            continue

        # Verify cat_op users are strictly {conv_op} plus an optional state-shift slice -> copy.
        cat_users = [graph.ops[uid] for uid in cat_val.users]
        copy_op: Op | None = None
        slice_state_op: Op | None = None
        ok_cat_users = True
        for u in cat_users:
            if u.id == conv_op.id:
                continue
            sb = slice_bounds(u, cat_val.shape)
            if sb != (2, 1, kernel_w + 1, 1) or slice_state_op is not None:
                ok_cat_users = False
                break
            s_res = u.results[0]
            if s_res in graph.outputs or len(graph.values[s_res].users) != 1:
                ok_cat_users = False
                break
            cand_copy = graph.ops[graph.values[s_res].users[0]]
            if (
                cand_copy.attributes.get("target") not in {"aten.copy.default", "aten.copy_.default"}
                or len(cand_copy.operands) != 2
                or cand_copy.operands[0] != state_id
                or cand_copy.operands[1] != s_res
            ):
                ok_cat_users = False
                break
            slice_state_op = u
            copy_op = cand_copy
        if not ok_cat_users:
            continue

        conv_res_id = conv_op.results[0]
        if conv_res_id in graph.outputs or len(graph.values[conv_res_id].users) != 1:
            continue
        slice_out_op = graph.ops[graph.values[conv_res_id].users[0]]
        if slice_bounds(slice_out_op, conv_out_val.shape) != (2, 1, 2, 1):
            continue

        unwrapped_w = _unwrap_contiguous_weight(w_val_id, channels, kernel_w, graph)
        if unwrapped_w is None:
            continue
        root_w_id, root_w_shape, w_view_ops = unwrapped_w

        post_ops = _match_post_activation_chain(
            slice_out_op.results[0], (batch, channels, 1), graph
        )

        outer_domains_list: list[IterationDomain] = []
        b_ax: Any = 0
        c_ax: Any = 0
        if batch > 1:
            b_ax = f"o{len(outer_domains_list)}"
            outer_domains_list.append(IterationDomain(b_ax, batch))
        if channels > 1:
            c_ax = f"o{len(outer_domains_list)}"
            outer_domains_list.append(IterationDomain(c_ax, channels))
        if not outer_domains_list:
            continue
        outer_domains = tuple(outer_domains_list)
        tile_domains = (IterationDomain(TILE_K_AXIS, kernel_w), IterationDomain(TILE_V_AXIS, 1))

        state_strides = canonical_strides(state_id, graph)
        new_x_strides = canonical_strides(new_x_id, graph)
        root_w_val = graph.values[root_w_id]
        w_strides = canonical_strides(root_w_id, graph)
        w_axes: tuple[Any, ...] = (
            (c_ax, 0, TILE_K_AXIS) if len(root_w_shape) == 3 else (c_ax, TILE_K_AXIS)
        )
        ext_loads: list[IndexedLoad] = [
            IndexedLoad(
                "ext:0",
                state_id,
                (b_ax, c_ax, TILE_K_AXIS),
                state_strides,
                state_val.dtype or "",
                state_val.shape,
            ),
            IndexedLoad(
                "ext:1",
                new_x_id,
                (b_ax, c_ax, 0),
                new_x_strides,
                new_x_val.dtype or "",
                new_x_val.shape,
            ),
            IndexedLoad(
                "ext:2",
                root_w_id,
                w_axes,
                w_strides,
                root_w_val.dtype or "",
                root_w_shape,
            ),
        ]
        bias_ld_step: IndexedLoad | None = None
        if bias_val_id is not None:
            bval = graph.values[bias_val_id]
            if bval.shape != (channels,) or bval.dtype is None:
                continue
            b_strides = canonical_strides(bias_val_id, graph)
            ext_loads.append(
                IndexedLoad("ext:3", bias_val_id, (c_ax,), b_strides, bval.dtype, bval.shape)
            )
            bias_ld_step = IndexedLoad(
                "l2", bias_val_id, (c_ax,), b_strides, bval.dtype, bval.shape
            )

        # Step 0: shifted state.
        state_dtype = state_val.dtype or ""
        new_state_vid = copy_op.results[0] if copy_op is not None else f"{cat_val_id}:shifted"
        copy_store: TensorStore | None = None
        inplace_targets: list[tuple[str, str]] = []
        stores: list[TensorStore] = []
        if copy_op is not None:
            is_inplace = copy_op.attributes.get("target") == "aten.copy_.default"
            copy_val = graph.values[copy_op.results[0]]
            copy_store = TensorStore(
                value_id=copy_op.results[0],
                shape=(batch, channels, kernel_w),
                dtype=copy_val.dtype or state_dtype,
                strides=(
                    state_strides if is_inplace else canonical_strides(copy_op.results[0], graph)
                ),
                owns_storage=not is_inplace,
            )
            stores.append(copy_store)
            if is_inplace:
                inplace_targets.append((copy_op.results[0], state_id))

        shift_state_ld = IndexedLoad(
            "l0",
            state_id,
            (b_ax, c_ax, AxisAffine((AxisTerm(TILE_K_AXIS),), offset=1)),
            state_strides,
            state_dtype,
            state_val.shape,
        )
        shift_x_ld = IndexedLoad(
            "l1",
            new_x_id,
            (b_ax, c_ax, 0),
            new_x_strides,
            new_x_val.dtype or state_dtype,
            new_x_val.shape,
        )
        shift_expr = Where(
            Binary(
                "lt",
                AxisIndex(TILE_K_AXIS, "torch.int64"),
                Constant(kernel_w - 1, "torch.int64"),
                "torch.bool",
            ),
            Load("l0", state_dtype),
            Load("l1", state_dtype),
            state_dtype,
        )
        steps: list[TileStep] = [
            TileStep(
                value_id=new_state_vid,
                role="vec_k",
                kind="map",
                dtype=state_dtype,
                loads=(shift_state_ld, shift_x_ld),
                init=None,
                combine=shift_expr,
                post=None,
                accumulator_dtype=None,
                external_store=copy_store,
                inplace_target_id=state_id if inplace_targets else None,
            )
        ]

        # Step 1: depthwise conv1d dot product over tk in exact accumulator_dtype.
        acc_dtype = conv_prog.accumulator_dtype or "torch.float32"
        conv_dtype = conv_out_val.dtype or state_dtype
        conv_vid = slice_out_op.results[0]
        ns_ld = IndexedLoad(
            "l0",
            new_state_vid,
            (b_ax, c_ax, TILE_K_AXIS),
            state_strides,
            state_dtype,
            (batch, channels, kernel_w),
        )
        w_ld = IndexedLoad(
            "l1",
            root_w_id,
            w_axes,
            w_strides,
            root_w_val.dtype or state_dtype,
            root_w_shape,
        )
        ns_expr: ScalarExpression = Load("l0", state_dtype)
        if state_dtype != acc_dtype:
            ns_expr = Cast(ns_expr, acc_dtype, cast_rounding(state_dtype, acc_dtype))
        w_dtype = root_w_val.dtype or state_dtype
        w_expr: ScalarExpression = Load("l1", w_dtype)
        if w_dtype != acc_dtype:
            w_expr = Cast(w_expr, acc_dtype, cast_rounding(w_dtype, acc_dtype))
        conv_combine = Binary(
            "add",
            Accumulator(acc_dtype),
            Binary("mul", ns_expr, w_expr, acc_dtype),
            acc_dtype,
        )
        post_acc: ScalarExpression = Accumulator(acc_dtype)
        conv_loads: list[IndexedLoad] = [ns_ld, w_ld]
        if bias_ld_step is not None:
            conv_loads.append(bias_ld_step)
            b_expr: ScalarExpression = Load("l2", bias_ld_step.dtype)
            if bias_ld_step.dtype != acc_dtype:
                b_expr = Cast(b_expr, acc_dtype, cast_rounding(bias_ld_step.dtype, acc_dtype))
            post_acc = Binary("add", post_acc, b_expr, acc_dtype)
        conv_post: ScalarExpression = (
            Cast(post_acc, conv_dtype, cast_rounding(acc_dtype, conv_dtype))
            if conv_dtype != acc_dtype
            else post_acc
        )
        conv_store: TensorStore | None = None
        if not post_ops:
            conv_store = TensorStore(
                value_id=conv_vid,
                shape=(batch, channels, 1),
                dtype=conv_dtype,
                strides=canonical_strides(conv_vid, graph),
                owns_storage=True,
            )
            stores.append(conv_store)
        steps.append(
            TileStep(
                value_id=conv_vid,
                role="scalar",
                kind="reduce_k",
                dtype=conv_dtype,
                loads=tuple(conv_loads),
                init=Constant(0.0, acc_dtype),
                combine=conv_combine,
                post=conv_post,
                accumulator_dtype=acc_dtype,
                external_store=conv_store,
            )
        )

        # Steps 2..N: trailing elementwise post-activation chain.
        for idx, pop in enumerate(post_ops):
            pprog = pop.tensor_program
            assert isinstance(pprog, TensorProgram)
            pres_id = pop.results[0]
            pres_val = graph.values[pres_id]
            p_loads: list[IndexedLoad] = []
            remap: dict[str, ScalarExpression] = {}
            for li, orig_ld in enumerate(pprog.loads):
                nid = f"l{li}"
                p_loads.append(
                    IndexedLoad(
                        nid,
                        orig_ld.value_id,
                        (b_ax, c_ax, 0),
                        canonical_strides(orig_ld.value_id, graph),
                        orig_ld.dtype,
                        (batch, channels, 1),
                    )
                )
                remap[orig_ld.id] = Load(nid, orig_ld.dtype)
            p_combine = substitute_loads(pprog.combine, remap)
            p_store: TensorStore | None = None
            if idx == len(post_ops) - 1:
                p_store = TensorStore(
                    value_id=pres_id,
                    shape=(batch, channels, 1),
                    dtype=pres_val.dtype or conv_dtype,
                    strides=canonical_strides(pres_id, graph),
                    owns_storage=True,
                )
                stores.append(p_store)
            steps.append(
                TileStep(
                    value_id=pres_id,
                    role="scalar",
                    kind="map",
                    dtype=pres_val.dtype or conv_dtype,
                    loads=tuple(p_loads),
                    init=None,
                    combine=p_combine,
                    post=None,
                    accumulator_dtype=None,
                    external_store=p_store,
                )
            )

        member_ids = {
            cat_op.id,
            conv_op.id,
            slice_out_op.id,
            *(vo.id for vo in w_view_ops),
            *(p.id for p in post_ops),
        }
        if slice_state_op is not None and copy_op is not None:
            member_ids.add(slice_state_op.id)
            member_ids.add(copy_op.id)
        ordered_ops = ordered_operations(tuple(graph.ops[oid] for oid in member_ids), graph)
        ext_inputs = tuple(dict.fromkeys(ld.value_id for ld in ext_loads))
        live_outs = tuple(s.value_id for s in stores)

        builder = TileBlockBuilder(outer_domains, tile_domains, graph)
        cand = builder.build_candidate(
            ordered_ops=ordered_ops,
            steps=steps,
            external_loads=ext_loads,
            stores=stores,
            inplace_targets=inplace_targets,
            decomposition="fused 1D depthwise sliding-window state update, convolution, and post-activation",
            external_inputs=ext_inputs,
            live_outputs=live_outs,
        )
        if cand is not None:
            found.append(cand)
    return found


__all__ = ["depthwise_window_candidates"]
