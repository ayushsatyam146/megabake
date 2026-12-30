"""CUDA multi-mode CuTe DSL provider for target-agnostic ``TileBlockProgram``s.

Lowers multi-stage ``TileBlockProgram``s (maps, reductions over K or V, multi-
output stores, and absorbed in-place state mutations sharing outer parallel
domains and inner ``(K, V)`` tile axes) into one persistent device body.

Selects dynamically between three execution modes from ``(shape, target)``:
- ``thread_1d`` (``size_v == 1``, ``size_k <= 16``): zero-barrier, zero-SMEM
  thread-parallel body (e.g. fused depthwise conv1d + SiLU).
- ``cta_wide`` (low/medium tile count or full-V reductions): one CTA per
  ``(outer, v_tile)`` tile with intra-warp butterfly ``reduce_v`` support.
- ``warp_autonomous`` (high tile count fitting register/SMEM budgets): every
  warp independently executes a ``(outer, v_tile)`` tile with zero
  ``sync_threads`` inside the tile loop.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import Any

from ....graph import DTYPE_BYTES, Region
from ....ir import (
    Accumulator,
    IndexedLoad,
    ScalarExpression,
    TensorStore,
    TileBlockProgram,
    TileStep,
    expr_load_ids,
)
from ...interface import (
    BodyConfig,
    BodyPlan,
    CandidateSet,
    LayoutContract,
    MemoryContract,
    ParticipantContract,
    PipelineContract,
    ProviderRejection,
    RecomputeContract,
    ResourceEvidence,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    SyncContract,
    TensorLayout,
    TileContract,
)
from ..interface import TargetFacts, widened_participants
from ..runtime.primitives import format_jit_body
from .expr_emit import (
    cast_expression,
    cutlass_dtype,
    emit_expression,
    ordered_reduction_operator,
    row_major_lines,
)
from .vector_emit import emit_guarded_vec_store, emit_warp_bfly_reduce, gmem_vec_offset_tensor

# Canonical inner tile axis names inside a TileBlockProgram.
TILE_K_AXIS = "tk"
TILE_V_AXIS = "tv"


@dataclass(frozen=True)
class GeneratedTileBlockBody:
    """Device-callable CuTe DSL body emitted for a ``TileBlockProgram``."""

    source: str
    threads_per_worker: int = 256
    tile_count: int = 1
    work_step: int = 1
    scratch_elements: int = 0


@dataclass(frozen=True)
class _TileLimits:
    """Hardware limits derived from ``TargetFacts`` or ``BodyConfig.evidence.resources``."""

    workers: int
    max_regs: int
    max_smem: int


@dataclass(frozen=True)
class _TilePlan:
    mode: str  # "thread_1d" | "cta_wide" | "warp_autonomous"
    threads: int
    tile_v: int
    vec: int
    v_threads: int
    k_threads: int
    k_iters: int
    v_tiles_per_outer: int
    outer_count: int
    total_tiles: int
    num_vk_slots: int
    num_mat_slots: int
    scratch_elements: int
    regs_estimate: int


def _limits_from_target(target: TargetFacts) -> _TileLimits:
    return _TileLimits(
        workers=target.worker_count,
        max_regs=target.max_registers_per_thread,
        max_smem=target.max_shared_memory_per_cta,
    )


def _limits_from_config(
    config: BodyConfig,
    *,
    target: TargetFacts | None = None,
    workers: int | None = None,
) -> _TileLimits:
    res = config.evidence.resources
    if target is not None:
        return _TileLimits(
            workers=workers if workers is not None else target.worker_count,
            max_regs=target.max_registers_per_thread,
            max_smem=target.max_shared_memory_per_cta,
        )
    res_workers = res.get("workers")
    res_regs = res.get("max_regs")
    res_smem = res.get("max_smem")
    eff_workers = (
        workers
        if workers is not None
        else int(res_workers)
        if isinstance(res_workers, int) and res_workers > 0
        else 1
    )
    eff_regs = int(res_regs) if isinstance(res_regs, int) and res_regs > 0 else 255
    eff_smem = (
        int(res_smem)
        if isinstance(res_smem, int) and res_smem > 0
        else max(config.scratch.size_bytes * 2, 48 * 1024)
    )
    return _TileLimits(workers=eff_workers, max_regs=eff_regs, max_smem=eff_smem)


def _inline_ephemeral_mat_steps(
    program: TileBlockProgram,
) -> tuple[tuple[TileStep, ...], dict[str, TileStep]]:
    """Inline single-use, non-stored ``mat_kv`` map steps into their immediate
    ``mat_kv`` map or ``vec_v`` ``reduce_k`` consumer."""
    use_counts: dict[str, int] = {}
    users_of: dict[str, list[int]] = {}
    for idx, step in enumerate(program.steps):
        for ld in step.loads:
            use_counts[ld.value_id] = use_counts.get(ld.value_id, 0) + 1
            users_of.setdefault(ld.value_id, []).append(idx)

    inlined: dict[str, TileStep] = {}
    kept: list[TileStep] = []
    for step in program.steps:
        if (
            step.role == "mat_kv"
            and step.kind == "map"
            and step.external_store is None
            and use_counts.get(step.value_id, 0) == 1
        ):
            consumer = program.steps[users_of[step.value_id][0]]
            if consumer.role == "mat_kv" or (
                consumer.role == "vec_v" and consumer.kind == "reduce_k"
            ):
                inlined[step.value_id] = step
                continue
        kept.append(step)
    return tuple(kept), inlined


def _liveness_slots(
    steps: Sequence[TileStep],
    inlined: Mapping[str, TileStep],
    role: str,
    *,
    require_cross_role_use: bool = False,
) -> tuple[dict[str, int], int]:
    """Assign compact recycled slot indices to steps of ``role`` via exact last-use liveness."""
    step_vids = {s.value_id for s in steps}

    def all_reads(step: TileStep) -> set[str]:
        found: set[str] = set()
        stack = [step]
        while stack:
            cur = stack.pop()
            for ld in cur.loads:
                if ld.value_id in inlined:
                    stack.append(inlined[ld.value_id])
                else:
                    found.add(ld.value_id)
        return found

    last_use: dict[str, int] = {}
    cross_role_used: set[str] = set()
    for idx, step in enumerate(steps):
        for vid in all_reads(step):
            if vid in step_vids:
                last_use[vid] = idx
                if step.role != role or step.kind == "reduce_k":
                    cross_role_used.add(vid)

    slot_of: dict[str, int] = {}
    active: dict[int, int] = {}
    max_slots = 0
    for idx, step in enumerate(steps):
        if step.role != role:
            continue
        if (
            require_cross_role_use
            and step.value_id not in cross_role_used
            and step.external_store is None
            and step.value_id not in last_use
        ):
            continue
        for slot in [s for s, end in active.items() if end < idx]:
            del active[slot]
        reuse_slot: int | None = None
        if role == "mat_kv":
            for slot, end in list(active.items()):
                if end == idx:
                    reuse_slot = slot
                    del active[slot]
                    break
        if reuse_slot is None:
            slot = 0
            while slot in active:
                slot += 1
        else:
            slot = reuse_slot
        slot_of[step.value_id] = slot
        end_idx = max(idx, last_use.get(step.value_id, idx))
        if end_idx >= idx:
            active[slot] = end_idx
        max_slots = max(max_slots, slot + 1)
    return slot_of, max_slots


def _is_mat_kv_vectorizable(program: TileBlockProgram, vec: int) -> bool:
    """True when all external ``mat_kv`` loads and stores can safely use ``vec``-wide accesses."""
    size_v = program.tile_domains[1].size
    if vec <= 1 or size_v % vec != 0:
        return False
    for ld in program.loads:
        if TILE_K_AXIS in ld.axes and TILE_V_AXIS in ld.axes:
            if ld.axes[-1] != TILE_V_AXIS or not ld.strides or ld.strides[-1] != 1:
                return False
            if DTYPE_BYTES[ld.dtype] * vec > 16:
                return False
            if any(
                s > 1 and st % vec != 0
                for s, st in zip((ld.source_shape or ())[:-1], ld.strides[:-1], strict=False)
            ):
                return False
    for step in program.steps:
        if step.external_store is not None and step.role == "mat_kv":
            st = step.external_store
            if not st.strides or st.strides[-1] != 1:
                return False
            if DTYPE_BYTES[st.dtype] * vec > 16:
                return False
            if any(
                s > 1 and stride % vec != 0
                for s, stride in zip(st.shape[:-1], st.strides[:-1], strict=True)
            ):
                return False
    return True


def _choose_tile_plan(
    program: TileBlockProgram,
    limits: _TileLimits,
    threads: int,
) -> _TilePlan | None:
    """Single canonical eligibility and tile/mode planner shared by ``get_candidates``,
    ``plan_body``, ``widen``, and ``emit``."""
    size_k = program.tile_domains[0].size
    size_v = program.tile_domains[1].size
    if size_k < 2 or size_v < 1 or threads < 32 or threads % 32 != 0:
        return None
    if any(
        step.kind in {"reduce_k", "reduce_v"}
        and ordered_reduction_operator(step.combine) not in {"add", "maximum"}
        for step in program.steps
    ):
        return None
    has_reduce_v = any(step.kind == "reduce_v" for step in program.steps)
    inplace_targets = {dst_id for _, dst_id in program.inplace_targets}
    has_shared_inplace_store = bool(
        inplace_targets
        and any(
            step.external_store is not None
            and step.role in {"scalar", "vec_k"}
            and (
                step.inplace_target_id in inplace_targets
                or not step.external_store.owns_storage
            )
            for step in program.steps
        )
    )
    outer_count = prod(d.size for d in program.outer_domains) if program.outer_domains else 1
    workers = max(1, limits.workers)

    if size_v == 1:
        if size_k > 16 or any(s.role in {"mat_kv", "vec_v"} for s in program.steps):
            return None
        total_tiles = max(1, min(workers, -(-outer_count // threads)))
        return _TilePlan(
            mode="thread_1d",
            threads=threads,
            tile_v=1,
            vec=1,
            v_threads=1,
            k_threads=1,
            k_iters=size_k,
            v_tiles_per_outer=1,
            outer_count=outer_count,
            total_tiles=total_tiles,
            num_vk_slots=0,
            num_mat_slots=0,
            scratch_elements=0,
            regs_estimate=min(64, size_k * 4 + 24),
        )
    if size_v < 2:
        return None

    mat_dtypes = {
        *(ld.dtype for ld in program.loads if TILE_K_AXIS in ld.axes and TILE_V_AXIS in ld.axes),
        *(s.dtype for s in program.steps if s.role == "mat_kv"),
    }
    max_elem_bytes = max((DTYPE_BYTES.get(dt, 4) for dt in mat_dtypes), default=4)
    max_vec = max(1, 16 // max_elem_bytes)
    vec = 1
    for cand_vec in (8, 4, 2):
        if cand_vec <= max_vec and _is_mat_kv_vectorizable(program, cand_vec):
            vec = cand_vec
            break

    kept_steps, inlined = _inline_ephemeral_mat_steps(program)
    _, num_vk_slots = _liveness_slots(kept_steps, inlined, "vec_k")
    _, num_mat_slots = _liveness_slots(kept_steps, inlined, "mat_kv")
    num_mat_slots = max(1, num_mat_slots)

    max_regs = limits.max_regs
    max_smem = limits.max_smem
    warps = threads // 32

    def try_warp_autonomous(tile_v: int) -> _TilePlan | None:
        if tile_v < vec or tile_v % vec != 0:
            return None
        v_threads = tile_v // vec
        if v_threads <= 0 or v_threads > 32 or 32 % v_threads != 0:
            return None
        k_threads = 32 // v_threads
        k_iters = -(-size_k // k_threads)
        regs_est = num_mat_slots * k_iters * vec + 40
        if regs_est > max_regs - 64:
            return None
        smem_elems = warps * max(1, num_vk_slots) * size_k
        if smem_elems * 4 > max_smem // 2:
            return None
        v_tiles = -(-size_v // tile_v)
        total_tiles = outer_count * v_tiles
        return _TilePlan(
            mode="warp_autonomous",
            threads=threads,
            tile_v=tile_v,
            vec=vec,
            v_threads=v_threads,
            k_threads=k_threads,
            k_iters=k_iters,
            v_tiles_per_outer=v_tiles,
            outer_count=outer_count,
            total_tiles=total_tiles,
            num_vk_slots=num_vk_slots,
            num_mat_slots=num_mat_slots,
            scratch_elements=max(1, smem_elems),
            regs_estimate=regs_est,
        )

    def try_cta_wide(tile_v: int) -> _TilePlan | None:
        if tile_v < vec or tile_v % vec != 0:
            return None
        v_threads = tile_v // vec
        if v_threads <= 0 or v_threads > threads or threads % v_threads != 0:
            return None
        if v_threads <= 32:
            if 32 % v_threads != 0:
                return None
        elif v_threads % 32 != 0:
            return None
        k_threads = threads // v_threads
        k_iters = -(-size_k // k_threads)
        regs_est = num_mat_slots * k_iters * vec + 36
        if regs_est > max_regs - 64:
            return None
        red_k_groups = warps if v_threads <= 32 else k_threads
        red_elems = max(red_k_groups * tile_v, warps * 2)
        smem_elems = num_vk_slots * size_k + red_elems
        if smem_elems * 4 > max_smem // 2:
            return None
        v_tiles = -(-size_v // tile_v)
        total_tiles = outer_count * v_tiles
        return _TilePlan(
            mode="cta_wide",
            threads=threads,
            tile_v=tile_v,
            vec=vec,
            v_threads=v_threads,
            k_threads=k_threads,
            k_iters=k_iters,
            v_tiles_per_outer=v_tiles,
            outer_count=outer_count,
            total_tiles=total_tiles,
            num_vk_slots=num_vk_slots,
            num_mat_slots=num_mat_slots,
            scratch_elements=max(1, smem_elems),
            regs_estimate=regs_est,
        )

    if has_reduce_v or has_shared_inplace_store:
        min_vt = max(1, -(-size_v // vec))
        vt = 1 << (min_vt - 1).bit_length()
        req_tile_v = vt * vec
        if outer_count > workers:
            wplan = try_warp_autonomous(req_tile_v)
            if wplan is not None:
                return wplan
        cplan = try_cta_wide(req_tile_v)
        if cplan is not None:
            return cplan
        return try_warp_autonomous(req_tile_v)

    preferred_tile_vs = [tv for tv in (32, 16) if tv >= vec and tv <= max(size_v, vec)]
    fallback_tile_vs = [tv for tv in (8, 4, 2, 1) if tv >= vec and tv <= max(size_v, vec)]
    cand_tile_vs = preferred_tile_vs or fallback_tile_vs or [vec]

    probe_tv = 16 if 16 in cand_tile_vs else cand_tile_vs[0]
    probe_tiles = outer_count * -(-size_v // probe_tv)
    if probe_tiles > workers:
        wa_candidates = [
            plan
            for tv in (*preferred_tile_vs, *fallback_tile_vs)
            if (plan := try_warp_autonomous(tv)) is not None
        ]
        if wa_candidates:
            for plan in wa_candidates:
                if plan.tile_v >= 16 and plan.total_tiles >= workers * 2:
                    return plan
            return wa_candidates[0]

    best_cta: _TilePlan | None = None
    for tv in preferred_tile_vs:
        plan = try_cta_wide(tv)
        if plan is None:
            continue
        if (
            best_cta is None
            or (
                best_cta.total_tiles < workers
                and plan.total_tiles > best_cta.total_tiles
                and plan.total_tiles <= workers
            )
        ):
            best_cta = plan
    if best_cta is not None:
        return best_cta

    for tv in fallback_tile_vs:
        plan = try_cta_wide(tv)
        if plan is not None:
            return plan
    for tv in (*preferred_tile_vs, *fallback_tile_vs):
        wplan = try_warp_autonomous(tv)
        if wplan is not None:
            return wplan
    return None


def _external_load_code(
    load: IndexedLoad,
    binding_idx: int,
    outer_names: Mapping[str, str],
    k_expr: str | None,
    v_expr: str | None,
) -> str:
    indices: list[str] = []
    for ax in load.axes:
        if isinstance(ax, int):
            indices.append(str(ax))
        elif ax == TILE_K_AXIS:
            assert k_expr is not None
            indices.append(k_expr)
        elif ax == TILE_V_AXIS:
            assert v_expr is not None
            indices.append(v_expr)
        else:
            indices.append(outer_names[ax])
    coord = ", ".join(indices) if indices else "0"
    return f"tensor_bindings[{binding_idx}][{coord}]"


def _external_mat_ptr_offset(
    axes: Sequence[Any],
    strides: Sequence[int],
    outer_names: Mapping[str, str],
    k_expr: str,
    v_expr: str,
) -> str:
    terms: list[str] = []
    for ax, st in zip(axes, strides, strict=True):
        if st == 0 or ax == 0:
            continue
        if isinstance(ax, int):
            terms.append(f"cutlass.Int64({ax * st})")
        elif ax == TILE_K_AXIS:
            terms.append(f"cutlass.Int64({k_expr}) * cutlass.Int64({st})")
        elif ax == TILE_V_AXIS:
            terms.append(f"cutlass.Int64({v_expr}) * cutlass.Int64({st})")
        else:
            terms.append(f"cutlass.Int64({outer_names[ax]}) * cutlass.Int64({st})")
    return " + ".join(terms) if terms else "cutlass.Int64(0)"


def _store_axis_map(
    store: TensorStore,
    program: TileBlockProgram,
    role: str,
) -> tuple[Any, ...]:
    """Reconstruct canonical axis tuple for an external store of ``role``."""
    outer_axes = [d.axis for d in program.outer_domains]
    outer_sizes = {d.axis: d.size for d in program.outer_domains}
    size_k = program.tile_domains[0].size
    size_v = program.tile_domains[1].size

    expected: list[str] = list(outer_axes)
    if role in {"vec_k", "mat_kv"}:
        expected.append(TILE_K_AXIS)
    if role in {"vec_v", "mat_kv"}:
        expected.append(TILE_V_AXIS)

    result: list[Any] = []
    exp_idx = 0
    for dim_size in store.shape:
        if dim_size == 1:
            result.append(0)
        else:
            assert exp_idx < len(expected), (
                f"store shape {store.shape} has more non-unit dims than {expected}"
            )
            ax = expected[exp_idx]
            exp_size = (
                size_k
                if ax == TILE_K_AXIS
                else size_v
                if ax == TILE_V_AXIS
                else outer_sizes[ax]
            )
            assert dim_size == exp_size, f"store dim {dim_size} != expected {exp_size} for {ax}"
            result.append(ax)
            exp_idx += 1
    assert exp_idx == len(expected)
    return tuple(result)


def _emit_thread_1d_body(
    program: TileBlockProgram,
    plan: _TilePlan,
    input_binding: Mapping[str, int],
    output_binding: Mapping[str, int],
    binding_type: str,
) -> GeneratedTileBlockBody:
    """Emit zero-barrier, zero-SMEM thread-parallel CuTe body for 1D small-K programs."""
    size_k = program.tile_domains[0].size
    threads = plan.threads
    outer_coords = {d.axis: d.axis for d in program.outer_domains}
    outer_coord_lines = (
        row_major_lines(program.outer_domains, outer_coords, "outer_index", "        ")
        if program.outer_domains
        else ""
    )

    body_lines: list[str] = []
    vec_k_vars: dict[str, str] = {}
    scalar_vars: dict[str, str] = {}

    def _eval_step_expr(
        expr: ScalarExpression,
        step_loads: Sequence[IndexedLoad],
        coords: Mapping[str, str],
        k_var: str | None,
    ) -> str:
        load_exprs: dict[str, str] = {}
        ext_indices: dict[str, int] = {}
        for ld in step_loads:
            if ld.value_id in vec_k_vars:
                if k_var is not None:
                    load_exprs[ld.id] = f"{vec_k_vars[ld.value_id]}[{k_var}]"
                    ext_indices[ld.id] = 0
            elif ld.value_id in scalar_vars:
                load_exprs[ld.id] = scalar_vars[ld.value_id]
                ext_indices[ld.id] = 0
            else:
                ext_indices[ld.id] = input_binding[ld.value_id]
        return emit_expression(
            expr, ext_indices, coords, tuple(step_loads), load_exprs=load_exprs
        ).code

    def _store_coords_str(st: TensorStore, role: str, k_var: str | None) -> str:
        axes = _store_axis_map(st, program, role)
        parts: list[str] = []
        for ax in axes:
            if ax == TILE_K_AXIS:
                assert k_var is not None
                parts.append(k_var)
            elif isinstance(ax, int):
                parts.append(str(ax))
            else:
                parts.append(str(ax))
        return ", ".join(parts)

    for s_idx, step in enumerate(program.steps):
        if step.role == "vec_k" and step.kind == "map":
            vname = f"_vk_{s_idx}"
            ct = cutlass_dtype(step.dtype)
            body_lines.append(
                f"        {vname} = cute.make_rmem_tensor(cute.make_layout({size_k}), {ct})\n"
            )
            for k_i in range(size_k):
                coords = {**outer_coords, TILE_K_AXIS: f"cutlass.Int32({k_i})"}
                val_code = _eval_step_expr(step.combine, step.loads, coords, str(k_i))
                body_lines.append(f"        {vname}[{k_i}] = ({val_code}).to({ct})\n")
            if step.external_store is not None:
                st = step.external_store
                s_bind = output_binding[st.value_id]
                st_axes = _store_axis_map(st, program, "vec_k")
                can_vec_k = (
                    size_k in (2, 4, 8)
                    and st.dtype in DTYPE_BYTES
                    and st.dtype != "torch.bool"
                    and size_k * DTYPE_BYTES[st.dtype] <= 16
                    and len(st.strides) == len(st_axes)
                    and TILE_K_AXIS in st_axes
                    and st.strides[st_axes.index(TILE_K_AXIS)] == 1
                    and all(
                        (ax * stride) % size_k == 0
                        if isinstance(ax, int)
                        else stride % size_k == 0
                        for ax, stride in zip(st_axes, st.strides, strict=True)
                        if ax != TILE_K_AXIS
                    )
                )
                if can_vec_k:
                    align_b = min(16, size_k * DTYPE_BYTES[st.dtype])
                    off = _external_mat_ptr_offset(st_axes, st.strides, outer_coords, "0", "0")
                    scalar_fb = [
                        f"tensor_bindings[{s_bind}][{_store_coords_str(st, 'vec_k', str(k_i))}] = {vname}[{k_i}]"
                        for k_i in range(size_k)
                    ]
                    for line in emit_guarded_vec_store(
                        "        ",
                        ptr_var=f"_vk_ptr_{s_idx}",
                        base_iter=f"tensor_bindings[{s_bind}].iterator",
                        offset_expr=off,
                        element_type=ct,
                        vec=size_k,
                        align_bytes=align_b,
                        rmem_var=vname,
                        scalar_fallback_lines=scalar_fb,
                    ):
                        body_lines.append(f"{line}\n")
                else:
                    for k_i in range(size_k):
                        c_str = _store_coords_str(st, "vec_k", str(k_i))
                        body_lines.append(
                            f"        tensor_bindings[{s_bind}][{c_str}] = {vname}[{k_i}]\n"
                        )
            vec_k_vars[step.value_id] = vname
        elif step.role == "scalar" and step.kind == "reduce_k":
            sname = f"_sc_{s_idx}"
            acc_dt = step.accumulator_dtype or "torch.float32"
            acc_ct = cutlass_dtype(acc_dt)
            out_ct = cutlass_dtype(step.dtype)
            init_val = step.init.value if step.init is not None else 0.0
            body_lines.append(f"        accumulator = {acc_ct}({float(init_val)!r})\n")
            for k_i in range(size_k):
                coords = {**outer_coords, TILE_K_AXIS: f"cutlass.Int32({k_i})"}
                comb_code = _eval_step_expr(step.combine, step.loads, coords, str(k_i))
                body_lines.append(f"        accumulator = ({comb_code}).to({acc_ct})\n")
            if step.post is not None:
                post_code = _eval_step_expr(step.post, step.loads, outer_coords, None)
                body_lines.append(f"        {sname} = ({post_code}).to({out_ct})\n")
            else:
                body_lines.append(f"        {sname} = accumulator.to({out_ct})\n")
            if step.external_store is not None:
                st = step.external_store
                s_bind = output_binding[st.value_id]
                c_str = _store_coords_str(st, "scalar", None)
                body_lines.append(f"        tensor_bindings[{s_bind}][{c_str}] = {sname}\n")
            scalar_vars[step.value_id] = sname
        elif step.role == "scalar" and step.kind == "map":
            sname = f"_sc_{s_idx}"
            out_ct = cutlass_dtype(step.dtype)
            val_code = _eval_step_expr(step.combine, step.loads, outer_coords, None)
            body_lines.append(f"        {sname} = ({val_code}).to({out_ct})\n")
            if step.external_store is not None:
                st = step.external_store
                s_bind = output_binding[st.value_id]
                c_str = _store_coords_str(st, "scalar", None)
                body_lines.append(f"        tensor_bindings[{s_bind}][{c_str}] = {sname}\n")
            scalar_vars[step.value_id] = sname
        else:
            raise ValueError(f"thread_1d TileBlock does not support step {step.role}/{step.kind}")

    source = format_jit_body(
        f"    # Thread-parallel 1D TileBlock (mode=thread_1d, K={size_k}, outer={plan.outer_count})\n"
        f"    gid = block * {threads} + thread\n"
        f"    gstride = workers * {threads}\n"
        f"    for outer_index in cutlass.range(gid, {plan.outer_count}, gstride, unroll=1):\n"
        f"{outer_coord_lines}{''.join(body_lines)}",
        binding_type=binding_type,
    )
    return GeneratedTileBlockBody(
        source=source,
        threads_per_worker=threads,
        tile_count=plan.total_tiles,
        work_step=1,
        scratch_elements=0,
    )


def _warp_reduce_lines(
    var: str, op: str, max_offset: int, min_offset: int, ind: str
) -> list[str]:
    offsets: list[int] = []
    off = max_offset
    while off >= min_offset:
        offsets.append(off)
        off //= 2
    return [
        f"{line}\n" for line in emit_warp_bfly_reduce(var, op, offsets, indent=ind, full_mask=True)
    ]


@dataclass
class _TileEmitState:
    program: TileBlockProgram
    plan: _TilePlan
    threads: int
    warps: int
    size_k: int
    size_v: int
    is_warp_auto: bool
    red_base: int
    ind: str
    input_binding: dict[str, int]
    output_binding: dict[str, int]
    outer_names: dict[str, str]
    inlined: dict[str, TileStep]
    vk_slots: dict[str, int]
    mat_slots: dict[str, int]
    scalar_var: dict[str, str]
    vv_var: dict[str, str]
    written_vk_slots: set[int]
    body_lines: list[str]

    def vk_smem_expr(self, slot: int, k_expr: str) -> str:
        if self.is_warp_auto:
            base = f"warp * {self.plan.num_vk_slots * self.size_k} + {slot * self.size_k}"
            return f"scratch[{base} + ({k_expr})]"
        return f"scratch[{slot * self.size_k} + ({k_expr})]"

    def eval_expr(
        self,
        expr: ScalarExpression,
        loads: Sequence[IndexedLoad],
        *,
        k_expr: str | None = None,
        v_expr: str | None = None,
        v_lane_j: int | None = None,
        k_iter_i: int | None = None,
        mat_ext_cache: Mapping[str, str] | None = None,
    ) -> Any:
        used_ids = expr_load_ids(expr)
        load_exprs: dict[str, str] = {}
        for ld in loads:
            if ld.id not in used_ids:
                continue
            vid = ld.value_id
            if vid in self.inlined:
                sub = self.inlined[vid]
                sub_val = self.eval_expr(
                    sub.combine,
                    sub.loads,
                    k_expr=k_expr,
                    v_expr=v_expr,
                    v_lane_j=v_lane_j,
                    k_iter_i=k_iter_i,
                    mat_ext_cache=mat_ext_cache,
                )
                load_exprs[ld.id] = cast_expression(sub_val, ld.dtype).code
            elif vid in self.scalar_var:
                load_exprs[ld.id] = self.scalar_var[vid]
            elif vid in self.vv_var:
                assert v_lane_j is not None
                load_exprs[ld.id] = f"{self.vv_var[vid]}_{v_lane_j}"
            elif vid in self.vk_slots:
                assert k_expr is not None
                raw = self.vk_smem_expr(self.vk_slots[vid], k_expr)
                load_exprs[ld.id] = (
                    raw if ld.dtype == "torch.float32" else f"{cutlass_dtype(ld.dtype)}({raw})"
                )
            elif vid in self.mat_slots:
                assert k_iter_i is not None and v_lane_j is not None
                load_exprs[ld.id] = f"_mat_{self.mat_slots[vid]}[{k_iter_i}, {v_lane_j}]"
            elif mat_ext_cache is not None and vid in mat_ext_cache:
                assert v_lane_j is not None
                load_exprs[ld.id] = f"{mat_ext_cache[vid]}[{v_lane_j}]"
            else:
                load_exprs[ld.id] = _external_load_code(
                    ld, self.input_binding[vid], self.outer_names, k_expr, v_expr
                )
        return emit_expression(
            expr, {ld.id: 0 for ld in loads}, {}, tuple(loads), load_exprs=load_exprs
        )

    def collect_ext_mat_loads(self, step: TileStep) -> list[IndexedLoad]:
        found: dict[str, IndexedLoad] = {}
        stack = [step]
        while stack:
            cur = stack.pop()
            for ld in cur.loads:
                if ld.value_id in self.inlined:
                    stack.append(self.inlined[ld.value_id])
                elif (
                    ld.value_id in self.input_binding
                    and TILE_K_AXIS in ld.axes
                    and TILE_V_AXIS in ld.axes
                    and ld.value_id not in found
                ):
                    found[ld.value_id] = ld
        return list(found.values())

    def emit_ext_mat_loads(
        self,
        ext_mats: Sequence[IndexedLoad],
        prefix: str,
        k_expr: str,
        *,
        need_k_guard: bool,
        need_v_guard: bool,
    ) -> dict[str, str]:
        cache: dict[str, str] = {}
        ind = self.ind
        plan = self.plan
        for m_idx, ld in enumerate(ext_mats):
            cname = f"{prefix}_{m_idx}"
            cache[ld.value_id] = cname
            b_idx = self.input_binding[ld.value_id]
            elem_t = cutlass_dtype(ld.dtype)
            if plan.vec > 1 and not need_k_guard and not need_v_guard:
                align_b = min(16, plan.vec * DTYPE_BYTES[ld.dtype])
                off = _external_mat_ptr_offset(
                    ld.axes, ld.strides, self.outer_names, k_expr, "v_col0"
                )
                tensor_expr = gmem_vec_offset_tensor(
                    elem_t,
                    f"tensor_bindings[{b_idx}].iterator",
                    off,
                    plan.vec,
                    align_bytes=align_b,
                )
                self.body_lines.append(f"{ind}{cname} = {tensor_expr}.load()\n")
            else:
                self.body_lines.append(
                    f"{ind}{cname} = cute.make_rmem_tensor(cute.make_layout({plan.vec}), {elem_t})\n"
                )
                for j in range(plan.vec):
                    v_expr = f"(v_col0 + {j})"
                    conds = []
                    if need_k_guard:
                        conds.append(f"{k_expr} < {self.size_k}")
                    if need_v_guard:
                        conds.append(f"{v_expr} < {self.size_v}")
                    acc_code = _external_load_code(ld, b_idx, self.outer_names, k_expr, v_expr)
                    if conds:
                        self.body_lines.append(f"{ind}if {' and '.join(conds)}:\n")
                        self.body_lines.append(f"{ind}    {cname}[{j}] = {acc_code}\n")
                        self.body_lines.append(f"{ind}else:\n")
                        self.body_lines.append(f"{ind}    {cname}[{j}] = {elem_t}(0)\n")
                    else:
                        self.body_lines.append(f"{ind}{cname}[{j}] = {acc_code}\n")
        return cache

    def emit_scalar_store(self, step: TileStep, vname: str) -> None:
        if step.external_store is None:
            return
        st = step.external_store
        st_axes = _store_axis_map(st, self.program, "scalar")
        b_idx = self.output_binding[st.value_id]
        coord = (
            ", ".join(str(ax) if isinstance(ax, int) else self.outer_names[ax] for ax in st_axes)
            or "0"
        )
        guard = "lane == 0" if self.is_warp_auto else "thread == 0"
        self.body_lines.append(f"{self.ind}if {guard} and v_tile == 0:\n")
        self.body_lines.append(f"{self.ind}    tensor_bindings[{b_idx}][{coord}] = {vname}\n")

    def emit_vec_v_store(self, step: TileStep, vprefix: str) -> None:
        if step.external_store is None:
            return
        st = step.external_store
        st_axes = _store_axis_map(st, self.program, "vec_v")
        b_idx = self.output_binding[st.value_id]
        vec = self.plan.vec
        self.body_lines.append(f"{self.ind}if tk == 0:\n")
        can_vec = (
            vec in (2, 4, 8)
            and self.size_v % self.plan.tile_v == 0
            and st.dtype in DTYPE_BYTES
            and st.dtype != "torch.bool"
            and vec * DTYPE_BYTES[st.dtype] <= 16
            and len(st.strides) == len(st_axes)
            and TILE_V_AXIS in st_axes
            and st.strides[st_axes.index(TILE_V_AXIS)] == 1
            and all(
                (ax * stride) % vec == 0 if isinstance(ax, int) else stride % vec == 0
                for ax, stride in zip(st_axes, st.strides, strict=True)
                if ax != TILE_V_AXIS
            )
        )
        scalar_lines: list[str] = []
        for j in range(vec):
            v_expr = f"(v_col0 + {j})"
            coord = ", ".join(
                str(ax)
                if isinstance(ax, int)
                else (v_expr if ax == TILE_V_AXIS else self.outer_names[ax])
                for ax in st_axes
            )
            if self.size_v % self.plan.tile_v != 0:
                scalar_lines.append(f"if {v_expr} < {self.size_v}:")
                scalar_lines.append(f"    tensor_bindings[{b_idx}][{coord}] = {vprefix}_{j}")
            else:
                scalar_lines.append(f"tensor_bindings[{b_idx}][{coord}] = {vprefix}_{j}")

        if can_vec:
            out_t = cutlass_dtype(st.dtype)
            align_b = min(16, vec * DTYPE_BYTES[st.dtype])
            off = _external_mat_ptr_offset(st_axes, st.strides, self.outer_names, "0", "v_col0")
            self.body_lines.append(
                f"{self.ind}    _vv_out = cute.make_rmem_tensor(cute.make_layout({vec}), {out_t})\n"
            )
            for j in range(vec):
                self.body_lines.append(f"{self.ind}    _vv_out[{j}] = {vprefix}_{j}\n")
            for line in emit_guarded_vec_store(
                f"{self.ind}    ",
                ptr_var="_vv_ptr",
                base_iter=f"tensor_bindings[{b_idx}].iterator",
                offset_expr=off,
                element_type=out_t,
                vec=vec,
                align_bytes=align_b,
                rmem_var="_vv_out",
                scalar_fallback_lines=scalar_lines,
            ):
                self.body_lines.append(f"{line}\n")
        else:
            for line in scalar_lines:
                self.body_lines.append(f"{self.ind}    {line}\n")


def _emit_tile_step(st: _TileEmitState, step_idx: int, step: TileStep) -> None:
    ind = st.ind
    plan = st.plan
    if step.role == "scalar" and step.kind == "map":
        vname = f"_sc_{step_idx}"
        val = cast_expression(st.eval_expr(step.combine, step.loads), step.dtype)
        st.body_lines.append(f"{ind}{vname} = {val.code}\n")
        st.scalar_var[step.value_id] = vname
        st.emit_scalar_store(step, vname)
    elif step.role == "vec_k" and step.kind == "map":
        _emit_vec_k_map_step(st, step_idx, step)
    elif step.role == "scalar" and step.kind == "reduce_k":
        _emit_scalar_reduce_k_step(st, step_idx, step)
    elif step.role == "scalar" and step.kind == "reduce_v":
        _emit_scalar_reduce_v_step(st, step_idx, step)
    elif step.role == "vec_v" and step.kind == "map":
        vprefix = f"_vv_{step_idx}"
        st.vv_var[step.value_id] = vprefix
        out_t = cutlass_dtype(step.dtype)
        for j in range(plan.vec):
            v_expr = f"(v_col0 + {j})"
            if st.size_v % plan.tile_v != 0:
                st.body_lines.append(f"{ind}{vprefix}_{j} = {out_t}(0)\n")
                st.body_lines.append(f"{ind}if {v_expr} < {st.size_v}:\n")
                val = cast_expression(
                    st.eval_expr(step.combine, step.loads, v_expr=v_expr, v_lane_j=j), step.dtype
                )
                st.body_lines.append(f"{ind}    {vprefix}_{j} = {val.code}\n")
            else:
                val = cast_expression(
                    st.eval_expr(step.combine, step.loads, v_expr=v_expr, v_lane_j=j), step.dtype
                )
                st.body_lines.append(f"{ind}{vprefix}_{j} = {val.code}\n")
        st.emit_vec_v_store(step, vprefix)
    elif step.role == "mat_kv" and step.kind == "map":
        _emit_mat_kv_map_step(st, step_idx, step)
    elif step.role == "vec_v" and step.kind == "reduce_k":
        _emit_vec_v_reduce_k_step(st, step_idx, step)


def _emit_vec_k_map_step(st: _TileEmitState, step_idx: int, step: TileStep) -> None:
    ind = st.ind
    slot = st.vk_slots[step.value_id]
    if not st.is_warp_auto and slot in st.written_vk_slots:
        st.body_lines.append(f"{ind}cute.arch.sync_threads()\n")
    st.written_vk_slots.add(slot)
    coop_threads = 32 if st.is_warp_auto else st.threads
    coop_tid = "lane" if st.is_warp_auto else "thread"
    for u in range(-(-st.size_k // coop_threads)):
        k_var = f"_k_{step_idx}_{u}"
        st.body_lines.append(f"{ind}{k_var} = {coop_tid} + {u * coop_threads}\n")
        need_guard = (u + 1) * coop_threads > st.size_k
        sub_ind = ind + ("    " if need_guard else "")
        if need_guard:
            st.body_lines.append(f"{ind}if {k_var} < {st.size_k}:\n")
        val = cast_expression(st.eval_expr(step.combine, step.loads, k_expr=k_var), step.dtype)
        f32_val = cast_expression(val, "torch.float32")
        st.body_lines.append(f"{sub_ind}{st.vk_smem_expr(slot, k_var)} = {f32_val.code}\n")
        if step.external_store is not None:
            ext = step.external_store
            st_axes = _store_axis_map(ext, st.program, "vec_k")
            b_idx = st.output_binding[ext.value_id]
            coord = ", ".join(
                str(ax)
                if isinstance(ax, int)
                else (k_var if ax == TILE_K_AXIS else st.outer_names[ax])
                for ax in st_axes
            )
            st.body_lines.append(f"{sub_ind}if v_tile == 0:\n")
            st.body_lines.append(f"{sub_ind}    tensor_bindings[{b_idx}][{coord}] = {val.code}\n")
    st.body_lines.append(f"{ind}cute.arch.{'sync_warp' if st.is_warp_auto else 'sync_threads'}()\n")


def _emit_scalar_reduce_k_step(st: _TileEmitState, step_idx: int, step: TileStep) -> None:
    ind = st.ind
    op = ordered_reduction_operator(step.combine) or "add"
    acc_t = cutlass_dtype(step.accumulator_dtype or "torch.float32")
    assert step.init is not None
    init_val = st.eval_expr(step.init, step.loads)
    vname = f"_sc_{step_idx}"
    coop_threads = 32 if st.is_warp_auto else st.threads
    coop_tid = "lane" if st.is_warp_auto else "thread"
    st.body_lines.append(f"{ind}accumulator = {acc_t}({init_val.code})\n")
    for u in range(-(-st.size_k // coop_threads)):
        k_var = f"_rk_{step_idx}_{u}"
        st.body_lines.append(f"{ind}{k_var} = {coop_tid} + {u * coop_threads}\n")
        need_guard = (u + 1) * coop_threads > st.size_k
        sub_ind = ind + ("    " if need_guard else "")
        if need_guard:
            st.body_lines.append(f"{ind}if {k_var} < {st.size_k}:\n")
        comb = st.eval_expr(step.combine, step.loads, k_expr=k_var)
        st.body_lines.append(f"{sub_ind}accumulator = {comb.code}\n")
    st.body_lines.extend(_warp_reduce_lines("accumulator", op, 16, 1, ind))
    if not st.is_warp_auto:
        st.body_lines.append(f"{ind}if lane == 0:\n")
        st.body_lines.append(
            f"{ind}    scratch[{st.red_base} + warp] = cutlass.Float32(accumulator)\n"
        )
        st.body_lines.append(f"{ind}cute.arch.sync_threads()\n")
        st.body_lines.append(f"{ind}accumulator = {acc_t}({init_val.code})\n")
        for w in range(st.warps):
            wval = f"{acc_t}(scratch[{st.red_base + w}])"
            if op == "maximum":
                st.body_lines.append(
                    f"{ind}accumulator = cute.arch.fmax(accumulator, {wval}, nan=True)\n"
                )
            else:
                st.body_lines.append(f"{ind}accumulator = accumulator + {wval}\n")
        st.body_lines.append(f"{ind}cute.arch.sync_threads()\n")
    post_val = (
        st.eval_expr(step.post, step.loads)
        if step.post is not None
        else st.eval_expr(Accumulator(step.accumulator_dtype or "torch.float32"), ())
    )
    st.body_lines.append(f"{ind}{vname} = {cast_expression(post_val, step.dtype).code}\n")
    st.scalar_var[step.value_id] = vname


def _emit_scalar_reduce_v_step(st: _TileEmitState, step_idx: int, step: TileStep) -> None:
    ind = st.ind
    plan = st.plan
    op = ordered_reduction_operator(step.combine) or "add"
    acc_t = cutlass_dtype(step.accumulator_dtype or "torch.float32")
    assert step.init is not None
    init_val = st.eval_expr(step.init, step.loads)
    vname = f"_sc_{step_idx}"
    need_v_guard = st.size_v % plan.tile_v != 0
    st.body_lines.append(f"{ind}accumulator = {acc_t}({init_val.code})\n")
    for j in range(plan.vec):
        v_expr = f"(v_col0 + {j})"
        sub_ind = ind + ("    " if need_v_guard else "")
        if need_v_guard:
            st.body_lines.append(f"{ind}if {v_expr} < {st.size_v}:\n")
        comb = st.eval_expr(step.combine, step.loads, v_expr=v_expr, v_lane_j=j)
        st.body_lines.append(f"{sub_ind}accumulator = {comb.code}\n")
    if plan.v_threads > 1:
        st.body_lines.extend(
            _warp_reduce_lines("accumulator", op, min(16, plan.v_threads // 2), 1, ind)
        )
    if plan.v_threads > 32:
        v_warps = plan.v_threads // 32
        st.body_lines.append(f"{ind}if lane == 0:\n")
        st.body_lines.append(
            f"{ind}    scratch[{st.red_base} + tk * {v_warps} + (tv4 // 32)] = cutlass.Float32(accumulator)\n"
        )
        st.body_lines.append(f"{ind}cute.arch.sync_threads()\n")
        st.body_lines.append(f"{ind}accumulator = {acc_t}({init_val.code})\n")
        for vw in range(v_warps):
            wval = f"{acc_t}(scratch[{st.red_base} + tk * {v_warps} + {vw}])"
            if op == "maximum":
                st.body_lines.append(
                    f"{ind}accumulator = cute.arch.fmax(accumulator, {wval}, nan=True)\n"
                )
            else:
                st.body_lines.append(f"{ind}accumulator = accumulator + {wval}\n")
        st.body_lines.append(f"{ind}cute.arch.sync_threads()\n")
    post_val = (
        st.eval_expr(step.post, step.loads)
        if step.post is not None
        else st.eval_expr(Accumulator(step.accumulator_dtype or "torch.float32"), ())
    )
    st.body_lines.append(f"{ind}{vname} = {cast_expression(post_val, step.dtype).code}\n")
    st.scalar_var[step.value_id] = vname
    st.emit_scalar_store(step, vname)


def _emit_mat_kv_map_step(st: _TileEmitState, step_idx: int, step: TileStep) -> None:
    ind = st.ind
    plan = st.plan
    slot = st.mat_slots[step.value_id]
    ext_mats = st.collect_ext_mat_loads(step)
    out_t = cutlass_dtype(step.dtype)
    need_v_guard = st.size_v % plan.tile_v != 0
    ext_cache_names = [
        st.emit_ext_mat_loads(
            ext_mats,
            f"_extm_{step_idx}_{i}",
            f"(tk + {i * plan.k_threads})",
            need_k_guard=(i + 1) * plan.k_threads > st.size_k,
            need_v_guard=need_v_guard,
        )
        for i in range(plan.k_iters)
    ]
    for i in range(plan.k_iters):
        k_expr = f"(tk + {i * plan.k_threads})"
        need_k_guard = (i + 1) * plan.k_threads > st.size_k
        st_out_vec = (
            step.external_store is not None
            and plan.vec > 1
            and not need_k_guard
            and not need_v_guard
        )
        if st_out_vec:
            st.body_lines.append(
                f"{ind}_stvec_{step_idx}_{i} = cute.make_rmem_tensor(cute.make_layout({plan.vec}), {out_t})\n"
            )
        for j in range(plan.vec):
            v_expr = f"(v_col0 + {j})"
            conds = []
            if need_k_guard:
                conds.append(f"{k_expr} < {st.size_k}")
            if need_v_guard:
                conds.append(f"{v_expr} < {st.size_v}")
            sub_ind = ind + ("    " if conds else "")
            if conds:
                st.body_lines.append(f"{ind}if {' and '.join(conds)}:\n")
            val = cast_expression(
                st.eval_expr(
                    step.combine,
                    step.loads,
                    k_expr=k_expr,
                    v_expr=v_expr,
                    v_lane_j=j,
                    k_iter_i=i,
                    mat_ext_cache=ext_cache_names[i],
                ),
                step.dtype,
            )
            st.body_lines.append(f"{sub_ind}_mat_{slot}[{i}, {j}] = {val.code}\n")
            if st_out_vec:
                st.body_lines.append(
                    f"{sub_ind}_stvec_{step_idx}_{i}[{j}] = _mat_{slot}[{i}, {j}]\n"
                )
            elif step.external_store is not None:
                ext = step.external_store
                st_axes = _store_axis_map(ext, st.program, "mat_kv")
                b_idx = st.output_binding[ext.value_id]
                coord = ", ".join(
                    str(ax)
                    if isinstance(ax, int)
                    else (
                        k_expr
                        if ax == TILE_K_AXIS
                        else v_expr
                        if ax == TILE_V_AXIS
                        else st.outer_names[ax]
                    )
                    for ax in st_axes
                )
                st.body_lines.append(
                    f"{sub_ind}tensor_bindings[{b_idx}][{coord}] = _mat_{slot}[{i}, {j}]\n"
                )
        if st_out_vec:
            assert step.external_store is not None
            ext = step.external_store
            st_axes = _store_axis_map(ext, st.program, "mat_kv")
            b_idx = st.output_binding[ext.value_id]
            align_b = min(16, plan.vec * DTYPE_BYTES[ext.dtype])
            off = _external_mat_ptr_offset(st_axes, ext.strides, st.outer_names, k_expr, "v_col0")
            store_tensor = gmem_vec_offset_tensor(
                out_t,
                f"tensor_bindings[{b_idx}].iterator",
                off,
                plan.vec,
                align_bytes=align_b,
            )
            st.body_lines.append(f"{ind}{store_tensor}.store(_stvec_{step_idx}_{i}.load())\n")


def _emit_vec_v_reduce_k_step(st: _TileEmitState, step_idx: int, step: TileStep) -> None:
    ind = st.ind
    plan = st.plan
    op = ordered_reduction_operator(step.combine) or "add"
    acc_t = cutlass_dtype(step.accumulator_dtype or "torch.float32")
    assert step.init is not None
    init_val = st.eval_expr(step.init, step.loads)
    vprefix = f"_vv_{step_idx}"
    st.vv_var[step.value_id] = vprefix
    for j in range(plan.vec):
        st.body_lines.append(f"{ind}_acc_{step_idx}_{j} = {acc_t}({init_val.code})\n")

    ext_mats = st.collect_ext_mat_loads(step)
    need_v_guard = st.size_v % plan.tile_v != 0
    for i in range(plan.k_iters):
        k_expr = f"(tk + {i * plan.k_threads})"
        need_k_guard = (i + 1) * plan.k_threads > st.size_k
        cache_i = st.emit_ext_mat_loads(
            ext_mats,
            f"_rextm_{step_idx}_{i}",
            k_expr,
            need_k_guard=need_k_guard,
            need_v_guard=need_v_guard,
        )
        for j in range(plan.vec):
            v_expr = f"(v_col0 + {j})"
            conds = []
            if need_k_guard:
                conds.append(f"{k_expr} < {st.size_k}")
            if need_v_guard:
                conds.append(f"{v_expr} < {st.size_v}")
            sub_ind = ind + ("    " if conds else "")
            if conds:
                st.body_lines.append(f"{ind}if {' and '.join(conds)}:\n")
            st.body_lines.append(f"{sub_ind}accumulator = _acc_{step_idx}_{j}\n")
            comb = st.eval_expr(
                step.combine,
                step.loads,
                k_expr=k_expr,
                v_expr=v_expr,
                v_lane_j=j,
                k_iter_i=i,
                mat_ext_cache=cache_i,
            )
            st.body_lines.append(f"{sub_ind}_acc_{step_idx}_{j} = {comb.code}\n")

    for j in range(plan.vec):
        if plan.v_threads < 32:
            st.body_lines.extend(
                _warp_reduce_lines(f"_acc_{step_idx}_{j}", op, 16, plan.v_threads, ind)
            )
        if not st.is_warp_auto:
            if plan.v_threads <= 32:
                st.body_lines.append(f"{ind}if k_in_warp == 0:\n")
                st.body_lines.append(
                    f"{ind}    scratch[{st.red_base} + warp * {plan.tile_v} + tv4 * {plan.vec} + {j}] = cutlass.Float32(_acc_{step_idx}_{j})\n"
                )
            else:
                st.body_lines.append(
                    f"{ind}scratch[{st.red_base} + tk * {plan.tile_v} + tv4 * {plan.vec} + {j}] = cutlass.Float32(_acc_{step_idx}_{j})\n"
                )

    if not st.is_warp_auto:
        red_k_groups = st.warps if plan.v_threads <= 32 else plan.k_threads
        st.body_lines.append(f"{ind}cute.arch.sync_threads()\n")
        for j in range(plan.vec):
            st.body_lines.append(f"{ind}accumulator = {acc_t}({init_val.code})\n")
            for w in range(red_k_groups):
                wval = f"{acc_t}(scratch[{st.red_base + w * plan.tile_v} + tv4 * {plan.vec} + {j}])"
                if op == "maximum":
                    st.body_lines.append(
                        f"{ind}accumulator = cute.arch.fmax(accumulator, {wval}, nan=True)\n"
                    )
                else:
                    st.body_lines.append(f"{ind}accumulator = accumulator + {wval}\n")
            post_val = (
                st.eval_expr(step.post, step.loads, v_expr=f"(v_col0 + {j})", v_lane_j=j)
                if step.post is not None
                else st.eval_expr(Accumulator(step.accumulator_dtype or "torch.float32"), ())
            )
            st.body_lines.append(
                f"{ind}{vprefix}_{j} = {cast_expression(post_val, step.dtype).code}\n"
            )
        st.body_lines.append(f"{ind}cute.arch.sync_threads()\n")
    else:
        for j in range(plan.vec):
            st.body_lines.append(f"{ind}accumulator = _acc_{step_idx}_{j}\n")
            post_val = (
                st.eval_expr(step.post, step.loads, v_expr=f"(v_col0 + {j})", v_lane_j=j)
                if step.post is not None
                else st.eval_expr(Accumulator(step.accumulator_dtype or "torch.float32"), ())
            )
            st.body_lines.append(
                f"{ind}{vprefix}_{j} = {cast_expression(post_val, step.dtype).code}\n"
            )
    st.emit_vec_v_store(step, vprefix)


def emit_tile_block_body(
    program: TileBlockProgram,
    config: BodyConfig,
    *,
    plan: _TilePlan | None = None,
    target: TargetFacts | None = None,
    workers: int | None = None,
    publish_tile: bool = False,
) -> GeneratedTileBlockBody:
    """Emit one CuTe DSL persistent device body for ``program``."""
    threads = config.participants.participating_threads
    if plan is None:
        limits = _limits_from_config(config, target=target, workers=workers)
        plan = _choose_tile_plan(program, limits, threads)
    if plan is None:
        raise ValueError(f"TileBlockProgram {program.source_target} is ineligible for CUDA tile_block")

    input_ids = tuple(dict.fromkeys(ld.value_id for ld in program.loads))
    input_binding = {vid: idx for idx, vid in enumerate(input_ids)}
    store_list = tuple(program.stores)
    output_binding = {
        store.value_id: len(input_ids) + idx for idx, store in enumerate(store_list)
    }
    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_ids) + len(store_list)))

    if plan.mode == "thread_1d":
        return _emit_thread_1d_body(program, plan, input_binding, output_binding, binding_type)

    kept_steps, inlined = _inline_ephemeral_mat_steps(program)
    vk_slots, _ = _liveness_slots(kept_steps, inlined, "vec_k")
    mat_slots, _ = _liveness_slots(kept_steps, inlined, "mat_kv")

    size_k = program.tile_domains[0].size
    size_v = program.tile_domains[1].size
    warps = threads // 32
    is_warp_auto = plan.mode == "warp_autonomous"
    outer_domains = program.outer_domains
    outer_names = {d.axis: f"o_{idx}" for idx, d in enumerate(outer_domains)}

    ind = "        "
    body_lines = [
        f"{ind}_mat_{slot} = cute.make_rmem_tensor(cute.make_layout(({plan.k_iters}, {plan.vec})), {cutlass_dtype(dt)})\n"
        for slot, dt in sorted(
            {mat_slots[s.value_id]: s.dtype for s in kept_steps if s.role == "mat_kv"}.items()
        )
    ]
    state = _TileEmitState(
        program=program,
        plan=plan,
        threads=threads,
        warps=warps,
        size_k=size_k,
        size_v=size_v,
        is_warp_auto=is_warp_auto,
        red_base=plan.num_vk_slots * size_k,
        ind=ind,
        input_binding=input_binding,
        output_binding=output_binding,
        outer_names=outer_names,
        inlined=inlined,
        vk_slots=vk_slots,
        mat_slots=mat_slots,
        scalar_var={},
        vv_var={},
        written_vk_slots=set(),
        body_lines=body_lines,
    )
    for step_idx, step in enumerate(kept_steps):
        _emit_tile_step(state, step_idx, step)

    publish_unpack = "    counters, wait_mode, wait_base = epilogue\n" if publish_tile else ""
    if publish_tile:
        sync_stmt = "cute.arch.sync_warp()" if is_warp_auto else "cute.arch.sync_threads()"
        leader_guard = "lane == 0" if is_warp_auto else "thread == 0"
        body_lines.append(f"{ind}{sync_stmt}\n")
        body_lines.append(f"{ind}if wait_mode == 1:\n")
        body_lines.append(f"{ind}    if {leader_guard}:\n")
        body_lines.append(
            f'{ind}        cute.arch.red(counters.iterator + wait_base + tile_id, cutlass.Int32(1), op="add", dtype="s32", sem="release", scope="gpu")\n'
        )

    outer_coord_lines = (
        row_major_lines(outer_domains, outer_names, "outer_index", "        ")
        if outer_domains
        else ""
    )

    if is_warp_auto:
        source = format_jit_body(
            f"    # Warp-autonomous TileBlock (mode=warp_autonomous, tile_v={plan.tile_v}, vec={plan.vec}, 0 CTA barriers)\n"
            f"{publish_unpack}"
            "    lane = thread % 32\n"
            "    warp = thread // 32\n"
            f"    tv4 = lane % {plan.v_threads}\n"
            f"    tk = lane // {plan.v_threads}\n"
            f"    total_warps = workers * {warps}\n"
            f"    for tile in cutlass.range(warp * workers + block, {plan.total_tiles}, total_warps):\n"
            "        tile_id = cutlass.Int32((cutlass.Int64(tile) * 1))\n"
            f"        v_tile = tile_id % {plan.v_tiles_per_outer}\n"
            f"        outer_index = tile_id // {plan.v_tiles_per_outer}\n"
            f"{outer_coord_lines}"
            f"        v_col0 = v_tile * {plan.tile_v} + tv4 * {plan.vec}\n"
            f"{''.join(body_lines)}",
            binding_type=binding_type,
        )
    else:
        source = format_jit_body(
            f"    # CTA-wide TileBlock (mode=cta_wide, tile_v={plan.tile_v}, vec={plan.vec})\n"
            f"{publish_unpack}"
            "    lane = thread % 32\n"
            "    warp = thread // 32\n"
            f"    tv4 = thread % {plan.v_threads}\n"
            f"    tk = thread // {plan.v_threads}\n"
            f"    k_in_warp = lane // {plan.v_threads}\n"
            f"    for tile in cutlass.range(block, {plan.total_tiles}, workers):\n"
            "        tile_id = cutlass.Int32((cutlass.Int64(tile) * 1))\n"
            f"        v_tile = tile_id % {plan.v_tiles_per_outer}\n"
            f"        outer_index = tile_id // {plan.v_tiles_per_outer}\n"
            f"{outer_coord_lines}"
            f"        v_col0 = v_tile * {plan.tile_v} + tv4 * {plan.vec}\n"
            f"{''.join(body_lines)}"
            f"        if tile + workers < {plan.total_tiles}:\n"
            "            cute.arch.sync_threads()\n",
            binding_type=binding_type,
        )

    return GeneratedTileBlockBody(
        source=source,
        threads_per_worker=threads,
        tile_count=plan.total_tiles,
        work_step=1,
        scratch_elements=plan.scratch_elements,
    )


def _tile_block_layouts(program: TileBlockProgram) -> LayoutContract:
    inputs = {
        ld.value_id: TensorLayout(
            dtype=ld.dtype,
            axes=tuple(ld.axes),
            strides=tuple(ld.strides),
            alignment_bytes=DTYPE_BYTES[ld.dtype],
            shape=ld.source_shape,
        )
        for ld in program.loads
    }
    step_by_store = {
        s.external_store.value_id: s.role for s in program.steps if s.external_store is not None
    }
    outputs = {}
    for st in program.stores:
        role = step_by_store.get(st.value_id, "vec_v")
        axes = _store_axis_map(st, program, role)
        outputs[st.value_id] = TensorLayout(
            dtype=st.dtype,
            axes=axes,
            strides=tuple(st.strides),
            alignment_bytes=DTYPE_BYTES[st.dtype],
            shape=tuple(st.shape),
        )
    return LayoutContract(inputs=inputs, outputs=outputs)


def _is_row_major_contiguous(shape: Sequence[int], strides: Sequence[int]) -> bool:
    if len(shape) != len(strides) or not shape:
        return False
    expected = 1
    for dim, stride in zip(reversed(shape), reversed(strides), strict=True):
        if dim > 1 and stride != expected:
            return False
        expected *= dim
    return True


def _tile_block_sync_contract(
    program: TileBlockProgram, plan: _TilePlan, *, table_launch: bool
) -> SyncContract:
    """Declare self-publishing tile counters when each ``tile_id`` writes one
    contiguous ``plan.tile_v`` slice of the single owned ``vec_v`` output."""
    if (
        not table_launch
        or plan.mode not in {"cta_wide", "warp_autonomous"}
        or plan.tile_v < 16
        or plan.tile_v % 16 != 0
        or program.tile_domains[1].size % plan.tile_v != 0
    ):
        return SyncContract()
    owned = [st for st in program.stores if st.owns_storage]
    if len(owned) != 1:
        return SyncContract()
    st = owned[0]
    step_role = next(
        (
            s.role
            for s in program.steps
            if s.external_store is not None and s.external_store.value_id == st.value_id
        ),
        None,
    )
    if step_role != "vec_v" or not _is_row_major_contiguous(st.shape, st.strides):
        return SyncContract()
    return SyncContract(publish_block_elements=plan.tile_v, wait_mechanism="self")


class TileBlockBodyProvider:
    """CUDA provider for target-agnostic ``TileBlockProgram``s."""

    provider_name = "tile_block"

    def describe_work(self, program: TileBlockProgram, config: BodyConfig, ctx: Any) -> Any:
        from ..planning.costmodel import generic_phase_work

        return generic_phase_work(program, config, ctx, rounds=1)

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        if not region.tensor_programs or len(region.tensor_programs) != 1:
            return CandidateSet((), ())
        program = region.tensor_programs[0]
        if not isinstance(program, TileBlockProgram):
            return CandidateSet((), ())
        threads = 256 if target.max_threads_per_cta >= 256 else 128
        plan = _choose_tile_plan(program, _limits_from_target(target), threads)
        if plan is None:
            return CandidateSet(
                (),
                (
                    ProviderRejection(
                        self.provider_name,
                        f"tile_block shape {program.tile_domains} does not fit on-chip budget",
                    ),
                ),
            )
        scratch_bytes = plan.scratch_elements * 4
        barriers = () if plan.mode in {"warp_autonomous", "thread_1d"} else ("cta_reduction",)
        worker_tile = (*(1 for _ in program.outer_domains), plan.tile_v)
        config = BodyConfig(
            provider=self.provider_name,
            name=f"tile_block_{plan.mode}_v{plan.tile_v}",
            semantic=SemanticContract(
                operation_family="tile_block",
                source_op_ids=region.source_op_ids,
                numerical_policy="source_semantics",
                semantics=region.semantics,
            ),
            layouts=_tile_block_layouts(program),
            tiles=TileContract(
                worker_tile_shape=worker_tile,
                group_shape=(1,) * len(worker_tile),
                work_partition=f"tile_block_{plan.mode}",
                accelerator_op_family=None,
                reduction_tile=(plan.k_threads,),
            ),
            participants=ParticipantContract(
                participating_threads=threads,
                waiting_threads=threads,
                participant_roles=("worker",) * (threads // 32),
                private_state_per_thread=min(128, max(32, plan.regs_estimate)),
            ),
            pipeline=PipelineContract(
                stage_count=1,
                barriers=barriers,
            ),
            scratch=ScratchContract(
                owner="cta",
                size_bytes=scratch_bytes,
                alignment_bytes=16,
                memory_space="smem",
            ),
            evidence=ResourceEvidence(
                measured=False,
                source="generated CuTe multi-mode TileBlock body",
                revision="tile_block_v2",
                resources={
                    "architecture": target.architecture,
                    "threads": threads,
                    "shared_bytes": scratch_bytes,
                    "mode": plan.mode,
                    "tile_v": plan.tile_v,
                    "vec": plan.vec,
                    "workers": target.worker_count,
                    "max_regs": target.max_registers_per_thread,
                    "max_smem": target.max_shared_memory_per_cta,
                },
                measurements={},
            ),
            recompute=RecomputeContract(allow_worker_recompute=False),
            memory=MemoryContract(inplace_output_accumulation=bool(program.inplace_targets)),
            sync=_tile_block_sync_contract(program, plan, table_launch=policy.table_launch),
            selection_preference=-3,
        )
        return CandidateSet((config,), ())

    def plan_body(
        self,
        program: TileBlockProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        target: TargetFacts | None = None,
        **options: Any,
    ) -> BodyPlan:
        threads = config.participants.participating_threads
        limits = _limits_from_config(config, target=target, workers=workers)
        plan = _choose_tile_plan(program, limits, threads)
        if plan is None:
            raise ValueError(
                f"TileBlockProgram {program.source_target} is ineligible for CUDA tile_block"
            )
        return BodyPlan(
            tile_count=plan.total_tiles,
            threads_per_worker=plan.threads,
            scratch_bytes=plan.scratch_elements * 4,
            work_step=1,
            details=plan,
        )

    def emit(
        self,
        program: TileBlockProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        target: TargetFacts | None = None,
        publish_tile: bool = False,
        **options: Any,
    ) -> GeneratedTileBlockBody:
        body_plan = self.plan_body(program, config, workers=workers, target=target)
        assert isinstance(body_plan.details, _TilePlan)
        return emit_tile_block_body(
            program,
            config,
            plan=body_plan.details,
            publish_tile=publish_tile,
        )

    def widen(
        self,
        program: TileBlockProgram,
        config: BodyConfig,
        threads: int,
        *,
        target: TargetFacts | None = None,
    ) -> BodyConfig:
        limits = _limits_from_config(config, target=target)
        plan = _choose_tile_plan(program, limits, threads)
        if plan is None:
            return config
        participants = widened_participants(config, threads)
        scratch_bytes = plan.scratch_elements * 4
        worker_tile = (*(1 for _ in program.outer_domains), plan.tile_v)
        return replace(
            config,
            name=f"tile_block_{plan.mode}_v{plan.tile_v}",
            participants=participants,
            tiles=replace(
                config.tiles,
                worker_tile_shape=worker_tile,
                work_partition=f"tile_block_{plan.mode}",
                reduction_tile=(plan.k_threads,),
            ),
            scratch=replace(
                config.scratch, size_bytes=max(config.scratch.size_bytes, scratch_bytes)
            ),
            sync=_tile_block_sync_contract(
                program, plan, table_launch=config.sync.publish_block_elements > 0
            ),
            evidence=replace(
                config.evidence,
                resources={
                    **config.evidence.resources,
                    "threads": threads,
                    "shared_bytes": max(config.scratch.size_bytes, scratch_bytes),
                    "mode": plan.mode,
                    "tile_v": plan.tile_v,
                    "vec": plan.vec,
                },
            ),
        )


__all__ = [
    "TILE_K_AXIS",
    "TILE_V_AXIS",
    "GeneratedTileBlockBody",
    "TileBlockBodyProvider",
    "emit_tile_block_body",
]
