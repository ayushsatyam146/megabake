"""Unified CuTe DSL warp-row contraction code emitter (sm80..sm121).

All three regime-1 (B=1) execution layouts — balanced 1-wave (including
intra-CTA warp-split-K ``wpr in (4, 2)`` and cross-CTA ``split_k > 1``),
balanced multi-pass (paired gate+up, unpaired multi-wave, and grouped
``[Q, K, V]`` siblings), and general tiled/counted/publishing warp-row GEMV —
share one parameterized pipeline of helpers driven by ``WarpRowPlan``:
- Activation staging (``warp0_poll`` counted wait + pipelined 16B loads)
- Folded RMSNorm activation staging (128-bit single-read vectorized + fallback)
- ``cp.async`` ring priming/pipelining and small-K register ``direct_ldg``
- Turnstile waits (including ``epilogue_only_turnstile``)
- Warp reductions, lane-0 vectorized stores, and fused split-CTA Int64 argmax
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .....ir import TensorProgram, expr_load_ids, reduced_row_axes
from ....interface import BodyConfig
from ...interface import TargetFacts
from ...runtime.primitives import format_jit_body
from ..expr_emit import (
    HALF_DTYPES,
    binding_indices,
    cast_expression,
    cutlass_dtype,
    emit_expression,
    emit_load_access,
)
from ..vector_emit import (
    ARGMAX_NEG_INF_KEY,
    alignment_mask_init,
    emit_argmax_post_key_update,
    emit_cta_max_reduce_lines,
    emit_split_argmax_merge,
    emit_split_argmax_store_partial,
    gmem_vec_offset_tensor,
    gmem_vec_tensor,
    smem_vec_offset_tensor,
    unpack_argmax_index_expr,
)
from .provider import (
    GeneratedContractionBody,
    WarpRowPlan,
    plan_grouped_warp_row_body,
    plan_warp_row_body,
    post_code,
    residual_preload_info,
)

# --------------------------------------------------------------------------
# Shared vector, ring, epilogue-unpack, and partition helpers


def _gvec(element: str, base: str, offset: str) -> str:
    return gmem_vec_offset_tensor(element, base, offset, 8, align_bytes=16)


def _svec(element: str, offset: str) -> str:
    return smem_vec_offset_tensor(element, "ring", offset, 8, align_bytes=16)


def _ring_slot(
    stage: str,
    v: int,
    r: int,
    way: int,
    *,
    rows: int,
    ways: int,
    slots: int,
    threads: int,
) -> str:
    index = (v * rows + r) * ways + way
    return f"((({stage}) * {slots} + {index}) * {threads} + thread) * 8"


def _fma_dot_lines(acc: str, x_var: str, w_expr: str, indent: str) -> list[str]:
    return [
        f"{indent}{acc} = {acc} + ({x_var} * {w_expr}.load().to(cutlass.Float32)).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)",
    ]


def _turnstile_wait_lines(indent: str) -> list[str]:
    """Wait on the preceding interval's turnstile counter AFTER weight stages are in flight."""
    return [
        f"{indent}if ts_wait_epoch != cutlass.Int32(0):",
        f"{indent}    if warp == 0:",
        f"{indent}        warp_wait_at_least(ts_counters.iterator + ts_slot, ts_wait_epoch)",
        f"{indent}    cute.arch.sync_threads()",
    ]


def _epilogue_unpack(
    *,
    argmax_fused: bool = False,
    split_k: bool = False,
    wait_block: int = 0,
    publish_tile: bool = False,
    turnstile_wait: bool = False,
) -> str:
    if (argmax_fused or split_k) and turnstile_wait:
        return "    floats, counters, float_base, counter_base, ts_slot, ts_wait_epoch = epilogue\n    ts_counters = counters\n"
    if argmax_fused or split_k:
        return "    floats, counters, float_base, counter_base = epilogue\n"
    if (wait_block or publish_tile) and turnstile_wait:
        return "    counters, wait_mode, wait_base, ts_slot, ts_wait_epoch = epilogue\n    ts_counters = counters\n"
    if wait_block or publish_tile:
        return "    counters, wait_mode, wait_base = epilogue\n"
    if turnstile_wait:
        return "    ts_counters, ts_slot, ts_wait_epoch = epilogue\n"
    return ""


def _norm_partials_init(offset_elements: int, warps: int, *, enabled: bool) -> str:
    if not enabled:
        return ""
    return (
        f"    norm_partials = cute.make_tensor(scratch.iterator + {offset_elements}, "
        f"cute.make_layout({warps}))\n"
    )


def _cta_warp_partition(
    total_units: int,
    workers: int,
    groups: int,
    *,
    block_expr: str = "block",
    cta_var: str = "cta_n",
    cta_start: str = "cta_start",
    cnt_var: str = "r_cnt",
    row_start: str = "n0",
    grp_var: str = "warp",
    vec_align: int = 1,
) -> list[str]:
    """Balanced CTA-contiguous + per-warp/group row partition."""
    cta_base = total_units // workers
    cta_rem = total_units % workers
    scale = f" * {vec_align}" if vec_align > 1 else ""
    return [
        f"    {cta_var} = cutlass.Int32({cta_base})",
        f"    {cta_start} = {block_expr} * {cta_base} + cutlass.Int32({cta_rem})",
        f"    if {block_expr} < {cta_rem}:",
        f"        {cta_var} = cutlass.Int32({cta_base + 1})",
        f"        {cta_start} = {block_expr} * {cta_base + 1}",
        f"    w_base_r = {cta_var} // {groups}",
        f"    w_rem = {cta_var} - w_base_r * {groups}",
        f"    {cnt_var} = w_base_r{scale}",
        f"    {row_start} = ({cta_start} + {grp_var} * w_base_r + w_rem){scale}",
        f"    if {grp_var} < w_rem:",
        f"        {cnt_var} = (w_base_r + cutlass.Int32(1)){scale}",
        f"        {row_start} = ({cta_start} + {grp_var} * (w_base_r + cutlass.Int32(1))){scale}",
    ]


def _emit_warp_reduce_lines(
    indent: str,
    rows: int,
    ways: int,
    *,
    row_guard_fn: Callable[[int], str | None] | None = None,
) -> list[str]:
    out: list[str] = []
    for r in range(rows):
        cond = row_guard_fn(r) if row_guard_fn is not None else None
        sub = indent + "    " if cond else indent
        if cond:
            out.append(f"{indent}if {cond}:")
        for way in range(ways):
            out.append(f"{sub}acc{way}_{r} = cute.arch.warp_reduction_sum(acc{way}_{r})")
    return out


def _argmax_final_reduce_source(active_tiles: int, threads: int, warps: int) -> str:
    """Shared split-CTA Int64 argmax reduction delegating to ``vector_emit.py``."""
    lines = [
        f"    _am_active = cutlass.min(workers, cutlass.Int32({active_tiles}))",
        f"    argmax_smem = cute.make_tensor(cute.recast_ptr(scratch.iterator, dtype=cutlass.Int64), cute.make_layout({warps + 1}))",
        *emit_cta_max_reduce_lines(
            "    ",
            "cta_best",
            warps,
            smem_var="argmax_smem",
            result_var="_am_cta",
            warp_reduce=False,
            sync_before_write=True,
            loop_var="_am_w",
            partial_var="_am_p",
        ),
        *emit_split_argmax_store_partial(
            "        ",
            "_am_cta",
            "float_base + block * cutlass.Int32(2)",
            prefix="_am_",
        ),
        *emit_split_argmax_merge(
            "    ",
            counter_index_expr="counter_base",
            expected_splits_expr="_am_active",
            first_slot_expr="float_base",
            smem_var="argmax_smem",
            flag_index=warps,
            threads=threads,
            warps=warps,
            store_winner_stmt=(
                f"cute.make_tensor(output.iterator, cute.make_layout(1))[0] = "
                f"{unpack_argmax_index_expr('_am_row', 'cutlass.Int64')}"
            ),
            best_var="_am_row",
            prefix="_am_",
        ),
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Shared activation staging & folded RMSNorm staging


def _stage_activation(
    first: int | str,
    count: int,
    threads: int,
    offset: int,
    block: int,
    reduction: int,
    gvec: Callable[[str, str], str],
    svec: Callable[[str], str],
    *,
    indent: str = "            ",
) -> list[str]:
    """Copy activation chunk into SMEM, with ``warp0_poll`` counted wait and
    pipelined 4-way 16-byte loads."""
    vectors = -(-count // 8)
    padded = -(-vectors // threads) * threads
    if block > 0 and block % 8 == 0 and isinstance(first, int) and first % block == 0:
        w0_num_blks = -(-min(count, reduction - first) // block)
        w0_blk_base = str(first // block)
        warp0_poll = 1 <= w0_num_blks <= 32
    elif (
        block > 0
        and block % 8 == 0
        and isinstance(first, str)
        and count % block == 0
        and reduction % count == 0
    ):
        w0_num_blks = count // block
        w0_blk_base = (
            f"c_idx * {w0_num_blks}" if first == f"c_idx * {count}" else f"({first}) // {block}"
        )
        warp0_poll = 1 <= w0_num_blks <= 32
    else:
        w0_num_blks = 0
        w0_blk_base = "0"
        warp0_poll = False

    lines: list[str] = []
    if warp0_poll:
        lines.extend(
            [
                f"{indent}if wait_mode == 2:",
                f"{indent}    if warp == 0:",
                f"{indent}        _w0_seen = cutlass.Int32(1)",
                f"{indent}        if lane < cutlass.Int32({w0_num_blks}):",
                f'{indent}            _w0_seen = cute.arch.load(counters.iterator + wait_base + {w0_blk_base} + lane, cutlass.Int32, sem="acquire", scope="gpu")',
                f"{indent}        while cute.arch.vote_any_sync(_w0_seen < cutlass.Int32(1)):",
                f"{indent}            if _w0_seen < cutlass.Int32(1):",
                f'{indent}                _w0_seen = cute.arch.load(counters.iterator + wait_base + {w0_blk_base} + lane, cutlass.Int32, sem="acquire", scope="gpu")',
                f"{indent}    cute.arch.sync_threads()",
            ]
        )

    n_iters = padded // threads
    full_iters = vectors // threads
    if (not block or warp0_poll) and 1 <= n_iters <= 16:
        group_sz = 4
        for base_it in range(0, full_iters, group_sz):
            end_it = min(base_it + group_sz, full_iters)
            for it in range(base_it, end_it):
                v_expr = f"thread + {it * threads}" if it > 0 else "thread"
                c_expr = f"({first}) + ({v_expr}) * 8"
                lines.append(
                    f"{indent}_xv_{it} = {gvec('x_base', f'cutlass.Int64({c_expr})')}.load()"
                )
            for it in range(base_it, end_it):
                v_expr = f"thread + {it * threads}" if it > 0 else "thread"
                c_expr = f"({first}) + ({v_expr}) * 8"
                lines.append(f"{indent}{svec(f'{offset} + ({c_expr})')}.store(_xv_{it})")
        if full_iters < n_iters:
            v_expr = f"thread + {full_iters * threads}" if full_iters > 0 else "thread"
            c_expr = f"({first}) + ({v_expr}) * 8"
            lines.append(f"{indent}if ({v_expr}) < {vectors}:")
            lines.append(
                f"{indent}    {svec(f'{offset} + ({c_expr})')}.store({gvec('x_base', f'cutlass.Int64({c_expr})')}.load())"
            )
    else:
        lines.append(
            f"{indent}for x_base_vector in cutlass.range(thread - lane, {padded}, {threads}):"
        )
        body = indent + "    "
        lines.append(f"{body}x_vector = x_base_vector + lane")
        lines.append(f"{body}x_column = ({first}) + x_vector * 8")
        if block and not warp0_poll:
            if isinstance(first, int):
                chunk_last_expr = f"cutlass.Int32({min(first + count, reduction) - 1})"
            else:
                chunk_last_expr = (
                    f"cutlass.min(({first}) + cutlass.Int32({count - 1}), "
                    f"cutlass.Int32({reduction - 1}))"
                )
            lines.append(f"{body}if wait_mode == 2:")
            ends = ("x_column", "x_column + 7") if block % 8 else ("x_column",)
            for e, end in enumerate(ends):
                lines.append(f"{body}    x_wait_{e} = {end}")
                lines.append(f"{body}    if x_wait_{e} > {chunk_last_expr}:")
                lines.append(f"{body}        x_wait_{e} = {chunk_last_expr}")
                counter = f"counters.iterator + wait_base + x_wait_{e} // {block}"
                lines.append(
                    f'{body}    x_seen_{e} = cute.arch.load({counter}, cutlass.Int32, sem="acquire", scope="gpu")'
                )
                lines.append(
                    f"{body}    while cute.arch.vote_any_sync(x_seen_{e} < cutlass.Int32(1)):"
                )
                lines.append(
                    f'{body}        x_seen_{e} = cute.arch.load({counter}, cutlass.Int32, sem="acquire", scope="gpu")'
                )
        lines.append(f"{body}if x_vector < {vectors}:")
        lines.append(
            f"{body}    {svec(f'{offset} + x_column')}.store({gvec('x_base', 'cutlass.Int64(x_column)')}.load())"
        )
    lines.append(f"{indent}cute.arch.sync_threads()")
    return lines


def _stage_normalized_activation(
    norm: TensorProgram,
    base: int,
    threads: int,
    offset: int,
    partials: str,
    element: str,
    *,
    indent: str = "            ",
) -> list[str]:
    """Fold a row RMSNorm directly into activation SMEM staging (128-bit single-read + fallback)."""
    rows = reduced_row_axes(norm) or set()
    (reduced,) = [domain for domain in norm.iteration_domains if domain.axis in norm.reduction_axes]
    reduction = reduced.size
    inputs = list(dict.fromkeys(load.value_id for load in norm.loads))
    load_indices = {load.id: base + inputs.index(load.value_id) for load in norm.loads}
    coordinates = {
        domain.axis: (
            "norm_k"
            if (domain.axis == reduced.axis or (domain.axis not in rows and domain.size != 1))
            else "norm_zero"
        )
        for domain in norm.iteration_domains
    }
    hoisted = {load.id: f"norm_load_{index}" for index, load in enumerate(norm.loads)}
    reduce_ids = expr_load_ids(norm.combine)
    post_ids = expr_load_ids(norm.post)
    reduce_loads = [load for load in norm.loads if load.id in reduce_ids]
    post_loads = [load for load in norm.loads if load.id in post_ids]

    def bind(loads) -> list[str]:
        return [
            f"{hoisted[load.id]} = {emit_load_access(load, load_indices[load.id], norm.loads, coordinates).code}"
            for load in loads
        ]

    assert norm.init is not None and norm.post is not None
    init = emit_expression(norm.init, load_indices, coordinates, norm.loads, load_exprs=hoisted)
    combine = emit_expression(
        norm.combine, load_indices, coordinates, norm.loads, load_exprs=hoisted
    )
    post = cast_expression(
        emit_expression(norm.post, load_indices, coordinates, norm.loads, load_exprs=hoisted),
        norm.store.dtype,
    )
    unroll = ", unroll_full=True" if -(-reduction // threads) <= 16 else ""
    scalar_lines = [
        f"{indent}norm_zero = cutlass.Int32(0)",
        f"{indent}norm_total = {cast_expression(init, 'torch.float32').code}",
        f"{indent}for norm_k in cutlass.range(thread, {reduction}, {threads}{unroll}):",
        *(f"{indent}    {line}" for line in bind(reduce_loads)),
        f"{indent}    accumulator = norm_total",
        f"{indent}    norm_total = {cast_expression(combine, 'torch.float32').code}",
        f"{indent}norm_total = cute.arch.warp_reduction_sum(norm_total)",
        f"{indent}if lane == 0:",
        f"{indent}    {partials}[warp] = norm_total",
        f"{indent}cute.arch.sync_threads()",
        f"{indent}accumulator = {partials}[0]",
        f"{indent}for norm_warp in cutlass.range_constexpr(1, {threads // 32}):",
        f"{indent}    accumulator = accumulator + {partials}[norm_warp]",
        f"{indent}for norm_k in cutlass.range(thread, {reduction}, {threads}{unroll}):",
        *(f"{indent}    {line}" for line in bind(post_loads)),
        f"{indent}    norm_value = {post.code}",
        f"{indent}    cute.make_tensor(ring + {offset} + norm_k, cute.make_layout(1))[0] = norm_value.to({element})",
        f"{indent}cute.arch.sync_threads()",
    ]

    n_vecs = -(-reduction // (threads * 8))
    valid_vec_axes = {
        reduced.axis,
        *(d.axis for d in norm.iteration_domains if d.axis not in rows and d.size == reduction),
    }
    can_vec = (
        norm.store.dtype in HALF_DTYPES
        and reduction % 8 == 0
        and 1 <= n_vecs <= 8
        and all(
            load.dtype == norm.store.dtype
            and load.strides
            and load.strides[-1] == 1
            and load.source_shape is not None
            and load.source_shape[-1] == reduction
            and all(sz == 1 for sz in load.source_shape[:-1])
            and not any(isinstance(ax, tuple) for ax in load.axes)
            and load.axes[-1] in valid_vec_axes
            for load in norm.loads
        )
    )
    if not can_vec:
        return scalar_lines

    reduce_value_ids = list(dict.fromkeys(load.value_id for load in reduce_loads))
    post_only_value_ids = list(
        dict.fromkeys(load.value_id for load in post_loads if load.value_id not in reduce_value_ids)
    )
    all_value_ids = [*reduce_value_ids, *post_only_value_ids]
    val_slot = {vid: base + inputs.index(vid) for vid in all_value_ids}
    vec_hoisted = {load.id: f"_nv_{inputs.index(load.value_id)}[_nj]" for load in norm.loads}
    v_combine = emit_expression(
        norm.combine, load_indices, coordinates, norm.loads, load_exprs=vec_hoisted
    )
    v_post = cast_expression(
        emit_expression(norm.post, load_indices, coordinates, norm.loads, load_exprs=vec_hoisted),
        norm.store.dtype,
    )

    v_indent = indent + "    "
    align_line = alignment_mask_init(
        "_norm_misaligned",
        [f"tensor_bindings[{val_slot[vid]}].iterator.toint()" for vid in all_value_ids],
        align_bytes=16,
        indent=indent,
        to_int32=False,
    ).rstrip("\n")
    vec_lines = [
        align_line,
        f"{indent}if _norm_misaligned == cutlass.Int64(0):",
        f"{v_indent}norm_total = {cast_expression(init, 'torch.float32').code}",
    ]
    exact_fit = reduction % (threads * 8) == 0
    for v_idx in range(n_vecs):
        k_expr = f"({v_idx * threads} + thread) * 8" if v_idx > 0 else "thread * 8"
        if not exact_fit:
            for vid in reduce_value_ids:
                idx = inputs.index(vid)
                vec_lines.append(
                    f"{v_indent}_nv_{idx}_v{v_idx} = cute.make_rmem_tensor(cute.make_layout(8), {element}).load()"
                )
            vec_lines.append(f"{v_indent}if {k_expr} < {reduction}:")
            b_ind = v_indent + "    "
        else:
            b_ind = v_indent
        for vid in reduce_value_ids:
            idx = inputs.index(vid)
            slot_i = val_slot[vid]
            tensor_expr = gmem_vec_offset_tensor(
                element,
                f"tensor_bindings[{slot_i}].iterator",
                f"cutlass.Int64({k_expr})",
                8,
                align_bytes=16,
            )
            vec_lines.append(f"{b_ind}_nv_{idx}_v{v_idx} = {tensor_expr}.load()")
            vec_lines.append(f"{b_ind}_nv_{idx} = _nv_{idx}_v{v_idx}")
        vec_lines.append(f"{b_ind}for _nj in cutlass.range_constexpr(8):")
        vec_lines.append(f"{b_ind}    accumulator = norm_total")
        vec_lines.append(f"{b_ind}    norm_total = {cast_expression(v_combine, 'torch.float32').code}")

    vec_lines.extend(
        [
            f"{v_indent}norm_total = cute.arch.warp_reduction_sum(norm_total)",
            f"{v_indent}if lane == 0:",
            f"{v_indent}    {partials}[warp] = norm_total",
            f"{v_indent}cute.arch.sync_threads()",
            f"{v_indent}accumulator = {partials}[0]",
            f"{v_indent}for norm_warp in cutlass.range_constexpr(1, {threads // 32}):",
            f"{v_indent}    accumulator = accumulator + {partials}[norm_warp]",
        ]
    )
    for v_idx in range(n_vecs):
        k_expr = f"({v_idx * threads} + thread) * 8" if v_idx > 0 else "thread * 8"
        if not exact_fit:
            vec_lines.append(f"{v_indent}if {k_expr} < {reduction}:")
            b_ind = v_indent + "    "
        else:
            b_ind = v_indent
        for vid in reduce_value_ids:
            idx = inputs.index(vid)
            vec_lines.append(f"{b_ind}_nv_{idx} = _nv_{idx}_v{v_idx}")
        for vid in post_only_value_ids:
            idx = inputs.index(vid)
            slot_i = val_slot[vid]
            tensor_expr = gmem_vec_offset_tensor(
                element,
                f"tensor_bindings[{slot_i}].iterator",
                f"cutlass.Int64({k_expr})",
                8,
                align_bytes=16,
            )
            vec_lines.append(f"{b_ind}_nv_{idx} = {tensor_expr}.load()")
        vec_lines.append(f"{b_ind}_nout = cute.make_rmem_tensor(cute.make_layout(8), {element})")
        vec_lines.append(f"{b_ind}for _nj in cutlass.range_constexpr(8):")
        vec_lines.append(f"{b_ind}    _nout[_nj] = ({v_post.code}).to({element})")
        vec_lines.append(f"{b_ind}{_svec(element, f'{offset} + {k_expr}')}.store(_nout.load())")
    vec_lines.append(f"{v_indent}cute.arch.sync_threads()")
    vec_lines.append(f"{indent}else:")
    vec_lines.extend(f"    {line}" for line in scalar_lines)
    return vec_lines


# --------------------------------------------------------------------------
# Shared cp.async / direct_ldg K-loop and lane-0 epilogue helpers


def _emit_cp_async_issue(
    stage: str,
    step: str,
    indent: str,
    *,
    vectors: int,
    step_elements: int,
    vec_stride: int,
    lane_expr: str,
    reduction: int,
    k_tail: bool,
    rows: int,
    ways: int,
    slots: int,
    threads: int,
    row_guard_fn: Callable[[int], str | None] | None,
    copy_stmt_fn: Callable[[int, int, str, str], str],
    k_col_prefix: str = "",
) -> list[str]:
    out: list[str] = []
    for v in range(vectors):
        column = f"({step}) * {step_elements} + {v * vec_stride} + {lane_expr} * 8"
        guard = indent
        if k_tail:
            out.append(f"{indent}if {column} < {reduction}:")
            guard = indent + "    "
        k_col_expr = f"{k_col_prefix}cutlass.Int64({column})"
        for r in range(rows):
            r_guard = guard
            cond = row_guard_fn(r) if row_guard_fn is not None else None
            if cond:
                out.append(f"{guard}if {cond}:")
                r_guard = guard + "    "
            for way in range(ways):
                slot_expr = _ring_slot(
                    stage, v, r, way, rows=rows, ways=ways, slots=slots, threads=threads
                )
                out.append(f"{r_guard}{copy_stmt_fn(r, way, k_col_expr, slot_expr)}")
    out.append(f"{indent}cute.arch.cp_async_commit_group()")
    return out


def _emit_stage_ring_prime(
    issue_fn: Callable[[str, str, str], list[str]], stages: int, steps: int, indent: str
) -> list[str]:
    out: list[str] = []
    for stage in range(stages):
        out += (
            issue_fn(str(stage), str(stage), indent)
            if stage < steps
            else [f"{indent}cute.arch.cp_async_commit_group()"]
        )
    out.append(f"{indent}stage = cutlass.Int32(0)")
    return out


def _emit_cp_async_stage_loop(
    indent: str,
    *,
    element: str,
    steps: int,
    stages: int,
    vectors: int,
    step_elements: int,
    vec_stride: int,
    lane_expr: str,
    reduction: int,
    k_tail: bool,
    ring_elements: int,
    rows: int,
    ways: int,
    slots: int,
    threads: int,
    issue_fn: Callable[[str, str, str], list[str]],
    row_guard_fn: Callable[[int], str | None] | None = None,
    next_issue_fn: Callable[[str, str, str], list[str]] | None = None,
    next_cond: str | None = None,
    first_step: int | str = 0,
    stop_step: int | str | None = None,
    static_drain: bool = False,
    static_continuous: bool = False,
) -> list[str]:
    out: list[str] = []

    def _emit_step_fmas(step_expr: str, stage_expr: str, body_indent: str) -> None:
        for v in range(vectors):
            col = f"{step_expr} + {v * vec_stride} + {lane_expr} * 8"
            ind = body_indent
            if k_tail:
                out.append(f"{ind}if {col} < {reduction}:")
                ind += "    "
            out.append(f"{ind}x_{v} = {_svec(element, f'{ring_elements} + {col}')}.load().to(cutlass.Float32)")
            for r in range(rows):
                r_ind = ind
                r_cond = row_guard_fn(r) if row_guard_fn is not None else None
                if r_cond:
                    out.append(f"{ind}if {r_cond}:")
                    r_ind = ind + "    "
                for way in range(ways):
                    slot_expr = _ring_slot(
                        stage_expr, v, r, way, rows=rows, ways=ways, slots=slots, threads=threads
                    )
                    out.extend(
                        _fma_dot_lines(f"acc{way}_{r}", f"x_{v}", _svec(element, slot_expr), r_ind)
                    )

    if static_drain:
        for st in range(steps):
            out.append(f"{indent}cute.arch.cp_async_wait_group({stages - 1 - st})")
            _emit_step_fmas(str(st * step_elements), str(st), indent)
        return out

    if static_continuous:
        assert next_issue_fn is not None and next_cond is not None
        for st in range(steps):
            out.append(f"{indent}cute.arch.cp_async_wait_group({stages - 1})")
            _emit_step_fmas(str(st * step_elements), str(st), indent)
            out.append(f"{indent}if {next_cond}:")
            out.extend(next_issue_fn(str(st), str(st), indent + "    "))
            out.append(f"{indent}else:")
            out.append(f"{indent}    cute.arch.cp_async_commit_group()")
        return out

    end_step = steps if stop_step is None else stop_step
    out.append(f"{indent}for step in cutlass.range({first_step}, {end_step}, unroll=1):")
    body_ind = indent + "    "
    out.append(f"{body_ind}cute.arch.cp_async_wait_group({stages - 1})")
    _emit_step_fmas(f"step * {step_elements}", "stage", body_ind)
    out.append(f"{body_ind}if step + {stages} < {steps}:")
    out.extend(issue_fn("stage", f"step + {stages}", body_ind + "    "))
    if next_issue_fn is not None and next_cond is not None:
        out.append(f"{body_ind}elif {next_cond}:")
        out.extend(next_issue_fn("stage", f"step + {stages - steps}", body_ind + "    "))
    out.append(f"{body_ind}else:")
    out.append(f"{body_ind}    cute.arch.cp_async_commit_group()")
    out.append(f"{body_ind}stage = stage + cutlass.Int32(1)")
    out.append(f"{body_ind}if stage == cutlass.Int32({stages}):")
    out.append(f"{body_ind}    stage = cutlass.Int32(0)")
    return out


def _emit_direct_ldg_loads(
    indent: str,
    *,
    steps: int,
    vectors: int,
    step_elements: int,
    reduction: int,
    rows: int,
    element: str,
    load_expr_fn: Callable[[int, str], str],
) -> list[str]:
    out: list[str] = []
    for st in range(steps):
        for v in range(vectors):
            col0 = st * step_elements + v * 256
            column = f"{col0} + lane * 8"
            need_guard = col0 + 256 > reduction
            if need_guard:
                for r in range(rows):
                    out.append(
                        f"{indent}wreg_{st}_{v}_{r} = cute.make_rmem_tensor(cute.make_layout(8), {element}).load()"
                    )
                out.append(f"{indent}if {column} < {reduction}:")
            ld_ind = indent + "    " if need_guard else indent
            for r in range(rows):
                out.append(f"{ld_ind}wreg_{st}_{v}_{r} = {load_expr_fn(r, column)}.load()")
    return out


def _emit_direct_ldg_dots(
    indent: str,
    *,
    first_step: int,
    stop_step: int,
    vectors: int,
    step_elements: int,
    reduction: int,
    rows: int,
    ring_elements: int,
    svec: Callable[[str], str],
    row_guard_fn: Callable[[int], str | None] | None,
) -> list[str]:
    out: list[str] = []
    for st in range(first_step, stop_step):
        for v in range(vectors):
            col0 = st * step_elements + v * 256
            column = f"{col0} + lane * 8"
            need_guard = col0 + 256 > reduction
            d_ind = indent + "    " if need_guard else indent
            if need_guard:
                out.append(f"{indent}if {column} < {reduction}:")
            out.append(f"{d_ind}x_{v} = {svec(f'{ring_elements} + {column}')}.load().to(cutlass.Float32)")
            for r in range(rows):
                r_ind = d_ind
                cond = row_guard_fn(r) if row_guard_fn is not None else None
                if cond:
                    out.append(f"{d_ind}if {cond}:")
                    r_ind = d_ind + "    "
                out.append(
                    f"{r_ind}acc0_{r} = acc0_{r} + (x_{v} * wreg_{st}_{v}_{r}.to(cutlass.Float32)).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)"
                )
    return out


def _emit_chunked_k_loop(
    indent: str,
    *,
    plan: WarpRowPlan,
    element: str,
    lane_expr: str,
    vec_stride: int,
    wait_block: int,
    norm: TensorProgram | None,
    norm_base: int,
    gvec: Callable[[str, str], str],
    svec: Callable[[str], str],
    issue: Callable[[str, str, str], list[str]],
    row_guard: Callable[[int], str | None] | None = None,
    stage_guard: str | None = None,
    turnstile_before_stage: bool = False,
    next_issue_fn: Callable[[str, str, str], list[str]] | None = None,
    next_cond: str | None = None,
    static_drain: bool = False,
    static_continuous: bool = False,
) -> list[str]:
    """Unified chunked activation-staging and K-reduction loop."""
    slots = plan.rows_per_warp * plan.ways * plan.vectors
    runtime_chunks = (
        plan.chunks > 1 and norm is None and plan.eff_reduction % plan.chunk == 0
    )
    lines: list[str] = []
    if runtime_chunks:
        if turnstile_before_stage and stage_guard is not None:
            lines.append(f"{indent}if {stage_guard}:")
            lines += _turnstile_wait_lines(indent + "    ")
        lines.append(f"{indent}for c_idx in cutlass.range(0, {plan.chunks}, unroll=1):")
        loop_ind = indent + "    "
        stage_ind = loop_ind
        if stage_guard is not None:
            lines.append(f"{loop_ind}if {stage_guard}:")
            stage_ind = loop_ind + "    "
        lines += _stage_activation(
            f"c_idx * {plan.chunk}",
            plan.chunk,
            plan.threads,
            plan.ring_elements,
            wait_block,
            plan.eff_reduction,
            gvec,
            svec,
            indent=stage_ind,
        )
        lines.append(f"{loop_ind}first_step = c_idx * {plan.chunk_steps}")
        lines += _emit_cp_async_stage_loop(
            loop_ind,
            element=element,
            steps=plan.steps,
            stages=plan.stages,
            vectors=plan.vectors,
            step_elements=plan.step_elements,
            vec_stride=vec_stride,
            lane_expr=lane_expr,
            reduction=plan.eff_reduction,
            k_tail=plan.k_tail,
            ring_elements=plan.ring_elements,
            rows=plan.rows_per_warp,
            ways=plan.ways,
            slots=slots,
            threads=plan.threads,
            issue_fn=issue,
            row_guard_fn=row_guard,
            next_issue_fn=next_issue_fn,
            next_cond=next_cond,
            first_step="first_step",
            stop_step=f"first_step + {plan.chunk_steps}",
        )
        return lines

    for c in range(plan.chunks):
        first_step = c * plan.chunk_steps
        stop_step = min((c + 1) * plan.chunk_steps, plan.steps)
        stage_ind = indent
        if stage_guard is not None:
            lines.append(f"{indent}if {stage_guard}:")
            stage_ind = indent + "    "
        if turnstile_before_stage and c == 0:
            lines += _turnstile_wait_lines(stage_ind)
        if norm is not None:
            if plan.chunks != 1 or wait_block:
                raise ValueError("a folded norm needs a single-chunk, uncounted activation")
            lines += _stage_normalized_activation(
                norm,
                norm_base,
                plan.threads,
                plan.ring_elements,
                "norm_partials",
                element,
                indent=stage_ind,
            )
        else:
            lines += _stage_activation(
                c * plan.chunk,
                min(plan.chunk, plan.eff_reduction - c * plan.chunk),
                plan.threads,
                plan.ring_elements,
                wait_block,
                plan.eff_reduction,
                gvec,
                svec,
                indent=stage_ind,
            )
        if plan.direct_ldg:
            lines += _emit_direct_ldg_dots(
                indent,
                first_step=first_step,
                stop_step=stop_step,
                vectors=plan.vectors,
                step_elements=plan.step_elements,
                reduction=plan.eff_reduction,
                rows=plan.rows_per_warp,
                ring_elements=plan.ring_elements,
                svec=svec,
                row_guard_fn=row_guard,
            )
        else:
            lines += _emit_cp_async_stage_loop(
                indent,
                element=element,
                steps=plan.steps,
                stages=plan.stages,
                vectors=plan.vectors,
                step_elements=plan.step_elements,
                vec_stride=vec_stride,
                lane_expr=lane_expr,
                reduction=plan.eff_reduction,
                k_tail=plan.k_tail,
                ring_elements=plan.ring_elements,
                rows=plan.rows_per_warp,
                ways=plan.ways,
                slots=slots,
                threads=plan.threads,
                issue_fn=issue,
                row_guard_fn=row_guard,
                next_issue_fn=next_issue_fn,
                next_cond=next_cond,
                first_step=first_step,
                stop_step=stop_step,
                static_drain=static_drain,
                static_continuous=static_continuous,
            )
    return lines


def _emit_lane0_stores(
    indent: str,
    *,
    rows: int,
    out_element: str,
    out_elem_bytes: int,
    post: str,
    col_expr_fn: Callable[[int], str],
    acc0_expr_fn: Callable[[int], str],
    row_valid_fn: Callable[[int], str | None],
    extra_bindings_fn: Callable[[int], list[str]] | None = None,
    vec_guard: str | None = None,
    vec_base_col: str | None = None,
) -> list[str]:
    """Emit lane-0 epilogue stores with optional aligned vector-store fast path."""
    out: list[str] = []
    can_vec = (
        vec_guard is not None
        and vec_base_col is not None
        and rows in (2, 4, 8)
        and rows * out_elem_bytes <= 16
    )
    if can_vec:
        align_b = min(16, rows * out_elem_bytes)
        out.append(
            f"{indent}_out_vec = cute.make_rmem_tensor(cute.make_layout({rows}), {out_element})"
        )
        out.append(f"{indent}if {vec_guard}:")
        for r in range(rows):
            out.append(f"{indent}    o1 = {col_expr_fn(r)}")
            out.append(f"{indent}    accumulator = {acc0_expr_fn(r)}")
            if extra_bindings_fn is not None:
                for line in extra_bindings_fn(r):
                    out.append(f"{indent}    {line}")
            out.append(f"{indent}    o0 = cutlass.Int32(0)")
            out.append(f"{indent}    _out_vec[{r}] = ({post}).to({out_element})")
        store_tensor = gmem_vec_tensor(
            out_element,
            f"(output.iterator + {vec_base_col}).toint()",
            rows,
            align_bytes=align_b,
        )
        out.append(f"{indent}    {store_tensor}.store(_out_vec.load())")
        out.append(f"{indent}else:")
        sub = indent + "    "
    else:
        sub = indent

    for r in range(rows):
        cond = row_valid_fn(r)
        body_ind = sub + "    " if cond else sub
        if cond:
            out.append(f"{sub}if {cond}:")
        out.append(f"{body_ind}o1 = {col_expr_fn(r)}")
        out.append(f"{body_ind}accumulator = {acc0_expr_fn(r)}")
        if extra_bindings_fn is not None:
            for line in extra_bindings_fn(r):
                out.append(f"{body_ind}{line}")
        out.append(f"{body_ind}o0 = cutlass.Int32(0)")
        out.append(f"{body_ind}stored = {post}")
        out.append(f"{body_ind}cute.make_tensor(output.iterator + o1, cute.make_layout(1))[0] = stored")
    return out


def _assemble_warp_row_body(
    *,
    plan: WarpRowPlan,
    binding_type: str,
    element: str,
    pre_init: str,
    post_init: str,
) -> GeneratedContractionBody:
    source = format_jit_body(
        f"{pre_init}"
        "    lane = thread % 32\n"
        "    warp = thread // 32\n"
        f"    ring = cute.recast_ptr(scratch.iterator, dtype={element})\n"
        "    copy_atom = cute.make_copy_atom(\n"
        "        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),\n"
        f"        {element},\n"
        "        num_bits_per_copy=128,\n"
        "    )\n"
        f"{post_init}",
        binding_type=binding_type,
    )
    return GeneratedContractionBody(
        source=source,
        threads_per_worker=plan.threads,
        tile_count=plan.tile_count,
        work_step=1,
        scratch_elements=plan.scratch_elements,
        phase_floats=plan.phase_floats,
        phase_counters=plan.phase_counters,
    )


# --------------------------------------------------------------------------
# Mode-specific thin orchestrators consuming WarpRowPlan + shared helpers


def _emit_balanced_1wave_body(
    program: TensorProgram,
    plan: WarpRowPlan,
    *,
    wait_block: int = 0,
    norm: TensorProgram | None = None,
    turnstile_wait: bool = False,
    epilogue_only_turnstile: bool = False,
) -> GeneratedContractionBody:
    use_split_k = plan.eff_split_k > 1
    cta_base = plan.columns // plan.n_ctas
    min_r = cta_base // plan.groups
    rem = plan.rows_per_warp != min_r
    element = cutlass_dtype(program.loads[0].dtype)
    indices = binding_indices(program.loads)
    left, right = program.loads[:2]
    x_index, w_index = indices[left.id], indices[right.id]
    row_stride = dict(zip(right.axes, right.strides, strict=True))["o1"]
    output_index = len(set(indices.values()))
    norm_inputs = len(dict.fromkeys(load.value_id for load in norm.loads)) if norm is not None else 0
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1 + norm_inputs))

    slots = plan.rows_per_warp * plan.vectors
    lane_expr = "grp_lane" if plan.wpr > 1 else "lane"
    vec_stride = plan.wpr * 256
    gvec = lambda base, off: _gvec(element, base, off)
    svec = lambda off: _svec(element, off)
    inline_rows = plan.rows_per_warp > 8
    row_guard = lambda r: f"{r} < r_cnt" if (rem and r >= min_r) else None

    def issue(stage: str, step: str, indent: str) -> list[str]:
        def _copy(r: int, _way: int, k_col_expr: str, slot_expr: str) -> str:
            row_expr = (
                f"cutlass.Int64(cutlass.min(n0 + cutlass.Int32({r}), cutlass.Int32({plan.columns - 1})))"
                if inline_rows
                else f"row_{r}"
            )
            return f"cute.copy(copy_atom, {gvec('w_base', f'{row_expr} * {row_stride} + {k_col_expr}')}, {svec(slot_expr)})"

        return _emit_cp_async_issue(
            stage,
            step,
            indent,
            vectors=plan.vectors,
            step_elements=plan.step_elements,
            vec_stride=vec_stride,
            lane_expr=lane_expr,
            reduction=plan.eff_reduction,
            k_tail=plan.k_tail,
            rows=plan.rows_per_warp,
            ways=1,
            slots=slots,
            threads=plan.threads,
            row_guard_fn=row_guard,
            copy_stmt_fn=_copy,
            k_col_prefix="k_start + " if use_split_k else "",
        )

    lines: list[str] = []
    if use_split_k:
        lines.extend(
            [
                f"    n_cta = block // cutlass.Int32({plan.eff_split_k})",
                f"    k_slice = block - n_cta * cutlass.Int32({plan.eff_split_k})",
                f"    k_start = cutlass.Int64(k_slice) * cutlass.Int64({plan.eff_reduction})",
                "    x_base = x_base + k_start",
            ]
        )
    if plan.wpr > 1:
        lines.extend(
            [
                f"    grp = warp // {plan.wpr}",
                f"    sub_w = warp - grp * {plan.wpr}",
                "    grp_lane = sub_w * 32 + lane",
            ]
        )
    lines += _cta_warp_partition(
        plan.columns,
        plan.n_ctas,
        plan.groups,
        block_expr="n_cta" if use_split_k else "block",
        grp_var="grp" if plan.wpr > 1 else "warp",
    )
    if not inline_rows:
        for r in range(plan.rows_per_warp):
            lines.append(f"    row_{r} = cutlass.Int64(n0 + {r})")
            if rem and r >= min_r:
                lines.append(f"    if {r} >= r_cnt:")
                lines.append(f"        row_{r} = cutlass.Int64({plan.columns - 1})")
    if plan.direct_ldg:
        lines += _emit_direct_ldg_loads(
            "    ",
            steps=plan.steps,
            vectors=plan.vectors,
            step_elements=plan.step_elements,
            reduction=plan.eff_reduction,
            rows=plan.rows_per_warp,
            element=element,
            load_expr_fn=lambda r, col: gvec(
                "w_base", f"row_{r} * {row_stride} + cutlass.Int64({col})"
            ),
        )
    else:
        lines += _emit_stage_ring_prime(issue, plan.stages, plan.steps, "    ")

    if turnstile_wait and not epilogue_only_turnstile:
        lines += _turnstile_wait_lines("    ")

    res_preload = (
        None if (use_split_k or epilogue_only_turnstile) else residual_preload_info(program, 1)
    )
    if res_preload is not None:
        _, res_bind_idx = res_preload
        res_el = (
            cutlass_dtype(program.loads[2].dtype)
            if program.loads[2].dtype in HALF_DTYPES
            else element
        )
        for r in range(plan.rows_per_warp):
            lines.append(f"    _ep_res_{r} = {res_el}(0)")
        lines.append("    if sub_w == 0 and lane == 0:" if plan.wpr > 1 else "    if lane == 0:")
        for r in range(plan.rows_per_warp):
            r_cond = f"        if {r} < r_cnt:\n            " if (rem and r >= min_r) else "        "
            lines.append(
                f"{r_cond}_ep_res_{r} = cute.make_tensor(tensor_bindings[{res_bind_idx}].iterator + (n0 + {r}), cute.make_layout(1))[0]"
            )
    for r in range(plan.rows_per_warp):
        lines.append(f"    acc0_{r} = cutlass.Float32(0.0)")

    runtime_chunks = (
        plan.chunks > 1 and norm is None and plan.eff_reduction % plan.chunk == 0
    )
    static_drain = (
        not runtime_chunks
        and not plan.direct_ldg
        and plan.chunks == 1
        and plan.steps == plan.stages
        and plan.steps <= 4
    )
    lines += _emit_chunked_k_loop(
        "    ",
        plan=plan,
        element=element,
        lane_expr=lane_expr,
        vec_stride=vec_stride,
        wait_block=wait_block,
        norm=norm,
        norm_base=output_index + 1,
        gvec=gvec,
        svec=svec,
        issue=issue,
        row_guard=row_guard,
        static_drain=static_drain,
    )
    if not plan.direct_ldg and not static_drain:
        lines.append("    cute.arch.cp_async_wait_group(0)")

    lines += _emit_warp_reduce_lines("    ", plan.rows_per_warp, 1, row_guard_fn=row_guard)

    post = (
        post_code(program, load_exprs={res_preload[0]: "_ep_res"})
        if res_preload is not None
        else post_code(program)
    )
    out_el = cutlass_dtype(program.store.dtype) if program.store.dtype in HALF_DTYPES else element
    out_bytes = 4 if program.store.dtype == "torch.float32" else 2
    align_b = min(16, plan.rows_per_warp * out_bytes)

    def _lane0_rows(acc_exprs: list[str]) -> list[str]:
        return _emit_lane0_stores(
            "        ",
            rows=plan.rows_per_warp,
            out_element=out_el,
            out_elem_bytes=out_bytes,
            post=post,
            col_expr_fn=lambda r: f"n0 + {r}",
            acc0_expr_fn=lambda r: acc_exprs[r],
            row_valid_fn=lambda r: f"{r} < r_cnt",
            extra_bindings_fn=(
                (lambda r: [f"_ep_res = _ep_res_{r}"]) if res_preload is not None else None
            ),
            vec_guard=(
                f"r_cnt == {plan.rows_per_warp} and "
                f"((output.iterator + n0).toint() & cutlass.Int64({align_b - 1})) == cutlass.Int64(0)"
            ),
            vec_base_col="n0",
        )

    if use_split_k:
        lines.append("    if lane == 0:")
        for r in range(plan.rows_per_warp):
            lines.append(f"        if {r} < r_cnt:")
            lines.append(
                f'            cute.arch.store(floats.iterator + float_base + k_slice * cutlass.Int32({plan.columns}) + (n0 + {r}), acc0_{r}, cop="cg")'
            )
        lines.extend(
            [
                "    sk_flag = cute.make_tensor(cute.recast_ptr(scratch.iterator, dtype=cutlass.Int32), cute.make_layout(1))",
                f"    if split_arrive_is_last(counters, counter_base + n_cta, cutlass.Int32({plan.eff_split_k}), sk_flag):",
                f"        for _sk_i in cutlass.range(thread, cta_n, {plan.threads}, unroll=1):",
                "            o1 = cta_start + _sk_i",
                "            accumulator = cutlass.Float32(0.0)",
                f"            for _sk_s in cutlass.range_constexpr({plan.eff_split_k}):",
                f'                accumulator = accumulator + cute.arch.load(floats.iterator + float_base + _sk_s * cutlass.Int32({plan.columns}) + o1, cutlass.Float32, cop="cg")',
                "            o0 = cutlass.Int32(0)",
                f"            stored = {post}",
                "            cute.make_tensor(output.iterator + o1, cute.make_layout(1))[0] = stored",
                "        cute.arch.sync_threads()",
                "        split_reset_counter(counters, counter_base + n_cta)",
            ]
        )
    elif plan.wpr > 1:
        red_base = (plan.ring_elements + plan.x_elements) // 2
        lines.append("    if lane == 0:")
        for r in range(plan.rows_per_warp):
            lines.append(
                f"        scratch[{red_base} + (grp * {plan.rows_per_warp} + {r}) * {plan.wpr} + sub_w] = acc0_{r}"
            )
        lines.append("    cute.arch.sync_threads()")
        if turnstile_wait and epilogue_only_turnstile:
            lines += _turnstile_wait_lines("    ")
        lines.append("    if sub_w == 0 and lane == 0:")
        acc_exprs = [
            " + ".join(
                f"scratch[{red_base} + (grp * {plan.rows_per_warp} + {r}) * {plan.wpr} + {sw}]"
                for sw in range(plan.wpr)
            )
            for r in range(plan.rows_per_warp)
        ]
        lines += _lane0_rows(acc_exprs)
    else:
        if turnstile_wait and epilogue_only_turnstile:
            lines += _turnstile_wait_lines("    ")
        lines.append("    if lane == 0:")
        lines += _lane0_rows([f"acc0_{r}" for r in range(plan.rows_per_warp)])

    norm_init = _norm_partials_init(
        (plan.ring_elements + plan.x_elements) // 2
        + (plan.groups * plan.rows_per_warp * plan.wpr if plan.wpr > 1 else 0),
        plan.warps,
        enabled=norm is not None,
    )
    epilogue_unpack = _epilogue_unpack(
        split_k=use_split_k, wait_block=wait_block, turnstile_wait=turnstile_wait
    )
    return _assemble_warp_row_body(
        plan=plan,
        binding_type=binding_type,
        element=element,
        pre_init=(
            f"    output = tensor_bindings[{output_index}]\n"
            f"    x_base = tensor_bindings[{x_index}].iterator\n"
            f"    w_base = tensor_bindings[{w_index}].iterator\n"
            f"{norm_init}"
        ),
        post_init=f"{epilogue_unpack}" + "\n".join(lines) + "\n",
    )


def _emit_multipass_body(
    programs: Sequence[TensorProgram],
    plan: WarpRowPlan,
    *,
    norm: TensorProgram | None = None,
    turnstile_wait: bool = False,
    epilogue_only_turnstile: bool = False,
    argmax_fused: bool = False,
) -> GeneratedContractionBody:
    num_sibs = len(programs)
    rep = programs[0]
    col_counts = [p.store.shape[1] for p in programs]
    prefixes: list[int] = []
    acc_prefix = 0
    for c in col_counts:
        prefixes.append(acc_prefix)
        acc_prefix += c
    total_cols = plan.columns

    element = cutlass_dtype(rep.loads[0].dtype)
    row_stride = dict(zip(rep.loads[1].axes, rep.loads[1].strides, strict=True))["o1"]
    norm_inputs = len(dict.fromkeys(load.value_id for load in norm.loads)) if norm is not None else 0
    if num_sibs > 1:
        x_index, w_index, w2_index, output_index = 0, 1, -1, 2
        norm_base = 1 + 2 * num_sibs
        binding_type = ", ".join("cute.Tensor" for _ in range(norm_base + norm_inputs))
    else:
        indices = binding_indices(rep.loads)
        x_index, w_index = indices[rep.loads[0].id], indices[rep.loads[1].id]
        w2_index = indices[rep.loads[2].id] if plan.is_paired else -1
        output_index = len(set(indices.values()))
        norm_base = output_index + 1
        binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1 + norm_inputs))

    pass_r = plan.rows_per_warp
    slots = pass_r * plan.ways * plan.vectors
    gvec = lambda base, off: _gvec(element, base, off)
    svec = lambda off: _svec(element, off)

    def issue(stage: str, step: str, indent: str, prefix: str = "") -> list[str]:
        def _copy(r: int, way: int, k_col_expr: str, slot_expr: str) -> str:
            if num_sibs > 1:
                src_tensor = gmem_vec_tensor(
                    element, f"{prefix}row_addr_{r} + {k_col_expr} * 2", 8, align_bytes=16
                )
                return f"cute.copy(copy_atom, {src_tensor}, {svec(slot_expr)})"
            base = ("w_base", "w2_base")[way]
            return f"cute.copy(copy_atom, {gvec(base, f'{prefix}row_{r} * {row_stride} + {k_col_expr}')}, {svec(slot_expr)})"

        return _emit_cp_async_issue(
            stage,
            step,
            indent,
            vectors=plan.vectors,
            step_elements=plan.step_elements,
            vec_stride=256,
            lane_expr="lane",
            reduction=plan.reduction,
            k_tail=plan.k_tail,
            rows=pass_r,
            ways=1 if num_sibs > 1 else plan.ways,
            slots=slots,
            threads=plan.threads,
            row_guard_fn=lambda r: f"{prefix}valid_{r}",
            copy_stmt_fn=_copy,
        )

    def pass_rows(p_off_expr: str, indent: str, prefix: str = "") -> list[str]:
        out: list[str] = []
        for r in range(pass_r):
            out.append(f"{indent}{prefix}valid_{r} = ({p_off_expr} + {r}) < g_count")
            out.append(f"{indent}{prefix}col_{r} = g_start + {p_off_expr} + {r}")
            if num_sibs > 1:
                out.append(f"{indent}if {prefix}col_{r} >= {total_cols}:")
                out.append(f"{indent}    {prefix}col_{r} = cutlass.Int32({total_cols - 1})")
                out.append(
                    f"{indent}{prefix}row_addr_{r} = w_addr_0 + cutlass.Int64({prefix}col_{r}) * {row_stride * 2}"
                )
                for s in range(1, num_sibs):
                    out.append(f"{indent}if {prefix}col_{r} >= {prefixes[s]}:")
                    out.append(
                        f"{indent}    {prefix}row_addr_{r} = w_addr_{s} + cutlass.Int64({prefix}col_{r} - {prefixes[s]}) * {row_stride * 2}"
                    )
            else:
                out.append(f"{indent}{prefix}row_{r} = cutlass.Int64({prefix}col_{r})")
                out.append(f"{indent}if not {prefix}valid_{r}:")
                out.append(f"{indent}    {prefix}row_{r} = cutlass.Int64({total_cols - 1})")
        return out

    continuous = plan.steps >= plan.stages and plan.num_passes > 1
    preload_single = plan.num_passes == 1
    can_vec_store = (
        num_sibs == 1 and not argmax_fused and plan.vec_align == pass_r and pass_r in {2, 4}
    )

    def emit_epilogue(ep_indent: str) -> list[str]:
        post = post_code(rep)
        if argmax_fused:
            out: list[str] = []
            for r in range(pass_r):
                out.append(f"{ep_indent}if valid_{r}:")
                out.extend(
                    emit_argmax_post_key_update(ep_indent + "    ", f"col_{r}", f"acc0_{r}", post)
                )
            return out
        if num_sibs > 1:
            out = []
            for r in range(pass_r):
                out.append(f"{ep_indent}if valid_{r}:")
                out.append(f"{ep_indent}    accumulator = acc0_{r}")
                out.append(f"{ep_indent}    o0 = cutlass.Int32(0)")
                out.append(f"{ep_indent}    o1 = col_{r}")
                out.append(f"{ep_indent}    stored = {post}")
                for s in range(num_sibs):
                    kw = "if" if s == 0 else ("elif" if s + 1 < num_sibs else "else")
                    cond = f" col_{r} < {prefixes[s + 1]}" if s + 1 < num_sibs else ""
                    out.append(f"{ep_indent}    {kw}{cond}:")
                    off = f"col_{r}" if s == 0 else f"(col_{r} - {prefixes[s]})"
                    out.append(
                        f"{ep_indent}        cute.make_tensor(out_{s}.iterator + {off}, cute.make_layout(1))[0] = stored"
                    )
            return out
        return _emit_lane0_stores(
            ep_indent,
            rows=pass_r,
            out_element=element,
            out_elem_bytes=2,
            post=post,
            col_expr_fn=lambda r: f"col_{r}",
            acc0_expr_fn=lambda r: f"acc0_{r}",
            row_valid_fn=lambda r: f"valid_{r}",
            extra_bindings_fn=(
                (lambda r: [f"accumulator_1 = acc1_{r}"]) if plan.is_paired else None
            ),
            vec_guard="valid_0 and _out_vec_ok" if can_vec_store else None,
            vec_base_col="col_0" if can_vec_store else None,
        )

    lines = _cta_warp_partition(
        total_cols // plan.vec_align,
        plan.n_ctas,
        plan.warps,
        cta_var="cta_u",
        cta_start="cta_u_start",
        cnt_var="g_count",
        row_start="g_start",
        vec_align=plan.vec_align,
    )
    if can_vec_store:
        lines.append(
            f"    _out_vec_ok = cute.arch.make_warp_uniform((output.iterator.toint() & cutlass.Int64({pass_r * 2 - 1})) == cutlass.Int64(0))"
        )
    if continuous or preload_single:
        lines += pass_rows("cutlass.Int32(0)", "    ")
        if plan.direct_ldg:
            lines += _emit_direct_ldg_loads(
                "    ",
                steps=plan.steps,
                vectors=plan.vectors,
                step_elements=plan.step_elements,
                reduction=plan.reduction,
                rows=pass_r,
                element=element,
                load_expr_fn=lambda r, col: gmem_vec_tensor(
                    element, f"row_addr_{r} + cutlass.Int64({col}) * 2", 8, align_bytes=16
                ),
            )
        else:
            lines += _emit_stage_ring_prime(issue, plan.stages, plan.steps, "    ")
    if turnstile_wait and not epilogue_only_turnstile:
        lines += _turnstile_wait_lines("    ")
    if norm is not None:
        lines += _stage_normalized_activation(
            norm, norm_base, plan.threads, plan.ring_elements, "norm_partials", element, indent="    "
        )
    else:
        lines += _stage_activation(
            0, plan.reduction, plan.threads, plan.ring_elements, 0, plan.reduction, gvec, svec, indent="    "
        )

    static_single = num_sibs > 1 and preload_single and plan.stages >= plan.steps and plan.steps <= 4
    if static_single:
        for r in range(pass_r):
            lines.append(f"    acc0_{r} = cutlass.Float32(0.0)")
        if plan.direct_ldg:
            lines += _emit_direct_ldg_dots(
                "    ",
                first_step=0,
                stop_step=plan.steps,
                vectors=plan.vectors,
                step_elements=plan.step_elements,
                reduction=plan.reduction,
                rows=pass_r,
                ring_elements=plan.ring_elements,
                svec=svec,
                row_guard_fn=lambda r: f"valid_{r}",
            )
        else:
            lines += _emit_cp_async_stage_loop(
                "    ",
                element=element,
                steps=plan.steps,
                stages=plan.stages,
                vectors=plan.vectors,
                step_elements=plan.step_elements,
                vec_stride=256,
                lane_expr="lane",
                reduction=plan.reduction,
                k_tail=plan.k_tail,
                ring_elements=plan.ring_elements,
                rows=pass_r,
                ways=1,
                slots=slots,
                threads=plan.threads,
                issue_fn=issue,
                row_guard_fn=lambda r: f"valid_{r}",
                static_drain=True,
            )
            if plan.stages > plan.steps:
                lines.append("    cute.arch.cp_async_wait_group(0)")
        lines += _emit_warp_reduce_lines("    ", pass_r, 1, row_guard_fn=lambda r: f"valid_{r}")
        lines.append("    if lane == 0:")
        lines += emit_epilogue("        ")
    else:
        lines.append(f"    for p_idx in cutlass.range(0, {plan.num_passes}, unroll=1):")
        lines.append(f"        p_off = p_idx * {pass_r}")
        if continuous:
            lines += pass_rows("p_off", "        ")
            lines += pass_rows(f"(p_idx + cutlass.Int32(1)) * {pass_r}", "        ", prefix="next_")
        elif not preload_single:
            lines += pass_rows("p_off", "        ")
            lines += _emit_stage_ring_prime(issue, plan.stages, plan.steps, "        ")
        for r in range(pass_r):
            for way in range(plan.ways):
                lines.append(f"        acc{way}_{r} = cutlass.Float32(0.0)")
        lines += _emit_cp_async_stage_loop(
            "        ",
            element=element,
            steps=plan.steps,
            stages=plan.stages,
            vectors=plan.vectors,
            step_elements=plan.step_elements,
            vec_stride=256,
            lane_expr="lane",
            reduction=plan.reduction,
            k_tail=plan.k_tail,
            ring_elements=plan.ring_elements,
            rows=pass_r,
            ways=plan.ways,
            slots=slots,
            threads=plan.threads,
            issue_fn=issue,
            row_guard_fn=lambda r: f"valid_{r}",
            next_issue_fn=(lambda st, s, ind: issue(st, s, ind, prefix="next_"))
            if continuous
            else None,
            next_cond=f"p_idx + cutlass.Int32(1) < {plan.num_passes}" if continuous else None,
            static_continuous=continuous and plan.steps == plan.stages and plan.steps <= 4 and num_sibs == 1,
        )
        if not continuous:
            lines.append("        cute.arch.cp_async_wait_group(0)")
        lines += _emit_warp_reduce_lines(
            "        ", pass_r, plan.ways, row_guard_fn=lambda r: f"valid_{r}"
        )
        if turnstile_wait and epilogue_only_turnstile:
            lines.append("        if p_idx == cutlass.Int32(0):")
            lines += _turnstile_wait_lines("            ")
        lines.append("        if lane == 0:")
        lines += emit_epilogue("            ")
        if continuous:
            lines.append("    cute.arch.cp_async_wait_group(0)")

    norm_init = _norm_partials_init(
        (plan.ring_elements + plan.x_elements) // 2, plan.warps, enabled=norm is not None
    )
    argmax_init = f"    cta_best = cutlass.Int64({ARGMAX_NEG_INF_KEY})\n" if argmax_fused else ""
    argmax_epilogue = (
        _argmax_final_reduce_source(plan.tile_count, plan.threads, plan.warps)
        if argmax_fused
        else ""
    )
    ts_unpack = _epilogue_unpack(argmax_fused=argmax_fused, turnstile_wait=turnstile_wait)
    if num_sibs > 1:
        ptr_inits = "".join(
            f"    w_addr_{s} = tensor_bindings[{1 + 2 * s}].iterator.toint()\n"
            f"    out_{s} = tensor_bindings[{2 + 2 * s}]\n"
            for s in range(num_sibs)
        )
    else:
        ptr_inits = (
            f"    output = tensor_bindings[{output_index}]\n"
            f"    w_base = tensor_bindings[{w_index}].iterator\n"
            + (f"    w2_base = tensor_bindings[{w2_index}].iterator\n" if plan.is_paired else "")
        )
    return _assemble_warp_row_body(
        plan=plan,
        binding_type=binding_type,
        element=element,
        pre_init=f"    x_base = tensor_bindings[{x_index}].iterator\n{ptr_inits}{norm_init}{ts_unpack}{argmax_init}",
        post_init="\n".join(lines) + f"\n{argmax_epilogue}",
    )


def _emit_tiled_body(
    program: TensorProgram,
    plan: WarpRowPlan,
    *,
    workers: int | None = None,
    wait_block: int = 0,
    publish_tile: bool = False,
    norm: TensorProgram | None = None,
    turnstile_wait: bool = False,
    epilogue_only_turnstile: bool = False,
    argmax_fused: bool = False,
) -> GeneratedContractionBody:
    element = cutlass_dtype(program.loads[0].dtype)
    indices = binding_indices(program.loads)
    left, right = program.loads[:2]
    x_index, w_index = indices[left.id], indices[right.id]
    w2_index = indices[program.loads[2].id] if plan.is_paired else -1
    row_stride = dict(zip(right.axes, right.strides, strict=True))["o1"]
    output_index = len(set(indices.values()))
    norm_inputs = len(dict.fromkeys(load.value_id for load in norm.loads)) if norm is not None else 0
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1 + norm_inputs))

    rows = plan.rows_per_warp
    slots = rows * plan.ways * plan.vectors
    gvec = lambda base, off: _gvec(element, base, off)
    svec = lambda off: _svec(element, off)
    inline_rows = rows > 8

    def issue(stage: str, step: str, indent: str, row: str = "row") -> list[str]:
        def _copy(r: int, way: int, k_col_expr: str, slot_expr: str) -> str:
            row_idx = (
                f"cutlass.Int64(cutlass.min({row}_n0 + cutlass.Int32({r}), cutlass.Int32({plan.columns - 1})))"
                if inline_rows
                else f"{row}_{r}"
            )
            base = ("w_base", "w2_base")[way]
            return f"cute.copy(copy_atom, {gvec(base, f'{row_idx} * {row_stride} + {k_col_expr}')}, {svec(slot_expr)})"

        return _emit_cp_async_issue(
            stage,
            step,
            indent,
            vectors=plan.vectors,
            step_elements=plan.step_elements,
            vec_stride=256,
            lane_expr="lane",
            reduction=plan.reduction,
            k_tail=plan.k_tail,
            rows=rows,
            ways=plan.ways,
            slots=slots,
            threads=plan.threads,
            row_guard_fn=None,
            copy_stmt_fn=_copy,
        )

    def tile_rows(name: str, tile: str, indent: str) -> list[str]:
        out = [f"{indent}{name}_n0 = cutlass.Int32({tile}) * {plan.columns_per_tile} + warp * {rows}"]
        if not inline_rows:
            for r in range(rows):
                out.append(f"{indent}{name}_{r} = cutlass.Int64({name}_n0 + {r})")
                out.append(f"{indent}if {name}_n0 + {r} >= {plan.columns}:")
                out.append(f"{indent}    {name}_{r} = cutlass.Int64({plan.columns - 1})")
        return out

    tiles = plan.tile_count
    continuous = plan.steps >= plan.stages and (workers is None or tiles > workers)
    prologue: list[str] = []
    if continuous:
        prologue = tile_rows("row", "block", "    ")
        prologue.append(f"    if block < {tiles}:")
        for stage in range(plan.stages):
            prologue += issue(str(stage), str(stage), "        ")
        prologue.append("    stage = cutlass.Int32(0)")

    lines = tile_rows("row", "tile", "        ")
    lines.append("        n0 = row_n0")
    if continuous:
        lines += tile_rows("next_row", "tile + workers", "        ")
    else:
        lines += _emit_stage_ring_prime(issue, plan.stages, plan.steps, "        ")
    for r in range(rows):
        for way in range(plan.ways):
            lines.append(f"        acc{way}_{r} = cutlass.Float32(0.0)")

    next_issue = (lambda st, s, ind: issue(st, s, ind, row="next_row")) if continuous else None
    next_cond = f"tile + workers < {tiles}" if continuous else None
    lines += _emit_chunked_k_loop(
        "        ",
        plan=plan,
        element=element,
        lane_expr="lane",
        vec_stride=256,
        wait_block=wait_block,
        norm=norm,
        norm_base=output_index + 1,
        gvec=gvec,
        svec=svec,
        issue=issue,
        stage_guard="tile == block",
        turnstile_before_stage=turnstile_wait and not epilogue_only_turnstile,
        next_issue_fn=next_issue,
        next_cond=next_cond,
        static_continuous=(
            plan.chunks == 1
            and continuous
            and plan.steps == plan.stages
            and plan.steps <= 4
            and workers is not None
        ),
    )
    if not continuous:
        lines.append("        cute.arch.cp_async_wait_group(0)")

    lines += _emit_warp_reduce_lines("        ", rows, plan.ways)
    if turnstile_wait and epilogue_only_turnstile:
        lines.append("        if tile == block:")
        lines += _turnstile_wait_lines("            ")

    lines.append("        if lane == 0:")
    post = post_code(program)
    if argmax_fused:
        for r in range(rows):
            lines.append(f"            if n0 + {r} < {plan.columns}:")
            lines.extend(
                emit_argmax_post_key_update("                ", f"n0 + {r}", f"acc0_{r}", post)
            )
    else:
        out_el = cutlass_dtype(program.store.dtype) if program.store.dtype in HALF_DTYPES else element
        out_bytes = 4 if program.store.dtype == "torch.float32" else 2
        align_b = min(16, rows * out_bytes)
        lines += _emit_lane0_stores(
            "            ",
            rows=rows,
            out_element=out_el,
            out_elem_bytes=out_bytes,
            post=post,
            col_expr_fn=lambda r: f"n0 + {r}",
            acc0_expr_fn=lambda r: f"acc0_{r}",
            row_valid_fn=lambda r: f"n0 + {r} < {plan.columns}",
            extra_bindings_fn=(
                (lambda r: [f"accumulator_1 = acc1_{r}"]) if plan.is_paired else None
            ),
            vec_guard=(
                f"n0 + {rows} <= {plan.columns} and "
                f"((output.iterator + n0).toint() & cutlass.Int64({align_b - 1})) == cutlass.Int64(0)"
            ),
            vec_base_col="n0",
        )
    if publish_tile:
        lines.extend(
            [
                "        cute.arch.sync_threads()",
                "        if wait_mode == 1:",
                "            if thread == 0:",
                '                cute.arch.red(counters.iterator + wait_base + cutlass.Int32(tile), cutlass.Int32(1), op="add", dtype="s32", sem="release", scope="gpu")',
            ]
        )

    norm_init = _norm_partials_init(
        (plan.ring_elements + plan.x_elements) // 2, plan.warps, enabled=norm is not None
    )
    prologue_source = "\n".join(prologue) + "\n" if continuous else ""
    drain = "    cute.arch.cp_async_wait_group(0)\n" if continuous else ""
    argmax_init = f"    cta_best = cutlass.Int64({ARGMAX_NEG_INF_KEY})\n" if argmax_fused else ""
    argmax_epilogue = (
        _argmax_final_reduce_source(tiles, plan.threads, plan.warps) if argmax_fused else ""
    )
    counted_unpack = _epilogue_unpack(
        argmax_fused=argmax_fused,
        wait_block=wait_block,
        publish_tile=publish_tile,
        turnstile_wait=turnstile_wait,
    )
    w2_init = f"    w2_base = tensor_bindings[{w2_index}].iterator\n" if plan.is_paired else ""
    return _assemble_warp_row_body(
        plan=plan,
        binding_type=binding_type,
        element=element,
        pre_init=(
            f"    output = tensor_bindings[{output_index}]\n"
            f"    x_base = tensor_bindings[{x_index}].iterator\n"
            f"    w_base = tensor_bindings[{w_index}].iterator\n"
            f"{w2_init}{norm_init}"
        ),
        post_init=(
            f"{counted_unpack}{argmax_init}{prologue_source}"
            f"    for tile in cutlass.range(block, {tiles}, workers):\n"
            + "\n".join(lines)
            + f"\n{drain}{argmax_epilogue}"
        ),
    )


# --------------------------------------------------------------------------
# Public entry points


def emit_grouped_warp_row_body(
    programs: list[TensorProgram],
    config: BodyConfig,
    workers: int,
    norm: TensorProgram | None = None,
    turnstile_wait: bool = False,
    max_shared_bytes: int | None = None,
    target: TargetFacts | None = None,
) -> GeneratedContractionBody:
    """Emit a horizontal sibling group (e.g. ``[Q, K, V]``) sharing one activation."""
    plan = plan_grouped_warp_row_body(
        programs,
        config,
        workers,
        norm=norm,
        target=target,
        max_shared_bytes=max_shared_bytes,
    )
    return _emit_multipass_body(
        programs,
        plan,
        norm=norm,
        turnstile_wait=turnstile_wait,
    )


def emit_warp_row_body(
    program: TensorProgram,
    config: BodyConfig,
    wait_block: int = 0,
    publish_tile: bool = False,
    norm: TensorProgram | None = None,
    workers: int | None = None,
    target: TargetFacts | None = None,
    turnstile_wait: bool = False,
    epilogue_only_turnstile: bool = False,
    max_shared_bytes: int | None = None,
    argmax_fused: bool = False,
    split_k: int = 1,
) -> GeneratedContractionBody:
    """Emit a regime-1 (B=1) warp-row contraction body from the canonical ``WarpRowPlan``."""
    plan = plan_warp_row_body(
        program,
        config,
        workers=workers,
        wait_block=wait_block,
        publish_tile=publish_tile,
        norm=norm,
        target=target,
        turnstile_wait=turnstile_wait,
        max_shared_bytes=max_shared_bytes,
        argmax_fused=argmax_fused,
        split_k=split_k,
    )
    if plan.mode == "balanced_multipass":
        return _emit_multipass_body(
            [program],
            plan,
            norm=norm,
            turnstile_wait=turnstile_wait,
            epilogue_only_turnstile=epilogue_only_turnstile,
            argmax_fused=argmax_fused,
        )
    if plan.mode == "balanced_1wave":
        return _emit_balanced_1wave_body(
            program,
            plan,
            wait_block=wait_block,
            norm=norm,
            turnstile_wait=turnstile_wait,
            epilogue_only_turnstile=epilogue_only_turnstile,
        )
    return _emit_tiled_body(
        program,
        plan,
        workers=workers,
        wait_block=wait_block,
        publish_tile=publish_tile,
        norm=norm,
        turnstile_wait=turnstile_wait,
        epilogue_only_turnstile=epilogue_only_turnstile,
        argmax_fused=argmax_fused,
    )


__all__ = [
    "emit_grouped_warp_row_body",
    "emit_warp_row_body",
]
