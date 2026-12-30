"""Shared 128-bit vectorized memory and split-CTA Int64 argmax emission helpers.

Reused across ``generic.py``, ``tile_block.py``, ``contraction/emit.py``, and
attention prepasses so alignment guards, vectorized GMEM/SMEM loads/stores,
and IEEE-754 total-order split-CTA argmax reductions are emitted from one
canonical implementation.
"""

from __future__ import annotations

from collections.abc import Sequence

# Low 32 bits of an argmax Int64 key store ``0xFFFFFFFF - index``, so ties keep
# the lowest index under signed Int64 maximum.
ARGMAX_INDEX_MASK = 0xFFFFFFFF
ARGMAX_NEG_INF_KEY = -(2**63)


# --------------------------------------------------------------------------
# 128-bit vectorized GMEM / SMEM load & store helpers


def gmem_vec_tensor(
    element_type: str,
    ptr_int_expr: str,
    vec: int,
    *,
    align_bytes: int = 16,
) -> str:
    """CuTe GMEM vector tensor view at integer byte address ``ptr_int_expr``."""
    return (
        f"cute.make_tensor("
        f"cute.make_ptr({element_type}, {ptr_int_expr}, cute.AddressSpace.gmem, "
        f"assumed_align={align_bytes}), cute.make_layout({vec}))"
    )


def smem_vec_tensor(
    element_type: str,
    ptr_int_expr: str,
    vec: int,
    *,
    align_bytes: int = 16,
) -> str:
    """CuTe SMEM vector tensor view at integer byte address ``ptr_int_expr``."""
    return (
        f"cute.make_tensor("
        f"cute.make_ptr({element_type}, {ptr_int_expr}, cute.AddressSpace.smem, "
        f"assumed_align={align_bytes}), cute.make_layout({vec}))"
    )


def gmem_vec_offset_tensor(
    element_type: str,
    base_iter: str,
    offset_expr: str,
    vec: int,
    *,
    align_bytes: int = 16,
) -> str:
    """CuTe GMEM vector tensor at ``(base_iter + offset_expr).toint()``."""
    return gmem_vec_tensor(
        element_type,
        f"({base_iter} + ({offset_expr})).toint()",
        vec,
        align_bytes=align_bytes,
    )


def smem_vec_offset_tensor(
    element_type: str,
    base_iter: str,
    offset_expr: str,
    vec: int,
    *,
    align_bytes: int = 16,
) -> str:
    """CuTe SMEM vector tensor at ``(base_iter + offset_expr).toint()``."""
    return smem_vec_tensor(
        element_type,
        f"({base_iter} + ({offset_expr})).toint()",
        vec,
        align_bytes=align_bytes,
    )


def alignment_mask_init(
    var_name: str,
    ptr_int_exprs: Sequence[str],
    *,
    align_bytes: int = 16,
    indent: str = "    ",
    to_int32: bool = True,
) -> str:
    """Emit a warp-uniform runtime pointer-alignment mask (0 iff all pointers are aligned)."""
    mask = align_bytes - 1
    combined = " | ".join(ptr_int_exprs) if len(ptr_int_exprs) > 1 else ptr_int_exprs[0]
    masked = f"(({combined}) & cutlass.Int64({mask}))"
    if to_int32:
        masked = f"{masked}.to(cutlass.Int32)"
    return f"{indent}{var_name} = cute.arch.make_warp_uniform({masked})\n"


def alignment_bool_init(
    var_name: str,
    checks: Sequence[tuple[str, int]],
    *,
    indent: str = "    ",
) -> str:
    """Emit a warp-uniform boolean alignment flag for heterogeneous per-pointer alignments."""
    parts = [
        f"(({ptr_expr} & cutlass.Int64({align_bytes - 1})) == cutlass.Int64(0))"
        for ptr_expr, align_bytes in checks
    ]
    cond = " and ".join(parts)
    return f"{indent}{var_name} = cute.arch.make_warp_uniform({cond})\n"


def emit_guarded_vec_store(
    indent: str,
    *,
    ptr_var: str,
    base_iter: str,
    offset_expr: str,
    element_type: str,
    vec: int,
    align_bytes: int,
    rmem_var: str,
    scalar_fallback_lines: Sequence[str],
) -> list[str]:
    """Emit a runtime alignment-guarded vectorized GMEM store with scalar fallback."""
    lines = [
        f"{indent}{ptr_var} = ({base_iter} + ({offset_expr})).toint()",
        f"{indent}if ({ptr_var} & cutlass.Int64({align_bytes - 1})) == cutlass.Int64(0):",
        (
            f"{indent}    "
            f"{gmem_vec_tensor(element_type, ptr_var, vec, align_bytes=align_bytes)}"
            f".store({rmem_var}.load())"
        ),
        f"{indent}else:",
    ]
    lines.extend(f"{indent}    {line}" for line in scalar_fallback_lines)
    return lines


# --------------------------------------------------------------------------
# Shared warp-butterfly, CTA-wide reduction, and 16B cp.async helpers


def emit_warp_bfly_reduce(
    var: str,
    op: str = "add",
    offsets: Sequence[int] = (16, 8, 4, 2, 1),
    *,
    indent: str = "",
    full_mask: bool = False,
) -> list[str]:
    """Emit a warp butterfly shuffle reduction loop for ``add`` or ``maximum``."""
    mask_args = ", mask=-1, mask_and_clamp=31" if full_mask else ""
    lines: list[str] = []
    for off in offsets:
        sh = f"cute.arch.shuffle_sync_bfly({var}, offset={off}{mask_args})"
        if op == "maximum":
            lines.append(f"{indent}{var} = cute.arch.fmax({var}, {sh}, nan=True)")
        else:
            lines.append(f"{indent}{var} = {var} + {sh}")
    return lines


def emit_cta_reduce(
    var: str,
    op: str,
    init_code: str,
    accumulator_type: str,
    *,
    warps_expr: str = "warps",
    smem_var: str = "scratch",
    warp_var: str = "warp",
    lane_var: str = "lane",
    loop_var: str = "warp_index",
    indent: str = "",
) -> list[str]:
    """Emit a warp-reduction + SMEM broadcast + CTA-wide merge into ``var``."""
    if op == "maximum":
        warp_reduce = (
            f"cute.arch.warp_reduction({var}, "
            "lambda left, right: cute.arch.fmax(left, right, nan=True))"
        )
        merge = f"{var} = cute.arch.fmax({var}, {smem_var}[{loop_var}], nan=True)"
    else:
        warp_reduce = f"cute.arch.warp_reduction_sum({var})"
        merge = f"{var} = {var} + {smem_var}[{loop_var}]"
    return [
        f"{indent}warp_partial = {warp_reduce}",
        f"{indent}if {lane_var} == 0:",
        f"{indent}    {smem_var}[{warp_var}] = warp_partial",
        f"{indent}cute.arch.sync_threads()",
        f"{indent}{var} = {accumulator_type}({init_code})",
        f"{indent}for {loop_var} in cutlass.range_constexpr({warps_expr}):",
        f"{indent}    {merge}",
    ]


def emit_cp_async_16_copy(
    smem_addr: str,
    gmem_addr: str,
    valid_expr: str,
    element_type: str,
    *,
    indent: str = "",
) -> str:
    """Emit one 16-byte predicated ``cp_async_16`` call."""
    return f"{indent}cp_async_16({smem_addr}, {gmem_addr}, {valid_expr}, {element_type})"


# --------------------------------------------------------------------------
# Shared IEEE-754 total-order Int64 argmax & split-CTA merge helpers


def emit_argmax_key_update(
    indent: str,
    value_expr: str,
    index_expr: str,
    *,
    best_var: str = "best",
    key_var: str = "key",
) -> list[str]:
    """Update Int64 total-order argmax key ``best_var`` using ``f32_argmax_key``."""
    return [
        f"{indent}{key_var} = f32_argmax_key({value_expr}, {index_expr})",
        f"{indent}if {key_var} > {best_var}:",
        f"{indent}    {best_var} = {key_var}",
    ]


def emit_argmax_post_key_update(
    indent: str,
    o1_expr: str,
    acc_expr: str,
    post_expr: str,
    *,
    best_var: str = "cta_best",
    key_var: str = "_am_key",
) -> list[str]:
    """Evaluate contraction ``post_expr`` at ``(0, o1_expr)`` and update ``best_var``."""
    return [
        f"{indent}o1 = {o1_expr}",
        f"{indent}accumulator = {acc_expr}",
        f"{indent}o0 = cutlass.Int32(0)",
        f"{indent}stored = {post_expr}",
        *emit_argmax_key_update(
            indent,
            "stored.to(cutlass.Float32)",
            "o1",
            best_var=best_var,
            key_var=key_var,
        ),
    ]


def emit_cta_max_reduce_lines(
    indent: str,
    var: str,
    warps: int,
    *,
    smem_var: str = "scratch",
    result_var: str | None = None,
    warp_reduce: bool = True,
    sync_before_write: bool = False,
    loop_var: str = "warp_index",
    partial_var: str = "partial",
) -> list[str]:
    """Reduce Int64 ``var`` across a CTA into ``result_var`` inside ``if thread == 0:``.

    Leaves the caller inside ``if thread == 0:`` (indented one level deeper than
    ``indent``) so thread-0 stores/unpacks can follow without an extra branch.
    """
    out_var = result_var or var
    lines: list[str] = []
    if warp_reduce:
        lines.append(f"{indent}{var} = cute.arch.warp_reduction_max({var})")
    if sync_before_write:
        lines.append(f"{indent}cute.arch.sync_threads()")
    lines.extend(
        [
            f"{indent}if lane == 0:",
            f"{indent}    {smem_var}[warp] = {var}",
            f"{indent}cute.arch.sync_threads()",
            f"{indent}if thread == 0:",
            f"{indent}    {out_var} = {smem_var}[0]",
            f"{indent}    for {loop_var} in cutlass.range_constexpr(1, {warps}):",
            f"{indent}        {partial_var} = {smem_var}[{loop_var}]",
            f"{indent}        if {partial_var} > {out_var}:",
            f"{indent}            {out_var} = {partial_var}",
        ]
    )
    return lines


def unpack_argmax_index_expr(best_var: str, output_type: str = "cutlass.Int64") -> str:
    """Recover the winning lowest index from an Int64 total-order argmax key."""
    return (
        f"(cutlass.Int64({ARGMAX_INDEX_MASK}) - "
        f"({best_var} & cutlass.Int64({ARGMAX_INDEX_MASK}))).to({output_type})"
    )


def emit_split_argmax_store_partial(
    indent: str,
    best_var: str,
    slot_expr: str,
    *,
    prefix: str = "_am_",
) -> list[str]:
    """Store one 64-bit argmax key into two ``cop="cg"`` Float32 workspace slots."""
    return [
        f"{indent}{prefix}slot = {slot_expr}",
        f"{indent}{prefix}lo = ({best_var} & cutlass.Int64(0xFFFFFFFF)).to(cutlass.Int32)",
        f"{indent}{prefix}hi = ({best_var} >> 32).to(cutlass.Int32)",
        f'{indent}cute.arch.store(floats.iterator + {prefix}slot, bits_to_f32({prefix}lo), cop="cg")',
        f'{indent}cute.arch.store(floats.iterator + {prefix}slot + 1, bits_to_f32({prefix}hi), cop="cg")',
    ]


def emit_split_argmax_merge(
    indent: str,
    *,
    counter_index_expr: str,
    expected_splits_expr: str,
    first_slot_expr: str,
    smem_var: str,
    flag_index: int,
    threads: int,
    warps: int,
    store_winner_stmt: str,
    best_var: str = "_am_row",
    prefix: str = "_am_",
) -> list[str]:
    """Emit the ``split_arrive_is_last`` + final Int64 argmax reduction + counter reset."""
    inner = indent + "    "
    lines = [
        (
            f"{indent}if split_arrive_is_last("
            f"counters, {counter_index_expr}, {expected_splits_expr}, "
            f"{smem_var}, cutlass.Int32({flag_index})):"
        ),
        f"{inner}{best_var} = cutlass.Int64({ARGMAX_NEG_INF_KEY})",
        f"{inner}for {prefix}s in cutlass.range(thread, {expected_splits_expr}, {threads}):",
        (
            f"{inner}    {prefix}rlo = f32_to_bits(cute.arch.load("
            f"floats.iterator + ({first_slot_expr}) + {prefix}s * 2, cutlass.Float32, "
            f'cop="cg")).to(cutlass.Int64) & cutlass.Int64(0xFFFFFFFF)'
        ),
        (
            f"{inner}    {prefix}rhi = f32_to_bits(cute.arch.load("
            f"floats.iterator + ({first_slot_expr}) + {prefix}s * 2 + 1, cutlass.Float32, "
            f'cop="cg")).to(cutlass.Int64)'
        ),
        f"{inner}    {prefix}cand = ({prefix}rhi << 32) | {prefix}rlo",
        f"{inner}    if {prefix}cand > {best_var}:",
        f"{inner}        {best_var} = {prefix}cand",
        *emit_cta_max_reduce_lines(
            inner,
            best_var,
            warps,
            smem_var=smem_var,
            warp_reduce=True,
            sync_before_write=True,
            loop_var=f"{prefix}w",
            partial_var=f"{prefix}p",
        ),
        f"{inner}    {store_winner_stmt}",
        f"{inner}split_reset_counter(counters, {counter_index_expr})",
    ]
    return lines


__all__ = [
    "ARGMAX_INDEX_MASK",
    "ARGMAX_NEG_INF_KEY",
    "alignment_bool_init",
    "alignment_mask_init",
    "emit_argmax_key_update",
    "emit_argmax_post_key_update",
    "emit_cp_async_16_copy",
    "emit_cta_max_reduce_lines",
    "emit_cta_reduce",
    "emit_guarded_vec_store",
    "emit_split_argmax_merge",
    "emit_split_argmax_store_partial",
    "emit_warp_bfly_reduce",
    "gmem_vec_offset_tensor",
    "gmem_vec_tensor",
    "smem_vec_offset_tensor",
    "smem_vec_tensor",
    "unpack_argmax_index_expr",
]
