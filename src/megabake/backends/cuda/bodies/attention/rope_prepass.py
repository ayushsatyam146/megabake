"""Canonical 128-bit vectorized fused ``[norm +] rotate_half`` RoPE + KV scatter
pre-pass emitter (sm80-sm121).

Single canonical implementation shared by ``attention/decode.py`` (``fast_short``)
and ``sm90/flash_attention.py`` (both direct-SMEM and global-buffer paths):
- Matches any 1-stage BF16 ``rotate_half`` RoPE OR any 2-stage
  ``(per-head 1-reduction norm -> BF16 rotate_half RoPE)`` prologue without
  hardcoding model shapes, epsilons, or norm formulas.
- Evaluates captured norm IR expressions via ``expr_emit.emit_expression`` with
  explicit ``load_exprs`` (zero global ``ContextVar`` state).
- Uses ``vector_emit`` helpers for all 128-bit vectorized GMEM/SMEM loads,
  stores, and warp-uniform pointer alignment masks.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .....ir import AxisAffine, Binary, Where, expr_load_ids
from .....ops.attention import Prologue
from ..expr_emit import cast_expression, cutlass_dtype, emit_expression
from ..vector_emit import (
    alignment_mask_init,
    emit_warp_bfly_reduce,
    gmem_vec_offset_tensor,
    gmem_vec_tensor,
    smem_vec_tensor,
)


@dataclass(frozen=True)
class VectorizedNormRopeSpec:
    """Binding and IR specification for a vectorized [optional norm] + RoPE prologue."""

    x_idx: int
    cos_idx: int
    sin_idx: int
    x_batch_stride: int
    x_head_stride: int
    cos_batch_stride: int
    # Optional per-head reduction stage (e.g. Qwen3/Gemma3/OLMo2 QK-Norm):
    # (param_slots_and_dtypes, init_code, comb_lo, comb_hi, post_lo, post_hi)
    norm_info: tuple[Any, ...] | None = None


def _has_where(expr: Any) -> bool:
    if isinstance(expr, Where):
        return True
    if isinstance(expr, Binary):
        return _has_where(expr.lhs) or _has_where(expr.rhs)
    if hasattr(expr, "operand"):
        return _has_where(expr.operand)
    return False


def extract_norm_rope_spec(
    prologue: Prologue,
    program: Any,
    batch: int,
    expected_heads: int,
    head_dim: int,
) -> VectorizedNormRopeSpec | None:
    """Match a 1-stage BF16 ``rotate_half`` RoPE prologue OR a 2-stage
    ``(per-head reduction norm -> BF16 rotate_half RoPE)`` prologue."""
    from .common import attention_bindings

    if head_dim not in (64, 128, 256):
        return None
    if len(prologue.stages) not in (1, 2):
        return None
    rope_st = prologue.stages[-1]
    stage = rope_st.program
    if (
        stage.source_target != "rope"
        or stage.reduction_axes
        or stage.store.dtype != "torch.bfloat16"
    ):
        return None
    half = head_dim // 2
    by_id = {ld.id: ld for ld in stage.loads}
    root = stage.combine
    if not isinstance(root, Binary) or root.operator != "add":
        return None

    if _has_where(root.lhs) == _has_where(root.rhs):
        return None
    rot_branch, main_branch = (
        (root.lhs, root.rhs) if _has_where(root.lhs) else (root.rhs, root.lhs)
    )
    main_loads = [by_id[i] for i in expr_load_ids(main_branch) if i in by_id]
    rot_loads = [by_id[i] for i in expr_load_ids(rot_branch) if i in by_id]
    if len(main_loads) != 2 or len(rot_loads) < 2:
        return None
    x_candidates = [
        ld
        for ld in main_loads
        if not isinstance(ld.axes[-1], AxisAffine)
        and ld.source_shape
        and len(ld.source_shape) == 4
    ]
    rot_affine_loads = [
        ld
        for ld in rot_loads
        if isinstance(ld.axes[-1], AxisAffine) and abs(ld.axes[-1].offset) == half
    ]
    rot_affine_values = {ld.value_id for ld in rot_affine_loads}
    x_matches = [ld for ld in x_candidates if ld.value_id in rot_affine_values]
    if len(x_matches) != 1:
        return None
    x_load = x_matches[0]
    cos_matches = [ld for ld in main_loads if ld.value_id != x_load.value_id]
    sin_matches = [ld for ld in rot_loads if ld.value_id != x_load.value_id]
    if len(cos_matches) != 1 or len(sin_matches) != 1:
        return None
    cos_load, sin_load = cos_matches[0], sin_matches[0]
    if (
        x_load.dtype != "torch.bfloat16"
        or cos_load.dtype != "torch.bfloat16"
        or sin_load.dtype != "torch.bfloat16"
        or not cos_load.strides
        or cos_load.strides[-1] != 1
        or not sin_load.strides
        or sin_load.strides[-1] != 1
        or cos_load.source_shape is None
        or len(cos_load.source_shape) != 4
        or sin_load.source_shape is None
        or len(sin_load.source_shape) != 4
        or cos_load.source_shape[1:3] != (1, 1)
        or sin_load.source_shape[1:3] != (1, 1)
        or cos_load.source_shape[-1] != head_dim
        or sin_load.source_shape[-1] != head_dim
    ):
        return None

    dom_axes = tuple(d.axis for d in stage.iteration_domains)
    if len(dom_axes) != 4:
        return None
    b_ax, h_ax, _s_ax, d_ax = dom_axes
    if (
        x_load.source_shape[2] != 1
        or (x_load.axes[0] != b_ax and not (x_load.source_shape[0] == 1 and x_load.axes[0] == 0))
        or (x_load.axes[1] != h_ax and not (x_load.source_shape[1] == 1 and x_load.axes[1] == 0))
        or x_load.axes[3] != d_ax
        or cos_load.axes[-1] != d_ax
        or sin_load.axes[-1] != d_ax
    ):
        return None

    indices, _ = attention_bindings(program)
    bindings = {ld.value_id: indices[ld.id] for ld in program.loads if ld.id in indices}
    if cos_load.value_id not in bindings or sin_load.value_id not in bindings:
        return None
    if cos_load.id in rope_st.inputs or sin_load.id in rope_st.inputs:
        return None
    cos_bs = cos_load.strides[0] if cos_load.source_shape[0] > 1 else 0
    sin_bs = sin_load.strides[0] if sin_load.source_shape[0] > 1 else 0
    if cos_bs != sin_bs or (
        cos_bs != 0 and (cos_load.axes[0] != b_ax or sin_load.axes[0] != b_ax)
    ):
        return None

    if len(prologue.stages) == 1:
        if (
            rope_st.inputs
            or x_load.value_id not in bindings
            or not x_load.strides
            or x_load.strides[-1] != 1
        ):
            return None
        return VectorizedNormRopeSpec(
            x_idx=bindings[x_load.value_id],
            cos_idx=bindings[cos_load.value_id],
            sin_idx=bindings[sin_load.value_id],
            x_batch_stride=int(x_load.strides[0]) if x_load.source_shape[0] > 1 else 0,
            x_head_stride=int(x_load.strides[1]) if x_load.source_shape[1] > 1 else 0,
            cos_batch_stride=int(cos_bs),
            norm_info=None,
        )

    # 2-stage: stage 0 is a per-head 1-reduction norm feeding stage 1's x loads.
    x_rope_ids = {x_load.id, *(ld.id for ld in rot_affine_loads)}
    if set(rope_st.inputs) != x_rope_ids or any(v != 0 for v in rope_st.inputs.values()):
        return None
    norm_st = prologue.stages[0]
    if norm_st.inputs:
        return None
    norm_prog = norm_st.program
    if (
        len(norm_prog.reduction_axes) != 1
        or norm_prog.post is None
        or norm_prog.init is None
        or norm_prog.store.dtype != "torch.bfloat16"
    ):
        return None
    red_ax = norm_prog.reduction_axes[0]
    red_size = next(
        (d.size for d in norm_prog.iteration_domains if d.axis == red_ax),
        0,
    )
    if red_size != head_dim:
        return None
    x_norm_loads = [
        ld
        for ld in norm_prog.loads
        if ld.source_shape is not None and len(ld.source_shape) == 4
    ]
    param_loads = [
        ld
        for ld in norm_prog.loads
        if ld.source_shape is not None
        and len(ld.source_shape) == 1
        and ld.source_shape[0] == head_dim
    ]
    if not x_norm_loads or len(x_norm_loads) + len(param_loads) != len(norm_prog.loads):
        return None
    x_vids = {ld.value_id for ld in x_norm_loads}
    if len(x_vids) != 1:
        return None
    x_vid = next(iter(x_vids))
    if x_vid not in bindings:
        return None
    x0 = x_norm_loads[0]
    if (
        x0.dtype != "torch.bfloat16"
        or not x0.strides
        or x0.strides[-1] != 1
        or x0.source_shape[-1] != head_dim
    ):
        return None
    if x0.source_shape == (batch, 1, expected_heads, head_dim):
        x_bs = int(x0.strides[0]) if batch > 1 else 0
        x_hs = int(x0.strides[2]) if expected_heads > 1 else 0
    elif x0.source_shape == (batch, expected_heads, 1, head_dim):
        x_bs = int(x0.strides[0]) if batch > 1 else 0
        x_hs = int(x0.strides[1]) if expected_heads > 1 else 0
    else:
        return None
    out_dim_ax = (
        norm_prog.iteration_domains[-2].axis
        if norm_prog.iteration_domains[-1].axis == red_ax
        else norm_prog.iteration_domains[-1].axis
    )
    for ld in x_norm_loads:
        if (
            ld.axes[-1] not in (red_ax, out_dim_ax)
            or ld.source_shape != x0.source_shape
            or ld.strides != x0.strides
        ):
            return None
    param_vids = list(dict.fromkeys(ld.value_id for ld in param_loads))
    param_specs: list[tuple[int, str]] = []
    for pvid in param_vids:
        if pvid not in bindings:
            return None
        pld = next(ld for ld in param_loads if ld.value_id == pvid)
        if pld.dtype not in {"torch.bfloat16", "torch.float16", "torch.float32"} or pld.strides != (
            1,
        ):
            return None
        if any(
            ld.axes != (red_ax,) and ld.axes != (out_dim_ax,)
            for ld in param_loads
            if ld.value_id == pvid
        ):
            return None
        param_specs.append((bindings[pvid], pld.dtype))

    norm_indices = {ld.id: bindings[ld.value_id] for ld in norm_prog.loads}
    dummy_coords = {d.axis: "cutlass.Int32(0)" for d in norm_prog.iteration_domains}
    hoisted_lo: dict[str, str] = {}
    hoisted_hi: dict[str, str] = {}
    for ld in norm_prog.loads:
        if ld.value_id == x_vid:
            hoisted_lo[ld.id] = "_x_lo[_j]"
            hoisted_hi[ld.id] = "_x_hi[_j]"
        else:
            pidx = param_vids.index(ld.value_id)
            hoisted_lo[ld.id] = f"_p{pidx}_lo[_j]"
            hoisted_hi[ld.id] = f"_p{pidx}_hi[_j]"

    init_code = cast_expression(
        emit_expression(
            norm_prog.init, norm_indices, dummy_coords, norm_prog.loads, load_exprs=hoisted_lo
        ),
        "torch.float32",
    ).code
    comb_lo = cast_expression(
        emit_expression(
            norm_prog.combine, norm_indices, dummy_coords, norm_prog.loads, load_exprs=hoisted_lo
        ),
        "torch.float32",
    ).code
    post_lo = cast_expression(
        emit_expression(
            norm_prog.post, norm_indices, dummy_coords, norm_prog.loads, load_exprs=hoisted_lo
        ),
        "torch.bfloat16",
    ).code
    comb_hi = cast_expression(
        emit_expression(
            norm_prog.combine, norm_indices, dummy_coords, norm_prog.loads, load_exprs=hoisted_hi
        ),
        "torch.float32",
    ).code
    post_hi = cast_expression(
        emit_expression(
            norm_prog.post, norm_indices, dummy_coords, norm_prog.loads, load_exprs=hoisted_hi
        ),
        "torch.bfloat16",
    ).code

    return VectorizedNormRopeSpec(
        x_idx=bindings[x_vid],
        cos_idx=bindings[cos_load.value_id],
        sin_idx=bindings[sin_load.value_id],
        x_batch_stride=x_bs,
        x_head_stride=x_hs,
        cos_batch_stride=int(cos_bs),
        norm_info=(tuple(param_specs), init_code, comb_lo, comb_hi, post_lo, post_hi),
    )


def emit_subwarp_norm_rope_lines(
    spec: VectorizedNormRopeSpec,
    head_dim: int,
    b_expr: str | None,
    head_expr: str,
    d_lo_expr: str,
    d_hi_expr: str,
    indent: str,
    *,
    out_lo_var: str = "_out_lo",
    out_hi_var: str = "_out_hi",
    store_f32_to_scratch: bool = False,
) -> list[str]:
    """Emit canonical 128-bit vectorized load + [optional sub-warp norm
    reduction] + exact BF16 ``rotate_half`` RoPE.

    When ``store_f32_to_scratch=False`` (default), writes BF16 results into
    8-element rmem tensors ``(out_lo_var, out_hi_var)``. When
    ``store_f32_to_scratch=True``, stores directly to FP32 ``scratch[d_lo + _j]``
    and ``scratch[d_hi + _j]`` (used by ``fast_short`` decode Q staging).
    """
    vecs_per_half = head_dim // 16
    # Sub-warp butterfly width: 4 lanes (hd=64 -> 2,1), 8 lanes (hd=128 -> 4,2,1),
    # 16 lanes (hd=256 -> 8,4,2,1).
    bfly_offsets = tuple(
        1 << shift for shift in range(vecs_per_half.bit_length() - 2, -1, -1)
    )
    x_off = (
        f"cutlass.Int64({b_expr}) * {spec.x_batch_stride} + "
        f"cutlass.Int64({head_expr}) * {spec.x_head_stride}"
        if (b_expr is not None and spec.x_batch_stride)
        else f"cutlass.Int64({head_expr}) * {spec.x_head_stride}"
    )
    cs_off = (
        f"cutlass.Int64({b_expr}) * {spec.cos_batch_stride}"
        if (b_expr is not None and spec.cos_batch_stride)
        else "cutlass.Int64(0)"
    )
    x_iter = f"tensor_bindings[{spec.x_idx}].iterator"
    c_iter = f"tensor_bindings[{spec.cos_idx}].iterator"
    s_iter = f"tensor_bindings[{spec.sin_idx}].iterator"
    lines = [
        f"{indent}_x_off = {x_off}",
        f"{indent}_cs_off = {cs_off}",
        f"{indent}_x_lo = {gmem_vec_offset_tensor('cutlass.BFloat16', x_iter, f'_x_off + {d_lo_expr}', 8)}.load()",
        f"{indent}_x_hi = {gmem_vec_offset_tensor('cutlass.BFloat16', x_iter, f'_x_off + {d_hi_expr}', 8)}.load()",
        f"{indent}_c_lo = {gmem_vec_offset_tensor('cutlass.BFloat16', c_iter, f'_cs_off + {d_lo_expr}', 8)}.load()",
        f"{indent}_c_hi = {gmem_vec_offset_tensor('cutlass.BFloat16', c_iter, f'_cs_off + {d_hi_expr}', 8)}.load()",
        f"{indent}_s_lo = {gmem_vec_offset_tensor('cutlass.BFloat16', s_iter, f'_cs_off + {d_lo_expr}', 8)}.load()",
        f"{indent}_s_hi = {gmem_vec_offset_tensor('cutlass.BFloat16', s_iter, f'_cs_off + {d_hi_expr}', 8)}.load()",
    ]
    if not store_f32_to_scratch:
        lines.extend(
            [
                f"{indent}{out_lo_var} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)",
                f"{indent}{out_hi_var} = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)",
            ]
        )

    def _emit_rope_store(nl_expr: str, nh_expr: str) -> list[str]:
        lo_val = f"bf16_mul_add_rn({nl_expr}, _c_lo[_j].to(cutlass.Float32), -({nh_expr}), _s_lo[_j].to(cutlass.Float32))"
        hi_val = f"bf16_mul_add_rn({nh_expr}, _c_hi[_j].to(cutlass.Float32), {nl_expr}, _s_hi[_j].to(cutlass.Float32))"
        if store_f32_to_scratch:
            return [
                f"{indent}    scratch[{d_lo_expr} + _j] = {lo_val}.to(cutlass.Float32)",
                f"{indent}    scratch[{d_hi_expr} + _j] = {hi_val}.to(cutlass.Float32)",
            ]
        return [
            f"{indent}    {out_lo_var}[_j] = {lo_val}",
            f"{indent}    {out_hi_var}[_j] = {hi_val}",
        ]

    if spec.norm_info is not None:
        param_specs, init_code, comb_lo, comb_hi, post_lo, post_hi = spec.norm_info
        lines.append(f"{indent}accumulator = {init_code}")
        lines.append(f"{indent}for _j in cutlass.range_constexpr(8):")
        lines.append(f"{indent}    accumulator = {comb_lo}")
        lines.append(f"{indent}    accumulator = {comb_hi}")
        lines.extend(emit_warp_bfly_reduce("accumulator", "add", bfly_offsets, indent=indent))
        for pidx, (pslot, pdtype) in enumerate(param_specs):
            ct = cutlass_dtype(pdtype)
            p_iter = f"tensor_bindings[{pslot}].iterator"
            lines.append(
                f"{indent}_p{pidx}_lo = {gmem_vec_offset_tensor(ct, p_iter, d_lo_expr, 8)}.load()"
            )
            lines.append(
                f"{indent}_p{pidx}_hi = {gmem_vec_offset_tensor(ct, p_iter, d_hi_expr, 8)}.load()"
            )
        lines.append(f"{indent}for _j in cutlass.range_constexpr(8):")
        lines.append(f"{indent}    _nl = ({post_lo}).to(cutlass.Float32)")
        lines.append(f"{indent}    _nh = ({post_hi}).to(cutlass.Float32)")
        lines.extend(_emit_rope_store("_nl", "_nh"))
    else:
        lines.append(f"{indent}for _j in cutlass.range_constexpr(8):")
        lines.append(f"{indent}    _nl = _x_lo[_j].to(cutlass.Float32)")
        lines.append(f"{indent}    _nh = _x_hi[_j].to(cutlass.Float32)")
        lines.extend(_emit_rope_store("_nl", "_nh"))
    return lines


def emit_fast_short_rope_and_kv_scatter(
    q_spec: VectorizedNormRopeSpec,
    k_spec: VectorizedNormRopeSpec,
    *,
    head_dim: int,
    group_size: int,
    k_seq_stride: int,
    v_seq_stride: int,
    nv_idx: int,
    nv_head_stride: int,
    indent: str = "            ",
) -> str:
    """Emit the single-head B=1 ``fast_short`` Q/K RoPE + SMEM/GMEM KV scatter
    block reusing ``emit_subwarp_norm_rope_lines``."""
    d_vecs = head_dim // 8
    half_d = head_dim // 2
    vecs_per_half = half_d // 8
    inner = indent + "    "
    nv_iter = f"tensor_bindings[{nv_idx}].iterator"
    lines: list[str] = [
        f"{indent}if thread < {vecs_per_half}:",
        f"{inner}_d_lo = thread * 8",
        f"{inner}_d_hi = _d_lo + {half_d}",
        *emit_subwarp_norm_rope_lines(
            q_spec,
            head_dim,
            None,
            "_head",
            "_d_lo",
            "_d_hi",
            inner,
            store_f32_to_scratch=True,
        ),
        f"{indent}elif thread < {2 * vecs_per_half}:",
        f"{inner}_d_lo = (thread - {vecs_per_half}) * 8",
        f"{inner}_d_hi = _d_lo + {half_d}",
        *emit_subwarp_norm_rope_lines(
            k_spec,
            head_dim,
            None,
            "_kv_head",
            "_d_lo",
            "_d_hi",
            inner,
            out_lo_var="_ko_lo",
            out_hi_var="_ko_hi",
        ),
        f"{inner}{smem_vec_tensor('cutlass.BFloat16', f'_sk_base + write_pos * {head_dim * 2} + _d_lo * 2', 8)}.store(_ko_lo.load())",
        f"{inner}{smem_vec_tensor('cutlass.BFloat16', f'_sk_base + write_pos * {head_dim * 2} + _d_hi * 2', 8)}.store(_ko_hi.load())",
        f"{inner}if (_head % cutlass.Int32({group_size})) == cutlass.Int32(0):",
        f"{inner}    _kdst = _k_hist_base + cutlass.Int64(write_pos) * {k_seq_stride * 2}",
        f"{inner}    {gmem_vec_tensor('cutlass.BFloat16', '_kdst + cutlass.Int64(_d_lo * 2)', 8)}.store(_ko_lo.load())",
        f"{inner}    {gmem_vec_tensor('cutlass.BFloat16', '_kdst + cutlass.Int64(_d_hi * 2)', 8)}.store(_ko_hi.load())",
        f"{indent}elif thread < {2 * vecs_per_half + d_vecs}:",
        f"{inner}_dv = (thread - {2 * vecs_per_half}) * 8",
        f"{inner}_nv_off = cutlass.Int64(_kv_head) * {nv_head_stride}",
        f"{inner}_vv = {gmem_vec_offset_tensor('cutlass.BFloat16', nv_iter, '_nv_off + _dv', 8)}.load()",
        f"{inner}{smem_vec_tensor('cutlass.BFloat16', f'_sv_base + write_pos * {head_dim * 2} + _dv * 2', 8)}.store(_vv)",
        f"{inner}if (_head % cutlass.Int32({group_size})) == cutlass.Int32(0):",
        f"{inner}    _vdst = _v_hist_base + cutlass.Int64(write_pos) * {v_seq_stride * 2}",
        f"{inner}    {gmem_vec_tensor('cutlass.BFloat16', '_vdst + cutlass.Int64(_dv * 2)', 8)}.store(_vv)",
    ]
    return "\n".join(lines) + "\n"


def emit_vectorized_norm_rope_prepass(
    prologues: Mapping[str, Prologue],
    program: Any,
    batch: int,
    query_heads: int,
    kv_heads: int,
    group: int,
    head_dim: int,
    items: int,
    k_index: int,
    v_index: int,
    new_v_index: int | None,
    scatters: Any,
    scalar_prepass: str,
    *,
    num_threads: int = 256,
    direct_smem: bool = False,
    s_uniform: int = 1,
    tail_k_off: int = 2560,
    tail_v_off: int = 2816,
    scatter_all_splits_expr: str = "False",
) -> str:
    """Emit a 128-bit vectorized sub-warp fused ``[norm +] rotate_half RoPE``
    pre-pass + KV scatter wrapping ``scalar_prepass`` as an alignment fallback."""
    if "attention:q" not in prologues:
        return scalar_prepass
    q_spec = extract_norm_rope_spec(
        prologues["attention:q"], program, batch, query_heads, head_dim
    )
    if q_spec is None:
        return scalar_prepass
    k_spec = None
    k_st = v_st = nv_st = None
    if scatters:
        if "attention:new_k" not in prologues or new_v_index is None:
            return scalar_prepass
        k_spec = extract_norm_rope_spec(
            prologues["attention:new_k"], program, batch, kv_heads, head_dim
        )
        if k_spec is None:
            return scalar_prepass
        k_load = next(ld for ld in program.loads if ld.id == "attention:k")
        v_load = next(ld for ld in program.loads if ld.id == "attention:v")
        nv_load = next(ld for ld in program.loads if ld.id == "attention:new_v")
        if (
            len(k_load.axes) != 4
            or k_load.axes[2] != "k"
            or len(v_load.axes) != 4
            or v_load.axes[2] != "k"
            or len(nv_load.axes) != 4
            or nv_load.axes[2] != 0
        ):
            return scalar_prepass
        k_st, v_st, nv_st = tuple(k_load.strides), tuple(v_load.strides), tuple(nv_load.strides)
        if k_st[-1] != 1 or v_st[-1] != 1 or nv_st[-1] != 1:
            return scalar_prepass

    half = head_dim // 2
    vecs_per_half = half // 8
    heads_per_warp = 32 // vecs_per_half
    warps = num_threads // 32
    total_tasks = items * s_uniform
    local_expr = f"((cutlass.Int32({total_tasks}) - block + workers - cutlass.Int32(1)) // workers)"

    align_slots = [q_spec.x_idx, q_spec.cos_idx, q_spec.sin_idx]
    if q_spec.norm_info is not None:
        align_slots.extend(pslot for pslot, _ in q_spec.norm_info[0])
    if k_spec is not None:
        align_slots.extend(
            [k_spec.x_idx, k_spec.cos_idx, k_spec.sin_idx, k_index, v_index, new_v_index]
        )
        if k_spec.norm_info is not None:
            align_slots.extend(pslot for pslot, _ in k_spec.norm_info[0])
    ptr_exprs = [f"tensor_bindings[{idx}].iterator.toint()" for idx in dict.fromkeys(align_slots)]

    lines: list[str] = [
        alignment_mask_init("_rope_misaligned", ptr_exprs, indent="    ", to_int32=False).rstrip(
            "\n"
        ),
        "    if _rope_misaligned == cutlass.Int64(0):",
        f"        _sub_lane = lane % cutlass.Int32({vecs_per_half})",
        f"        _sub_head = lane // cutlass.Int32({vecs_per_half})",
        "        _d_lo = _sub_lane * cutlass.Int32(8)",
        f"        _d_hi = _d_lo + cutlass.Int32({half})",
        f"        _n_loc = {local_expr}",
        "        if _n_loc > cutlass.Int32(0):",
        f"            _q_total = _n_loc * cutlass.Int32({group})",
        f"            _q_warps = (_q_total + cutlass.Int32({heads_per_warp - 1})) // cutlass.Int32({heads_per_warp})",
        f"            for _qw in cutlass.range(warp, _q_warps, {warps}, unroll=1):",
        f"                _qh_slot = _qw * cutlass.Int32({heads_per_warp}) + _sub_head",
        "                _q_valid = _qh_slot < _q_total",
        "                _q_eff = _qh_slot if _q_valid else cutlass.Int32(0)",
        f"                _q_loc = _q_eff // cutlass.Int32({group})",
        f"                _gq_r = _q_eff - _q_loc * cutlass.Int32({group})",
        "                _q_task = block + _q_loc * workers",
        (
            f"                _q_item = _q_task // cutlass.Int32({s_uniform})"
            if s_uniform > 1
            else "                _q_item = _q_task"
        ),
        f"                _qb = _q_item // cutlass.Int32({kv_heads})",
        f"                _qhead = (_q_item - _qb * cutlass.Int32({kv_heads})) * cutlass.Int32({group}) + _gq_r",
        *emit_subwarp_norm_rope_lines(
            q_spec, head_dim, "_qb", "_qhead", "_d_lo", "_d_hi", "                "
        ),
        "                if _q_valid:",
        *(
            [
                f"                    {smem_vec_tensor('cutlass.BFloat16', f'_sq_base + (_gq_r * cutlass.Int32({head_dim}) + _d_lo) * cutlass.Int32(2)', 8)}.store(_out_lo.load())",
                f"                    {smem_vec_tensor('cutlass.BFloat16', f'_sq_base + (_gq_r * cutlass.Int32({head_dim}) + _d_hi) * cutlass.Int32(2)', 8)}.store(_out_hi.load())",
            ]
            if direct_smem
            else (
                [
                    f"                    _qr_off = cutlass.Int64(_q_task) * {group * head_dim} + cutlass.Int64(_gq_r) * {head_dim}",
                    f"                    {gmem_vec_offset_tensor('cutlass.BFloat16', 'query_rows.iterator', '_qr_off + _d_lo', 8)}.store(_out_lo.load())",
                    f"                    {gmem_vec_offset_tensor('cutlass.BFloat16', 'query_rows.iterator', '_qr_off + _d_hi', 8)}.store(_out_hi.load())",
                ]
                if s_uniform > 1
                else [
                    f"                    _qr_off = cutlass.Int64(_qb) * {query_heads * head_dim} + cutlass.Int64(_qhead) * {head_dim}",
                    f"                    {gmem_vec_offset_tensor('cutlass.BFloat16', 'query_rows.iterator', '_qr_off + _d_lo', 8)}.store(_out_lo.load())",
                    f"                    {gmem_vec_offset_tensor('cutlass.BFloat16', 'query_rows.iterator', '_qr_off + _d_hi', 8)}.store(_out_hi.load())",
                ]
            )
        ),
    ]

    if k_spec is not None:
        assert (
            k_st is not None
            and v_st is not None
            and nv_st is not None
            and new_v_index is not None
        )
        split_scatter_cond = (
            f"({scatter_all_splits_expr})"
            if (s_uniform > 1 and scatter_all_splits_expr != "False")
            else (
                f"((_k_task % cutlass.Int32({s_uniform})) == cutlass.Int32(0))"
                if s_uniform > 1
                else "True"
            )
        )
        k_iter = f"tensor_bindings[{k_index}].iterator"
        v_iter = f"tensor_bindings[{v_index}].iterator"
        nv_iter = f"tensor_bindings[{new_v_index}].iterator"
        lines.extend(
            [
                f"            _k_warps = (_n_loc + cutlass.Int32({heads_per_warp - 1})) // cutlass.Int32({heads_per_warp})",
                (
                    f"            _k_warp_id = warp - cutlass.Int32(1) if warp > cutlass.Int32(0) else cutlass.Int32({warps - 1})"
                    if warps >= 2
                    else "            _k_warp_id = warp"
                ),
                f"            for _kw in cutlass.range(_k_warp_id, _k_warps, {warps}, unroll=1):",
                f"                _k_loc = _kw * cutlass.Int32({heads_per_warp}) + _sub_head",
                "                _k_in = _k_loc < _n_loc",
                "                _k_eff = _k_loc if _k_in else cutlass.Int32(0)",
                "                _k_task = block + _k_eff * workers",
                f"                _k_valid = _k_in and {split_scatter_cond}",
                (
                    f"                _k_item = _k_task // cutlass.Int32({s_uniform})"
                    if s_uniform > 1
                    else "                _k_item = _k_task"
                ),
                f"                _kb = _k_item // cutlass.Int32({kv_heads})",
                f"                _kh = _k_item - _kb * cutlass.Int32({kv_heads})",
                *emit_subwarp_norm_rope_lines(
                    k_spec, head_dim, "_kb", "_kh", "_d_lo", "_d_hi", "                "
                ),
                "                if _k_valid:",
                f"                    _kdst = cutlass.Int64(_kb) * {k_st[0]} + cutlass.Int64(_kh) * {k_st[1]} + cutlass.Int64(write_pos) * {k_st[2]}",
                f"                    {gmem_vec_offset_tensor('cutlass.BFloat16', k_iter, '_kdst + _d_lo', 8)}.store(_out_lo.load())",
                f"                    {gmem_vec_offset_tensor('cutlass.BFloat16', k_iter, '_kdst + _d_hi', 8)}.store(_out_hi.load())",
                f"                    _nv_off = cutlass.Int64(_kb) * {nv_st[0]} + cutlass.Int64(_kh) * {nv_st[1]}",
                f"                    _vdst = cutlass.Int64(_kb) * {v_st[0]} + cutlass.Int64(_kh) * {v_st[1]} + cutlass.Int64(write_pos) * {v_st[2]}",
                f"                    _vv_lo = {gmem_vec_offset_tensor('cutlass.BFloat16', nv_iter, '_nv_off + _d_lo', 8)}.load()",
                f"                    _vv_hi = {gmem_vec_offset_tensor('cutlass.BFloat16', nv_iter, '_nv_off + _d_hi', 8)}.load()",
                f"                    {gmem_vec_offset_tensor('cutlass.BFloat16', v_iter, '_vdst + _d_lo', 8)}.store(_vv_lo)",
                f"                    {gmem_vec_offset_tensor('cutlass.BFloat16', v_iter, '_vdst + _d_hi', 8)}.store(_vv_hi)",
                *(
                    [
                        f"                    {smem_vec_tensor('cutlass.BFloat16', f'_sq_base + cutlass.Int32({tail_k_off}) + _d_lo * cutlass.Int32(2)', 8)}.store(_out_lo.load())",
                        f"                    {smem_vec_tensor('cutlass.BFloat16', f'_sq_base + cutlass.Int32({tail_k_off}) + _d_hi * cutlass.Int32(2)', 8)}.store(_out_hi.load())",
                        f"                    {smem_vec_tensor('cutlass.BFloat16', f'_sq_base + cutlass.Int32({tail_v_off}) + _d_lo * cutlass.Int32(2)', 8)}.store(_vv_lo)",
                        f"                    {smem_vec_tensor('cutlass.BFloat16', f'_sq_base + cutlass.Int32({tail_v_off}) + _d_hi * cutlass.Int32(2)', 8)}.store(_vv_hi)",
                    ]
                    if direct_smem
                    else []
                ),
            ]
        )

    lines.append("    else:")
    lines.append(textwrap.indent(scalar_prepass, "    ").rstrip("\n"))
    return "\n".join(lines) + "\n"


__all__ = [
    "VectorizedNormRopeSpec",
    "emit_fast_short_rope_and_kv_scatter",
    "emit_subwarp_norm_rope_lines",
    "emit_vectorized_norm_rope_prepass",
    "extract_norm_rope_spec",
]
