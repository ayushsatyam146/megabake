"""Algebraic-IR-to-CuTe-DSL device microkernel emitter for MegaBake v2 (TD-VM).

Compiles any ``TensorProgram`` (``elementwise``, ``gather``, ``copy``, non-contiguous
``view``, ``reduction``) and ``Attention`` decode prologue directly into compact
``@cute.jit`` device functions that operate on ``addrs[slot]`` (``Int64`` device
pointers) inside the single persistent ``megabake_cute_td_vm_kernel``.
"""

from __future__ import annotations

import hashlib
from math import prod
from typing import Any

from ...ir import (
    Accumulator,
    AxisAffine,
    AxisIndex,
    AxisTerm,
    Binary,
    Cast,
    Constant,
    DataIndex,
    ExprIndex,
    IndexedLoad,
    Load,
    ScalarExpression,
    TensorProgram,
    Unary,
    Where,
)
from ...ops.attention import Attention, Prologue, absorbed_kv_scatters

DTYPE_TO_CUTE: dict[str, str] = {
    "torch.bfloat16": "BFloat16",
    "torch.float16": "Float16",
    "torch.float32": "Float32",
    "torch.float64": "Float32",
    "torch.int32": "Int32",
    "torch.int64": "Int64",
    "torch.bool": "Boolean",
    "torch.uint8": "Uint8",
}

DTYPE_ELEM_BYTES: dict[str, int] = {
    "torch.bfloat16": 2,
    "torch.float16": 2,
    "torch.float32": 4,
    "torch.float64": 8,
    "torch.int32": 4,
    "torch.int64": 8,
    "torch.bool": 1,
    "torch.uint8": 1,
}


def cute_type(dtype: str) -> str:
    return DTYPE_TO_CUTE.get(dtype, "Float32")


def elem_bytes(dtype: str) -> int:
    return DTYPE_ELEM_BYTES.get(dtype, 2)


def is_zero_copy_view(
    reg: Any,
    gemm_weight_values: set[str],
) -> bool:
    """True when a ``view`` region is a true zero-copy alias (same memory layout
    or a 2D weight transpose consumed directly by swapAB ``QuackGemmSm90``)."""
    prog = reg.program
    if prog.family != "view" or prog.store is None or len(prog.loads) != 1:
        return False
    load = prog.loads[0]
    store = prog.store
    out_id = reg.outputs[0] if reg.outputs else store.value_id
    # 2D weight transpose consumed by QuackGemmSm90 (which expects (M, K) = W^T^T = W).
    if out_id in gemm_weight_values and len(store.shape) == 2:
        return True
    # Must preserve total element count.
    if load.source_shape is not None and prod(int(d) for d in load.source_shape) != prod(int(d) for d in store.shape):
        return False
    # Check that flat index maps identically: every non-unit dimension has
    # zero offset and matching contiguous stride.
    dom_sizes = {d.axis: int(d.size) for d in prog.iteration_domains}
    # Compute expected output flat strides for each output axis.
    out_axes = [d.axis for d in prog.iteration_domains if d.axis not in prog.reduction_axes]
    expected_stride: dict[str, int] = {}
    s = 1
    for ax in reversed(out_axes):
        expected_stride[ax] = s
        s *= max(1, dom_sizes.get(ax, 1))
    # Verify total linear offset from load.axes & load.strides equals sum(ax * expected_stride[ax]).
    actual_stride: dict[str, int] = {}
    for ax_expr, st in zip(load.axes, load.strides):
        st_i = int(st)
        if isinstance(ax_expr, str):
            if dom_sizes.get(ax_expr, 1) > 1:
                actual_stride[ax_expr] = actual_stride.get(ax_expr, 0) + st_i
        elif isinstance(ax_expr, AxisAffine):
            if ax_expr.offset != 0:
                return False
            for term in ax_expr.terms:
                if term.divisor != 1 or term.modulus != 0:
                    return False
                if dom_sizes.get(term.axis, 1) > 1:
                    actual_stride[term.axis] = actual_stride.get(term.axis, 0) + st_i * term.scale
        else:
            return False
    for ax in out_axes:
        if dom_sizes.get(ax, 1) > 1 and actual_stride.get(ax, -1) != expected_stride[ax]:
            return False
    return True


def _emit_axis_expr(
    ax_expr: Any,
    axis_vars: dict[str, str],
    load_map: dict[str, IndexedLoad],
    slot_exprs: dict[str, str],
) -> str:
    if isinstance(ax_expr, str):
        return axis_vars.get(ax_expr, "Int32(0)")
    if isinstance(ax_expr, int):
        return f"Int32({ax_expr})"
    if isinstance(ax_expr, AxisAffine):
        parts: list[str] = []
        for t in ax_expr.terms:
            v = axis_vars.get(t.axis, "Int32(0)")
            if t.divisor != 1:
                v = f"({v} // Int32({t.divisor}))"
            if t.modulus != 0:
                v = f"({v} % Int32({t.modulus}))"
            if t.scale != 1:
                v = f"({v} * Int32({t.scale}))"
            parts.append(v)
        if ax_expr.offset != 0 or not parts:
            parts.append(f"Int32({ax_expr.offset})")
        return "(" + " + ".join(parts) + ")"
    if isinstance(ax_expr, DataIndex):
        idx_load = load_map[ax_expr.load_id]
        return f"({_emit_indexed_load(idx_load, axis_vars, load_map, slot_exprs)}).to(Int64)"
    if isinstance(ax_expr, ExprIndex):
        return f"({_emit_expr(ax_expr.expr, axis_vars, load_map, slot_exprs)}).to(Int64)"
    return "Int32(0)"


def _emit_flat_offset(
    axes: tuple[Any, ...],
    strides: tuple[int, ...],
    axis_vars: dict[str, str],
    load_map: dict[str, IndexedLoad],
    slot_exprs: dict[str, str],
) -> str:
    terms: list[str] = []
    for ax_expr, st in zip(axes, strides):
        st_i = int(st)
        if st_i == 0:
            continue
        coord = _emit_axis_expr(ax_expr, axis_vars, load_map, slot_exprs)
        if st_i == 1:
            terms.append(f"Int64({coord})")
        else:
            terms.append(f"(Int64({coord}) * Int64({st_i}))")
    return " + ".join(terms) if terms else "Int64(0)"


def _emit_indexed_load(
    load: IndexedLoad,
    axis_vars: dict[str, str],
    load_map: dict[str, IndexedLoad],
    slot_exprs: dict[str, str],
    base_offset_elems: int = 0,
) -> str:
    ct = cute_type(load.dtype)
    eb = elem_bytes(load.dtype)
    off = _emit_flat_offset(load.axes, load.strides, axis_vars, load_map, slot_exprs)
    if base_offset_elems != 0:
        off = f"({off} + Int64({base_offset_elems}))"
    addr = slot_exprs[load.value_id]
    ptr_ct = "Uint8" if ct == "Boolean" else ct
    raw = (
        f"cute.make_tensor("
        f"cute.make_ptr({ptr_ct}, {addr} + ({off}) * Int64({eb}), cute.AddressSpace.gmem, assumed_align={eb}), "
        f"cute.make_layout(1))[0]"
    )
    return f"({raw} != Uint8(0))" if ct == "Boolean" else raw


def _emit_expr(
    expr: ScalarExpression,
    axis_vars: dict[str, str],
    load_map: dict[str, IndexedLoad],
    slot_exprs: dict[str, str],
    acc_name: str = "acc",
) -> str:
    if isinstance(expr, Constant):
        ct = cute_type(expr.dtype)
        if ct == "Boolean":
            return f"Boolean({bool(expr.value)!r})"
        if ct in ("Int32", "Int64"):
            return f"{ct}({int(expr.value)})"
        v = float(expr.value)
        if v == float("inf"):
            return f"{ct}(3.4028235e38)"
        if v == float("-inf"):
            return f"{ct}(-3.4028235e38)"
        return f"{ct}({v!r})"
    if isinstance(expr, AxisIndex):
        v = axis_vars.get(expr.axis, "Int32(0)")
        ct = cute_type(expr.dtype)
        if expr.start != 0 or expr.step != 1:
            v = f"(Int32({expr.start}) + ({v}) * Int32({expr.step}))"
        return f"({v}).to({ct})" if ct != "Int32" else v
    if isinstance(expr, Accumulator):
        return acc_name if expr.index == 0 else f"{acc_name}_{expr.index}"
    if isinstance(expr, Load):
        return _emit_indexed_load(load_map[expr.load_id], axis_vars, load_map, slot_exprs)
    if isinstance(expr, Cast):
        inner = _emit_expr(expr.operand, axis_vars, load_map, slot_exprs, acc_name)
        ct = cute_type(expr.dtype)
        return f"({inner}).to({ct})"
    if isinstance(expr, Unary):
        x = _emit_expr(expr.operand, axis_vars, load_map, slot_exprs, acc_name)
        op = expr.operator
        if op == "neg":
            return f"(-({x}))"
        if op == "abs":
            return f"cute.abs({x})"
        if op == "exp":
            return f"cute.math.exp(({x}).to(Float32), fastmath=True)"
        if op == "log":
            return f"cute.math.log(({x}).to(Float32), fastmath=True)"
        if op == "sqrt":
            return f"cute.math.sqrt(({x}).to(Float32), fastmath=True)"
        if op == "rsqrt":
            return f"cute.math.rsqrt(({x}).to(Float32), fastmath=True)"
        if op == "sin":
            return f"cute.math.sin(({x}).to(Float32), fastmath=True)"
        if op == "cos":
            return f"cute.math.cos(({x}).to(Float32), fastmath=True)"
        if op == "tanh":
            return f"cute.math.tanh(({x}).to(Float32), fastmath=True)"
        if op == "sigmoid":
            return f"(Float32(1.0) / (Float32(1.0) + cute.math.exp(-({x}).to(Float32), fastmath=True)))"
        if op == "silu":
            return f"(({x}).to(Float32) / (Float32(1.0) + cute.math.exp(-({x}).to(Float32), fastmath=True)))"
        if op == "reciprocal":
            return f"(Float32(1.0) / ({x}).to(Float32))"
        if op == "logical_not":
            return f"(~({x}))"
        return x
    if isinstance(expr, Binary):
        a = _emit_expr(expr.lhs, axis_vars, load_map, slot_exprs, acc_name)
        b = _emit_expr(expr.rhs, axis_vars, load_map, slot_exprs, acc_name)
        op = expr.operator
        ct = cute_type(expr.dtype)
        if op == "add":
            return f"(({a}) + ({b}))"
        if op == "sub":
            return f"(({a}) - ({b}))"
        if op == "mul":
            return f"(({a}) * ({b}))"
        if op == "div":
            if ct in ("Int32", "Int64"):
                return f"(({a}) // ({b}))"
            return f"(({a}).to(Float32) / ({b}).to(Float32))"
        if op == "floordiv":
            return f"(({a}) // ({b}))"
        if op == "mod":
            return f"(({a}) % ({b}))"
        if op == "maximum":
            return f"cute.arch.fmax(({a}).to(Float32), ({b}).to(Float32), nan=True)"
        if op == "minimum":
            return f"cute.arch.fmin(({a}).to(Float32), ({b}).to(Float32), nan=True)"
        if op == "pow":
            if isinstance(expr.rhs, Constant) and float(expr.rhs.value) == 2.0:
                return f"(({a}).to(Float32) * ({a}).to(Float32))"
            if isinstance(expr.rhs, Constant) and float(expr.rhs.value) == 3.0:
                return f"(({a}).to(Float32) * ({a}).to(Float32) * ({a}).to(Float32))"
            return f"cute.math.exp(({b}).to(Float32) * cute.math.log(cute.abs(({a}).to(Float32)), fastmath=True), fastmath=True)"
        if op == "eq":
            return f"(({a}) == ({b}))"
        if op == "ne":
            return f"(({a}) != ({b}))"
        if op == "lt":
            return f"(({a}) < ({b}))"
        if op == "le":
            return f"(({a}) <= ({b}))"
        if op == "gt":
            return f"(({a}) > ({b}))"
        if op == "ge":
            return f"(({a}) >= ({b}))"
        if op == "logical_and":
            return f"(({a}) & ({b}))"
        if op == "logical_or":
            return f"(({a}) | ({b}))"
        return f"(({a}) + ({b}))"
    if isinstance(expr, Where):
        c = _emit_expr(expr.condition, axis_vars, load_map, slot_exprs, acc_name)
        t = _emit_expr(expr.true_value, axis_vars, load_map, slot_exprs, acc_name)
        f = _emit_expr(expr.false_value, axis_vars, load_map, slot_exprs, acc_name)
        return f"(({t}) if ({c}) else ({f}))"
    return "Float32(0.0)"


def _row_major_decode(domains: list[tuple[str, int]], flat_var: str, indent: str) -> list[str]:
    lines: list[str] = []
    rem = flat_var
    for idx, (ax, sz) in enumerate(domains):
        stride = prod(s for _, s in domains[idx + 1 :]) if idx + 1 < len(domains) else 1
        if sz <= 1:
            lines.append(f"{indent}{ax} = Int32(0)")
        elif stride == 1:
            lines.append(f"{indent}{ax} = {rem}")
        else:
            lines.append(f"{indent}{ax} = {rem} // Int32({stride})")
            lines.append(f"{indent}_rem_{idx} = {rem} - {ax} * Int32({stride})")
            rem = f"_rem_{idx}"
    return lines


def program_structural_key(program: TensorProgram, kind: str) -> str:
    """Value-ID-agnostic structural signature so identical layers share 1 function."""
    val_to_idx: dict[str, int] = {}
    for ld in program.loads:
        if ld.value_id not in val_to_idx:
            val_to_idx[ld.value_id] = len(val_to_idx)
    store = program.store
    sig = (
        kind,
        tuple((d.axis, int(d.size)) for d in program.iteration_domains),
        tuple(program.reduction_axes),
        program.accumulator_dtype,
        tuple(
            (ld.id, val_to_idx[ld.value_id], ld.axes, tuple(int(s) for s in ld.strides), ld.dtype)
            for ld in program.loads
        ),
        (
            tuple(int(s) for s in store.shape),
            tuple(int(s) for s in store.strides),
            store.dtype,
            store.axes,
        )
        if store is not None
        else None,
        repr(program.init),
        repr(program.combine),
        repr(program.post),
    )
    return hashlib.sha1(repr(sig).encode()).hexdigest()[:12]


def ordered_program_inputs(program: TensorProgram) -> tuple[str, ...]:
    """Deduplicated input value IDs in deterministic load order."""
    return tuple(dict.fromkeys(ld.value_id for ld in program.loads))


def emit_map_fn(fn_name: str, program: TensorProgram, threads: int = 256) -> tuple[str, int]:
    """Emit a ``@cute.jit`` map/gather/copy/view function. Returns ``(source, num_inputs)``."""
    assert program.store is not None
    inputs = ordered_program_inputs(program)
    slot_exprs = {vid: f"addrs[op_table[idx, {2 + i}]]" for i, vid in enumerate(inputs)}
    load_map = {ld.id: ld for ld in program.loads}

    out_domains = [
        (d.axis, int(d.size))
        for d in program.iteration_domains
        if d.axis not in program.reduction_axes
    ]
    total_elems = prod(sz for _, sz in out_domains) if out_domains else 1
    axis_vars = {ax: f"ax_{i}" for i, (ax, _) in enumerate(out_domains)}
    named_domains = [(axis_vars[ax], sz) for ax, sz in out_domains]

    decode_lines = _row_major_decode(named_domains, "flat", "        ")
    val_expr = _emit_expr(program.combine, axis_vars, load_map, slot_exprs)

    out_ct = cute_type(program.store.dtype)
    out_ptr_ct = "Uint8" if out_ct == "Boolean" else out_ct
    out_eb = elem_bytes(program.store.dtype)
    if program.store.axes is not None:
        out_off = _emit_flat_offset(
            program.store.axes, program.store.strides, axis_vars, load_map, slot_exprs
        )
    else:
        out_axes = tuple(ax for ax, _ in out_domains)
        out_off = _emit_flat_offset(
            out_axes, program.store.strides, axis_vars, load_map, slot_exprs
        )

    store_val = f"(Uint8(1) if ({val_expr}) else Uint8(0))" if out_ct == "Boolean" else f"({val_expr}).to({out_ct})"
    src = f"""@cute.jit
def {fn_name}(
    addrs: cute.Tensor,
    op_table: cute.Tensor,
    idx: Int32,
    block: Int32,
    thread: Int32,
    workers: Int32,
):
    out_addr = addrs[op_table[idx, 1]]
    for flat in cutlass.range(block * Int32({threads}) + thread, Int32({total_elems}), workers * Int32({threads}), unroll=1):
{chr(10).join(decode_lines)}
        _val = {store_val}
        _out_off = {out_off}
        cute.make_tensor(
            cute.make_ptr({out_ptr_ct}, out_addr + _out_off * Int64({out_eb}), cute.AddressSpace.gmem, assumed_align={out_eb}),
            cute.make_layout(1),
        )[0] = _val
"""
    return src, len(inputs)


def _referenced_axes(expr: ScalarExpression | None, load_map: dict[str, IndexedLoad]) -> set[str]:
    axes: set[str] = set()
    if expr is None:
        return axes
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, AxisIndex):
            axes.add(node.axis)
        elif isinstance(node, Load):
            ld = load_map.get(node.load_id)
            if ld is not None:
                for ax in ld.axes:
                    if isinstance(ax, str):
                        axes.add(ax)
                    elif isinstance(ax, AxisAffine):
                        for t in ax.terms:
                            axes.add(t.axis)
        elif isinstance(node, (Unary, Cast)):
            stack.append(node.operand)
        elif isinstance(node, Binary):
            stack.append(node.lhs)
            stack.append(node.rhs)
        elif isinstance(node, Where):
            stack.extend((node.condition, node.true_value, node.false_value))
    return axes


def emit_reduction_fn(fn_name: str, program: TensorProgram, threads: int = 256) -> tuple[str, int]:
    """Emit a ``@cute.jit`` warp+SMEM reduction function (handles RMSNorm, LayerNorm, sum, max)."""
    assert program.store is not None
    inputs = ordered_program_inputs(program)
    slot_exprs = {vid: f"addrs[op_table[idx, {2 + i}]]" for i, vid in enumerate(inputs)}
    load_map = {ld.id: ld for ld in program.loads}
    warps = threads // 32

    out_domains = [
        (d.axis, int(d.size))
        for d in program.iteration_domains
        if d.axis not in program.reduction_axes
    ]
    red_domain = next(d for d in program.iteration_domains if d.axis in program.reduction_axes)
    red_size = int(red_domain.size)

    # Split output domains into row_domains (reduced together) and post_domains (e.g. hidden_dim in RMSNorm).
    red_ref = _referenced_axes(program.combine, load_map) | _referenced_axes(program.init, load_map)
    row_domains = [(ax, sz) for ax, sz in out_domains if ax in red_ref]
    post_domains = [(ax, sz) for ax, sz in out_domains if ax not in red_ref]

    axis_vars = {ax: f"ax_{i}" for i, (ax, _) in enumerate(out_domains)}
    axis_vars[red_domain.axis] = "r_idx"

    row_count = prod(sz for _, sz in row_domains) if row_domains else 1
    post_count = prod(sz for _, sz in post_domains) if post_domains else 1

    row_decode = _row_major_decode([(axis_vars[ax], sz) for ax, sz in row_domains], "row", "        ")
    post_decode = _row_major_decode([(axis_vars[ax], sz) for ax, sz in post_domains], "p_idx", "            ")

    acc_ct = cute_type(program.accumulator_dtype or "torch.float32")
    init_expr = _emit_expr(program.init, axis_vars, load_map, slot_exprs) if program.init is not None else f"{acc_ct}(0.0)"
    comb_expr = _emit_expr(program.combine, axis_vars, load_map, slot_exprs, acc_name="acc")
    post_expr = _emit_expr(program.post, axis_vars, load_map, slot_exprs, acc_name="acc") if program.post is not None else "acc"

    is_max = isinstance(program.combine, Binary) and program.combine.operator == "maximum"
    warp_red = (
        "cute.arch.warp_reduction(acc, lambda l, r: cute.arch.fmax(l, r, nan=True))"
        if is_max
        else "cute.arch.warp_reduction_sum(acc)"
    )
    merge_op = (
        "acc = cute.arch.fmax(acc, smem_red[w], nan=True)"
        if is_max
        else "acc = acc + smem_red[w]"
    )

    out_ct = cute_type(program.store.dtype)
    out_eb = elem_bytes(program.store.dtype)
    out_axes = tuple(ax for ax, _ in out_domains)
    out_off = _emit_flat_offset(out_axes, program.store.strides, axis_vars, load_map, slot_exprs)

    if post_domains:
        post_block = f"""        for p_idx in cutlass.range(thread, Int32({post_count}), Int32({threads}), unroll=1):
{chr(10).join(post_decode)}
            _out_val = ({post_expr}).to({out_ct})
            _out_off = {out_off}
            cute.make_tensor(
                cute.make_ptr({out_ct}, out_addr + _out_off * Int64({out_eb}), cute.AddressSpace.gmem, assumed_align={out_eb}),
                cute.make_layout(1),
            )[0] = _out_val"""
    else:
        post_block = f"""        if thread == Int32(0):
            _out_val = ({post_expr}).to({out_ct})
            _out_off = {out_off}
            cute.make_tensor(
                cute.make_ptr({out_ct}, out_addr + _out_off * Int64({out_eb}), cute.AddressSpace.gmem, assumed_align={out_eb}),
                cute.make_layout(1),
            )[0] = _out_val"""

    src = f"""@cute.jit
def {fn_name}(
    addrs: cute.Tensor,
    op_table: cute.Tensor,
    idx: Int32,
    storage,
    block: Int32,
    thread: Int32,
    workers: Int32,
):
    out_addr = addrs[op_table[idx, 1]]
    warp = thread // Int32(32)
    lane = thread & Int32(31)
    smem_red = cute.make_tensor(
        cute.recast_ptr(storage.data.data_ptr(), dtype={acc_ct}),
        cute.make_layout({warps}),
    )
    for row in cutlass.range(block, Int32({row_count}), workers, unroll=1):
{chr(10).join(row_decode)}
        acc = ({init_expr}).to({acc_ct})
        for r_idx in cutlass.range(thread, Int32({red_size}), Int32({threads}), unroll=1):
            acc = ({comb_expr}).to({acc_ct})
        wp = {warp_red}
        if lane == Int32(0):
            smem_red[warp] = wp
        cute.arch.sync_threads()
        acc = ({init_expr}).to({acc_ct})
        for w in cutlass.range_constexpr({warps}):
            {merge_op}
{post_block}
        cute.arch.sync_threads()
"""
    return src, len(inputs)


def _emit_attn_load_offset(
    ld: IndexedLoad,
    b_var: str,
    h_var: str,
    d_var: str,
) -> str:
    """Compute flat element offset for a 4D attention operand (BHSD or BSHD) at (b, h, 0, d)."""
    axes = ld.axes
    strides = ld.strides
    coords: list[str] = []
    for i, ax in enumerate(axes):
        if i == 0:
            coords.append(b_var)
        elif ax == "d" or i == len(axes) - 1:
            coords.append(d_var)
        elif ax == "s" or isinstance(ax, int) or (
            isinstance(ax, AxisAffine) and not ax.terms and ax.offset == 0
        ) or (ld.source_shape is not None and i < len(ld.source_shape) and int(ld.source_shape[i]) == 1):
            coords.append("Int32(0)")
        else:
            coords.append(h_var)
    terms: list[str] = []
    for c, st in zip(coords, strides):
        st_i = int(st)
        if st_i == 0 or c == "Int32(0)":
            continue
        if st_i == 1:
            terms.append(f"Int64({c})")
        else:
            terms.append(f"(Int64({c}) * Int64({st_i}))")
    return " + ".join(terms) if terms else "Int64(0)"


def _emit_prologue_expr(
    prologue: Prologue,
    program: TensorProgram,
    slot_exprs: dict[str, str],
    b_var: str,
    h_var: str,
    d_var: str,
) -> str:
    """Evaluate a pure-elementwise attention prologue (e.g. RoPE) at (b, h, 0, d)."""
    op = prologue.operand

    def eval_stage(stage_idx: int, flat_elem_expr: str) -> str:
        stage = prologue.stages[stage_idx]
        sp = stage.program
        assert sp.store is not None
        out_doms = [(d.axis, int(d.size)) for d in sp.iteration_domains if d.axis not in sp.reduction_axes]
        # Decompose flat_elem_expr into stage output axes
        stage_axis_vars: dict[str, str] = {}
        rem = flat_elem_expr
        for i, (ax, sz) in enumerate(out_doms):
            st = prod(s for _, s in out_doms[i + 1 :]) if i + 1 < len(out_doms) else 1
            if sz <= 1:
                stage_axis_vars[ax] = "Int32(0)"
            elif st == 1:
                stage_axis_vars[ax] = rem
            else:
                stage_axis_vars[ax] = f"(({rem}) // Int32({st}))"
                rem = f"(({rem}) % Int32({st}))"

        sp_load_map = {ld.id: ld for ld in sp.loads}

        def eval_expr(expr: ScalarExpression) -> str:
            if isinstance(expr, Load):
                if expr.load_id in stage.inputs:
                    src_idx = stage.inputs[expr.load_id]
                    ld = sp_load_map[expr.load_id]
                    off = _emit_flat_offset(ld.axes, ld.strides, stage_axis_vars, sp_load_map, slot_exprs)
                    extra = stage.offsets.get(expr.load_id, 0)
                    if extra != 0:
                        off = f"(({off}) + Int64({extra}))"
                    return eval_stage(src_idx, f"({off}).to(Int32)")
                return _emit_indexed_load(sp_load_map[expr.load_id], stage_axis_vars, sp_load_map, slot_exprs)
            if isinstance(expr, Constant):
                return _emit_expr(expr, stage_axis_vars, sp_load_map, slot_exprs)
            if isinstance(expr, AxisIndex):
                return _emit_expr(expr, stage_axis_vars, sp_load_map, slot_exprs)
            if isinstance(expr, Cast):
                return f"({eval_expr(expr.operand)}).to({cute_type(expr.dtype)})"
            if isinstance(expr, Unary):
                x = eval_expr(expr.operand)
                op_u = expr.operator
                if op_u == "neg":
                    return f"(-({x}))"
                if op_u == "abs":
                    return f"cute.abs({x})"
                if op_u == "sin":
                    return f"cute.math.sin(({x}).to(Float32), fastmath=True)"
                if op_u == "cos":
                    return f"cute.math.cos(({x}).to(Float32), fastmath=True)"
                if op_u == "exp":
                    return f"cute.math.exp(({x}).to(Float32), fastmath=True)"
                if op_u == "rsqrt":
                    return f"cute.math.rsqrt(({x}).to(Float32), fastmath=True)"
                if op_u == "logical_not":
                    return f"(~({x}))"
                return x
            if isinstance(expr, Binary):
                a = eval_expr(expr.lhs)
                b = eval_expr(expr.rhs)
                op_b = expr.operator
                ops = {
                    "add": "+",
                    "sub": "-",
                    "mul": "*",
                    "floordiv": "//",
                    "mod": "%",
                    "eq": "==",
                    "ne": "!=",
                    "lt": "<",
                    "le": "<=",
                    "gt": ">",
                    "ge": ">=",
                    "logical_and": "&",
                    "logical_or": "|",
                }
                if op_b in ops:
                    return f"(({a}) {ops[op_b]} ({b}))"
                if op_b == "div":
                    return f"(({a}).to(Float32) / ({b}).to(Float32))"
                if op_b == "pow":
                    if isinstance(expr.rhs, Constant) and float(expr.rhs.value) == 2.0:
                        return f"(({a}).to(Float32) * ({a}).to(Float32))"
                    return f"cute.math.exp(({b}).to(Float32) * cute.math.log(cute.abs(({a}).to(Float32)), fastmath=True), fastmath=True)"
                if op_b == "maximum":
                    return f"cute.arch.fmax(({a}).to(Float32), ({b}).to(Float32), nan=True)"
                if op_b == "minimum":
                    return f"cute.arch.fmin(({a}).to(Float32), ({b}).to(Float32), nan=True)"
                return f"(({a}) + ({b}))"
            if isinstance(expr, Where):
                c = eval_expr(expr.condition)
                t = eval_expr(expr.true_value)
                f = eval_expr(expr.false_value)
                return f"(({t}) if ({c}) else ({f}))"
            return "Float32(0.0)"

        return f"({eval_expr(sp.combine)}).to({cute_type(sp.store.dtype)})"

    # Compute operand flat index from (b, h, 0, d)
    op_off = _emit_attn_load_offset(op, b_var, h_var, d_var)
    if prologue.offset != 0:
        op_off = f"(({op_off}) + Int64({prologue.offset}))"
    return eval_stage(len(prologue.stages) - 1, f"({op_off}).to(Int32)")


def emit_flash_decode_fn(
    fn_name: str,
    flash_sym: str,
    region: Any,
    workers: int,
    shared_capacity: int,
) -> tuple[str, dict[str, Any]]:
    """Emit a ``@cute.jit`` attention decode function combining RoPE prepass,
    absorbed StaticCache K/V scatter, and upstream ``FlashDecodeSm90.phase``."""
    prog: TensorProgram = region.program
    attn: Attention = region.semantics
    g = attn.grouping
    batch, q_heads, kv_heads, head_dim = g.batch, g.query_heads, g.kv_heads, g.head_dim
    group = g.group_size
    load_map = {ld.id: ld for ld in prog.loads}
    k_load = load_map["attention:k"]
    capacity = int(k_load.source_shape[2]) if k_load.source_shape and len(k_load.source_shape) >= 3 else 1024

    inputs = ordered_program_inputs(prog)
    slot_exprs = {vid: f"addrs[op_table[idx, {2 + i}]]" for i, vid in enumerate(inputs)}

    k_addr = slot_exprs[k_load.value_id]
    v_load = load_map["attention:v"]
    v_addr = slot_exprs[v_load.value_id]
    vlen_load = load_map["attention:valid_length"]
    vlen_ct = cute_type(vlen_load.dtype)
    vlen_eb = elem_bytes(vlen_load.dtype)
    vlen_addr = slot_exprs[vlen_load.value_id]
    vlen_offset = int(attn.mask.valid_length_offset)

    # Query prepass expression (with or without RoPE prologue)
    if "attention:q" in attn.prologues:
        q_expr = _emit_prologue_expr(attn.prologues["attention:q"], prog, slot_exprs, "b", "head", "d")
    else:
        q_ld = load_map["attention:q"]
        q_off = _emit_attn_load_offset(q_ld, "b", "head", "d")
        q_addr_ld = slot_exprs[q_ld.value_id]
        q_expr = f"cute.make_tensor(cute.make_ptr(BFloat16, {q_addr_ld} + ({q_off}) * Int64(2), cute.AddressSpace.gmem, assumed_align=2), cute.make_layout(1))[0]"

    # Absorbed StaticCache K/V scatter
    scatters = absorbed_kv_scatters(prog)
    scatter_lines = ""
    if scatters:
        sc_k = scatters["attention:new_k"]
        wpos_ld = load_map[sc_k.index_load_id]
        wpos_ct = cute_type(wpos_ld.dtype)
        wpos_eb = elem_bytes(wpos_ld.dtype)
        wpos_addr = slot_exprs[wpos_ld.value_id]
        wpos_off = int(sc_k.index_offset)
        if "attention:new_k" in attn.prologues:
            k_expr = _emit_prologue_expr(attn.prologues["attention:new_k"], prog, slot_exprs, "b", "kv_head", "d")
        else:
            nk_ld = load_map["attention:new_k"]
            nk_off = _emit_attn_load_offset(nk_ld, "b", "kv_head", "d")
            nk_addr_ld = slot_exprs[nk_ld.value_id]
            k_expr = f"cute.make_tensor(cute.make_ptr(BFloat16, {nk_addr_ld} + ({nk_off}) * Int64(2), cute.AddressSpace.gmem, assumed_align=2), cute.make_layout(1))[0]"
        nv_ld = load_map["attention:new_v"]
        nv_off = _emit_attn_load_offset(nv_ld, "b", "kv_head", "d")
        nv_addr_ld = slot_exprs[nv_ld.value_id]
        v_expr = f"cute.make_tensor(cute.make_ptr(BFloat16, {nv_addr_ld} + ({nv_off}) * Int64(2), cute.AddressSpace.gmem, assumed_align=2), cute.make_layout(1))[0]"
        kv_b_stride = kv_heads * capacity * head_dim
        kv_h_stride = capacity * head_dim
        scatter_lines = f"""    write_pos = cute.make_tensor(
        cute.make_ptr({wpos_ct}, {wpos_addr}, cute.AddressSpace.gmem, assumed_align={wpos_eb}),
        cute.make_layout(1),
    )[0].to(Int32) + Int32({wpos_off})
    for item in cutlass.range(block, Int32({batch * kv_heads}), workers, unroll=1):
        b = item // Int32({kv_heads})
        kv_head = item - b * Int32({kv_heads})
        if thread < Int32({head_dim}):
            d = thread
            _kv_off = Int64(b) * Int64({kv_b_stride}) + Int64(kv_head) * Int64({kv_h_stride}) + Int64(write_pos) * Int64({head_dim}) + Int64(d)
            cute.make_tensor(
                cute.make_ptr(BFloat16, {k_addr} + _kv_off * Int64(2), cute.AddressSpace.gmem, assumed_align=2),
                cute.make_layout(1),
            )[0] = ({k_expr}).to(BFloat16)
            cute.make_tensor(
                cute.make_ptr(BFloat16, {v_addr} + _kv_off * Int64(2), cute.AddressSpace.gmem, assumed_align=2),
                cute.make_layout(1),
            )[0] = ({v_expr}).to(BFloat16)
"""

    # Compute FlashDecodeSm90 tile_n & smem split inside storage.data
    from .fa4_kernel import DESCRIPTOR_BYTES, FlashDecodeSm90

    flash_shared_bytes = ((FlashDecodeSm90.shared_bytes_for(head_dim, 2) + 1023) // 1024) * 1024
    lent_bytes = max(32 * 1024, shared_capacity - flash_shared_bytes - 1024)
    tile_n = min(224, lent_bytes // (4 * head_dim * 2)) // 16 * 16
    tile_n = max(64, tile_n)

    q_buf_bytes = ((batch * q_heads * head_dim * 2 + 127) // 128) * 128
    desc_bytes = 128 + workers * DESCRIPTOR_BYTES

    src = f"""@cute.jit
def {fn_name}(
    addrs: cute.Tensor,
    op_table: cute.Tensor,
    idx: Int32,
    storage,
    scratch_f32: cute.Tensor,
    flash_descs: cute.Tensor,
    flash_prep,
    block: Int32,
    thread: Int32,
    workers: Int32,
):
    out_addr = addrs[op_table[idx, 1]]
    keys = cute.make_tensor(
        cute.make_ptr({vlen_ct}, {vlen_addr}, cute.AddressSpace.gmem, assumed_align={vlen_eb}),
        cute.make_layout(1),
    )[0].to(Int32) + Int32({vlen_offset})
    q_addr = ((scratch_f32.iterator.toint() + Int64(127)) // Int64(128)) * Int64(128)
    for item in cutlass.range(block, Int32({batch * kv_heads}), workers, unroll=1):
        b = item // Int32({kv_heads})
        kv_head = item - b * Int32({kv_heads})
        for e in cutlass.range(thread, Int32({group * head_dim}), Int32(256), unroll=1):
            head = kv_head * Int32({group}) + e // Int32({head_dim})
            d = e - (e // Int32({head_dim})) * Int32({head_dim})
            _q_off = (Int64(b) * Int64({q_heads}) + Int64(head)) * Int64({head_dim}) + Int64(d)
            cute.make_tensor(
                cute.make_ptr(BFloat16, q_addr + _q_off * Int64(2), cute.AddressSpace.gmem, assumed_align=2),
                cute.make_layout(1),
            )[0] = ({q_expr}).to(BFloat16)
{scatter_lines}    cute.arch.fence_proxy("async.global")
    cute.arch.sync_threads()
    if block < Int32({batch * kv_heads}):
        _smem_base = storage.data.data_ptr().toint()
        _lent_addr = ((_smem_base + Int32({flash_shared_bytes}) + Int32(1023)) // Int32(1024)) * Int32(1024)
        _lent_ptr = cute.make_ptr(Uint8, _lent_addr, cute.AddressSpace.smem, assumed_align=1024)
        {flash_sym}.phase(
            flash_prep,
            q_addr,
            out_addr,
            {k_addr},
            {v_addr},
            keys,
            flash_descs.iterator.toint(),
            storage.data.data_ptr(),
            _lent_ptr,
            block,
            workers,
        )
    cute.arch.sync_threads()
"""
    meta = {
        "batch": batch,
        "query_heads": q_heads,
        "kv_heads": kv_heads,
        "capacity": capacity,
        "head_dim": head_dim,
        "tile_n": tile_n,
        "num_stages": 2,
        "softmax_scale": float(attn.scale),
        "num_inputs": len(inputs),
        "q_buf_bytes": q_buf_bytes,
        "desc_bytes": desc_bytes,
    }
    return src, meta
