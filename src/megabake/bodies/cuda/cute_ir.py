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


def match_rmsnorm(
    program: TensorProgram,
    red_size: int,
    post_count: int,
) -> tuple[str, str, float] | None:
    """Detect standard BF16 RMSNorm ``w * (x * rsqrt(sum(x^2) / N + eps))`` for
    128-bit vectorized BF16x8 single-pass register-cached execution.

    Returns ``(x_value_id, w_value_id, eps)`` or ``None`` (falls back to generic).
    """
    if (
        program.store is None
        or program.store.dtype != "torch.bfloat16"
        or red_size != post_count
        or red_size % 8 != 0
        or len(program.loads) < 2
        or program.post is None
    ):
        return None
    # Check combine is acc + x^2 (pow(x, 2) or x * x)
    comb = program.combine
    if not (isinstance(comb, Binary) and comb.operator == "add"):
        return None
    sq_node = comb.rhs if isinstance(comb.lhs, Accumulator) else (comb.lhs if isinstance(comb.rhs, Accumulator) else None)
    if sq_node is None:
        return None
    while isinstance(sq_node, Cast):
        sq_node = sq_node.operand
    x_load_id: str | None = None
    if isinstance(sq_node, Binary) and sq_node.operator == "pow":
        if isinstance(sq_node.rhs, Constant) and float(sq_node.rhs.value) == 2.0:
            op = sq_node.lhs
            while isinstance(op, Cast):
                op = op.operand
            if isinstance(op, Load):
                x_load_id = op.load_id
    elif isinstance(sq_node, Binary) and sq_node.operator == "mul":
        l, r = sq_node.lhs, sq_node.rhs
        while isinstance(l, Cast):
            l = l.operand
        while isinstance(r, Cast):
            r = r.operand
        if isinstance(l, Load) and isinstance(r, Load) and l.load_id == r.load_id:
            x_load_id = l.load_id
    if x_load_id is None:
        return None
    load_map = {ld.id: ld for ld in program.loads}
    x_ld = load_map.get(x_load_id)
    if x_ld is None or x_ld.dtype != "torch.bfloat16" or not x_ld.strides or x_ld.strides[-1] != 1:
        return None
    # Walk post to find eps in rsqrt(... + eps) and weight load (1D BF16 stride (1,))
    eps: float | None = None
    w_value_id: str | None = None
    x_in_post = False
    other_loads: set[str] = set()
    stack: list[Any] = [program.post]
    while stack:
        n = stack.pop()
        if isinstance(n, Unary) and n.operator == "rsqrt":
            inner = n.operand
            while isinstance(inner, Cast):
                inner = inner.operand
            if isinstance(inner, Binary) and inner.operator == "add":
                if isinstance(inner.rhs, Constant):
                    eps = float(inner.rhs.value)
                elif isinstance(inner.lhs, Constant):
                    eps = float(inner.lhs.value)
        elif isinstance(n, Load):
            ld = load_map.get(n.load_id)
            if ld is not None:
                if ld.value_id == x_ld.value_id:
                    x_in_post = True
                elif ld.dtype == "torch.bfloat16" and ld.strides == (1,):
                    w_value_id = ld.value_id
                else:
                    other_loads.add(ld.value_id)
        elif isinstance(n, (Unary, Cast)):
            stack.append(n.operand)
        elif isinstance(n, Binary):
            # Reject if weight is shifted (e.g. Gemma (1 + w))
            if n.operator in ("add", "sub") and not isinstance(n.lhs, Accumulator):
                # Allow the inner rsqrt(acc/N + eps) addition only
                pass
            stack.append(n.lhs)
            stack.append(n.rhs)
        elif isinstance(n, Where):
            return None
    if eps is None or w_value_id is None or not x_in_post or other_loads:
        return None
    # Verify top-level post is strictly mul(w, cast?(mul(x, rsqrt(...)))) with no additive shift on w
    top = program.post
    while isinstance(top, Cast):
        top = top.operand
    if not (isinstance(top, Binary) and top.operator == "mul"):
        return None
    def _is_w_load(node: Any) -> bool:
        while isinstance(node, Cast):
            node = node.operand
        return isinstance(node, Load) and load_map[node.load_id].value_id == w_value_id
    if not (_is_w_load(top.lhs) or _is_w_load(top.rhs)):
        return None
    return x_ld.value_id, w_value_id, eps


def emit_reduction_fn(
    fn_name: str,
    program: TensorProgram,
    threads: int = 256,
    *,
    ring_a_bytes: int = 0,
) -> tuple[str, int]:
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

    # Fast path: single-pass 128-bit vectorized BF16x8 RMSNorm (zero second read of x, hoisted rsqrt).
    rms = match_rmsnorm(program, red_size, post_count)
    if rms is not None and red_size <= threads * 8 and (red_size % 8) == 0:
        x_vid, w_vid, eps = rms
        x_addr = slot_exprs[x_vid]
        w_addr = slot_exprs[w_vid]
        n_vecs = red_size // 8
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
    x_base = {x_addr}
    w_base = {w_addr}
    warp = thread // Int32(32)
    lane = thread & Int32(31)
    smem_red = cute.make_tensor(
        cute.recast_ptr(storage.data.data_ptr() + Int32({ring_a_bytes}), dtype=Float32),
        cute.make_layout({warps}),
    )
    for row in cutlass.range(block, Int32({row_count}), workers, unroll=1):
        acc = Float32(0.0)
        if thread < Int32({n_vecs}):
            _off_b = (Int64(row) * Int64({red_size}) + Int64(thread) * Int64(8)) * Int64(2)
            _x_vec = cute.make_tensor(
                cute.make_ptr(BFloat16, x_base + _off_b, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout(8),
            ).load()
            for _k in cutlass.range_constexpr(8):
                _xf = _x_vec[_k].to(Float32)
                acc = acc + _xf * _xf
        wp = cute.arch.warp_reduction_sum(acc)
        if lane == Int32(0):
            smem_red[warp] = wp
        body_sync()
        total = Float32(0.0)
        for w in cutlass.range_constexpr({warps}):
            total = total + smem_red[w]
        inv_rms = cute.math.rsqrt(total / Float32({float(red_size)!r}) + Float32({eps!r}), fastmath=True)
        if thread < Int32({n_vecs}):
            _off_b = (Int64(row) * Int64({red_size}) + Int64(thread) * Int64(8)) * Int64(2)
            _w_off_b = Int64(thread) * Int64(16)
            _x_vec2 = cute.make_tensor(
                cute.make_ptr(BFloat16, x_base + _off_b, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout(8),
            ).load()
            _w_vec = cute.make_tensor(
                cute.make_ptr(BFloat16, w_base + _w_off_b, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout(8),
            ).load()
            _out_vec = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
            for _k in cutlass.range_constexpr(8):
                _normed = (_x_vec2[_k].to(Float32) * inv_rms).to(BFloat16)
                _out_vec[_k] = (_w_vec[_k].to(Float32) * _normed.to(Float32)).to(BFloat16)
            cute.make_tensor(
                cute.make_ptr(BFloat16, out_addr + _off_b, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout(8),
            ).store(_out_vec.load())
        body_sync()
"""
        return src, len(inputs)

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
        cute.recast_ptr(storage.data.data_ptr() + Int32({ring_a_bytes}), dtype={acc_ct}),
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
        body_sync()
        acc = ({init_expr}).to({acc_ct})
        for w in cutlass.range_constexpr({warps}):
            {merge_op}
{post_block}
        body_sync()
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

    def eval_stage(stage_idx: int, flat_elem_expr: str, direct_axes: dict[str, str] | None = None) -> str:
        stage = prologue.stages[stage_idx]
        sp = stage.program
        assert sp.store is not None
        out_doms = [(d.axis, int(d.size)) for d in sp.iteration_domains if d.axis not in sp.reduction_axes]
        # Decompose flat_elem_expr into stage output axes (or bind directly when shapes match!)
        if direct_axes is not None:
            stage_axis_vars = direct_axes
        else:
            stage_axis_vars = {}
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

    # Compute operand flat index from (b, h, 0, d) — bind directly without div/mod when contiguous!
    top_sp = prologue.stages[-1].program
    top_doms = [(d.axis, int(d.size)) for d in top_sp.iteration_domains if d.axis not in top_sp.reduction_axes]
    direct_axes: dict[str, str] | None = None
    if prologue.offset == 0 and len(top_doms) == len(op.axes):
        matches = True
        cand: dict[str, str] = {}
        for i, (ax, sz) in enumerate(top_doms):
            exp_st = prod(s for _, s in top_doms[i + 1 :]) if i + 1 < len(top_doms) else 1
            if sz <= 1:
                cand[ax] = "Int32(0)"
            else:
                if int(op.strides[i]) != exp_st:
                    matches = False
                    break
                if i == 0:
                    cand[ax] = b_var
                elif i == len(top_doms) - 1:
                    cand[ax] = d_var
                else:
                    cand[ax] = h_var
        if matches:
            direct_axes = cand
    if direct_axes is not None:
        return eval_stage(len(prologue.stages) - 1, "Int32(0)", direct_axes=direct_axes)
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
    *,
    publish_heads: bool = False,
    qkv_wait_tiles: tuple[int, int, int] | None = None,
    ring_a_bytes: int = 0,
) -> tuple[str, dict[str, Any]]:
    """Emit a ``@cute.jit`` attention decode function combining RoPE prepass,
    vectorized StaticCache K/V scatter, pre-built K/V TMA descriptors, and
    tail-split Stream-KV via upstream ``FlashDecodeSm90.phase``."""
    prog: TensorProgram = region.program
    attn: Attention = region.semantics
    g = attn.grouping
    batch, q_heads, kv_heads, head_dim = g.batch, g.query_heads, g.kv_heads, g.head_dim
    group = g.group_size
    # Pad GQA group up to next divisor of 64 (e.g. Qwen2-0.5B group=7 -> 8) so upstream
    # FlashDecodeSm90 PackGQA runs unmodified on ANY model's head grouping!
    group_pad = next((gp for gp in (1, 2, 4, 8, 16, 32, 64) if gp >= group), 64)
    q_heads_pad = kv_heads * group_pad
    needs_group_unpad = group_pad != group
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

    # Stream-KV plan: split K/V across SMs when rows < workers (e.g. batch=1)
    # or small-wave tail (rows <= 2*workers, e.g. Qwen2 64/60 -> 60 full + 4*4=16 tail);
    # for multi-wave decode (rows > 2*workers, e.g. Llama 256/60), head_major=True +
    # FlashDecode->O-proj per-head overlap hides wave 5 without duplicating epilogue!
    rows = batch * kv_heads
    max_splits = 1
    full_rows = 0
    if rows < workers and capacity >= 256:
        max_splits = min(16, workers // max(1, rows))
        full_rows = 0
    elif rows > workers and rows <= 2 * workers and capacity >= 256:
        rem = rows % workers
        if 0 < rem <= workers // 4 and (rows - rem) % kv_heads == 0:
            ts = min(4, workers // rem)
            if ts > 1:
                max_splits = ts
                full_rows = rows - rem
    tail_rows = (rows - full_rows) if full_rows > 0 else rows
    tail_b0 = (full_rows // kv_heads) if full_rows > 0 else 0
    virtual_batches = (
        (batch + (batch - tail_b0) * max_splits)
        if (full_rows > 0 and max_splits > 1)
        else (batch * max_splits)
    )

    # Compute FlashDecodeSm90 (num_stages, tile_n) adaptively from available SMEM
    # to maximize TMA pipeline depth (3-4 stages) for hiding HBM latency.
    from .fa4_kernel import DESCRIPTOR_BYTES, FlashDecodeSm90

    avail_smem = shared_capacity - ring_a_bytes
    if max_splits > 1 and full_rows == 0:
        tile_n = 64
        num_stages = 2
        for cand_stages in (4, 3, 2):
            f_sb = ((FlashDecodeSm90.shared_bytes_for(head_dim, cand_stages) + 1023) // 1024) * 1024
            if 2 * cand_stages * tile_n * head_dim * 2 <= avail_smem - f_sb - 1024:
                num_stages = cand_stages
                break
        flash_shared_bytes = ((FlashDecodeSm90.shared_bytes_for(head_dim, num_stages) + 1023) // 1024) * 1024
    else:
        target_tile_n = 128 if head_dim <= 64 else 96
        num_stages = 2
        tile_n = 64
        chosen = False
        for cand_stages in (4, 3):
            f_sb = ((FlashDecodeSm90.shared_bytes_for(head_dim, cand_stages) + 1023) // 1024) * 1024
            if 2 * cand_stages * target_tile_n * head_dim * 2 <= avail_smem - f_sb - 1024:
                num_stages = cand_stages
                tile_n = target_tile_n
                flash_shared_bytes = f_sb
                chosen = True
                break
        if not chosen:
            flash_shared_bytes = ((FlashDecodeSm90.shared_bytes_for(head_dim, 2) + 1023) // 1024) * 1024
            lent_bytes = max(32 * 1024, avail_smem - flash_shared_bytes - 1024)
            tile_n = min(224, lent_bytes // (4 * head_dim * 2)) // 16 * 16
            tile_n = max(64, tile_n)

    q_buf_bytes = ((virtual_batches * q_heads_pad * head_dim * 2 + 127) // 128) * 128
    o_partial_bytes = q_buf_bytes if (max_splits > 1 or needs_group_unpad) else 0
    lse_bytes = ((virtual_batches * q_heads_pad * 4 + 127) // 128) * 128 if max_splits > 1 else 0
    total_scratch_bytes = 256 + q_buf_bytes + o_partial_bytes + lse_bytes
    desc_bytes = DESCRIPTOR_BYTES

    # Absorbed StaticCache K/V scatter (vectorized BF16x8 for V when aligned)
    scatters = absorbed_kv_scatters(prog)
    wpos_setup = ""
    kv_scatter_inner = ""
    if scatters:
        sc_k = scatters["attention:new_k"]
        wpos_ld = load_map[sc_k.index_load_id]
        wpos_ct = cute_type(wpos_ld.dtype)
        wpos_eb = elem_bytes(wpos_ld.dtype)
        wpos_addr = slot_exprs[wpos_ld.value_id]
        wpos_off = int(sc_k.index_offset)
        wpos_setup = f"""    write_pos = cute.make_tensor(
        cute.make_ptr({wpos_ct}, {wpos_addr}, cute.AddressSpace.gmem, assumed_align={wpos_eb}),
        cute.make_layout(1),
    )[0].to(Int32) + Int32({wpos_off})
"""
        if "attention:new_k" in attn.prologues:
            k_expr = _emit_prologue_expr(attn.prologues["attention:new_k"], prog, slot_exprs, "b", "kv_head", "d")
        else:
            nk_ld = load_map["attention:new_k"]
            nk_off = _emit_attn_load_offset(nk_ld, "b", "kv_head", "d")
            nk_addr_ld = slot_exprs[nk_ld.value_id]
            k_expr = f"cute.make_tensor(cute.make_ptr(BFloat16, {nk_addr_ld} + ({nk_off}) * Int64(2), cute.AddressSpace.gmem, assumed_align=2), cute.make_layout(1))[0]"
        nv_ld = load_map["attention:new_v"]
        nv_addr_ld = slot_exprs[nv_ld.value_id]
        kv_b_stride = kv_heads * capacity * head_dim
        kv_h_stride = capacity * head_dim
        vec_v = (
            head_dim % 8 == 0
            and len(nv_ld.strides) == 4
            and int(nv_ld.strides[3]) == 1
            and int(nv_ld.strides[0]) % 8 == 0
        )
        if vec_v and head_dim <= 128:
            nv_off_vd = _emit_attn_load_offset(nv_ld, "b", "kv_head", "_vd")
            v_vecs = head_dim // 8
            kv_body = f"""            if thread < Int32({head_dim}):
                d = thread
                _kv_off = Int64(b) * Int64({kv_b_stride}) + Int64(kv_head) * Int64({kv_h_stride}) + Int64(write_pos) * Int64({head_dim}) + Int64(d)
                cute.make_tensor(
                    cute.make_ptr(BFloat16, {k_addr} + _kv_off * Int64(2), cute.AddressSpace.gmem, assumed_align=2),
                    cute.make_layout(1),
                )[0] = ({k_expr}).to(BFloat16)
            elif thread < Int32({head_dim + v_vecs}):
                _vd = (thread - Int32({head_dim})) * Int32(8)
                _v_dst_off = Int64(b) * Int64({kv_b_stride}) + Int64(kv_head) * Int64({kv_h_stride}) + Int64(write_pos) * Int64({head_dim}) + Int64(_vd)
                _v_vec = cute.make_tensor(
                    cute.make_ptr(BFloat16, {nv_addr_ld} + ({nv_off_vd}) * Int64(2), cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout(8),
                ).load()
                cute.make_tensor(
                    cute.make_ptr(BFloat16, {v_addr} + _v_dst_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout(8),
                ).store(_v_vec)
"""
        else:
            nv_off = _emit_attn_load_offset(nv_ld, "b", "kv_head", "d")
            v_expr = f"cute.make_tensor(cute.make_ptr(BFloat16, {nv_addr_ld} + ({nv_off}) * Int64(2), cute.AddressSpace.gmem, assumed_align=2), cute.make_layout(1))[0]"
            kv_body = f"""            if thread < Int32({head_dim}):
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
        if max_splits > 1:
            cond = "(is_tail == Int32(0)) | (split_idx == write_split)" if full_rows > 0 else "split_idx == write_split"
            kv_scatter_inner = f"        if {cond}:\n" + kv_body
        else:
            kv_scatter_inner = "\n".join(line[4:] for line in kv_body.splitlines()) + "\n"

    # Item decode for prepass (matches FlashDecodeSm90._decode_work_item)
    if max_splits > 1 and full_rows > 0:
        split_setup = f"""    n_blocks = (keys + Int32({tile_n}) - Int32(1)) // Int32({tile_n})
    active_splits = Int32(1)
    if keys >= Int32(256):
        if n_blocks > Int32(1):
            active_splits = n_blocks if n_blocks < Int32({max_splits}) else Int32({max_splits})
    active_total = Int32({full_rows}) + Int32({tail_rows}) * active_splits
    write_split = Int32(0)
    if active_splits > Int32(1):
        _tb = write_pos // Int32({tile_n})
        _sb = n_blocks // active_splits
        _sr = n_blocks - _sb * active_splits
        _bd = _sr * (_sb + Int32(1))
        write_split = (_tb // (_sb + Int32(1))) if _tb < _bd else (_sr + (_tb - _bd) // _sb)
""" if scatters else f"""    n_blocks = (keys + Int32({tile_n}) - Int32(1)) // Int32({tile_n})
    active_splits = Int32(1)
    if keys >= Int32(256):
        if n_blocks > Int32(1):
            active_splits = n_blocks if n_blocks < Int32({max_splits}) else Int32({max_splits})
    active_total = Int32({full_rows}) + Int32({tail_rows}) * active_splits
"""
        item_decode = f"""        row = item
        split_idx = Int32(0)
        is_tail = Int32(0)
        if active_splits > Int32(1):
            if item >= Int32({full_rows}):
                _t = item - Int32({full_rows})
                _tr = _t // active_splits
                split_idx = _t - _tr * active_splits
                row = Int32({full_rows}) + _tr
                is_tail = Int32(1)
        b = row // Int32({kv_heads})
        kv_head = row - b * Int32({kv_heads})
        virtual_batch = b if is_tail == Int32(0) else (Int32({batch}) + (b - Int32({tail_b0})) * active_splits + split_idx)
"""
    elif max_splits > 1:
        split_setup = f"""    n_blocks = (keys + Int32({tile_n}) - Int32(1)) // Int32({tile_n})
    active_splits = Int32(1)
    if keys >= Int32(256):
        _des = n_blocks // Int32({num_stages})
        if _des > Int32(1):
            active_splits = _des if _des < Int32({max_splits}) else Int32({max_splits})
    active_total = Int32({rows}) * active_splits
    write_split = Int32(0)
    if active_splits > Int32(1):
        _tb = write_pos // Int32({tile_n})
        _sb = n_blocks // active_splits
        _sr = n_blocks - _sb * active_splits
        _bd = _sr * (_sb + Int32(1))
        write_split = (_tb // (_sb + Int32(1))) if _tb < _bd else (_sr + (_tb - _bd) // _sb)
""" if scatters else f"""    n_blocks = (keys + Int32({tile_n}) - Int32(1)) // Int32({tile_n})
    active_splits = Int32(1)
    if keys >= Int32(256):
        _des = n_blocks // Int32({num_stages})
        if _des > Int32(1):
            active_splits = _des if _des < Int32({max_splits}) else Int32({max_splits})
    active_total = Int32({rows}) * active_splits
"""
        item_decode = f"""        row = item // active_splits
        split_idx = item - row * active_splits
        b = row // Int32({kv_heads})
        kv_head = row - b * Int32({kv_heads})
        virtual_batch = b * active_splits + split_idx
"""
    else:
        split_setup = f"    active_splits = Int32(1)\n    active_total = Int32({rows})\n"
        use_head_major = publish_heads and not needs_group_unpad and batch > 1
        if use_head_major:
            item_decode = f"""        kv_head = item // Int32({batch})
        b = item - kv_head * Int32({batch})
        virtual_batch = b
"""
        else:
            item_decode = f"""        b = item // Int32({kv_heads})
        kv_head = item - b * Int32({kv_heads})
        virtual_batch = b
"""

    # Split-KV LSE combine epilogue when max_splits > 1
    zero_copy_unsplit = full_rows > 0 and max_splits > 1 and not needs_group_unpad
    if max_splits > 1:
        if full_rows > 0:
            unsplit_branch = (
                "            if item < Int32({full_rows}):\n                pass\n".format(full_rows=full_rows)
                if zero_copy_unsplit
                else f"""            if item < Int32({full_rows}):
                b = item // Int32({kv_heads})
                kv_head = item - b * Int32({kv_heads})
                for v_idx in cutlass.range(thread, Int32({group * (head_dim // 8)}), Int32(256), unroll=1):
                    g_i = v_idx // Int32({head_dim // 8})
                    d_i = (v_idx - g_i * Int32({head_dim // 8})) * Int32(8)
                    h_i = kv_head * Int32({group}) + g_i
                    h_pad = kv_head * Int32({group_pad}) + g_i
                    off_p = (Int64(b) * Int64({q_heads_pad}) + Int64(h_pad)) * Int64({head_dim}) + Int64(d_i)
                    off_o = (Int64(b) * Int64({q_heads}) + Int64(h_i)) * Int64({head_dim}) + Int64(d_i)
                    pv = cute.make_tensor(cute.make_ptr(BFloat16, o_partial_addr + off_p * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()
                    cute.make_tensor(cute.make_ptr(BFloat16, out_addr + off_o * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(pv)
"""
            )
            combine_block = f"""    if active_splits > Int32(1):
        cute.arch.fence_proxy("async.global")
        cute.arch.sync_threads()
        smem_last = cute.make_tensor(cute.recast_ptr(storage.data.data_ptr(), dtype=Int32), cute.make_layout(1))
        smem_w = cute.make_tensor(cute.recast_ptr(storage.data.data_ptr() + Int32(16), dtype=Float32), cute.make_layout({group * max_splits}))
        _fenced = Int32(0)
        for item in cutlass.range(block, active_total, workers, unroll=1):
{unsplit_branch}            else:
                if _fenced == Int32(0):
                    cute.arch.fence_acq_rel_gpu()
                    _fenced = Int32(1)
                _t = item - Int32({full_rows})
                c_slot = _t // active_splits
                row = Int32({full_rows}) + c_slot
                b = row // Int32({kv_heads})
                kv_head = row - b * Int32({kv_heads})
                vb_base = Int32({batch}) + (b - Int32({tail_b0})) * active_splits
                if thread == Int32(0):
                    arr = cute.arch.atomic_add(counters.iterator + flash_sem_base + c_slot, Int32(1), sem="acq_rel", scope="gpu")
                    smem_last[0] = Int32(1) if arr == active_splits - Int32(1) else Int32(0)
                cute.arch.sync_threads()
                if smem_last[0] != Int32(0):
                    if thread < Int32({group}):
                        g_i = thread
                        m_lse = Float32(-1.0e30)
                        for s in cutlass.range(active_splits, unroll=1):
                            lo = (Int64(vb_base + s) * Int64({q_heads_pad}) + Int64(kv_head * Int32({group_pad}) + g_i)) * Int64(4)
                            lv = cute.make_tensor(cute.make_ptr(Float32, lse_addr + lo, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1))[0]
                            smem_w[g_i * Int32({max_splits}) + s] = lv
                            m_lse = cute.arch.fmax(m_lse, lv, nan=False)
                        s_exp = Float32(0.0)
                        for s in cutlass.range(active_splits, unroll=1):
                            lv = smem_w[g_i * Int32({max_splits}) + s]
                            wv = cute.math.exp(lv - m_lse, fastmath=True) if lv > Float32(-1.0e29) else Float32(0.0)
                            smem_w[g_i * Int32({max_splits}) + s] = wv
                            s_exp = s_exp + wv
                        inv_s = Float32(0.0) if s_exp <= Float32(0.0) else Float32(1.0) / s_exp
                        for s in cutlass.range(active_splits, unroll=1):
                            smem_w[g_i * Int32({max_splits}) + s] = smem_w[g_i * Int32({max_splits}) + s] * inv_s
                    cute.arch.sync_threads()
                    for v_idx in cutlass.range(thread, Int32({group * (head_dim // 8)}), Int32(256), unroll=1):
                        g_i = v_idx // Int32({head_dim // 8})
                        d_i = (v_idx - g_i * Int32({head_dim // 8})) * Int32(8)
                        h_i = kv_head * Int32({group}) + g_i
                        h_pad = kv_head * Int32({group_pad}) + g_i
                        acc_v = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                        acc_v.fill(Float32(0.0))
                        for s in cutlass.range(active_splits, unroll=1):
                            ws = smem_w[g_i * Int32({max_splits}) + s]
                            po = (Int64(vb_base + s) * Int64({q_heads_pad}) + Int64(h_pad)) * Int64({head_dim}) + Int64(d_i)
                            pv = cute.make_tensor(cute.make_ptr(BFloat16, o_partial_addr + po * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()
                            for _k in cutlass.range_constexpr(8):
                                acc_v[_k] = acc_v[_k] + ws * pv[_k].to(Float32)
                        ov = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                        for _k in cutlass.range_constexpr(8):
                            ov[_k] = acc_v[_k].to(BFloat16)
                        oo = (Int64(b) * Int64({q_heads}) + Int64(h_i)) * Int64({head_dim}) + Int64(d_i)
                        cute.make_tensor(cute.make_ptr(BFloat16, out_addr + oo * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(ov.load())
                    {"" if not (publish_heads and zero_copy_unsplit) else f'''body_sync()
                    if thread < Int32({group}):
                        cute.arch.fence_acq_rel_gpu()
                        cute.arch.red(counters.iterator + pub_base + kv_head * Int32({group}) + thread, Int32(1), op="add", dtype="s32", sem="relaxed", scope="gpu")'''}
                    if thread == Int32(0):
                        cute.arch.atomic_exch(counters.iterator + flash_sem_base + c_slot, Int32(0), sem="relaxed", scope="gpu")
                cute.arch.sync_threads()
"""
        else:
            combine_block = f"""    if active_splits > Int32(1):
        cute.arch.fence_proxy("async.global")
        cute.arch.fence_acq_rel_gpu()
        cute.arch.sync_threads()
        smem_last = cute.make_tensor(cute.recast_ptr(storage.data.data_ptr(), dtype=Int32), cute.make_layout(1))
        smem_w = cute.make_tensor(cute.recast_ptr(storage.data.data_ptr() + Int32(16), dtype=Float32), cute.make_layout({group * max_splits}))
        for item in cutlass.range(block, active_total, workers, unroll=1):
            row = item // active_splits
            b = row // Int32({kv_heads})
            kv_head = row - b * Int32({kv_heads})
            vb_base = b * active_splits
            if thread == Int32(0):
                arr = cute.arch.atomic_add(counters.iterator + flash_sem_base + row, Int32(1), sem="acq_rel", scope="gpu")
                smem_last[0] = Int32(1) if arr == active_splits - Int32(1) else Int32(0)
            cute.arch.sync_threads()
            if smem_last[0] != Int32(0):
                if thread < Int32({group}):
                    g_i = thread
                    m_lse = Float32(-1.0e30)
                    for s in cutlass.range(active_splits, unroll=1):
                        lo = (Int64(vb_base + s) * Int64({q_heads_pad}) + Int64(kv_head * Int32({group_pad}) + g_i)) * Int64(4)
                        lv = cute.make_tensor(cute.make_ptr(Float32, lse_addr + lo, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(1))[0]
                        smem_w[g_i * Int32({max_splits}) + s] = lv
                        m_lse = cute.arch.fmax(m_lse, lv, nan=False)
                    s_exp = Float32(0.0)
                    for s in cutlass.range(active_splits, unroll=1):
                        lv = smem_w[g_i * Int32({max_splits}) + s]
                        wv = cute.math.exp(lv - m_lse, fastmath=True) if lv > Float32(-1.0e29) else Float32(0.0)
                        smem_w[g_i * Int32({max_splits}) + s] = wv
                        s_exp = s_exp + wv
                    inv_s = Float32(0.0) if s_exp <= Float32(0.0) else Float32(1.0) / s_exp
                    for s in cutlass.range(active_splits, unroll=1):
                        smem_w[g_i * Int32({max_splits}) + s] = smem_w[g_i * Int32({max_splits}) + s] * inv_s
                cute.arch.sync_threads()
                for v_idx in cutlass.range(thread, Int32({group * (head_dim // 8)}), Int32(256), unroll=1):
                    g_i = v_idx // Int32({head_dim // 8})
                    d_i = (v_idx - g_i * Int32({head_dim // 8})) * Int32(8)
                    h_i = kv_head * Int32({group}) + g_i
                    h_pad = kv_head * Int32({group_pad}) + g_i
                    acc_v = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    acc_v.fill(Float32(0.0))
                    for s in cutlass.range(active_splits, unroll=1):
                        ws = smem_w[g_i * Int32({max_splits}) + s]
                        po = (Int64(vb_base + s) * Int64({q_heads_pad}) + Int64(h_pad)) * Int64({head_dim}) + Int64(d_i)
                        pv = cute.make_tensor(cute.make_ptr(BFloat16, o_partial_addr + po * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()
                        for _k in cutlass.range_constexpr(8):
                            acc_v[_k] = acc_v[_k] + ws * pv[_k].to(Float32)
                    ov = cute.make_rmem_tensor(cute.make_layout(8), BFloat16)
                    for _k in cutlass.range_constexpr(8):
                        ov[_k] = acc_v[_k].to(BFloat16)
                    oo = (Int64(b) * Int64({q_heads}) + Int64(h_i)) * Int64({head_dim}) + Int64(d_i)
                    cute.make_tensor(cute.make_ptr(BFloat16, out_addr + oo * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(ov.load())
                if thread == Int32(0):
                    cute.arch.atomic_exch(counters.iterator + flash_sem_base + row, Int32(0), sem="relaxed", scope="gpu")
            cute.arch.sync_threads()
"""
    elif needs_group_unpad:
        combine_block = f"""    cute.arch.fence_proxy("async.global")
    cute.arch.sync_threads()
    for item in cutlass.range(block, Int32({rows}), workers, unroll=1):
        b = item // Int32({kv_heads})
        kv_head = item - b * Int32({kv_heads})
        for v_idx in cutlass.range(thread, Int32({group * (head_dim // 8)}), Int32(256), unroll=1):
            g_i = v_idx // Int32({head_dim // 8})
            d_i = (v_idx - g_i * Int32({head_dim // 8})) * Int32(8)
            h_i = kv_head * Int32({group}) + g_i
            h_pad = kv_head * Int32({group_pad}) + g_i
            off_p = (Int64(b) * Int64({q_heads_pad}) + Int64(h_pad)) * Int64({head_dim}) + Int64(d_i)
            off_o = (Int64(b) * Int64({q_heads}) + Int64(h_i)) * Int64({head_dim}) + Int64(d_i)
            pv = cute.make_tensor(cute.make_ptr(BFloat16, o_partial_addr + off_p * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()
            cute.make_tensor(cute.make_ptr(BFloat16, out_addr + off_o * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(pv)
"""
    else:
        combine_block = ""

    o_target_expr = (
        "o_partial_addr"
        if needs_group_unpad
        else "(o_partial_addr if active_splits > Int32(1) else out_addr)"
    )
    unsplit_unpad_block = ""
    if max_splits > 1 and needs_group_unpad:
        unsplit_unpad_block = f"""    if active_splits == Int32(1):
        cute.arch.fence_proxy("async.global")
        cute.arch.sync_threads()
        for item in cutlass.range(block, Int32({rows}), workers, unroll=1):
            b = item // Int32({kv_heads})
            kv_head = item - b * Int32({kv_heads})
            for v_idx in cutlass.range(thread, Int32({group * (head_dim // 8)}), Int32(256), unroll=1):
                g_i = v_idx // Int32({head_dim // 8})
                d_i = (v_idx - g_i * Int32({head_dim // 8})) * Int32(8)
                h_i = kv_head * Int32({group}) + g_i
                h_pad = kv_head * Int32({group_pad}) + g_i
                off_p = (Int64(b) * Int64({q_heads_pad}) + Int64(h_pad)) * Int64({head_dim}) + Int64(d_i)
                off_o = (Int64(b) * Int64({q_heads}) + Int64(h_i)) * Int64({head_dim}) + Int64(d_i)
                pv = cute.make_tensor(cute.make_ptr(BFloat16, o_partial_addr + off_p * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()
                cute.make_tensor(cute.make_ptr(BFloat16, out_addr + off_o * Int64(2), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).store(pv)
"""

    use_head_major = publish_heads and max_splits == 1 and not needs_group_unpad and batch > 1
    can_publish = publish_heads and not needs_group_unpad and (max_splits == 1 or zero_copy_unsplit)
    pub_args = (
        "            publish_counters=counters,\n"
        "            publish_base=pub_base,\n"
        if can_publish
        else ""
    )
    qkv_wait_block = ""
    if qkv_wait_tiles is not None and head_dim % 64 == 0:
        q_t0, k_t0, v_t0 = qkv_wait_tiles
        hd_t = head_dim // 64
        n_q = group * hd_t
        n_kv = hd_t
        n_tot = n_q + 2 * n_kv
        if n_tot <= 32:
            qkv_wait_block = f"""        if thread < Int32(32):
            _wt = Int32(0)
            if thread < Int32({n_q}):
                _wt = Int32({q_t0}) + kv_head * Int32({n_q}) + thread
            elif thread < Int32({n_q + n_kv}):
                _wt = Int32({k_t0}) + kv_head * Int32({n_kv}) + (thread - Int32({n_q}))
            elif thread < Int32({n_tot}):
                _wt = Int32({v_t0}) + kv_head * Int32({n_kv}) + (thread - Int32({n_q + n_kv}))
            _ws = Int32(1)
            if thread < Int32({n_tot}):
                _ws = cute.arch.load(counters.iterator + qkv_wait_base + _wt, Int32, sem="acquire", scope="gpu")
            while cute.arch.vote_any_sync((thread < Int32({n_tot})) & (_ws < Int32(1))):
                nanosleep(Int32(32))
                if thread < Int32({n_tot}):
                    _ws = cute.arch.load(counters.iterator + qkv_wait_base + _wt, Int32, sem="acquire", scope="gpu")
        body_sync()
"""
    # Replace cute.arch.sync_threads() with body_sync() in flash combine/prepass and offset storage.data by ring_a_bytes
    combine_block = combine_block.replace("cute.arch.sync_threads()", "body_sync()").replace(
        "storage.data.data_ptr()", f"(storage.data.data_ptr() + Int32({ring_a_bytes}))"
    )
    unsplit_unpad_block = unsplit_unpad_block.replace("cute.arch.sync_threads()", "body_sync()")
    o_unsplit_arg = "            o_unsplit_address=out_addr,\n" if zero_copy_unsplit else ""
    src = f"""@cute.jit
def {fn_name}(
    addrs: cute.Tensor,
    op_table: cute.Tensor,
    idx: Int32,
    storage,
    scratch_f32: cute.Tensor,
    flash_descs: cute.Tensor,
    flash_layer_idx: Int32,
    counters: cute.Tensor,
    flash_sem_base: Int32,
    pub_base: Int32,
    qkv_wait_base: Int32,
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
{wpos_setup}{split_setup}    q_addr = ((scratch_f32.iterator.toint() + Int64(127)) // Int64(128)) * Int64(128)
    o_partial_addr = q_addr + Int64({q_buf_bytes})
    lse_addr = o_partial_addr + Int64({o_partial_bytes})
    for item in cutlass.range(block, active_total, workers, unroll=1):
{item_decode}{qkv_wait_block}        for e in cutlass.range(thread, Int32({group * head_dim}), Int32(256), unroll=1):
            g_local = e // Int32({head_dim})
            head = kv_head * Int32({group}) + g_local
            head_pad = kv_head * Int32({group_pad}) + g_local
            d = e - g_local * Int32({head_dim})
            _q_off = (Int64(virtual_batch) * Int64({q_heads_pad}) + Int64(head_pad)) * Int64({head_dim}) + Int64(d)
            cute.make_tensor(
                cute.make_ptr(BFloat16, q_addr + _q_off * Int64(2), cute.AddressSpace.gmem, assumed_align=2),
                cute.make_layout(1),
            )[0] = ({q_expr}).to(BFloat16)
{kv_scatter_inner}    cute.arch.fence_proxy("async.global")
    body_sync()
    if block < active_total:
        _smem_base = storage.data.data_ptr().toint() + Int32({ring_a_bytes})
        _lent_addr = ((_smem_base + Int32({flash_shared_bytes}) + Int32(1023)) // Int32(1024)) * Int32(1024)
        _lent_ptr = cute.make_ptr(Uint8, _lent_addr, cute.AddressSpace.smem, assumed_align=1024)
        _layer_desc = ((flash_descs.iterator.toint() + Int64(127)) // Int64(128)) * Int64(128) + Int64(flash_layer_idx) * Int64({DESCRIPTOR_BYTES})
        _o_target = {o_target_expr}
        {flash_sym}.phase(
            flash_prep,
            q_addr,
            _o_target,
            {k_addr},
            {v_addr},
            keys,
            _layer_desc,
            storage.data.data_ptr() + Int32({ring_a_bytes}),
            _lent_ptr,
            block,
            workers,
            descriptors_ready=True,
            active_splits=active_splits,
            lse_address=lse_addr,
            shared_descriptors=True,
{pub_args}{o_unsplit_arg}        )
{combine_block}{unsplit_unpad_block}    body_sync()
"""
    meta = {
        "batch": batch,
        "query_heads": q_heads_pad,
        "kv_heads": kv_heads,
        "capacity": capacity,
        "head_dim": head_dim,
        "tile_n": tile_n,
        "num_stages": num_stages,
        "softmax_scale": float(attn.scale),
        "max_splits": max_splits,
        "full_rows": full_rows,
        "head_major": use_head_major,
        "publishes_heads": can_publish,
        "k_slot_col": 2 + inputs.index(k_load.value_id),
        "v_slot_col": 2 + inputs.index(v_load.value_id),
        "num_inputs": len(inputs),
        "q_buf_bytes": total_scratch_bytes,
        "desc_bytes": desc_bytes,
    }
    return src, meta
