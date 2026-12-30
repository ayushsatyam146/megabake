"""Target-agnostic algebraic and structural IR canonicalization pass.

Runs between ``lowering.py`` and ``regions.py`` using the single operator trait
table in ``ir.py``. Preserves exact floating-point rounding and explicit
``Cast`` nodes while normalizing equivalent IR spellings into one canonical
normal form across ``TensorProgram``, ``TileBlockProgram``, and
``FlexAttentionProgram``:

1. Single bottom-up ``canonicalize_expr`` pass:
   - Domain-aware size-1 ``AxisIndex`` folding (automatically folds unit-dim
     ``select_scatter`` conditions ``0 <= o_d < 1`` -> ``True`` -> ``src``
     with zero raw ``source_target`` / ``fx_args`` peeking!).
   - Exact constant folding (bool/int arithmetic & comparisons).
   - Algebraic identities (``x + 0``, ``x - 0``, ``x * 1``, ``x / 1``,
     ``pow(x, 1)``, ``pow(x, 2) -> mul(x, x)``, ``pow(x, 0.5) -> sqrt(x)``,
     ``pow(x, -0.5) -> rsqrt(x)``, ``1 / sqrt(x)`` & ``reciprocal(sqrt(x))``
     -> ``rsqrt(x)``, ``neg(neg(x)) -> x``, ``not(not(x)) -> x``).
   - Boolean & ``Where`` simplifications (bool ``bitwise_* -> logical_*``,
     ``True & x -> x``, ``False & x -> False``, ``True | x -> True``,
     ``False | x -> x``, ``Where(True/False, a, b)``, ``Where(c, a, a) -> a``,
     ``Where(not(c), a, b) -> Where(c, b, a)``).
   - Comparison & commutativity normalization (``a > b -> b < a``,
     ``a >= b -> b <= a``, constant-right on commutative ops).
   - Identity / redundant cast elimination (``Cast(x, x.dtype)`` when exact,
     ``Cast(Cast(x, T), T) -> Cast(x, T)``).
2. ``ExprIndex`` canonicalization inside ``IndexedLoad.axes`` & ``TensorStore.axes``.
3. Dead-load pruning (detaching dropped operands from ``Value.users``) and
   fixpoint DCE over zero-user pure ops.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from .graph import ComputeGraph, Op, Value
from .ir import (
    BINARY_OP_TRAITS,
    UNARY_OP_TRAITS,
    AxisExpression,
    AxisIndex,
    Binary,
    Cast,
    Constant,
    DataIndex,
    ExprIndex,
    FlexAttentionProgram,
    IndexedLoad,
    ScalarExpression,
    TensorProgram,
    TileBlockProgram,
    Unary,
    Where,
    expr_load_ids,
)

_FLOAT_DTYPES = frozenset({"torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"})


def _is_num(val: object, target: float) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and val == target


def _const_fold_binary(op: str, lhs: Constant, rhs: Constant, dtype: str) -> Constant | None:
    lv, rv = lhs.value, rhs.value
    if op == "logical_and" and isinstance(lv, bool) and isinstance(rv, bool):
        return Constant(lv and rv, "torch.bool")
    if op == "logical_or" and isinstance(lv, bool) and isinstance(rv, bool):
        return Constant(lv or rv, "torch.bool")
    if op == "logical_xor" and isinstance(lv, bool) and isinstance(rv, bool):
        return Constant(lv != rv, "torch.bool")
    if isinstance(lv, bool) or isinstance(rv, bool):
        if op == "eq":
            return Constant(lv == rv, "torch.bool")
        if op == "ne":
            return Constant(lv != rv, "torch.bool")
        return None
    if isinstance(lv, int) and isinstance(rv, int):
        if op == "add":
            return Constant(lv + rv, dtype)
        if op == "sub":
            return Constant(lv - rv, dtype)
        if op == "mul":
            return Constant(lv * rv, dtype)
        if op == "floor_div" and rv != 0:
            return Constant(lv // rv, dtype)
        if op == "remainder" and rv != 0:
            return Constant(lv % rv, dtype)
        if op == "eq":
            return Constant(lv == rv, "torch.bool")
        if op == "ne":
            return Constant(lv != rv, "torch.bool")
        if op == "lt":
            return Constant(lv < rv, "torch.bool")
        if op == "le":
            return Constant(lv <= rv, "torch.bool")
        if op == "gt":
            return Constant(lv > rv, "torch.bool")
        if op == "ge":
            return Constant(lv >= rv, "torch.bool")
        if op == "maximum":
            return Constant(max(lv, rv), dtype)
        if op == "minimum":
            return Constant(min(lv, rv), dtype)
    return None


def _const_fold_unary(op: str, operand: Constant, dtype: str) -> Constant | None:
    v = operand.value
    if op == "logical_not" and isinstance(v, bool):
        return Constant(not v, "torch.bool")
    if op == "neg" and not isinstance(v, bool) and isinstance(v, (int, float)):
        return Constant(-v, dtype)
    if op == "abs" and not isinstance(v, bool) and isinstance(v, (int, float)):
        return Constant(abs(v), dtype)
    return None


def _canonicalize_binary(node: Binary, domain_sizes: Mapping[str, int] | None) -> ScalarExpression:
    lhs = canonicalize_expr(node.lhs, domain_sizes)
    rhs = canonicalize_expr(node.rhs, domain_sizes)
    assert lhs is not None and rhs is not None
    op = node.operator
    dtype = node.dtype

    trait = BINARY_OP_TRAITS.get(op)
    if trait is not None:
        if dtype == "torch.bool" and trait.bool_logical_equiv is not None:
            op = trait.bool_logical_equiv
            trait = BINARY_OP_TRAITS[op]
        if trait.flip_operator is not None:
            op = trait.flip_operator
            lhs, rhs = rhs, lhs
            trait = BINARY_OP_TRAITS[op]
        if trait.commutative and isinstance(lhs, Constant) and not isinstance(rhs, Constant):
            lhs, rhs = rhs, lhs

    # Constant folding (exact int/bool ops)
    if isinstance(lhs, Constant) and isinstance(rhs, Constant):
        folded = _const_fold_binary(op, lhs, rhs, dtype)
        if folded is not None:
            return folded

    # Algebraic powers & reciprocal-sqrt normalizations
    if op == "pow" and isinstance(rhs, Constant):
        if _is_num(rhs.value, 2) and lhs.dtype == dtype:
            return Binary("mul", lhs, lhs, dtype)
        if _is_num(rhs.value, 1) and lhs.dtype == dtype:
            return lhs
        if _is_num(rhs.value, 0.5) and dtype in _FLOAT_DTYPES:
            return Unary("sqrt", lhs, dtype)
        if _is_num(rhs.value, -0.5) and dtype in _FLOAT_DTYPES:
            return Unary("rsqrt", lhs, dtype)
    if (
        op == "div"
        and isinstance(lhs, Constant)
        and _is_num(lhs.value, 1)
        and isinstance(rhs, Unary)
        and rhs.operator == "sqrt"
        and rhs.dtype == dtype
    ):
        return Unary("rsqrt", rhs.operand, dtype)

    # Boolean absorbing & identity laws
    if trait is not None and dtype == "torch.bool":
        if trait.absorbing_value is not None and isinstance(rhs, Constant) and rhs.value is trait.absorbing_value:
            return Constant(trait.absorbing_value, "torch.bool")
        if trait.identity_rhs is not None and isinstance(rhs, Constant) and rhs.value is trait.identity_rhs:
            return lhs

    # Exact arithmetic identity laws (preserve dtype / avoid changing float -0.0 or NaN unless int/axis)
    if trait is not None and trait.identity_rhs is not None and not isinstance(trait.identity_rhs, bool):
        if isinstance(rhs, Constant) and _is_num(rhs.value, trait.identity_rhs):
            if dtype not in _FLOAT_DTYPES and lhs.dtype == dtype:
                return lhs

    if op != node.operator or lhs is not node.lhs or rhs is not node.rhs:
        return Binary(op, lhs, rhs, dtype)
    return node


def _canonicalize_unary(node: Unary, domain_sizes: Mapping[str, int] | None) -> ScalarExpression:
    inner = canonicalize_expr(node.operand, domain_sizes)
    assert inner is not None
    op = node.operator
    dtype = node.dtype
    trait = UNARY_OP_TRAITS.get(op)
    if trait is not None and dtype == "torch.bool" and trait.bool_logical_equiv is not None:
        op = trait.bool_logical_equiv
        trait = UNARY_OP_TRAITS[op]

    if isinstance(inner, Constant):
        folded = _const_fold_unary(op, inner, dtype)
        if folded is not None:
            return folded

    # reciprocal(sqrt(x)) -> rsqrt(x)
    if op == "reciprocal" and isinstance(inner, Unary) and inner.operator == "sqrt" and inner.dtype == dtype:
        return Unary("rsqrt", inner.operand, dtype)

    # Involution cancellation: neg(neg(x)) -> x, logical_not(logical_not(x)) -> x
    if trait is not None and trait.involution and isinstance(inner, Unary) and inner.operator == op and inner.operand.dtype == dtype:
        return inner.operand

    if op != node.operator or inner is not node.operand:
        return Unary(op, inner, dtype)
    return node


def _canonicalize_where(node: Where, domain_sizes: Mapping[str, int] | None) -> ScalarExpression:
    cond = canonicalize_expr(node.condition, domain_sizes)
    tval = canonicalize_expr(node.true_value, domain_sizes)
    fval = canonicalize_expr(node.false_value, domain_sizes)
    assert cond is not None and tval is not None and fval is not None

    if isinstance(cond, Constant) and isinstance(cond.value, bool):
        chosen = tval if cond.value else fval
        if chosen.dtype == node.dtype:
            return chosen
    if tval == fval and tval.dtype == node.dtype:
        return tval
    if isinstance(cond, Unary) and cond.operator == "logical_not":
        return Where(cond.operand, fval, tval, node.dtype)
    if cond is not node.condition or tval is not node.true_value or fval is not node.false_value:
        return Where(cond, tval, fval, node.dtype)
    return node


def _canonicalize_cast(node: Cast, domain_sizes: Mapping[str, int] | None) -> ScalarExpression:
    inner = canonicalize_expr(node.operand, domain_sizes)
    assert inner is not None
    # Redundant same-target nested cast: Cast(Cast(x, T), T) -> Cast(x, T)
    if isinstance(inner, Cast) and inner.dtype == node.dtype:
        return inner
    # Exact identity cast on a non-accumulator expression of identical dtype
    if inner.dtype == node.dtype and node.rounding == "exact" and isinstance(inner, (Constant, AxisIndex)):
        return inner
    if inner is not node.operand:
        return replace(node, operand=inner)
    return node


def canonicalize_expr(
    expr: ScalarExpression | None,
    domain_sizes: Mapping[str, int] | None = None,
) -> ScalarExpression | None:
    """Single bottom-up canonicalization pass over ``ScalarExpression``."""
    if expr is None:
        return None
    if isinstance(expr, AxisIndex):
        if domain_sizes is not None and domain_sizes.get(expr.axis) == 1:
            return Constant(expr.start, expr.dtype)
        return expr
    if isinstance(expr, Binary):
        return _canonicalize_binary(expr, domain_sizes)
    if isinstance(expr, Unary):
        return _canonicalize_unary(expr, domain_sizes)
    if isinstance(expr, Where):
        return _canonicalize_where(expr, domain_sizes)
    if isinstance(expr, Cast):
        return _canonicalize_cast(expr, domain_sizes)
    return expr


def _canonicalize_axes(
    axes: tuple[AxisExpression, ...],
    domain_sizes: Mapping[str, int] | None,
) -> tuple[AxisExpression, ...]:
    changed = False
    out: list[AxisExpression] = []
    for axis in axes:
        if isinstance(axis, ExprIndex):
            new_expr = canonicalize_expr(axis.expr, domain_sizes)
            assert new_expr is not None
            if isinstance(new_expr, AxisIndex) and new_expr.start == 0 and new_expr.step == 1:
                out.append(new_expr.axis)
                changed = True
            elif (
                isinstance(new_expr, Constant)
                and isinstance(new_expr.value, int)
                and not isinstance(new_expr.value, bool)
                and new_expr.value >= 0
            ):
                out.append(new_expr.value)
                changed = True
            elif new_expr is not axis.expr:
                out.append(ExprIndex(new_expr))
                changed = True
            else:
                out.append(axis)
        else:
            out.append(axis)
    return tuple(out) if changed else axes


def _canonicalize_loads(
    loads: tuple[IndexedLoad, ...],
    domain_sizes: Mapping[str, int] | None,
) -> tuple[IndexedLoad, ...]:
    changed = False
    out: list[IndexedLoad] = []
    for ld in loads:
        new_axes = _canonicalize_axes(ld.axes, domain_sizes)
        if new_axes is not ld.axes:
            out.append(replace(ld, axes=new_axes))
            changed = True
        else:
            out.append(ld)
    return tuple(out) if changed else loads


def _detach_unused_operands(
    op_id: str,
    op: Op,
    live_load_values: set[str],
    values: dict[str, Value],
) -> Op:
    """Remove operands no longer referenced by any load on ``op`` and update ``Value.users``."""
    new_operands = tuple(vid for vid in op.operands if vid in live_load_values)
    if new_operands == op.operands:
        return op
    kept = set(new_operands)
    for dropped in op.operands:
        if dropped not in kept and dropped in values:
            val = values[dropped]
            values[dropped] = replace(val, users=tuple(u for u in val.users if u != op_id))
    return replace(op, operands=new_operands)


def _canonicalize_tensor_program(
    op_id: str,
    op: Op,
    prog: TensorProgram,
    values: dict[str, Value],
) -> Op:
    domain_sizes = {d.axis: d.size for d in prog.iteration_domains}
    new_loads = _canonicalize_loads(prog.loads, domain_sizes)
    new_combine = canonicalize_expr(prog.combine, domain_sizes)
    new_post = canonicalize_expr(prog.post, domain_sizes)
    new_store = prog.store
    if prog.store.axes is not None:
        new_store_axes = _canonicalize_axes(prog.store.axes, domain_sizes)
        if new_store_axes is not prog.store.axes:
            new_store = replace(prog.store, axes=new_store_axes)

    assert new_combine is not None
    loads_by_id = {ld.id: ld for ld in new_loads}
    used_loads = expr_load_ids(new_combine) | expr_load_ids(new_post)
    for sc in prog.absorbed_scatters:
        used_loads.update((sc.source_load_id, sc.index_load_id))
    for br in prog.bounded_reads:
        used_loads.update((br.load_id, br.bound_load_id))
    if new_store.axes is not None:
        for ax in new_store.axes:
            if isinstance(ax, DataIndex):
                used_loads.add(ax.load_id)
            elif isinstance(ax, ExprIndex):
                used_loads |= expr_load_ids(ax.expr)
    worklist = list(used_loads)
    while worklist:
        ld = loads_by_id.get(worklist.pop())
        if ld is None:
            continue
        for ax in ld.axes:
            deps: set[str] = set()
            if isinstance(ax, DataIndex):
                deps.add(ax.load_id)
            elif isinstance(ax, ExprIndex):
                deps |= expr_load_ids(ax.expr)
            for dep in deps:
                if dep not in used_loads:
                    used_loads.add(dep)
                    worklist.append(dep)
    pruned_loads = tuple(ld for ld in new_loads if ld.id in used_loads)

    if (
        pruned_loads == prog.loads
        and new_combine is prog.combine
        and new_post is prog.post
        and new_store is prog.store
    ):
        return op

    new_prog = replace(
        prog,
        loads=pruned_loads,
        combine=new_combine,
        post=new_post,
        store=new_store,
    )
    updated = replace(op, tensor_program=new_prog)
    if len(pruned_loads) < len(prog.loads) and not prog.has_side_effects:
        live_vids = {ld.value_id for ld in pruned_loads}
        updated = _detach_unused_operands(op_id, updated, live_vids, values)
    return updated


def _canonicalize_tile_block(op: Op, prog: TileBlockProgram) -> Op:
    domain_sizes = {d.axis: d.size for d in prog.iteration_domains}
    changed = False
    new_steps = []
    for step in prog.steps:
        new_loads = _canonicalize_loads(step.loads, domain_sizes)
        new_combine = canonicalize_expr(step.combine, domain_sizes)
        new_post = canonicalize_expr(step.post, domain_sizes)
        assert new_combine is not None
        if new_loads is not step.loads or new_combine is not step.combine or new_post is not step.post:
            new_steps.append(
                replace(step, loads=new_loads, combine=new_combine, post=new_post)
            )
            changed = True
        else:
            new_steps.append(step)
    if not changed:
        return op
    return replace(op, tensor_program=replace(prog, steps=tuple(new_steps)))


def _canonicalize_flex_attention(
    op_id: str, op: Op, prog: FlexAttentionProgram, values: dict[str, Value]
) -> Op:
    new_score = canonicalize_expr(prog.score_mod_expr)
    new_mask = canonicalize_expr(prog.mask_mod_expr)
    new_score_loads = _canonicalize_loads(prog.score_mod_loads, None)
    new_mask_loads = _canonicalize_loads(prog.mask_mod_loads, None)

    if isinstance(new_mask, Constant) and new_mask.value is True:
        new_mask = None
    score_used = expr_load_ids(new_score)
    mask_used = expr_load_ids(new_mask)
    pruned_score_loads = tuple(ld for ld in new_score_loads if ld.id in score_used)
    pruned_mask_loads = tuple(ld for ld in new_mask_loads if ld.id in mask_used)
    if (
        new_score is prog.score_mod_expr
        and new_mask is prog.mask_mod_expr
        and pruned_score_loads == prog.score_mod_loads
        and pruned_mask_loads == prog.mask_mod_loads
    ):
        return op
    updated = replace(
        op,
        tensor_program=replace(
            prog,
            score_mod_expr=new_score,
            score_mod_loads=pruned_score_loads,
            mask_mod_expr=new_mask,
            mask_mod_loads=pruned_mask_loads,
        ),
    )
    if (
        len(pruned_score_loads) < len(prog.score_mod_loads)
        or len(pruned_mask_loads) < len(prog.mask_mod_loads)
    ):
        live_vids = {
            prog.q,
            prog.k,
            prog.v,
            *(ld.value_id for ld in pruned_score_loads),
            *(ld.value_id for ld in pruned_mask_loads),
        }
        updated = _detach_unused_operands(op_id, updated, live_vids, values)
    return updated


def canonicalize_graph(graph: ComputeGraph) -> ComputeGraph:
    """Run target-agnostic IR canonicalization + fixpoint DCE over ``graph``."""
    ops = dict(graph.ops)
    values = dict(graph.values)

    for op_id, op in list(ops.items()):
        prog = op.tensor_program
        if isinstance(prog, TensorProgram):
            ops[op_id] = _canonicalize_tensor_program(op_id, op, prog, values)
        elif isinstance(prog, TileBlockProgram):
            ops[op_id] = _canonicalize_tile_block(op, prog)
        elif isinstance(prog, FlexAttentionProgram):
            ops[op_id] = _canonicalize_flex_attention(op_id, op, prog, values)

    # Fixpoint DCE over pure zero-user ops not referenced by graph.outputs.
    output_set = set(graph.outputs)
    dropped_fx_ids: set[str] = set()
    changed = True
    while changed:
        changed = False
        for op_id in list(ops):
            op = ops[op_id]
            prog = op.tensor_program
            if not isinstance(prog, TensorProgram):
                continue
            if op.effects.has_side_effects or prog.has_side_effects:
                continue
            if prog.family not in {"elementwise", "view", "copy"}:
                continue
            if all(rid not in output_set and not values[rid].users for rid in op.results):
                dropped_fx_ids.update(op.source_fx_ids)
                del ops[op_id]
                for rid in op.results:
                    values.pop(rid, None)
                for operand_id in op.operands:
                    if operand_id in values:
                        val = values[operand_id]
                        values[operand_id] = replace(
                            val, users=tuple(u for u in val.users if u != op_id)
                        )
                changed = True

    if dropped_fx_ids:
        live_fx_ids = {sid for op in ops.values() for sid in op.source_fx_ids}
        pruned_fx = dropped_fx_ids - live_fx_ids
        if pruned_fx:
            source_nodes = {
                sid: node for sid, node in graph.source_nodes.items() if sid not in pruned_fx
            }
            return replace(graph, values=values, ops=ops, source_nodes=source_nodes)
    return replace(graph, values=values, ops=ops)


__all__ = ["canonicalize_expr", "canonicalize_graph"]
