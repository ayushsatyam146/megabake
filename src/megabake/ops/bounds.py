"""Canonical ``ScalarExpression`` linear-inequality and key-loop bound solver.

ONE single solver (``solve_expr_bounds``) shared by:
- ``ops/flex_mod.py`` (directly over canonicalized ``FlexAttentionProgram`` expressions),
- ``ops/attention.py`` & ``ops/attention_eager.py`` (by composing the mask
  subgraph's lowered ``TensorProgram``s into a ``ScalarExpression`` via
  ``compose_graph_mask_expr`` and delegating directly to ``solve_expr_bounds``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod

from ..graph import ComputeGraph
from ..ir import (
    AxisIndex,
    Binary,
    Cast,
    Constant,
    IndexedLoad,
    Load,
    ScalarExpression,
    TensorProgram,
    Unary,
    Where,
)
from .matching import producer_of
from .views import (
    is_iota_value,
    is_transparent_passthrough,
    scalar_constant,
    unwrap_single_element_scalar,
)

# Symbolic variable keys in a LinearForm: "" holds the integer constant.
KV_VAR = "_kv"
Q_VAR = "_q"

LinearForm = dict[str, int]

_FLIP_CMP = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}
_WIDE_INT_DTYPES = frozenset({"torch.int32", "torch.int64"})


@dataclass(frozen=True)
class BoundResult:
    """Normalized key-loop bounds extracted from one or more linear inequalities.

    - ``upper = (symbol, offset)`` means ``kv < symbol + offset``.
    - ``lower = (symbol, offset)`` means ``kv >= symbol + offset``.
    - ``causal = delta`` means ``kv <= q + delta``.
    - ``causal_lower = delta`` means ``kv >= q + delta`` (when ``allow_q_lower`` is enabled).
    - ``trivial_true`` means the inequality is unconditionally satisfied over
      ``[0, kv_length)`` and adds no new runtime clamp.
    """

    upper: tuple[str, int] | None = None
    lower: tuple[str, int] | None = None
    causal: int | None = None
    causal_lower: int | None = None
    trivial_true: bool = False


def combine_linear(left: LinearForm, right: LinearForm, sign: int = 1) -> LinearForm:
    """Return ``left + sign * right`` with zero coefficients pruned."""
    combined = dict(left)
    for term, coeff in right.items():
        combined[term] = combined.get(term, 0) + sign * coeff
    return {term: coeff for term, coeff in combined.items() if coeff}


def negate_linear(form: LinearForm) -> LinearForm:
    """Return ``-form``."""
    return {term: -coeff for term, coeff in form.items()}


def solve_kv_inequality(
    cmp_op: str,
    left: LinearForm,
    right: LinearForm,
    kv_length: int,
    *,
    kv_var: str = KV_VAR,
    q_var: str | None = Q_VAR,
    allow_q_lower: bool = False,
) -> BoundResult | None:
    """Solve ``left <cmp_op> right`` into a normalized ``BoundResult`` on ``kv_var``."""
    if cmp_op not in _FLIP_CMP:
        return None
    difference = combine_linear(left, right, -1)
    kv = difference.pop(kv_var, 0)
    if kv == 0:
        if any(term != "" for term in difference):
            return None
        diff_c = difference.get("", 0)
        satisfied = (
            (cmp_op == "le" and diff_c <= 0)
            or (cmp_op == "lt" and diff_c < 0)
            or (cmp_op == "ge" and diff_c >= 0)
            or (cmp_op == "gt" and diff_c > 0)
        )
        return BoundResult(trivial_true=True) if satisfied else None
    if kv not in {1, -1}:
        return None
    if kv == -1:
        difference = negate_linear(difference)
        cmp_op = _FLIP_CMP[cmp_op]

    constant = -difference.pop("", 0)
    terms = {term: -coeff for term, coeff in difference.items() if coeff}
    if len(terms) > 1 or any(coeff != 1 for coeff in terms.values()):
        return None
    term = next(iter(terms), None)

    if cmp_op in {"lt", "le"}:
        stop = constant + (1 if cmp_op == "le" else 0)
        if term is None:
            return BoundResult(trivial_true=True) if stop >= kv_length else None
        if q_var is not None and term == q_var:
            return BoundResult(causal=stop - 1)
        return BoundResult(upper=(term, stop))

    start = constant + (1 if cmp_op == "gt" else 0)
    if term is None:
        return BoundResult(trivial_true=True) if start <= 0 else None
    if q_var is not None and term == q_var:
        return BoundResult(causal_lower=start) if allow_q_lower else None
    return BoundResult(lower=(term, start))


def merge_bounds(left: BoundResult, right: BoundResult) -> BoundResult | None:
    """Intersect two conjunction ``BoundResult``s, tightening matching symbols."""
    if left.upper is not None and right.upper is not None:
        if left.upper[0] != right.upper[0]:
            return None
        upper: tuple[str, int] | None = (left.upper[0], min(left.upper[1], right.upper[1]))
    else:
        upper = left.upper or right.upper

    if left.lower is not None and right.lower is not None:
        if left.lower[0] != right.lower[0]:
            return None
        lower: tuple[str, int] | None = (left.lower[0], max(left.lower[1], right.lower[1]))
    else:
        lower = left.lower or right.lower

    if left.causal is not None and right.causal is not None:
        causal: int | None = min(left.causal, right.causal)
    else:
        causal = left.causal if left.causal is not None else right.causal

    if left.causal_lower is not None and right.causal_lower is not None:
        causal_lower: int | None = max(left.causal_lower, right.causal_lower)
    else:
        causal_lower = left.causal_lower if left.causal_lower is not None else right.causal_lower

    return BoundResult(
        upper=upper,
        lower=lower,
        causal=causal,
        causal_lower=causal_lower,
        trivial_true=left.trivial_true and right.trivial_true,
    )


def window_from_bounds(
    upper: tuple[str, int] | None, lower: tuple[str, int] | None
) -> int | None:
    """Sliding-window length when ``lower`` and ``upper`` bracket the same symbol."""
    if upper is None or lower is None:
        return None
    if lower[0] != upper[0] or upper[1] - lower[1] <= 0:
        return None
    return upper[1] - lower[1]


def extract_expr_linear_form(
    expr: ScalarExpression,
    scalar_loads: Mapping[str, str],
    *,
    decode: bool,
) -> LinearForm | None:
    """Extract a ``LinearForm`` in ``KV_VAR``, ``Q_VAR`` (when not ``decode``),
    and 1-element integer buffer loads (when ``decode``) from a ``ScalarExpression``."""
    if isinstance(expr, Constant):
        if isinstance(expr.value, int) and not isinstance(expr.value, bool):
            return {"": expr.value} if expr.value else {}
        return None
    if isinstance(expr, AxisIndex):
        if expr.axis == "k":
            if expr.step not in {-1, 1}:
                return None
            form: LinearForm = {KV_VAR: expr.step}
            if expr.start:
                form[""] = expr.start
            return form
        if expr.axis == "s":
            if decode:
                return {"": expr.start} if expr.start else {}
            if expr.step not in {-1, 1}:
                return None
            form = {Q_VAR: expr.step}
            if expr.start:
                form[""] = expr.start
            return form
        return None
    if isinstance(expr, Load):
        if decode and expr.load_id in scalar_loads:
            return {scalar_loads[expr.load_id]: 1}
        return None
    if isinstance(expr, Cast):
        if expr.dtype in _WIDE_INT_DTYPES:
            return extract_expr_linear_form(expr.operand, scalar_loads, decode=decode)
        return None
    if isinstance(expr, Unary) and expr.operator == "neg":
        inner = extract_expr_linear_form(expr.operand, scalar_loads, decode=decode)
        return None if inner is None else negate_linear(inner)
    if isinstance(expr, Binary) and expr.operator in {"add", "sub"}:
        left = extract_expr_linear_form(expr.lhs, scalar_loads, decode=decode)
        right = extract_expr_linear_form(expr.rhs, scalar_loads, decode=decode)
        if left is None or right is None:
            return None
        return combine_linear(left, right, 1 if expr.operator == "add" else -1)
    return None


def _split_expr_conjuncts(expr: ScalarExpression) -> list[ScalarExpression]:
    conjuncts: list[ScalarExpression] = []
    stack: list[ScalarExpression] = [expr]
    while stack:
        node = stack.pop()
        if (
            isinstance(node, Binary)
            and node.operator in {"bitwise_and", "logical_and"}
            and node.dtype == "torch.bool"
        ):
            stack.append(node.rhs)
            stack.append(node.lhs)
        else:
            conjuncts.append(node)
    return conjuncts


def _join_expr_conjuncts(conjuncts: Sequence[ScalarExpression]) -> ScalarExpression | None:
    if not conjuncts:
        return None
    expr = conjuncts[0]
    for item in conjuncts[1:]:
        expr = Binary("logical_and", expr, item, "torch.bool")
    return expr


def solve_expr_bounds(
    expr: ScalarExpression | None,
    loads: Sequence[IndexedLoad],
    kv_length: int,
    query_length: int,
    *,
    allow_q_lower: bool = False,
    allow_scalar_loads: bool | None = None,
) -> tuple[BoundResult, ScalarExpression | None]:
    """Single canonical boolean ``ScalarExpression`` linear-bound solver.

    Returns ``(bounds, remaining_expr)`` where ``bounds`` is tightened across
    all compatible conjuncts via ``merge_bounds`` and ``remaining_expr`` holds
    any unconsumed conjuncts (``None`` when exact).
    """
    if expr is None:
        return BoundResult(trivial_true=True), None

    decode = query_length == 1
    use_scalar_loads = decode if allow_scalar_loads is None else allow_scalar_loads
    scalar_loads = {
        load.id: load.value_id
        for load in loads
        if load.source_shape is not None
        and prod(load.source_shape) == 1
        and load.dtype in _WIDE_INT_DTYPES
    }
    conjuncts = _split_expr_conjuncts(expr)
    accumulated = BoundResult(trivial_true=True)
    lower_conjuncts: list[ScalarExpression] = []
    remaining: list[ScalarExpression] = []

    for node in conjuncts:
        if isinstance(node, Constant) and node.value is True:
            continue
        solved: BoundResult | None = None
        if isinstance(node, Binary) and node.operator in _FLIP_CMP:
            left = extract_expr_linear_form(node.lhs, scalar_loads, decode=use_scalar_loads)
            right = extract_expr_linear_form(node.rhs, scalar_loads, decode=use_scalar_loads)
            if left is not None and right is not None:
                solved = solve_kv_inequality(
                    node.operator,
                    left,
                    right,
                    kv_length,
                    kv_var=KV_VAR,
                    q_var=None if decode else Q_VAR,
                    allow_q_lower=allow_q_lower,
                )
        if solved is None:
            remaining.append(node)
            continue
        if solved.trivial_true:
            continue
        merged = merge_bounds(accumulated, solved)
        if merged is None:
            remaining.append(node)
            continue
        accumulated = merged
        if solved.lower is not None:
            lower_conjuncts.append(node)

    if (
        accumulated.lower is not None
        and window_from_bounds(accumulated.upper, accumulated.lower) is None
    ):
        remaining.extend(lower_conjuncts)
        accumulated = BoundResult(
            upper=accumulated.upper,
            lower=None,
            causal=accumulated.causal,
            causal_lower=accumulated.causal_lower,
            trivial_true=accumulated.trivial_true,
        )

    return accumulated, _join_expr_conjuncts(remaining)


# ---------------------------------------------------------------------------
# ComputeGraph -> ScalarExpression adapter (delegates to solve_expr_bounds)
# ---------------------------------------------------------------------------


def _is_query_axis_iota(value_id: str, q_len: int | None, graph: ComputeGraph) -> bool:
    if q_len is None or q_len <= 1:
        return False
    val = graph.values.get(value_id)
    if val is None or val.shape is None or len(val.shape) < 2:
        return False
    if val.shape[-2] != q_len or val.shape[-1] != 1 or prod(val.shape[:-2]) != 1:
        return False
    return is_iota_value(value_id, q_len, graph)


def _is_key_axis_iota(value_id: str, kv_len: int, graph: ComputeGraph) -> bool:
    val = graph.values.get(value_id)
    if val is None or val.shape is None or not val.shape:
        return False
    if val.shape[-1] != kv_len or prod(val.shape[:-1]) != 1:
        return False
    return is_iota_value(value_id, kv_len, graph)


def compose_graph_mask_expr(
    value_id: str,
    kv_len: int,
    graph: ComputeGraph,
    *,
    q_len: int | None = None,
) -> tuple[ScalarExpression, tuple[IndexedLoad, ...]]:
    """Compose a boolean/integer ``ComputeGraph`` mask subgraph into a single
    ``ScalarExpression`` over ``AxisIndex("k")``, ``AxisIndex("s")``, and
    1-element scalar ``IndexedLoad``s so ``solve_expr_bounds`` handles every
    attention mask uniformly."""
    loads: list[IndexedLoad] = []
    load_id_by_val: dict[str, str] = {}

    def _scalar_load(vid: str) -> Load:
        if vid not in load_id_by_val:
            val = graph.values[vid]
            lid = f"bound:{len(loads)}"
            load_id_by_val[vid] = lid
            loads.append(
                IndexedLoad(
                    id=lid,
                    value_id=vid,
                    axes=(0,) * len(val.shape or ()),
                    strides=val.strides or (),
                    dtype=val.dtype or "torch.int64",
                    source_shape=val.shape or (1,),
                )
            )
        val = graph.values[vid]
        return Load(load_id_by_val[vid], val.dtype or "torch.int64")

    def _opaque(vid: str) -> Load:
        val = graph.values.get(vid)
        dtype = (val.dtype if val is not None and val.dtype else "torch.bool")
        return Load(f"opaque:{vid}", dtype)

    def _walk(vid: str, seen: frozenset[str]) -> ScalarExpression:
        if vid in seen:
            return _opaque(vid)
        next_seen = seen | {vid}
        const = scalar_constant(vid, graph)
        if isinstance(const, bool):
            return Constant(const, "torch.bool")
        if isinstance(const, int):
            return Constant(const, "torch.int64")
        if _is_query_axis_iota(vid, q_len, graph):
            return AxisIndex("s", "torch.int64")
        if _is_key_axis_iota(vid, kv_len, graph):
            return AxisIndex("k", "torch.int64")
        scalar = unwrap_single_element_scalar(vid, graph)
        if scalar is not None:
            base_expr: ScalarExpression = _scalar_load(scalar[0])
            if scalar[1]:
                base_expr = Binary(
                    "add", base_expr, Constant(scalar[1], "torch.int64"), "torch.int64"
                )
            return base_expr

        op = producer_of(vid, graph)
        if op is None:
            return _opaque(vid)
        if is_transparent_passthrough(
            op,
            graph=graph,
            allow_copy=True,
            allow_cast=True,
            allow_view_dtype=True,
            allow_prefix_slice=True,
        ):
            return _walk(op.operands[0], next_seen)

        prog = op.tensor_program
        if not isinstance(prog, TensorProgram) or prog.family != "elementwise":
            return _opaque(vid)
        loads_by_id = {ld.id: ld.value_id for ld in prog.loads}

        def _subst(node: ScalarExpression) -> ScalarExpression:
            if isinstance(node, Load):
                src_vid = loads_by_id.get(node.load_id)
                return _walk(src_vid, next_seen) if src_vid is not None else node
            if isinstance(node, Binary):
                return Binary(node.operator, _subst(node.lhs), _subst(node.rhs), node.dtype)
            if isinstance(node, Unary):
                return Unary(node.operator, _subst(node.operand), node.dtype)
            if isinstance(node, Cast):
                return Cast(_subst(node.operand), node.dtype, node.rounding)
            if isinstance(node, Where):
                return Where(
                    _subst(node.condition),
                    _subst(node.true_value),
                    _subst(node.false_value),
                    node.dtype,
                )
            return node

        return _subst(prog.combine)

    return _walk(value_id, frozenset()), tuple(loads)


def solve_graph_cond_bounds(
    cond_id: str,
    kv_len: int,
    graph: ComputeGraph,
    *,
    q_len: int | None = None,
    allow_q_lower: bool = False,
    allow_scalar_loads: bool = True,
    partial: bool = False,
) -> BoundResult | None:
    """Solve linear bounds on a ``ComputeGraph`` boolean condition by composing it
    into a ``ScalarExpression`` and running the single ``solve_expr_bounds`` solver."""
    expr, loads = compose_graph_mask_expr(cond_id, kv_len, graph, q_len=q_len)
    effective_q = 1 if q_len is None else q_len
    bounds, remaining = solve_expr_bounds(
        expr,
        loads,
        kv_len,
        effective_q,
        allow_q_lower=allow_q_lower,
        allow_scalar_loads=allow_scalar_loads,
    )
    if not partial:
        return None if remaining is not None else bounds
    if (
        bounds.upper is None
        and bounds.lower is None
        and bounds.causal is None
        and bounds.causal_lower is None
        and not bounds.trivial_true
    ):
        return None
    if remaining is not None and (
        bounds.upper is None
        and bounds.lower is None
        and bounds.causal is None
        and bounds.causal_lower is None
    ):
        return None
    return bounds


__all__ = [
    "KV_VAR",
    "Q_VAR",
    "BoundResult",
    "LinearForm",
    "combine_linear",
    "compose_graph_mask_expr",
    "extract_expr_linear_form",
    "merge_bounds",
    "negate_linear",
    "solve_expr_bounds",
    "solve_graph_cond_bounds",
    "solve_kv_inequality",
    "window_from_bounds",
]
