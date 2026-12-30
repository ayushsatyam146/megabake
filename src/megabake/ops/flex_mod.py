"""Key-loop bound extraction from canonicalized ``FlexAttentionProgram`` mod expressions.

FX subgraph lowering for ``score_mod`` / ``mask_mod`` lives in Stage-2
``megabake.flex_lowering`` so ``ops/*`` stays completely free of ``torch`` FX
graph translation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..flex_lowering import COORDINATE_AXES, RAW_SCORE
from ..ir import IndexedLoad, ScalarExpression, expr_load_ids
from .bounds import solve_expr_bounds, window_from_bounds


@dataclass(frozen=True)
class KeyBounds:
    """Key-loop bounds extracted from a canonicalized ``mask_mod`` ``ScalarExpression``.

    - ``upper`` = ``(buffer_value_id, stop)``: keys below ``buffer[0] + stop``;
    - ``window``: of those, only the last ``window`` (0: all);
    - ``causal`` = ``c``: keys up to ``q_idx + c`` (prefill only);
    - ``remaining_expr`` / ``remaining_loads``: residual mask conjuncts not
      expressed by the bounds above (``None`` / ``()`` when ``exact`` is True).
    """

    upper: tuple[str, int] | None = None
    window: int = 0
    causal: int | None = None
    remaining_expr: ScalarExpression | None = None
    remaining_loads: tuple[IndexedLoad, ...] = ()
    exact: bool = False


def flex_key_bounds(
    mask_expr: ScalarExpression | None,
    mask_loads: Sequence[IndexedLoad],
    kv_length: int,
    query_length: int,
) -> KeyBounds:
    """Extract key-loop bounds from a canonicalized ``mask_mod`` expression via
    ``ops.bounds.solve_expr_bounds`` (merging all compatible conjuncts so tighter
    bounds always win)."""
    if mask_expr is None:
        return KeyBounds(exact=True)

    bounds, remaining_expr = solve_expr_bounds(mask_expr, mask_loads, kv_length, query_length)
    decode = query_length == 1
    window = window_from_bounds(bounds.upper, bounds.lower) or 0
    used_load_ids = expr_load_ids(remaining_expr)
    remaining_loads = tuple(load for load in mask_loads if load.id in used_load_ids)
    return KeyBounds(
        upper=bounds.upper if decode else None,
        window=window if decode else 0,
        causal=None if decode else bounds.causal,
        remaining_expr=remaining_expr,
        remaining_loads=remaining_loads,
        exact=remaining_expr is None,
    )


__all__ = [
    "COORDINATE_AXES",
    "RAW_SCORE",
    "KeyBounds",
    "flex_key_bounds",
]
