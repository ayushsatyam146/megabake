"""Canonical affine index, coordinate evaluation, and stride algebra for MegaBake IR."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from .ir import (
    AxisAffine,
    AxisExpression,
    AxisIndex,
    AxisTerm,
    Binary,
    Constant,
    DataIndex,
    ExprIndex,
    ScalarExpression,
    iter_expr,
)


def expression_axes(expression: ScalarExpression) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(node.axis for node in iter_expr(expression) if isinstance(node, AxisIndex))
    )


def axis_references(axis: AxisExpression) -> tuple[str, ...]:
    if isinstance(axis, str):
        return (axis,)
    if isinstance(axis, (int, DataIndex)):
        return ()
    if isinstance(axis, ExprIndex):
        return expression_axes(axis.expr)
    return tuple(dict.fromkeys(term.axis for term in axis.terms))


def axes_referenced(axes: Sequence[object]) -> frozenset[str]:
    found: set[str] = set()
    for axis in axes:
        if isinstance(axis, str):
            found.add(axis)
        elif isinstance(axis, AxisAffine):
            found.update(term.axis for term in axis.terms)
        elif isinstance(axis, ExprIndex):
            found.update(expression_axes(axis.expr))
    return frozenset(found)


def eval_affine(axis: AxisExpression, coordinates: Mapping[str, int]) -> int:
    if isinstance(axis, str):
        return coordinates[axis]
    if isinstance(axis, int):
        return axis
    if not isinstance(axis, AxisAffine):
        raise TypeError(f"cannot evaluate non-affine axis {axis!r}")
    value = axis.offset
    for term in axis.terms:
        coordinate = coordinates[term.axis] // term.divisor
        if term.modulus:
            coordinate %= term.modulus
        value += coordinate * term.scale
    return value


def affine_bounds(affine: AxisAffine, domain_sizes: Mapping[str, int]) -> tuple[int, int]:
    lo = affine.offset
    hi = affine.offset
    for term in affine.terms:
        size = domain_sizes[term.axis]
        dom_max = max(size - 1, 0)
        q_max = dom_max // term.divisor if term.divisor > 1 else dom_max
        t_hi = min(q_max, term.modulus - 1) if term.modulus > 0 else q_max
        if term.scale >= 0:
            hi += t_hi * term.scale
        else:
            lo += t_hi * term.scale
    return lo, hi


def compose_axis(
    axis: AxisExpression,
    mapping: Mapping[str, int | str | AxisAffine],
) -> AxisExpression | None:
    if isinstance(axis, int):
        return axis
    if isinstance(axis, str):
        return mapping.get(axis)
    if isinstance(axis, AxisAffine):
        terms: list[AxisTerm] = []
        offset = axis.offset
        for term in axis.terms:
            mapped = mapping.get(term.axis)
            if mapped is None:
                return None
            if isinstance(mapped, int):
                if term.divisor != 1 or term.modulus != 0:
                    q = mapped // term.divisor
                    if term.modulus:
                        q %= term.modulus
                    offset += q * term.scale
                else:
                    offset += mapped * term.scale
            elif isinstance(mapped, str):
                terms.append(replace(term, axis=mapped))
            elif (
                isinstance(mapped, AxisAffine)
                and term.divisor == 1
                and term.modulus == 0
                and len(mapped.terms) == 1
            ):
                offset += mapped.offset * term.scale
                terms.append(
                    replace(mapped.terms[0], scale=mapped.terms[0].scale * term.scale)
                )
            else:
                return None
        return AxisAffine(tuple(terms), offset) if terms else offset
    return None


def compose_axes(
    axes: Sequence[AxisExpression],
    mapping: Mapping[str, int | str | AxisAffine],
) -> tuple[AxisExpression, ...] | None:
    out: list[AxisExpression] = []
    for axis in axes:
        rewritten = compose_axis(axis, mapping)
        if rewritten is None:
            return None
        out.append(rewritten)
    return tuple(out)


def affine_to_expr(affine: AxisAffine, dtype: str = "torch.int64") -> ScalarExpression:
    expr: ScalarExpression | None = None
    for term in affine.terms:
        piece: ScalarExpression = AxisIndex(term.axis, dtype)
        if term.divisor != 1:
            piece = Binary("floor_div", piece, Constant(term.divisor, dtype), dtype)
        if term.modulus != 0:
            piece = Binary("remainder", piece, Constant(term.modulus, dtype), dtype)
        if term.scale != 1:
            piece = Binary("mul", piece, Constant(term.scale, dtype), dtype)
        expr = piece if expr is None else Binary("add", expr, piece, dtype)
    if expr is None:
        return Constant(affine.offset, dtype)
    if affine.offset > 0:
        return Binary("add", expr, Constant(affine.offset, dtype), dtype)
    if affine.offset < 0:
        return Binary("sub", expr, Constant(-affine.offset, dtype), dtype)
    return expr


def contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides: list[int] = []
    stride = 1
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    return tuple(reversed(strides))


__all__ = [
    "affine_bounds",
    "affine_to_expr",
    "axes_referenced",
    "axis_references",
    "compose_axes",
    "compose_axis",
    "contiguous_strides",
    "eval_affine",
    "expression_axes",
]
