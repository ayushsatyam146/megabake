"""Scalar expression, axis-coordinate, load-access, and cast emission for CUDA CuTe DSL.

Stateless and explicit: hoisted/register-bound loads are passed via the explicit
``load_exprs`` mapping parameter rather than mutating a global ``ContextVar``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ....graph import DTYPE_BYTES
from ....ir import (
    Accumulator,
    AxisAffine,
    AxisExpression,
    AxisIndex,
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
    expr_has_accumulator,
    iter_expr,
)
from ..runtime.primitives import CUTLASS_TYPES


class UnsupportedExpression(ValueError):
    """Raised when a scalar IR expression, axis, or dtype cannot be lowered to CuTe DSL."""


@dataclass(frozen=True)
class TypedExpression:
    """Emitted CuTe DSL scalar expression paired with its PyTorch dtype string."""

    code: str
    dtype: str


_BINARY_SYMBOLS: dict[str, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "floor_div": "//",
    "bitwise_and": "&",
    # Integer coordinates only; float remainder follows Python and differs.
    "remainder": "%",
    "bitwise_or": "|",
    "bitwise_xor": "^",
    # Logical operators are lowered for boolean operands only.
    "logical_and": "&",
    "logical_or": "|",
    "logical_xor": "^",
    "eq": "==",
    "ne": "!=",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
}

_ARITHMETIC = frozenset({"add", "sub", "mul", "div"})
_COMPARISON_OPS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})
HALF_DTYPES = frozenset({"torch.bfloat16", "torch.float16"})
_HALF_DTYPES = HALF_DTYPES
_FLOAT_ORDER = ("torch.float16", "torch.bfloat16", "torch.float32", "torch.float64")
_INT_ORDER = (
    "torch.bool",
    "torch.uint8",
    "torch.int8",
    "torch.int16",
    "torch.int32",
    "torch.int64",
)

_UNARY_FUNCTIONS: dict[str, str] = {
    "abs": "cute.abs",
    "sigmoid": "sigmoid",
    "reciprocal": "reciprocal",
    "tanh": "cute.tanh",
    "rsqrt": "cute.rsqrt",
    "sqrt": "cute.sqrt",
    "exp": "cute.exp",
    "exp2": "cute.math.exp2",
    "expm1": "cute.math.expm1",
    "log": "cute.math.log",
    "log1p": "cute.math.log1p",
    "log2": "cute.math.log2",
    "erf": "cute.math.erf",
    "floor": "cute.math.floor",
    "ceil": "cute.math.ceil",
    "trunc": "cute.math.trunc",
    "cos": "cute.cos",
    "sin": "cute.sin",
}

# Strided per-thread loops with at most this many iterations unroll fully so
# independent loads stay in flight together.
DEFAULT_UNROLL_ITERATIONS = 16


def cutlass_dtype(dtype: str) -> str:
    """Return the CuTe/CUTLASS scalar type string for PyTorch ``dtype``."""
    try:
        return CUTLASS_TYPES[dtype]
    except KeyError as error:
        raise UnsupportedExpression(f"unsupported dtype {dtype}") from error


def dtype_bytes(dtype: str) -> int:
    """Return the element byte width for PyTorch ``dtype``."""
    try:
        return DTYPE_BYTES[dtype]
    except KeyError as error:
        raise UnsupportedExpression(f"unsupported dtype {dtype}") from error


def format_constant(value: float | bool) -> str:
    """Format a Python scalar literal safely for CuTe DSL codegen."""
    if isinstance(value, float):
        if math.isnan(value):
            return 'float("nan")'
        if math.isinf(value):
            return 'float("-inf")' if value < 0 else 'float("inf")'
    return repr(value)


def float32_literal(value: float) -> str:
    """Emit a CuTe-traceable ``cutlass.Float32(...)`` constant (NaN/Inf safe)."""
    return f"cutlass.Float32({format_constant(float(value))})"


def cast_expression(value: TypedExpression, dtype: str) -> TypedExpression:
    """Emit an explicit ``.to(<type>)`` cast when ``value.dtype != dtype``."""
    target_type = cutlass_dtype(dtype)
    if value.dtype == dtype:
        return value
    return TypedExpression(f"({value.code}).to({target_type})", dtype)


def binding_indices(loads: Sequence[IndexedLoad]) -> dict[str, int]:
    """Map each load ID to its ``tensor_bindings`` slot in first-load value order."""
    values = tuple(dict.fromkeys(load.value_id for load in loads))
    return {load.id: values.index(load.value_id) for load in loads}


def ordered_reduction_operator(expression: ScalarExpression) -> str | None:
    """Return the binary reduction operator when exactly one side uses ``Accumulator``."""
    if not isinstance(expression, Binary):
        return None
    left = expr_has_accumulator(expression.lhs)
    right = expr_has_accumulator(expression.rhs)
    return expression.operator if left != right else None


def is_add_reduction(expression: ScalarExpression) -> bool:
    """True when ``expression`` is an ordered addition into ``Accumulator``."""
    return ordered_reduction_operator(expression) == "add"


def contains_axis_index(expression: ScalarExpression | None) -> bool:
    """True when ``expression`` references any ``AxisIndex`` node."""
    return any(isinstance(node, AxisIndex) for node in iter_expr(expression))


def paired_contraction_loads(program: TensorProgram) -> bool:
    """True when ``program.post`` reads ``Accumulator(index=1)`` (paired gate+up)."""
    return program.post is not None and any(
        isinstance(node, Accumulator) and node.index == 1 for node in iter_expr(program.post)
    )


def epilogue_loads(program: TensorProgram) -> tuple[IndexedLoad, ...]:
    """Loads read by a contraction's fused epilogue beyond the GEMM operands."""
    return program.loads[3:] if paired_contraction_loads(program) else program.loads[2:]


def emit_axis_expr(
    axis: AxisExpression,
    axis_coordinates: Mapping[str, str],
    loads: Sequence[IndexedLoad] = (),
    *,
    load_exprs: Mapping[str, str] | None = None,
) -> str:
    """Emit a CuTe DSL integer coordinate expression for ``axis``."""
    if isinstance(axis, str):
        try:
            return axis_coordinates[axis]
        except KeyError as error:
            raise UnsupportedExpression(f"unknown axis {axis!r}") from error
    if isinstance(axis, int):
        return str(axis)
    if isinstance(axis, DataIndex):
        if load_exprs is not None and axis.load_id in load_exprs:
            return load_exprs[axis.load_id]
        indices = binding_indices(loads)
        for candidate in loads:
            if candidate.id == axis.load_id:
                return emit_load_access(
                    candidate,
                    indices[candidate.id],
                    loads,
                    axis_coordinates,
                    load_exprs=load_exprs,
                ).code
        raise UnsupportedExpression(f"unknown data index {axis.load_id}")
    if isinstance(axis, ExprIndex):
        value = emit_expression(
            axis.expr,
            binding_indices(loads),
            axis_coordinates,
            loads,
            load_exprs=load_exprs,
        )
        return cast_expression(value, "torch.int64").code
    if not isinstance(axis, AxisAffine):
        raise UnsupportedExpression(f"unsupported indexed axis {axis!r}")
    code = str(axis.offset)
    for term in axis.terms:
        coordinate = axis_coordinates[term.axis]
        if term.divisor != 1:
            coordinate = f"({coordinate} // {term.divisor})"
        if term.modulus:
            coordinate = f"({coordinate} % {term.modulus})"
        if term.scale != 1:
            coordinate = f"({coordinate} * {term.scale})"
        code = f"{code} + {coordinate}"
    return f"({code})"


def emit_load_offset(
    axes: Sequence[AxisExpression],
    strides: Sequence[int],
    coord_names: Mapping[str, str],
    loads: Sequence[IndexedLoad] = (),
    *,
    load_exprs: Mapping[str, str] | None = None,
) -> str:
    """Emit a linear ``cutlass.Int64`` element offset expression for strided indexing."""
    terms: list[str] = []
    for axis, stride in zip(axes, strides, strict=True):
        if stride == 0 or axis == 0:
            continue
        if isinstance(axis, int):
            terms.append(f"cutlass.Int64({axis * stride})")
        elif isinstance(axis, str):
            terms.append(f"cutlass.Int64({coord_names[axis]}) * cutlass.Int64({stride})")
        elif isinstance(axis, AxisAffine):
            affine_code = emit_axis_expr(axis, coord_names, loads, load_exprs=load_exprs)
            terms.append(f"cutlass.Int64({affine_code}) * cutlass.Int64({stride})")
        else:
            raise UnsupportedExpression(f"unsupported offset axis {axis!r}")
    return " + ".join(terms) if terms else "cutlass.Int64(0)"


def emit_load_access(
    load: IndexedLoad,
    binding_index: int,
    loads: Sequence[IndexedLoad],
    axis_coordinates: Mapping[str, str],
    *,
    load_exprs: Mapping[str, str] | None = None,
) -> TypedExpression:
    """Emit a bounds-checked CuTe tensor element read for ``load``."""
    coordinates: list[str] = []
    bounds: list[str] = []
    for axis in load.axes:
        coordinate = emit_axis_expr(axis, axis_coordinates, loads, load_exprs=load_exprs)
        coordinates.append(coordinate)
        if load.source_shape is not None and not isinstance(axis, DataIndex):
            size = load.source_shape[len(coordinates) - 1]
            bounds.append(f"0 <= ({coordinate}) < {size}")
    coordinate_code = ", ".join(coordinates) or "0"
    access = f"tensor_bindings[{binding_index}][{coordinate_code}]"
    if bounds:
        zero = f"{cutlass_dtype(load.dtype)}(0)"
        access = f"({access} if {' and '.join(bounds)} else {zero})"
    return TypedExpression(access, load.dtype)


def emit_expression(
    expression: ScalarExpression,
    load_indices: Mapping[str, int],
    axis_coordinates: Mapping[str, str],
    loads: Sequence[IndexedLoad],
    *,
    load_exprs: Mapping[str, str] | None = None,
) -> TypedExpression:
    """Emit a CuTe DSL expression string for ``expression``.

    ``load_exprs`` optionally maps ``load_id -> pre-evaluated variable/expr`` so
    callers can hoist loads into registers or vectorized fragments without
    mutating any global state.
    """
    if isinstance(expression, Load):
        if load_exprs is not None and expression.load_id in load_exprs:
            load = next(
                (candidate for candidate in loads if candidate.id == expression.load_id),
                None,
            )
            dtype = load.dtype if load is not None else expression.dtype
            return TypedExpression(load_exprs[expression.load_id], dtype)
        index = load_indices.get(expression.load_id)
        if index is None:
            raise UnsupportedExpression(f"unknown load {expression.load_id}")
        load = next(candidate for candidate in loads if candidate.id == expression.load_id)
        return emit_load_access(load, index, loads, axis_coordinates, load_exprs=load_exprs)

    if isinstance(expression, Constant):
        return TypedExpression(
            f"{cutlass_dtype(expression.dtype)}({format_constant(expression.value)})",
            expression.dtype,
        )

    if isinstance(expression, Accumulator):
        name = "accumulator" if expression.index == 0 else f"accumulator_{expression.index}"
        return TypedExpression(name, expression.dtype)

    if isinstance(expression, AxisIndex):
        coordinate = axis_coordinates.get(expression.axis)
        if coordinate is None:
            raise UnsupportedExpression(f"unknown axis {expression.axis}")
        coord_code = coordinate
        if expression.step != 1:
            coord_code = f"({coord_code} * {expression.step})"
        if expression.start != 0:
            coord_code = f"({coord_code} + {expression.start})"
        return cast_expression(TypedExpression(coord_code, "torch.int64"), expression.dtype)

    if isinstance(expression, Unary):
        operand = cast_expression(
            emit_expression(
                expression.operand,
                load_indices,
                axis_coordinates,
                loads,
                load_exprs=load_exprs,
            ),
            expression.dtype,
        )
        return TypedExpression(_unary_code(expression.operator, operand), expression.dtype)

    if isinstance(expression, Binary):
        left = emit_expression(
            expression.lhs, load_indices, axis_coordinates, loads, load_exprs=load_exprs
        )
        right = emit_expression(
            expression.rhs, load_indices, axis_coordinates, loads, load_exprs=load_exprs
        )
        if expression.operator in _COMPARISON_OPS:
            comparison_dtype = _comparison_dtype(left.dtype, right.dtype)
            left = cast_expression(left, comparison_dtype)
            right = cast_expression(right, comparison_dtype)
        else:
            left = cast_expression(left, expression.dtype)
            right = cast_expression(right, expression.dtype)

        if expression.operator == "pow":
            rhs_const = (
                expression.rhs.operand if isinstance(expression.rhs, Cast) else expression.rhs
            )
            if (
                isinstance(rhs_const, Constant)
                and not isinstance(rhs_const.value, bool)
                and rhs_const.value in (2, 2.0)
            ):
                code = f"({left.code} * {left.code})"
            else:
                code = f"cute.pow({left.code}, {right.code})"
        elif expression.operator == "maximum":
            code = f"cute.arch.fmax({left.code}, {right.code}, nan=True)"
        elif expression.operator == "minimum":
            code = f"cute.arch.fmin({left.code}, {right.code}, nan=True)"
        else:
            symbol = _BINARY_SYMBOLS.get(expression.operator)
            if symbol is None:
                raise UnsupportedExpression(f"unsupported binary operator {expression.operator}")
            if expression.dtype in _HALF_DTYPES and expression.operator in _ARITHMETIC:
                # PyTorch computes half-precision arithmetic in float32 and
                # rounds each result, preserving every intermediate rounding
                # point when operations are fused.
                left = cast_expression(left, "torch.float32")
                right = cast_expression(right, "torch.float32")
                if expression.operator == "div" and _is_exp_plus_one(expression.rhs):
                    expr_code = f"({left.code} * cute.arch.rcp_approx({right.code}))"
                else:
                    expr_code = f"({left.code} {symbol} {right.code})"
                return cast_expression(
                    TypedExpression(expr_code, "torch.float32"),
                    expression.dtype,
                )
            if (
                expression.operator == "div"
                and expression.dtype == "torch.float32"
                and _is_exp_plus_one(expression.rhs)
            ):
                code = f"({left.code} * cute.arch.rcp_approx({right.code}))"
            else:
                code = f"({left.code} {symbol} {right.code})"
        return TypedExpression(code, expression.dtype)

    if isinstance(expression, Where):
        condition = cast_expression(
            emit_expression(
                expression.condition,
                load_indices,
                axis_coordinates,
                loads,
                load_exprs=load_exprs,
            ),
            "torch.bool",
        )
        true_value = cast_expression(
            emit_expression(
                expression.true_value,
                load_indices,
                axis_coordinates,
                loads,
                load_exprs=load_exprs,
            ),
            expression.dtype,
        )
        false_value = cast_expression(
            emit_expression(
                expression.false_value,
                load_indices,
                axis_coordinates,
                loads,
                load_exprs=load_exprs,
            ),
            expression.dtype,
        )
        # Parenthesized as a whole so nested selects never bind to neighbours.
        return TypedExpression(
            f"(({true_value.code}) if ({condition.code}) else ({false_value.code}))",
            expression.dtype,
        )

    if isinstance(expression, Cast):
        return cast_expression(
            emit_expression(
                expression.operand,
                load_indices,
                axis_coordinates,
                loads,
                load_exprs=load_exprs,
            ),
            expression.dtype,
        )

    raise UnsupportedExpression(f"unsupported scalar expression {expression!r}")


def coordinate_lines(
    shape: Sequence[int],
    strides: Sequence[int],
    value: str = "linear_index",
    *,
    suffix: str = "",
    indent: str = "            ",
) -> str:
    """Decompose a flat index into stride-ordered coordinates ``o{i}{suffix}``."""
    if len(shape) != len(strides):
        raise UnsupportedExpression("output shape and strides do not match")
    lines: list[str] = []
    remainder = value
    axes = sorted(
        range(len(shape)),
        key=lambda index: (strides[index] == 0, strides[index], index),
    )
    for position, index in enumerate(axes):
        size = shape[index]
        coordinate = f"o{index}{suffix}"
        lines.append(f"{indent}{coordinate} = {remainder} % {size}\n")
        if position < len(axes) - 1:
            lines.append(f"{indent}{remainder} = {remainder} // {size}\n")
    return "".join(lines)


def row_major_lines(
    domains: Sequence[Any], names: Mapping[str, str], value: str, indent: str
) -> str:
    """Decompose ``value`` into row-major coordinates without reassigning a
    remainder variable (keeps the CuTe DSL preprocessor recursion shallow)."""
    lines: list[str] = []
    stride = 1
    for domain in reversed(domains):
        lines.append(f"{indent}{names[domain.axis]} = ({value} // {stride}) % {domain.size}")
        stride *= domain.size
    return "\n".join(lines) + "\n"


def strided_range(
    start: str,
    size: int,
    threads: int,
    *,
    unroll_limit: int = DEFAULT_UNROLL_ITERATIONS,
) -> str:
    """``cutlass.range`` over ``start, start + threads, ...`` below ``size``."""
    unroll = ", unroll_full=True" if -(-size // threads) <= unroll_limit else ""
    return f"cutlass.range({start}, {size}, {threads}{unroll})"


def gather_bounds_lines(
    load: IndexedLoad, hoisted_names: Mapping[str, str], *, indent: str = "            "
) -> str:
    """Emit warp-voted ``trap_if`` guards for data-indexed gather coordinates."""
    lines = ""
    for position, axis in enumerate(load.axes):
        if not isinstance(axis, DataIndex) or load.source_shape is None:
            continue
        index = hoisted_names[axis.load_id]
        size = load.source_shape[position]
        lines += f"{indent}trap_if({index} < 0 or {index} >= {size})\n"
    return lines


def scatter_bounds_lines(
    store: Any,
    hoisted_names: Mapping[str, str],
    active_guard: str,
    *,
    indent: str = "            ",
) -> str:
    """Emit warp-voted ``trap_if`` guards for data-indexed scatter coordinates."""
    lines = ""
    target_shape = store.target_shape or store.shape
    for position, axis in enumerate(store.axes or ()):
        if not isinstance(axis, DataIndex):
            continue
        index = hoisted_names[axis.load_id]
        size = target_shape[position]
        lines += f"{indent}trap_if(({active_guard}) and ({index} < 0 or {index} >= {size}))\n"
    return lines


def _unary_code(operator: str, operand: TypedExpression) -> str:
    if operator == "relu":
        zero = f"{cutlass_dtype(operand.dtype)}(0)"
        return f"(({operand.code}) if (({operand.code}) > {zero}) else {zero})"
    if operator == "neg":
        return f"(-({operand.code}))"
    if operator == "logical_not":
        false = f"{cutlass_dtype(operand.dtype)}(False)"
        return f"(({operand.code}) == {false})"
    function = _UNARY_FUNCTIONS.get(operator)
    if function is None:
        raise UnsupportedExpression(f"unsupported unary operator {operator}")
    if operand.dtype in _HALF_DTYPES:
        # PyTorch opmath: half-precision math runs in float32 and rounds once.
        widened = cast_expression(operand, "torch.float32")
        return cast_expression(
            TypedExpression(
                _unary_function_code(function, widened, fast_half=True), "torch.float32"
            ),
            operand.dtype,
        ).code
    return _unary_function_code(function, operand, fast_half=False)


def _is_exp_plus_one(expression: Any) -> bool:
    """True when ``expression`` computes ``1 + exp(...)`` (strictly >= 1.0)."""
    while isinstance(expression, Cast):
        expression = expression.operand
    if not isinstance(expression, Binary) or expression.operator != "add":
        return False

    def _is_one(node: Any) -> bool:
        while isinstance(node, Cast):
            node = node.operand
        return isinstance(node, Constant) and not isinstance(node.value, bool) and node.value in (
            1,
            1.0,
        )

    def _is_exp(node: Any) -> bool:
        while isinstance(node, Cast):
            node = node.operand
        return isinstance(node, Unary) and node.operator in {"exp", "exp2"}

    return (_is_one(expression.lhs) and _is_exp(expression.rhs)) or (
        _is_exp(expression.lhs) and _is_one(expression.rhs)
    )


def _unary_function_code(
    function: str, operand: TypedExpression, *, fast_half: bool = False
) -> str:
    one = f"{cutlass_dtype(operand.dtype)}(1.0)"
    if function == "sigmoid":
        if fast_half and operand.dtype == "torch.float32":
            denom = (
                f"({one} + cute.math.exp2(-({operand.code}) * "
                f"{cutlass_dtype(operand.dtype)}(1.4426950408889634), fastmath=True))"
            )
            return f"cute.arch.rcp_approx({denom})"
        return f"({one} / ({one} + cute.exp(-({operand.code}))))"
    if function == "cute.exp":
        if fast_half and operand.dtype == "torch.float32":
            return (
                f"cute.math.exp2(({operand.code}) * "
                f"{cutlass_dtype(operand.dtype)}(1.4426950408889634), fastmath=True)"
            )
        return f"cute.exp({operand.code})"
    if function == "reciprocal":
        return f"({one} / ({operand.code}))"
    return f"{function}({operand.code})"


def _comparison_dtype(left: str, right: str) -> str:
    if left == right:
        return left
    left_float = left in _FLOAT_ORDER
    right_float = right in _FLOAT_ORDER
    if left_float and right_float:
        if {left, right} == {"torch.float16", "torch.bfloat16"}:
            return "torch.float32"
        return left if _FLOAT_ORDER.index(left) > _FLOAT_ORDER.index(right) else right
    if left_float:
        return left
    if right_float:
        return right
    if left == "torch.bool":
        return right
    if right == "torch.bool":
        return left
    return left if _INT_ORDER.index(left) > _INT_ORDER.index(right) else right


__all__ = [
    "DEFAULT_UNROLL_ITERATIONS",
    "HALF_DTYPES",
    "TypedExpression",
    "UnsupportedExpression",
    "binding_indices",
    "cast_expression",
    "contains_axis_index",
    "coordinate_lines",
    "cutlass_dtype",
    "dtype_bytes",
    "emit_axis_expr",
    "emit_expression",
    "emit_load_access",
    "emit_load_offset",
    "epilogue_loads",
    "float32_literal",
    "format_constant",
    "gather_bounds_lines",
    "is_add_reduction",
    "ordered_reduction_operator",
    "paired_contraction_loads",
    "row_major_lines",
    "scatter_bounds_lines",
    "strided_range",
]
