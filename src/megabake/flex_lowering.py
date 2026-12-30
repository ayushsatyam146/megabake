"""Stage-2 FX lowering for ``flex_attention`` ``score_mod`` and ``mask_mod`` subgraphs.

Lives alongside ``lowering.py`` (Stage 2) so ``lowering.py`` never imports upward
into Stage-4 semantic matchers (``ops/*``), and ``ops/*`` stays free of PyTorch FX
subgraph translation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from .graph import Value
from .ir import (
    BINARY_OP_TRAITS,
    AxisExpression,
    AxisIndex,
    Binary,
    Cast,
    Constant,
    ExprIndex,
    IndexedLoad,
    Load,
    ScalarExpression,
    Unary,
    UnsupportedLowering,
    Where,
    cast_rounding,
)

RAW_SCORE = "attention:raw_score"
COORDINATE_AXES = ("b", "h", "s", "k")

_BINARY = {
    "add": "add",
    "sub": "sub",
    "rsub": "rsub",
    "mul": "mul",
    "div": "div",
    "truediv": "div",
    "floordiv": "floor_div",
    "floor_divide": "floor_div",
    "remainder": "remainder",
    "mod": "remainder",
    "bitwise_and": "bitwise_and",
    "and_": "bitwise_and",
    "bitwise_or": "bitwise_or",
    "or_": "bitwise_or",
    "bitwise_xor": "bitwise_xor",
    "xor": "bitwise_xor",
    "logical_and": "logical_and",
    "logical_or": "logical_or",
    "logical_xor": "logical_xor",
    "eq": "eq",
    "ne": "ne",
    "lt": "lt",
    "le": "le",
    "gt": "gt",
    "ge": "ge",
    "maximum": "maximum",
    "minimum": "minimum",
    "max": "maximum",
    "min": "minimum",
    "pow": "pow",
}
_UNARY = {
    "neg": "neg",
    "abs": "abs",
    "exp": "exp",
    "exp2": "exp2",
    "expm1": "expm1",
    "log": "log",
    "log2": "log2",
    "log1p": "log1p",
    "tanh": "tanh",
    "sigmoid": "sigmoid",
    "rsqrt": "rsqrt",
    "sqrt": "sqrt",
    "relu": "relu",
    "reciprocal": "reciprocal",
    "sin": "sin",
    "cos": "cos",
    "floor": "floor",
    "ceil": "ceil",
    "trunc": "trunc",
    "erf": "erf",
    "logical_not": "logical_not",
    "bitwise_not": "logical_not",
    "invert": "logical_not",
    "not_": "logical_not",
}
_PASSTHROUGH = frozenset(
    {
        "clone",
        "alias",
        "lift_fresh_copy",
        "detach",
        "contiguous",
        "view",
        "reshape",
        "_unsafe_view",
        "squeeze",
        "unsqueeze",
        "expand",
        "expand_as",
        "flatten",
    }
)
_CASTS = frozenset({"_to_copy", "convert_element_type", "to", "type_as"})
_FLOAT_DTYPES = frozenset({"torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"})


def call_name(node: torch.fx.Node) -> str:
    """``ge`` for ``aten.ge.Tensor`` and ``operator.ge`` alike."""
    return getattr(node.target, "__name__", str(node.target)).split(".")[0]


def _node_dtype(node: Any) -> str | None:
    """A mod node's dtype as the mod evaluates it (half-precision scores run in FP32)."""
    value = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    if not isinstance(value, torch.Tensor):
        return None
    dtype = str(value.dtype)
    return "torch.float32" if dtype in {"torch.bfloat16", "torch.float16"} else dtype


def _traced_dtype(node: Any) -> str | None:
    value = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return str(value.dtype) if isinstance(value, torch.Tensor) else None


def _cast_python_scalar(value: float | bool, target_dtype: str) -> int | float | bool:
    if target_dtype == "torch.bool":
        return bool(value)
    if target_dtype in _FLOAT_DTYPES:
        return float(value)
    return int(value)


def _constant(value: Any) -> Constant:
    if isinstance(value, bool):
        return Constant(value, "torch.bool")
    if isinstance(value, int):
        return Constant(value, "torch.int64")
    if isinstance(value, float):
        return Constant(value, "torch.float32")
    raise UnsupportedLowering(f"flex mod constant {value!r} is not a scalar")


def _dtype_of(expression: ScalarExpression) -> str:
    return expression.dtype if isinstance(expression, Load) else getattr(expression, "dtype", "torch.float32")


@dataclass
class _Buffer:
    value: Value
    axes: list[ScalarExpression | None]
    slices: dict[int, tuple[int, int, int]] = field(default_factory=dict)

    def free(self) -> list[int]:
        return [dim for dim, axis in enumerate(self.axes) if axis is None]


@dataclass
class _Translation:
    kind: Literal["score", "mask"]
    load_prefix: str
    replaced: Mapping[torch.fx.Node, ScalarExpression]
    loads: list[IndexedLoad] = field(default_factory=list)
    env: dict[torch.fx.Node, Any] = field(default_factory=dict)

    def load(self, buffer: _Buffer) -> Load:
        shape = buffer.value.shape or ()
        axes: list[AxisExpression] = []
        for dim, index in enumerate(buffer.axes):
            if index is None:
                if shape[dim] != 1:
                    raise UnsupportedLowering("flex mod reads a buffer slice, not one element")
                index = Constant(0, "torch.int64")
            start, step, _len = buffer.slices.get(
                dim, (0, 1, shape[dim] if dim < len(shape) else 0)
            )
            if step != 1:
                index = Binary("mul", index, Constant(step, "torch.int64"), "torch.int64")
            if start != 0:
                index = Binary("add", index, Constant(start, "torch.int64"), "torch.int64")
            axes.append(_axis(index))
        if buffer.value.strides is None or buffer.value.dtype is None:
            raise UnsupportedLowering("flex mod buffer lacks a static layout")
        for existing in self.loads:
            if existing.value_id == buffer.value.id and existing.axes == tuple(axes):
                return Load(existing.id, existing.dtype)
        load = IndexedLoad(
            f"{self.load_prefix}:{len(self.loads)}",
            buffer.value.id,
            tuple(axes),
            buffer.value.strides,
            buffer.value.dtype,
            buffer.value.shape,
        )
        self.loads.append(load)
        return Load(load.id, load.dtype)

    def scalar(self, argument: Any) -> ScalarExpression:
        if isinstance(argument, torch.fx.Node):
            value = self.env[argument]
            return self.load(value) if isinstance(value, _Buffer) else value
        return _constant(argument)

    def index(self, argument: Any) -> ScalarExpression:
        expression = self.scalar(argument)
        dtype = _dtype_of(expression)
        if dtype in _FLOAT_DTYPES or dtype == "torch.bool":
            raise UnsupportedLowering("flex mod indexes a buffer with a non-integer value")
        return expression


def _axis(index: ScalarExpression) -> AxisExpression:
    if isinstance(index, AxisIndex) and index.start == 0 and index.step == 1:
        return index.axis
    if (
        isinstance(index, Constant)
        and isinstance(index.value, int)
        and not isinstance(index.value, bool)
    ):
        if index.value < 0:
            raise UnsupportedLowering("flex mod reads a buffer at a negative index")
        return index.value
    return ExprIndex(index)


def _index_dims(buffer: _Buffer, indices: Sequence[Any], translation: _Translation) -> _Buffer:
    free = buffer.free()
    if len(indices) > len(free):
        raise UnsupportedLowering("flex mod indexes a buffer with too many indices")
    axes = list(buffer.axes)
    for dim, argument in zip(free, indices):
        if argument is None:
            continue
        axes[dim] = translation.index(argument)
    return _Buffer(buffer.value, axes, dict(buffer.slices))


def _translate_node(node: torch.fx.Node, translation: _Translation) -> Any:
    name = call_name(node)
    args, kwargs = node.args, node.kwargs
    dtype = _node_dtype(node)
    first = (
        translation.env.get(args[0]) if args and isinstance(args[0], torch.fx.Node) else None
    )
    if isinstance(first, _Buffer):
        if (
            name in {"index", "_unsafe_index"}
            and len(args) == 2
            and isinstance(args[1], (list, tuple))
        ):
            return _index_dims(first, args[1], translation)
        if name == "select" and len(args) == 3 and isinstance(args[1], int):
            free = first.free()
            dim = free[args[1] % len(free)]
            index = args[2]
            if isinstance(index, int) and index < 0:
                orig_size = (first.value.shape or ())[dim]
                _, _, cur_len = first.slices.get(dim, (0, 1, orig_size))
                index += cur_len
            axes = list(first.axes)
            axes[dim] = translation.index(index)
            return _Buffer(first.value, axes, dict(first.slices))
        if name == "getitem" and len(args) == 2:
            index = args[1]
            indices = tuple(index) if isinstance(index, (tuple, list)) else (index,)
            if all(item is None or isinstance(item, (int, torch.fx.Node)) for item in indices):
                return _index_dims(first, indices, translation)
            raise UnsupportedLowering("flex mod slices a buffer with getitem")
        if name == "slice" and len(args) >= 2 and isinstance(args[1], int):
            free = first.free()
            dim = free[args[1] % len(free)]
            orig_size = (first.value.shape or ())[dim]
            outer_start, outer_step, cur_len = first.slices.get(dim, (0, 1, orig_size))
            start = args[2] if len(args) > 2 and args[2] is not None else 0
            end = args[3] if len(args) > 3 and args[3] is not None else cur_len
            step = args[4] if len(args) > 4 else 1
            if (
                not isinstance(start, int)
                or not isinstance(end, int)
                or not isinstance(step, int)
                or step < 1
            ):
                raise UnsupportedLowering("flex mod slices a buffer dynamically")
            start = max(0, min(cur_len, start + cur_len if start < 0 else start))
            end = max(start, min(cur_len, end + cur_len if end < 0 else end))
            new_len = (end - start + step - 1) // step
            slices = {
                **first.slices,
                dim: (outer_start + outer_step * start, outer_step * step, new_len),
            }
            return _Buffer(first.value, list(first.axes), slices)
        if name in _PASSTHROUGH and all(
            (first.value.shape or ())[dim] == 1 for dim in first.free()
        ):
            return first
    if name in _PASSTHROUGH and args:
        return translation.scalar(args[0])
    if name in _CASTS and args:
        operand = translation.scalar(args[0])
        target = _traced_dtype(node) or _dtype_of(operand)
        if target == _dtype_of(operand):
            return operand
        return Cast(operand, target, cast_rounding(_dtype_of(operand), target))
    if name in {"full", "scalar_tensor"} and args:
        value = args[1] if name == "full" else args[0]
        constant = _constant(value)
        target = dtype or constant.dtype
        return Constant(_cast_python_scalar(constant.value, target), target)
    if name in {"where", "where_self"} and len(args) == 3:
        condition = translation.scalar(args[0])
        true_value = translation.scalar(args[1])
        false_value = translation.scalar(args[2])
        return Where(condition, true_value, false_value, dtype or _dtype_of(true_value))
    if name in {"clamp", "clamp_min", "clamp_max"} and args:
        result = translation.scalar(args[0])
        target = dtype or _dtype_of(result)
        low = args[1] if name in {"clamp", "clamp_min"} and len(args) > 1 else kwargs.get("min")
        high = (
            (args[2] if len(args) > 2 else kwargs.get("max"))
            if name == "clamp"
            else (args[1] if name == "clamp_max" and len(args) > 1 else None)
        )
        if low is not None:
            result = Binary("maximum", result, translation.scalar(low), target)
        if high is not None:
            result = Binary("minimum", result, translation.scalar(high), target)
        return result
    if name in _UNARY and len(args) == 1:
        operand = translation.scalar(args[0])
        target = dtype or _dtype_of(operand)
        operator_name = _UNARY[name]
        if operator_name == "logical_not" and target != "torch.bool":
            raise UnsupportedLowering("flex mod inverts the bits of an integer")
        return Unary(operator_name, operand, target)
    if name in _BINARY and len(args) == 2 and kwargs.get("alpha", 1) == 1:
        lhs, rhs = translation.scalar(args[0]), translation.scalar(args[1])
        operator_name = _BINARY[name]
        if operator_name == "rsub":
            operator_name, lhs, rhs = "sub", rhs, lhs
        trait = BINARY_OP_TRAITS[operator_name]
        target = "torch.bool" if trait.comparison else (dtype or _dtype_of(lhs))
        if operator_name == "div" and kwargs.get("rounding_mode") is not None:
            raise UnsupportedLowering("flex mod divides with a rounding mode")
        return Binary(operator_name, lhs, rhs, target)
    raise UnsupportedLowering(f"flex mod op {node.target} is not translated")


def mod_parts(
    module: torch.fx.GraphModule,
) -> tuple[list[torch.fx.Node], list[torch.fx.Node], Any]:
    """A mod graph's placeholders, computing nodes and returned value."""
    nodes = list(module.graph.nodes)
    placeholders = [item for item in nodes if item.op == "placeholder"]
    body = [item for item in nodes if item.op not in {"placeholder", "output"}]
    output = next((item for item in nodes if item.op == "output"), None)
    result = output.args[0] if output is not None and output.args else None
    if isinstance(result, (tuple, list)):
        result = result[0] if len(result) == 1 else None
    return placeholders, body, result


def translate_flex_mod_subgraph(
    module: torch.fx.GraphModule,
    kind: Literal["score", "mask"],
    buffers: Sequence[Value | Any],
    *,
    load_prefix: str | None = None,
    replaced: Mapping[torch.fx.Node, ScalarExpression] | None = None,
) -> tuple[ScalarExpression | None, tuple[IndexedLoad, ...]]:
    """Translate ``module`` (a ``score_mod`` or ``mask_mod``) into a scalar IR
    expression and the buffer loads it reads."""
    placeholders, body, result = mod_parts(module)
    coordinates = 4
    leading = 1 if kind == "score" else 0
    if len(placeholders) != leading + coordinates + len(buffers):
        raise UnsupportedLowering(f"flex {kind}_mod takes {len(placeholders)} arguments")
    translation = _Translation(
        kind,
        load_prefix or f"attention:{kind}_mod",
        dict(replaced or {}),
    )
    if kind == "score":
        translation.env[placeholders[0]] = Load(RAW_SCORE, "torch.float32")
    for placeholder, axis in zip(placeholders[leading : leading + coordinates], COORDINATE_AXES):
        translation.env[placeholder] = AxisIndex(axis, "torch.int64")
    for placeholder, buffer in zip(placeholders[leading + coordinates :], buffers, strict=True):
        if isinstance(buffer, Value):
            if buffer.shape is None:
                raise UnsupportedLowering("flex mod buffer lacks a static shape")
            translation.env[placeholder] = _Buffer(buffer, [None] * len(buffer.shape))
        else:
            translation.env[placeholder] = _constant(buffer)
    for node in body:
        if node in translation.replaced:
            translation.env[node] = translation.replaced[node]
            continue
        if node.op == "get_attr" or node.op != "call_function":
            raise UnsupportedLowering(f"flex mod node {node.op} {node.target} is not translated")
        translation.env[node] = _translate_node(node, translation)
    if not isinstance(result, torch.fx.Node):
        if isinstance(result, (bool, int, float)):
            expression: ScalarExpression = _constant(result)
        else:
            raise UnsupportedLowering(f"flex {kind}_mod returns no value")
    else:
        expression = translation.scalar(result)
    if kind == "score":
        if expression == Load(RAW_SCORE, "torch.float32"):
            return None, ()
        if _dtype_of(expression) != "torch.float32":
            expression = Cast(
                expression,
                "torch.float32",
                cast_rounding(_dtype_of(expression), "torch.float32"),
            )
    else:
        if isinstance(expression, Constant) and expression.value is True:
            return None, ()
        if _dtype_of(expression) != "torch.bool":
            expression = Binary("ne", expression, Constant(0, _dtype_of(expression)), "torch.bool")
    return expression, tuple(translation.loads)


__all__ = [
    "COORDINATE_AXES",
    "RAW_SCORE",
    "call_name",
    "mod_parts",
    "translate_flex_mod_subgraph",
]
