"""``flex_attention``'s ``score_mod`` and ``mask_mod`` subgraphs as scalar IR.

PyTorch traces each mod into an FX graph over 0-d tensors: ``score_mod(score,
b, h, q_idx, kv_idx, *score_mod_other_buffers)`` and ``mask_mod(b, h, q_idx,
kv_idx, *mask_mod_other_buffers)``. ``translate_flex_mod_subgraph`` turns one
into a ``ScalarExpression`` that attention bodies evaluate per score:

- ``score`` is ``Load(RAW_SCORE)`` (the scaled FP32 score), and ``b``, ``h``,
  ``q_idx`` and ``kv_idx`` are ``AxisIndex("b" | "h" | "s" | "k")``;
- arithmetic, comparisons, bitwise and logical ops, ``where`` and casts map
  to ``Binary``, ``Unary``, ``Where`` and ``Cast`` (the ops ``generic`` emits);
- reading a buffer (``aten.index.Tensor``, ``select``, ``slice``,
  ``getitem``, or a 0-d / one-element buffer used as a value) becomes an
  ``IndexedLoad`` of that buffer whose axes are the index expressions:
  an axis name when the index is a coordinate, a constant, or ``ExprIndex``.

Anything else raises ``UnsupportedLowering``: an untranslatable mod keeps
its flex call unlowered rather than mask wrongly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from ..graph import Value
from ..ir import (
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
_COMPARISONS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})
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
# Ops that only re-describe a 0-d or one-element value.
_PASSTHROUGH = frozenset(
    {"clone", "alias", "lift_fresh_copy", "detach", "contiguous", "view", "reshape",
     "_unsafe_view", "squeeze", "unsqueeze", "expand", "expand_as", "flatten"}
)
_CASTS = frozenset({"_to_copy", "convert_element_type", "to", "type_as"})


def call_name(node: torch.fx.Node) -> str:
    """``ge`` for ``aten.ge.Tensor`` and ``operator.ge`` alike."""
    return getattr(node.target, "__name__", str(node.target)).split(".")[0]


def _node_dtype(node: Any) -> str | None:
    """A mod node's dtype as the mod evaluates it.

    flex_attention traces its mods with example scores of the query's dtype
    (BF16), but evaluates them on FP32 scores, its working precision (the
    math reference and the Triton kernel alike), so half-precision results
    of the trace are FP32 at run time."""
    value = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    if not isinstance(value, torch.Tensor):
        return None
    dtype = str(value.dtype)
    return "torch.float32" if dtype in {"torch.bfloat16", "torch.float16"} else dtype


def _traced_dtype(node: Any) -> str | None:
    value = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    return str(value.dtype) if isinstance(value, torch.Tensor) else None


def _constant(value: Any) -> Constant:
    if isinstance(value, bool):
        return Constant(value, "torch.bool")
    if isinstance(value, int):
        return Constant(value, "torch.int64", weak_type=True)
    if isinstance(value, float):
        return Constant(value, "torch.float32", weak_type=True)
    raise UnsupportedLowering(f"flex mod constant {value!r} is not a scalar")


def _dtype_of(expression: ScalarExpression) -> str:
    if isinstance(expression, Load):
        return expression.dtype
    return getattr(expression, "dtype", "torch.float32")


def _float_dtype(dtype: str) -> bool:
    return dtype in {"torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"}


def _rounding(source: str, target: str) -> str:
    if source == target:
        return "exact"
    if _float_dtype(target):
        return "nearest_even" if _float_dtype(source) else "exact"
    return "truncate" if _float_dtype(source) else "exact"


@dataclass
class _Buffer:
    """A buffer argument while it is still being indexed: ``axes`` holds,
    per source dimension, its index expression once indexed, and ``slices``
    the (start, step) of a sliced, not yet indexed dimension."""

    value: Value
    axes: list[ScalarExpression | None]
    slices: dict[int, tuple[int, int]] = field(default_factory=dict)

    def free(self) -> list[int]:
        return [dim for dim, axis in enumerate(self.axes) if axis is None]


@dataclass
class _Translation:
    kind: Literal["score", "mask"]
    buffers: Mapping[torch.fx.Node, Value | Any]
    load_prefix: str
    replaced: Mapping[torch.fx.Node, ScalarExpression]
    loads: list[IndexedLoad] = field(default_factory=list)
    env: dict[torch.fx.Node, Any] = field(default_factory=dict)

    def load(self, buffer: _Buffer) -> Load:
        """The element a fully indexed buffer addresses (size-1 dimensions
        left free read index 0)."""
        shape = buffer.value.shape or ()
        axes: list[AxisExpression] = []
        for dim, index in enumerate(buffer.axes):
            if index is None:
                if shape[dim] != 1:
                    raise UnsupportedLowering("flex mod reads a buffer slice, not one element")
                index = Constant(0, "torch.int64")
            start, step = buffer.slices.get(dim, (0, 1))
            if (start, step) != (0, 1):
                index = _simplify(
                    Binary(
                        "add",
                        Constant(start, "torch.int64"),
                        Binary("mul", Constant(step, "torch.int64"), index, "torch.int64"),
                        "torch.int64",
                    )
                )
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
        """``argument`` as a scalar expression."""
        if isinstance(argument, torch.fx.Node):
            value = self.env[argument]
            return self.load(value) if isinstance(value, _Buffer) else value
        return _constant(argument)

    def index(self, argument: Any) -> ScalarExpression:
        """An index argument as an integer expression."""
        expression = self.scalar(argument)
        if _float_dtype(_dtype_of(expression)) or _dtype_of(expression) == "torch.bool":
            raise UnsupportedLowering("flex mod indexes a buffer with a non-integer value")
        return expression


def _axis(index: ScalarExpression) -> AxisExpression:
    """A load axis for an index expression: the coordinate itself, a
    constant, or a computed index."""
    if isinstance(index, AxisIndex) and index.start == 0 and index.step == 1:
        return index.axis
    if isinstance(index, Constant) and isinstance(index.value, int) and not isinstance(index.value, bool):
        if index.value < 0:
            raise UnsupportedLowering("flex mod reads a buffer at a negative index")
        return index.value
    return ExprIndex(index)


def _simplify(expression: ScalarExpression) -> ScalarExpression:
    """Fold the identities tracing leaves (``x + 0``, ``True & x``)."""
    if isinstance(expression, Binary):
        lhs, rhs = expression.lhs, expression.rhs
        if expression.operator in {"add", "sub"} and isinstance(rhs, Constant) and rhs.value == 0 and not isinstance(rhs.value, bool):
            if _dtype_of(lhs) == expression.dtype or isinstance(lhs, AxisIndex):
                return lhs
        if expression.operator == "add" and isinstance(lhs, Constant) and lhs.value == 0 and not isinstance(lhs.value, bool):
            if _dtype_of(rhs) == expression.dtype or isinstance(rhs, AxisIndex):
                return rhs
        if expression.operator in {"bitwise_and", "logical_and"} and expression.dtype == "torch.bool":
            for constant, other in ((lhs, rhs), (rhs, lhs)):
                if isinstance(constant, Constant) and constant.value is True:
                    return other
                if isinstance(constant, Constant) and constant.value is False:
                    return Constant(False, "torch.bool")
    return expression


def _index_dims(buffer: _Buffer, indices: Sequence[Any], translation: _Translation) -> _Buffer:
    """``buffer[i0, i1, ...]`` over its free dimensions (None skips one)."""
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
    first = translation.env.get(args[0]) if args and isinstance(args[0], torch.fx.Node) else None
    if isinstance(first, _Buffer):
        if name in {"index", "_unsafe_index"} and len(args) == 2 and isinstance(args[1], (list, tuple)):
            return _index_dims(first, args[1], translation)
        if name == "select" and len(args) == 3 and isinstance(args[1], int):
            free = first.free()
            dim = free[args[1] % len(free)]
            index = args[2]
            if isinstance(index, int) and index < 0:
                index += (first.value.shape or ())[dim]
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
            size = (first.value.shape or ())[dim]
            start = args[2] if len(args) > 2 and args[2] is not None else 0
            step = args[4] if len(args) > 4 else 1
            if not isinstance(start, int) or not isinstance(step, int) or step < 1:
                raise UnsupportedLowering("flex mod slices a buffer dynamically")
            start = start + size if start < 0 else start
            outer_start, outer_step = first.slices.get(dim, (0, 1))
            slices = {**first.slices, dim: (outer_start + outer_step * start, outer_step * step)}
            return _Buffer(first.value, list(first.axes), slices)
        if name in _PASSTHROUGH and all(
            (first.value.shape or ())[dim] == 1 for dim in first.free()
        ):
            return first
    if name in _PASSTHROUGH and args:
        return translation.scalar(args[0])
    if name in _CASTS and args:
        # An explicit cast keeps the dtype it names.
        operand = translation.scalar(args[0])
        target = _traced_dtype(node) or _dtype_of(operand)
        if target == _dtype_of(operand):
            return operand
        return Cast(operand, target, _rounding(_dtype_of(operand), target))
    if name in {"full", "scalar_tensor"} and args:
        value = args[1] if name == "full" else args[0]
        constant = _constant(value)
        target = dtype or constant.dtype
        return Constant(type(value)(value) if target != "torch.bool" else bool(value), target)
    if name in {"where", "where_self"} and len(args) == 3:
        condition = translation.scalar(args[0])
        true_value = translation.scalar(args[1])
        false_value = translation.scalar(args[2])
        return Where(condition, true_value, false_value, dtype or _dtype_of(true_value))
    if name in {"clamp", "clamp_min", "clamp_max"} and args:
        result = translation.scalar(args[0])
        target = dtype or _dtype_of(result)
        low = args[1] if name in {"clamp", "clamp_min"} and len(args) > 1 else kwargs.get("min")
        high = (args[2] if len(args) > 2 else kwargs.get("max")) if name == "clamp" else (
            args[1] if name == "clamp_max" and len(args) > 1 else None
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
    if name in _BINARY and len(args) == 2 and not kwargs.get("alpha", 1) != 1:
        lhs, rhs = translation.scalar(args[0]), translation.scalar(args[1])
        operator_name = _BINARY[name]
        if operator_name == "rsub":
            operator_name, lhs, rhs = "sub", rhs, lhs
        if operator_name in _COMPARISONS:
            target = "torch.bool"
        else:
            target = dtype or _dtype_of(lhs)
        if operator_name == "div" and kwargs.get("rounding_mode") is not None:
            raise UnsupportedLowering("flex mod divides with a rounding mode")
        return _simplify(Binary(operator_name, lhs, rhs, target))
    raise UnsupportedLowering(f"flex mod op {node.target} is not translated")


def mod_parts(module: torch.fx.GraphModule) -> tuple[list[torch.fx.Node], list[torch.fx.Node], Any]:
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
    """``module`` (a ``score_mod`` or ``mask_mod``) as a scalar expression and
    the buffer loads it reads.

    ``buffers`` are the mod's extra arguments in order: a graph ``Value`` for
    each tensor buffer, the Python value for any other. ``replaced`` gives
    nodes whose value is already known (conjuncts of a mask a body bounds its
    key loop by, replaced with ``True``). The expression is None when the mod
    is the identity (``score_mod``) or always true (``mask_mod``)."""
    placeholders, body, result = mod_parts(module)
    coordinates = 4
    leading = 1 if kind == "score" else 0
    if len(placeholders) != leading + coordinates + len(buffers):
        raise UnsupportedLowering(f"flex {kind}_mod takes {len(placeholders)} arguments")
    translation = _Translation(
        kind,
        {},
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
    expression = _simplify(expression)
    if kind == "score":
        if expression == Load(RAW_SCORE, "torch.float32"):
            return None, ()
        if _dtype_of(expression) != "torch.float32":
            expression = Cast(expression, "torch.float32", _rounding(_dtype_of(expression), "torch.float32"))
    else:
        if isinstance(expression, Constant) and expression.value is True:
            return None, tuple(translation.loads)
        if _dtype_of(expression) != "torch.bool":
            expression = Binary("ne", expression, Constant(0, _dtype_of(expression)), "torch.bool")
    return expression, tuple(translation.loads)


# Key bounds a mask implies (_flex_key_bounds): a linear form over kv_idx,
# q_idx, one buffer ("buffer id") and a constant ("").
_LinearForm = dict[str, int]
_KV = "kv_idx"
_Q = "q_idx"
_LINEAR_PASSTHROUGH = frozenset(
    {"_to_copy", "convert_element_type", "clone", "view", "reshape", "squeeze", "select", "getitem",
     "alias", "lift_fresh_copy", "unsqueeze", "expand"}
)


@dataclass(frozen=True)
class KeyBounds:
    """What a mask's conjuncts say about the visible keys.

    ``upper`` = (buffer value id, stop): keys below ``buffer[0] + stop``;
    ``window``: of those, only the last ``window`` (0: all); ``causal`` = c:
    keys up to ``q_idx + c``. ``consumed`` are the conjunct nodes these
    bounds express exactly, which the mask expression need not test."""

    upper: tuple[str, int] | None = None
    window: int = 0
    causal: int | None = None
    consumed: frozenset[torch.fx.Node] = frozenset()
    # Whether the bounds are the whole mask (every conjunct consumed).
    exact: bool = False


def flex_key_bounds(
    module: torch.fx.GraphModule,
    buffers: Sequence[str | None],
    kv_length: int,
    query_length: int,
) -> KeyBounds:
    """The key bounds of ``mask_mod(b, h, q_idx, kv_idx, *buffers)`` that a body
    can apply by clamping its key loop, and the conjuncts they consume.

    The mask's top-level conjunction is split into conjuncts; each one linear
    in ``kv_idx`` (coefficient +-1), constants and at most one of: a
    one-element integer buffer (``buffers`` names each buffer's value, None
    where it is no such tensor) when ``query_length`` is 1, or ``q_idx`` with
    coefficient 1 otherwise, is a bound. Hugging Face's StaticCache decode
    mask ``kv_idx + 0 <= q_idx + q_offset`` (q_idx 0, q_offset a buffer) gives
    ``upper = (q_offset, 1)``; its prefill mask ``kv_idx <= q_idx`` gives
    ``causal = 0``. Bounds the key range implies (``kv_idx >= 0``, ``kv_idx <
    KV_LEN``) are consumed too. Every other conjunct stays in the mask."""
    placeholders, _, result = mod_parts(module)
    if len(placeholders) != 4 + len(buffers) or not isinstance(result, torch.fx.Node):
        return KeyBounds()
    q_idx, kv_idx = placeholders[2], placeholders[3]
    named = {
        placeholder: value_id
        for placeholder, value_id in zip(placeholders[4:], buffers, strict=True)
        if value_id is not None
    }
    decode = query_length == 1

    def linear(node: Any) -> _LinearForm | None:
        if isinstance(node, bool):
            return None
        if isinstance(node, int):
            return {"": node}
        if node is kv_idx:
            return {_KV: 1}
        if node is q_idx:
            return {} if decode else {_Q: 1}
        if node in named and decode:
            return {named[node]: 1}
        if not isinstance(node, torch.fx.Node) or node.op != "call_function" or node.kwargs:
            return None
        name = call_name(node)
        if name in _LINEAR_PASSTHROUGH and node.args:
            # One-element (or 0-d) operands: views, casts and element 0.
            return linear(node.args[0])
        if name in {"add", "sub"} and len(node.args) == 2:
            left, right = linear(node.args[0]), linear(node.args[1])
            if left is None or right is None:
                return None
            sign = 1 if name == "add" else -1
            combined = dict(left)
            for term, coefficient in right.items():
                combined[term] = combined.get(term, 0) + sign * coefficient
            return {term: coefficient for term, coefficient in combined.items() if coefficient}
        return None

    conjuncts: list[torch.fx.Node] = []
    pending: list[Any] = [result]
    while pending:
        node = pending.pop()
        if (
            isinstance(node, torch.fx.Node)
            and node.op == "call_function"
            and call_name(node) in {"and_", "bitwise_and", "logical_and"}
            and len(node.args) == 2
            and _node_dtype(node) in {None, "torch.bool"}
            and len(node.users) <= 1
        ):
            pending.extend(node.args)
        elif isinstance(node, torch.fx.Node):
            conjuncts.append(node)
    always = {
        node
        for node in conjuncts
        if node.op == "call_function"
        and call_name(node) in {"full", "scalar_tensor"}
        and node.args
        and (node.args[-1] if call_name(node) == "full" else node.args[0]) is True
    }
    upper: tuple[str, int] | None = None
    lower: tuple[str, int] | None = None
    lower_node: torch.fx.Node | None = None
    causal: int | None = None
    consumed: set[torch.fx.Node] = set()
    for node in conjuncts:
        if node.op != "call_function" or node.kwargs:
            continue
        name = call_name(node)
        if name not in {"lt", "le", "gt", "ge"} or len(node.args) != 2:
            continue
        left, right = linear(node.args[0]), linear(node.args[1])
        if left is None or right is None:
            continue
        # left OP right  <=>  difference OP 0
        difference = dict(left)
        for term, coefficient in right.items():
            difference[term] = difference.get(term, 0) - coefficient
        kv = difference.pop(_KV, 0)
        if kv not in {1, -1}:
            continue
        if kv == -1:  # negate both sides: OP flips
            difference = {term: -coefficient for term, coefficient in difference.items()}
            name = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}[name]
        # kv_idx OP bound, bound = -difference.
        constant = -difference.pop("", 0)
        terms = {term: -coefficient for term, coefficient in difference.items() if coefficient}
        if len(terms) > 1 or any(coefficient != 1 for coefficient in terms.values()):
            continue
        term = next(iter(terms), None)
        if name in {"lt", "le"}:
            stop = constant + (name == "le")
            if term is None:
                if stop >= kv_length:
                    consumed.add(node)
            elif term == _Q:
                # kv_idx <= q_idx + (stop - 1); the tightest one bounds the loop.
                if causal is None or stop - 1 < causal:
                    causal = stop - 1
                consumed.add(node)
            elif upper is None:
                upper = (term, stop)
                consumed.add(node)
        else:
            start = constant + (name == "gt")
            if term is None:
                if start <= 0:
                    consumed.add(node)
            elif term != _Q and lower is None:
                lower, lower_node = (term, start), node
                consumed.add(node)
    window = 0
    if lower is not None:
        if upper is None or lower[0] != upper[0] or upper[1] - lower[1] <= 0:
            # Not a window below the same bound: the mask tests it.
            consumed.discard(lower_node)
        else:
            window = upper[1] - lower[1]
    # Looser q_idx-relative conjuncts are implied by the tightest, which the
    # body applies, so all of them are consumed.
    consumed |= always
    return KeyBounds(
        upper,
        window,
        causal if not decode else None,
        frozenset(consumed),
        exact=set(conjuncts) <= consumed,
    )


__all__ = [
    "COORDINATE_AXES",
    "RAW_SCORE",
    "KeyBounds",
    "call_name",
    "flex_key_bounds",
    "mod_parts",
    "translate_flex_mod_subgraph",
]
