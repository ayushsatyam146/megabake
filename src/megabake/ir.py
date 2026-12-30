"""MegaBake tensor-program IR: pure mathematical loop/expression programs.

Contains zero hardware concepts and zero cost-model accounting fields.
Structural IR verification lives in ``ir_verify.py``; algebraic & view
normalizations live in ``canonicalize.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class IterationDomain:
    axis: str
    size: int


@dataclass(frozen=True)
class AxisTerm:
    axis: str
    scale: int = 1
    divisor: int = 1
    modulus: int = 0


@dataclass(frozen=True)
class AxisAffine:
    terms: tuple[AxisTerm, ...]
    offset: int = 0


@dataclass(frozen=True)
class DataIndex:
    load_id: str


@dataclass(frozen=True)
class ExprIndex:
    """Index computed by an integer scalar expression over iteration axes/loads."""

    expr: ScalarExpression


@dataclass(frozen=True)
class IndexedLoad:
    id: str
    value_id: str
    axes: tuple[AxisExpression, ...]
    strides: tuple[int, ...]
    dtype: str
    source_shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class TensorStore:
    value_id: str
    shape: tuple[int, ...]
    dtype: str
    strides: tuple[int, ...]
    owns_storage: bool
    axes: tuple[AxisExpression, ...] | None = None
    target_shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Constant:
    value: int | float | bool
    dtype: str


@dataclass(frozen=True)
class Load:
    load_id: str
    dtype: str


@dataclass(frozen=True)
class Accumulator:
    dtype: str
    index: int = 0


@dataclass(frozen=True)
class Unary:
    operator: str
    operand: ScalarExpression
    dtype: str


@dataclass(frozen=True)
class AxisIndex:
    axis: str
    dtype: str
    start: int = 0
    step: int = 1


@dataclass(frozen=True)
class Binary:
    operator: str
    lhs: ScalarExpression
    rhs: ScalarExpression
    dtype: str


@dataclass(frozen=True)
class Where:
    condition: ScalarExpression
    true_value: ScalarExpression
    false_value: ScalarExpression
    dtype: str


@dataclass(frozen=True)
class Cast:
    operand: ScalarExpression
    dtype: str
    rounding: str


ScalarExpression = Constant | Load | Accumulator | Unary | AxisIndex | Binary | Where | Cast

AxisExpression = str | int | AxisAffine | DataIndex | ExprIndex


@dataclass(frozen=True)
class AbsorbedScatter:
    """In-place scatter absorbed into a consuming program (e.g. KV-cache update)."""

    target_value_id: str
    source_load_id: str
    index_load_id: str
    axis: int
    index_offset: int = 0
    rows: int = 1


@dataclass(frozen=True)
class BoundedSliceRead:
    """A load reading only ``[0, bound[0])`` along ``axis`` (clamped to ``capacity``)."""

    load_id: str
    axis: int
    bound_load_id: str
    capacity: int = 0


@runtime_checkable
class RegionProgram(Protocol):
    """Unified executable-region IR contract implemented by ``TensorProgram``
    and ``TileBlockProgram``."""

    @property
    def family(self) -> str: ...
    @property
    def source_target(self) -> str: ...
    @property
    def decomposition(self) -> str: ...
    @property
    def iteration_domains(self) -> tuple[IterationDomain, ...]: ...
    @property
    def reduction_axes(self) -> tuple[str, ...]: ...
    @property
    def loads(self) -> tuple[IndexedLoad, ...]: ...
    @property
    def store(self) -> TensorStore: ...
    @property
    def all_stores(self) -> tuple[TensorStore, ...]: ...
    @property
    def accumulator_dtype(self) -> str | None: ...
    @property
    def absorbed_scatters(self) -> tuple[AbsorbedScatter, ...]: ...
    @property
    def bounded_reads(self) -> tuple[BoundedSliceRead, ...]: ...
    @property
    def inplace_targets(self) -> tuple[tuple[str, str], ...]: ...
    @property
    def has_side_effects(self) -> bool: ...


@dataclass(frozen=True)
class TensorProgram:
    family: str
    source_target: str
    decomposition: str
    iteration_domains: tuple[IterationDomain, ...]
    reduction_axes: tuple[str, ...]
    loads: tuple[IndexedLoad, ...]
    init: Constant | None
    combine: ScalarExpression
    post: ScalarExpression | None
    accumulator_dtype: str | None
    store: TensorStore
    absorbed_scatters: tuple[AbsorbedScatter, ...] = ()
    bounded_reads: tuple[BoundedSliceRead, ...] = ()

    @property
    def all_stores(self) -> tuple[TensorStore, ...]:
        return (self.store,)

    @property
    def inplace_targets(self) -> tuple[tuple[str, str], ...]:
        return ()

    @property
    def has_side_effects(self) -> bool:
        return (self.family != "view" and not self.store.owns_storage) or bool(
            self.absorbed_scatters
        )


@dataclass(frozen=True)
class TileStep:
    """One pure-math operation inside a ``TileBlockProgram``."""

    value_id: str
    role: str  # "scalar" | "vec_k" | "vec_v" | "mat_kv"
    kind: str  # "map" | "reduce_k" | "reduce_v"
    dtype: str
    loads: tuple[IndexedLoad, ...]
    init: Constant | None
    combine: ScalarExpression
    post: ScalarExpression | None
    accumulator_dtype: str | None
    external_store: TensorStore | None = None
    inplace_target_id: str | None = None


@dataclass(frozen=True)
class TileBlockProgram:
    """Target-agnostic multi-stage tile-block DAG keeping intermediate tiles on-chip."""

    family: str
    source_target: str
    decomposition: str
    outer_domains: tuple[IterationDomain, ...]
    tile_domains: tuple[IterationDomain, ...]
    steps: tuple[TileStep, ...]
    loads: tuple[IndexedLoad, ...]
    stores: tuple[TensorStore, ...]
    inplace_targets: tuple[tuple[str, str], ...] = ()

    @property
    def all_stores(self) -> tuple[TensorStore, ...]:
        return self.stores

    @property
    def has_side_effects(self) -> bool:
        return any(not store.owns_storage for store in self.stores) or bool(self.inplace_targets)

    @property
    def store(self) -> TensorStore:
        for candidate in self.stores:
            if candidate.owns_storage:
                return candidate
        return self.stores[0]

    @property
    def iteration_domains(self) -> tuple[IterationDomain, ...]:
        return (*self.outer_domains, *self.tile_domains)

    @property
    def reduction_axes(self) -> tuple[str, ...]:
        return ()

    @property
    def accumulator_dtype(self) -> str:
        return "torch.float32"

    @property
    def absorbed_scatters(self) -> tuple[AbsorbedScatter, ...]:
        return ()

    @property
    def bounded_reads(self) -> tuple[BoundedSliceRead, ...]:
        return ()


@dataclass(frozen=True)
class SdpaProgram:
    """Typed lowered representation of an ATen scaled-dot-product attention op."""

    source_target: str
    decomposition: str
    q: str
    k: str
    v: str
    mask: str | None = None
    is_causal: bool = False
    scale: float | None = None
    enable_gqa: bool = False
    dropout_p: float = 0.0
    family: str = "sdpa"


@dataclass(frozen=True)
class FlexAttentionProgram:
    """Typed lowered representation of a ``higher_order.flex_attention`` op."""

    source_target: str
    decomposition: str
    q: str
    k: str
    v: str
    scale: float
    enable_gqa: bool = False
    score_mod_expr: ScalarExpression | None = None
    score_mod_loads: tuple[IndexedLoad, ...] = ()
    mask_mod_expr: ScalarExpression | None = None
    mask_mod_loads: tuple[IndexedLoad, ...] = ()
    is_causal: bool = False
    window_offsets: tuple[int | None, int | None] | None = None
    valid_length_value_id: str | None = None
    valid_length_offset: int = 0
    family: str = "flex_attention"


@dataclass(frozen=True)
class AttributeProgram:
    """Typed representation of an FX ``get_attr`` subgraph/table attribute."""

    source_target: str
    decomposition: str
    attribute_name: str
    family: str = "graph_attribute"


CanonicalProgram = SdpaProgram | FlexAttentionProgram | AttributeProgram
LoweredProgram = TensorProgram | TileBlockProgram | CanonicalProgram


@dataclass(frozen=True)
class BinaryOpTrait:
    """Algebraic and typing traits for one scalar IR binary operator."""

    commutative: bool = False
    associative: bool = False
    comparison: bool = False
    flip_operator: str | None = None
    bool_logical_equiv: str | None = None
    identity_rhs: int | float | bool | None = None
    identity_lhs: int | float | bool | None = None
    absorbing_value: bool | None = None


@dataclass(frozen=True)
class UnaryOpTrait:
    """Algebraic traits for one scalar IR unary operator."""

    involution: bool = False
    bool_logical_equiv: str | None = None


BINARY_OP_TRAITS: dict[str, BinaryOpTrait] = {
    "add": BinaryOpTrait(commutative=True, associative=True, identity_rhs=0, identity_lhs=0),
    "sub": BinaryOpTrait(identity_rhs=0),
    "mul": BinaryOpTrait(commutative=True, associative=True, identity_rhs=1, identity_lhs=1),
    "div": BinaryOpTrait(identity_rhs=1),
    "floor_div": BinaryOpTrait(identity_rhs=1),
    "remainder": BinaryOpTrait(),
    "pow": BinaryOpTrait(identity_rhs=1),
    "maximum": BinaryOpTrait(commutative=True, associative=True),
    "minimum": BinaryOpTrait(commutative=True, associative=True),
    "bitwise_and": BinaryOpTrait(commutative=True, associative=True, bool_logical_equiv="logical_and"),
    "bitwise_or": BinaryOpTrait(commutative=True, associative=True, bool_logical_equiv="logical_or"),
    "bitwise_xor": BinaryOpTrait(commutative=True, associative=True, bool_logical_equiv="logical_xor"),
    "logical_and": BinaryOpTrait(
        commutative=True, associative=True, identity_rhs=True, identity_lhs=True, absorbing_value=False
    ),
    "logical_or": BinaryOpTrait(
        commutative=True, associative=True, identity_rhs=False, identity_lhs=False, absorbing_value=True
    ),
    "logical_xor": BinaryOpTrait(
        commutative=True, associative=True, identity_rhs=False, identity_lhs=False
    ),
    "eq": BinaryOpTrait(commutative=True, comparison=True),
    "ne": BinaryOpTrait(commutative=True, comparison=True),
    "lt": BinaryOpTrait(comparison=True),
    "le": BinaryOpTrait(comparison=True),
    "gt": BinaryOpTrait(comparison=True, flip_operator="lt"),
    "ge": BinaryOpTrait(comparison=True, flip_operator="le"),
    "argmax": BinaryOpTrait(),
}

UNARY_OP_TRAITS: dict[str, UnaryOpTrait] = {
    "neg": UnaryOpTrait(involution=True),
    "abs": UnaryOpTrait(),
    "exp": UnaryOpTrait(),
    "exp2": UnaryOpTrait(),
    "expm1": UnaryOpTrait(),
    "log": UnaryOpTrait(),
    "log1p": UnaryOpTrait(),
    "log2": UnaryOpTrait(),
    "sqrt": UnaryOpTrait(),
    "rsqrt": UnaryOpTrait(),
    "sin": UnaryOpTrait(),
    "cos": UnaryOpTrait(),
    "tanh": UnaryOpTrait(),
    "sigmoid": UnaryOpTrait(),
    "silu": UnaryOpTrait(),
    "gelu": UnaryOpTrait(),
    "relu": UnaryOpTrait(),
    "erf": UnaryOpTrait(),
    "floor": UnaryOpTrait(),
    "ceil": UnaryOpTrait(),
    "trunc": UnaryOpTrait(),
    "reciprocal": UnaryOpTrait(),
    "bitwise_not": UnaryOpTrait(involution=True, bool_logical_equiv="logical_not"),
    "logical_not": UnaryOpTrait(involution=True),
}

VALID_BINARY_OPERATORS: frozenset[str] = frozenset(BINARY_OP_TRAITS)
VALID_UNARY_OPERATORS: frozenset[str] = frozenset(UNARY_OP_TRAITS)

_INT_MIN_VALUES: dict[str, int] = {
    "torch.uint8": 0,
    "torch.int8": -(1 << 7),
    "torch.int16": -(1 << 15),
    "torch.int32": -(1 << 31),
    "torch.int64": -(1 << 63),
}

_INT_MAX_VALUES: dict[str, int] = {
    "torch.uint8": (1 << 8) - 1,
    "torch.int8": (1 << 7) - 1,
    "torch.int16": (1 << 15) - 1,
    "torch.int32": (1 << 31) - 1,
    "torch.int64": (1 << 63) - 1,
}


def reduction_identity(dtype: str, operator_name: str) -> Constant:
    """Pure identity constant for a scalar IR reduction operator."""
    if operator_name == "maximum":
        if dtype in _FLOAT_DTYPES:
            return Constant(float("-inf"), dtype)
        if dtype == "torch.bool":
            return Constant(False, dtype)
        if dtype in _INT_MIN_VALUES:
            return Constant(_INT_MIN_VALUES[dtype], dtype)
        raise UnsupportedLowering(f"unsupported maximum reduction dtype {dtype!r}")
    if operator_name == "minimum":
        if dtype in _FLOAT_DTYPES:
            return Constant(float("inf"), dtype)
        if dtype == "torch.bool":
            return Constant(True, dtype)
        if dtype in _INT_MAX_VALUES:
            return Constant(_INT_MAX_VALUES[dtype], dtype)
        raise UnsupportedLowering(f"unsupported minimum reduction dtype {dtype!r}")
    return Constant(0, dtype)


class UnsupportedLowering(ValueError):
    pass


_FLOAT_DTYPES = frozenset(
    {"torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"}
)
_KNOWN_DTYPES = _FLOAT_DTYPES | frozenset(
    {"torch.bool", "torch.uint8", "torch.int8", "torch.int16", "torch.int32", "torch.int64"}
)


def cast_rounding(source_dtype: str, target_dtype: str) -> str:
    """Canonical ``Cast.rounding`` mode for a cast from ``source_dtype`` to ``target_dtype``."""
    if source_dtype not in _KNOWN_DTYPES or target_dtype not in _KNOWN_DTYPES:
        return "pytorch_default"
    if source_dtype == target_dtype:
        return "exact"
    src_float = source_dtype in _FLOAT_DTYPES
    dst_float = target_dtype in _FLOAT_DTYPES
    if src_float and not dst_float:
        return "truncate_toward_zero"
    if src_float and dst_float:
        return "round_nearest_even"
    return "pytorch_default"


def iter_expr(expression: ScalarExpression | None) -> Iterator[ScalarExpression]:
    """Yield every node in ``expression`` in pre-order."""
    if expression is None:
        return
    pending: list[ScalarExpression] = [expression]
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, (Unary, Cast)):
            pending.append(node.operand)
        elif isinstance(node, Binary):
            pending.extend((node.rhs, node.lhs))
        elif isinstance(node, Where):
            pending.extend((node.false_value, node.true_value, node.condition))


def map_expr(
    expression: ScalarExpression,
    transform: Callable[[ScalarExpression], ScalarExpression | None],
) -> ScalarExpression:
    """Rewrite ``expression`` top-down via ``transform``."""
    replaced = transform(expression)
    if replaced is not None:
        return replaced
    if isinstance(expression, (Constant, Load, AxisIndex, Accumulator)):
        return expression
    if isinstance(expression, (Unary, Cast)):
        return replace(expression, operand=map_expr(expression.operand, transform))
    if isinstance(expression, Binary):
        return replace(
            expression,
            lhs=map_expr(expression.lhs, transform),
            rhs=map_expr(expression.rhs, transform),
        )
    if isinstance(expression, Where):
        return replace(
            expression,
            condition=map_expr(expression.condition, transform),
            true_value=map_expr(expression.true_value, transform),
            false_value=map_expr(expression.false_value, transform),
        )
    raise ValueError(f"unsupported scalar expression {expression!r}")


def expr_load_ids(expression: ScalarExpression | None) -> set[str]:
    return {node.load_id for node in iter_expr(expression) if isinstance(node, Load)}


def expr_has_accumulator(expression: ScalarExpression | None) -> bool:
    return any(isinstance(node, Accumulator) for node in iter_expr(expression))


def expression_referenced_axes(
    expression: ScalarExpression | None, loads: Sequence[IndexedLoad]
) -> set[str] | None:
    by_id = {load.id: load for load in loads}
    axes: set[str] = set()
    for node in iter_expr(expression):
        if isinstance(node, Load):
            for axis in by_id[node.load_id].axes:
                if isinstance(axis, str):
                    axes.add(axis)
                elif isinstance(axis, AxisAffine):
                    axes.update(term.axis for term in axis.terms)
                elif not isinstance(axis, int):
                    return None
        elif isinstance(node, AxisIndex):
            axes.add(node.axis)
        elif not isinstance(node, (Constant, Accumulator, Unary, Cast, Binary, Where)):
            return None
    return axes


def reduced_row_axes(program: TensorProgram) -> set[str] | None:
    axes = expression_referenced_axes(program.combine, program.loads)
    if axes is None:
        return None
    return axes | (expression_referenced_axes(program.init, program.loads) or set())
