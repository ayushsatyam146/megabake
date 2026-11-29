"""MegaBake's tensor-program IR: the per-element programs lowering produces,
regions fuse, and device bodies implement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IterationDomain:
    axis: str
    size: int


@dataclass(frozen=True)
class AxisPredicate:
    axis: str
    upper_bound: int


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
    """An index computed by a scalar expression over iteration axes and other
    loads (a flex_attention mod's ``buffer[kv_idx - q_idx]``, say); bodies
    evaluate it as an ``Int64`` coordinate."""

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
    # Optional scatter target axes (length == len(target_shape)) when a program
    # writes a smaller iteration domain into a larger pre-existing buffer.
    axes: tuple[AxisExpression, ...] | None = None
    target_shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Constant:
    value: int | float | bool
    dtype: str
    weak_type: bool = False


@dataclass(frozen=True)
class Load:
    load_id: str
    dtype: str


@dataclass(frozen=True)
class Accumulator:
    dtype: str
    # Which accumulator of a paired contraction: 0 multiplies the first right
    # operand (load 1), 1 the second (load 2) with the same left operand.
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
    """An in-place scatter a program performs into a graph input it does not
    otherwise store: ``target[..., index[0] + index_offset, ...] = source``
    along ``axis`` (a KV-cache ``index_copy_``, absorbed into the attention
    that reads the cache). ``source_load_id`` and ``index_load_id`` name the
    program's loads of the written rows and of the one-element index;
    ``rows`` is how many rows the scatter writes along ``axis`` (the source's
    extent there, fixed at absorption: a fused prologue may later rebind the
    source load to a leaf of another shape)."""

    target_value_id: str
    source_load_id: str
    index_load_id: str
    axis: int
    index_offset: int = 0
    rows: int = 1


@dataclass(frozen=True)
class BoundedSliceRead:
    """A load that reads only ``[0, bound[0] + bound_offset)`` along ``axis``
    (clamped to ``[0, capacity]``), ``bound`` being the one-element load
    ``bound_load_id``: the keys a decode attention's mask leaves visible."""

    load_id: str
    axis: int
    bound_load_id: str
    bound_offset: int = 0
    capacity: int = 0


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
    predicates: tuple[AxisPredicate, ...]
    absorbed_scatters: tuple[AbsorbedScatter, ...] = ()
    bounded_reads: tuple[BoundedSliceRead, ...] = ()


@dataclass(frozen=True)
class CanonicalProgram:
    family: str
    source_target: str
    decomposition: str
    result_roles: tuple[str, ...]
    semantics: Mapping[str, Any]


class UnsupportedLowering(ValueError):
    pass
