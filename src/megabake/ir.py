"""MegaBake's tensor-program IR: the per-element programs lowering produces,
regions fuse, and device bodies implement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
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


def expression_referenced_axes(
    expression: ScalarExpression | None, loads: Sequence[IndexedLoad]
) -> set[str] | None:
    """Iteration axes an expression reads; None when an index is data dependent."""
    by_id = {load.id: load for load in loads}
    axes: set[str] = set()
    pending: list[Any] = [expression]
    while pending:
        node = pending.pop()
        if node is None or isinstance(node, (Constant, Accumulator)):
            continue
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
        elif isinstance(node, (Unary, Cast)):
            pending.append(node.operand)
        elif isinstance(node, Binary):
            pending.extend((node.lhs, node.rhs))
        elif isinstance(node, Where):
            pending.extend((node.condition, node.true_value, node.false_value))
        else:
            return None
    return axes


def reduced_row_axes(program: TensorProgram) -> set[str] | None:
    """Output axes a reduction's combine and init read: one reduction runs
    per coordinate of these. The other output axes only take the post
    expression. None when an index is data dependent."""
    axes = expression_referenced_axes(program.combine, program.loads)
    if axes is None:
        return None
    return axes | (expression_referenced_axes(program.init, program.loads) or set())


def worker_rounds(program: TensorProgram, threads: int, elements_per_thread: int) -> int:
    """Rounds of dependent memory latency one worker spends running every
    tile of a map or reduction program alone: map tiles of ``threads *
    elements_per_thread`` elements, or reduced rows."""
    elements = prod(program.store.shape)
    if program.family != "reduction":
        return -(-elements // (threads * elements_per_thread))
    output_domains = [
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    ]
    reduced_axes = reduced_row_axes(program)
    row_domains = [
        domain for domain in output_domains if reduced_axes is None or domain.axis in reduced_axes
    ]
    if len(row_domains) == len(output_domains):
        return elements
    return prod(domain.size for domain in row_domains)
