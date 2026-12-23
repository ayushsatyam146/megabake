"""An einsum view of tensor programs: which ranks index which tensor.

A ``TensorProgram`` already is an extended einsum: its iteration domains are
ranks, its reduction axes are the contracted ranks, and each load names the
ranks that index it. ``EinsumView`` keeps only that, so flops and bytes moved
follow from index sets and not from operator names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod

from .graph import DTYPE_BYTES
from .ir import Accumulator, AxisAffine, DataIndex, ExprIndex, TensorProgram


@dataclass(frozen=True)
class EinsumTensor:
    name: str
    ranks: frozenset[str]
    item_bytes: int
    elements: int
    output: bool = False


@dataclass(frozen=True)
class EinsumView:
    ranks: Mapping[str, int]
    tensors: tuple[EinsumTensor, ...]
    reduced: frozenset[str]
    accumulators: int = 0
    opaque: bool = False

    @property
    def inputs(self) -> tuple[EinsumTensor, ...]:
        return tuple(tensor for tensor in self.tensors if not tensor.output)

    @property
    def output(self) -> EinsumTensor:
        return next(tensor for tensor in self.tensors if tensor.output)

    @property
    def points(self) -> int:
        return prod(self.ranks.values())

    @property
    def flops(self) -> int:
        return 2 * self.points * self.accumulators

    def bytes_read(self) -> int:
        return sum(tensor.elements * tensor.item_bytes for tensor in self.inputs)

    def bytes_written(self) -> int:
        return self.output.elements * self.output.item_bytes


def _item_bytes(dtype: str) -> int:
    return DTYPE_BYTES.get(dtype, 0)


def _ranks_of(axes: Sequence[object]) -> frozenset[str]:
    names: set[str] = set()
    for axis in axes:
        if isinstance(axis, str):
            names.add(axis)
        elif isinstance(axis, AxisAffine):
            names.update(term.axis for term in axis.terms)
    return frozenset(names)


def _accumulators(program: TensorProgram) -> int:
    if program.family != "contraction":
        return 0
    found: set[int] = set()
    stack = [program.post, program.combine]
    while stack:
        node = stack.pop()
        if isinstance(node, Accumulator):
            found.add(node.index)
        for name in ("operand", "lhs", "rhs", "condition", "true_value", "false_value"):
            child = getattr(node, name, None)
            if child is not None and not isinstance(child, (str, int, float)):
                stack.append(child)
    return max(1, len(found))


def einsum_view(program: TensorProgram) -> EinsumView:
    ranks = {domain.axis: domain.size for domain in program.iteration_domains}
    tensors: dict[tuple[str, frozenset[str]], EinsumTensor] = {}
    opaque = False
    for load in program.loads:
        if any(isinstance(axis, (DataIndex, ExprIndex)) for axis in load.axes):
            opaque = True
        indexed = _ranks_of(load.axes)
        dense = prod(ranks[rank] for rank in indexed)
        elements = min(dense, prod(load.source_shape)) if load.source_shape else dense
        key = (load.value_id, indexed)
        if key not in tensors:
            tensors[key] = EinsumTensor(
                load.value_id, indexed, _item_bytes(load.dtype), max(1, elements)
            )
    output_ranks = frozenset(ranks) - frozenset(program.reduction_axes)
    output = EinsumTensor(
        program.store.value_id,
        output_ranks,
        _item_bytes(program.store.dtype),
        max(1, prod(program.store.shape)),
        output=True,
    )
    return EinsumView(
        ranks=ranks,
        tensors=(*tensors.values(), output),
        reduced=frozenset(program.reduction_axes),
        accumulators=_accumulators(program),
        opaque=opaque,
    )
