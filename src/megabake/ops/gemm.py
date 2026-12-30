"""GEMMs: contractions read through aliasing views, and contractions fused
with the elementwise chain that consumes their results (epilogues)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

from ..affine import compose_axes as _gemm_load_axes
from ..affine import contiguous_strides as _contiguous_strides
from ..graph import ComputeGraph, Op, RegionCandidate, root_storage_id
from ..ir import (
    Accumulator,
    AxisAffine,
    AxisIndex,
    AxisTerm,
    Cast,
    IndexedLoad,
    Load,
    ScalarExpression,
    TensorProgram,
    TensorStore,
    cast_rounding,
    iter_expr,
    map_expr,
)
from .elementwise import (
    compose_scalar_chain,
    is_scalar_operation,
    scalar_fusion_operations,
)
from .matching import (
    has_illegal_effects,
    is_contraction,
    op_positions,
    producer_of,
    substitute_loads,
)
from .views import producing_view


@dataclass(frozen=True)
class _FoundContraction:
    contraction: Op
    views: tuple[Op, ...]


@dataclass(frozen=True)
class ViewPlusGemm:
    """The contraction reads ``source`` through ``view``, which only aliases it."""

    view: str
    source: str


@dataclass(frozen=True)
class GemmEpilogue:
    """One contraction, or two paired ones (gate and up projections sharing a
    left operand), whose consumer chain runs as their epilogue."""

    contractions: tuple[str, ...]

    @property
    def paired(self) -> bool:
        return len(self.contractions) == 2


def view_semantics(operation: Op, graph: ComputeGraph) -> ViewPlusGemm | None:
    """A contraction that reads an operand through an aliasing view."""
    program = operation.tensor_program
    if not isinstance(program, TensorProgram) or program.family != "contraction":
        return None

    for load in program.loads:
        view_operation = producing_view(load.value_id, graph)
        if view_operation is None:
            continue
        view_program = view_operation.tensor_program
        assert isinstance(view_program, TensorProgram)
        view_load = view_program.loads[0]
        if load.strides != view_load.strides:
            continue
        return ViewPlusGemm(view_operation.id, view_load.value_id)
    return None


def epilogue_candidates(
    graph: ComputeGraph, reserved: frozenset[str] = frozenset()
) -> tuple[RegionCandidate, ...]:
    """GEMMs fused with the elementwise chain that consumes their results.

    The chain becomes the contraction's ``post`` expression: every read of
    the GEMM result at the output position is replaced by the GEMM's own
    result expression (the accumulator rounded to the result dtype), and the
    chain's other operands become loads indexed by the GEMM's output axes. A
    chain over two GEMMs of the same left operand and shape (gate and up
    projections) forms a paired contraction: accumulator 1 multiplies
    ``loads[2]`` as accumulator 0 multiplies ``loads[1]``.
    """
    found: list[RegionCandidate] = []
    for tail in graph.ops.values():
        if not is_scalar_operation(tail) or _absorbed_by_consumer_chain(tail, graph):
            continue
        candidate = _gemm_epilogue_candidate(tail, graph, reserved)
        if candidate is not None:
            found.append(candidate)
    return tuple(found)


def _absorbed_by_consumer_chain(operation: Op, graph: ComputeGraph) -> bool:
    """Whether ``operation``'s only consumer also reads a GEMM result, so the
    epilogue (a paired one) forms at that consumer instead."""
    result = operation.results[0]
    users = graph.values[result].users
    if result in graph.outputs or len(users) != 1:
        return False
    consumer = graph.ops[users[0]]
    return is_scalar_operation(consumer) and any(
        _viewed_contraction(operand_id, graph) is not None
        for operand_id in consumer.operands
        if operand_id != result
    )


def _gemm_epilogue_candidate(
    tail: Op, graph: ComputeGraph, excluded: frozenset[str] = frozenset()
) -> RegionCandidate | None:
    if has_illegal_effects(tail):
        return None
    # ``scalar_fusion_operations`` already guarantees every op in ``chain[:-1]``
    # is side-effect free, shares ``tail``'s layout, is not a graph output, and
    # has all users inside ``chain``.
    chain = scalar_fusion_operations(tail, graph, excluded)
    chain_ids = {operation.id for operation in chain}
    composed = compose_scalar_chain(chain, graph)
    if composed is None or _has_axis_index(composed.combine):
        return None

    leaves = {
        load.id: found
        for load in composed.loads
        if (found := _viewed_contraction(load.value_id, graph)) is not None
    }
    contraction_ids = list(dict.fromkeys(found.contraction.id for found in leaves.values()))
    if not 1 <= len(contraction_ids) <= 2:
        return None
    positions = op_positions(graph)
    contractions = [
        graph.ops[op_id] for op_id in sorted(contraction_ids, key=positions.__getitem__)
    ]
    first = contractions[0].tensor_program
    assert isinstance(first, TensorProgram)
    rows, columns = first.store.shape if len(first.store.shape) == 2 else (0, 0)
    store = composed.store
    if not _is_row_major_gemm(first) or prod(store.shape) != rows * columns:
        return None
    if not store.owns_storage or _significant_strides(
        store.strides, store.shape
    ) != _significant_strides(_contiguous_strides(store.shape), store.shape):
        return None
    for contraction in contractions:
        found_for_contraction = [
            found for found in leaves.values() if found.contraction.id == contraction.id
        ]
        views = [view for found in found_for_contraction for view in found.views]
        allowed = chain_ids | {view.id for view in views}
        path_values = (
            contraction.results[0],
            *(view.results[0] for view in views),
        )
        if any(
            value_id in graph.outputs
            or any(user not in allowed for user in graph.values[value_id].users)
            for value_id in path_values
        ):
            return None

    base_loads = first.loads
    assert first.post is not None
    posts: dict[str, ScalarExpression] = {contractions[0].id: first.post}
    if len(contractions) == 2:
        second = contractions[1].tensor_program
        assert isinstance(second, TensorProgram) and second.post is not None
        if not _pairs_with(first, second, graph):
            return None
        base_loads = (*first.loads, replace(second.loads[1], id=f"load:{len(first.loads)}"))
        posts[contractions[1].id] = _with_accumulator(second.post, 1)

    chain_axes = tuple(domain.axis for domain in composed.iteration_domains)
    coordinates = _gemm_coordinates(store.shape, rows, columns)
    if coordinates is None:
        return None
    axis_map = dict(zip(chain_axes, coordinates, strict=True))
    extra_loads: list[IndexedLoad] = []
    replacements: dict[str, ScalarExpression] = {}
    for load in composed.loads:
        if load.id in leaves:
            found = leaves[load.id]
            contraction = found.contraction
            result = graph.values[load.value_id]
            source = graph.values[contraction.results[0]]
            if (
                len(load.axes) != len(chain_axes)
                or any(
                    axis != chain_axis and not (size == 1 and axis == 0)
                    for axis, chain_axis, size in zip(load.axes, chain_axes, store.shape)
                )
                or load.dtype != first.store.dtype
                or result.storage_offset != source.storage_offset
                or _significant_strides(load.strides, store.shape)
                != _significant_strides(_contiguous_strides(store.shape), store.shape)
            ):
                return None
            replacements[load.id] = posts[contraction.id]
            continue
        axes = _gemm_load_axes(load.axes, axis_map)
        if axes is None:
            return None
        load_id = f"load:{len(base_loads) + len(extra_loads)}"
        extra_loads.append(replace(load, id=load_id, axes=axes))
        replacements[load.id] = Load(load_id, load.dtype)

    post = substitute_loads(composed.combine, replacements)
    if post.dtype != store.dtype:
        post = Cast(post, store.dtype, cast_rounding(post.dtype, store.dtype))

    program = replace(
        first,
        decomposition="indexed multiply-accumulate with a fused elementwise epilogue",
        loads=(*base_loads, *extra_loads),
        post=post,
        store=TensorStore(store.value_id, (rows, columns), store.dtype, (columns, 1), True),
    )
    operations = (*contractions, *chain)
    return RegionCandidate(
        id=f"region:{tail.id.removeprefix('op:')}:gemm_epilogue",
        source_op_ids=tuple(operation.id for operation in operations),
        external_inputs=tuple(dict.fromkeys(load.value_id for load in program.loads)),
        live_outputs=(tail.results[0],),
        tensor_program=program,
        semantics=GemmEpilogue(tuple(contraction.id for contraction in contractions)),
    )


def _viewed_contraction(value_id: str, graph: ComputeGraph) -> _FoundContraction | None:
    """Return the contraction producing ``value_id`` through zero or more aliasing
    views, along with the traversed view ops."""
    views: list[Op] = []
    while (view := producing_view(value_id, graph)) is not None:
        views.append(view)
        view_program = view.tensor_program
        assert isinstance(view_program, TensorProgram)
        value_id = view_program.loads[0].value_id
    producer = producer_of(value_id, graph)
    if producer is not None and is_contraction(producer):
        return _FoundContraction(producer, tuple(views))
    return None


def _is_row_major_gemm(program: TensorProgram) -> bool:
    if len(program.store.shape) != 2 or len(program.reduction_axes) != 1:
        return False
    _, columns = program.store.shape
    return program.store.strides == (columns, 1) and program.store.owns_storage


def _pairs_with(first: TensorProgram, second: TensorProgram, graph: ComputeGraph) -> bool:
    """Whether two unbiased GEMMs share their left operand storage and shape."""
    if len(first.loads) != 2 or len(second.loads) != 2 or not _is_row_major_gemm(second):
        return False
    first_left, second_left = first.loads[0], second.loads[0]
    first_right, second_right = first.loads[1], second.loads[1]
    left_values = graph.values[first_left.value_id], graph.values[second_left.value_id]
    return (
        first.iteration_domains == second.iteration_domains
        and (first_left.axes, first_left.strides, first_left.dtype, first_left.source_shape)
        == (second_left.axes, second_left.strides, second_left.dtype, second_left.source_shape)
        and not left_values[0].storage_relation.unknown
        and not left_values[1].storage_relation.unknown
        and root_storage_id(graph.values, first_left.value_id)
        == root_storage_id(graph.values, second_left.value_id)
        and left_values[0].storage_offset == left_values[1].storage_offset
        and first.combine == second.combine
        and first.post == second.post
        and first.store.shape == second.store.shape
        and first.store.dtype == second.store.dtype
        and (first_right.axes, first_right.strides, first_right.dtype)
        == (second_right.axes, second_right.strides, second_right.dtype)
    )


def _with_accumulator(expression: ScalarExpression, index: int) -> ScalarExpression:
    return map_expr(
        expression,
        lambda node: replace(node, index=index) if isinstance(node, Accumulator) else None,
    )


def _has_axis_index(expression: ScalarExpression) -> bool:
    return any(isinstance(node, AxisIndex) for node in iter_expr(expression))


def _significant_strides(strides: tuple[int, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(stride for stride, size in zip(strides, shape, strict=True) if size != 1)


def _gemm_coordinates(
    shape: tuple[int, ...], rows: int, columns: int
) -> list[int | str | AxisAffine] | None:
    """Each axis of a contiguous ``shape`` as a function of GEMM output
    coordinates ``o0`` (rows) and ``o1`` (columns)."""
    split = len(shape)
    inner = 1
    while split > 0 and inner < columns:
        split -= 1
        inner *= shape[split]
    if inner != columns or prod(shape[:split]) != rows:
        return None
    coordinates: list[int | str | AxisAffine] = []
    for index, size in enumerate(shape):
        axis, end, extent = ("o1", len(shape), columns) if index >= split else ("o0", split, rows)
        below = prod(shape[index + 1 : end])
        if size == 1:
            coordinates.append(0)
        elif below == 1 and size == extent:
            coordinates.append(axis)
        else:
            modulus = 0 if size * below == extent else size
            coordinates.append(AxisAffine((AxisTerm(axis, 1, below, modulus),)))
    return coordinates


__all__ = ["GemmEpilogue", "ViewPlusGemm", "epilogue_candidates", "view_semantics"]
