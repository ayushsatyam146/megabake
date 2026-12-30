"""Shared ``TileBlockProgram`` construction, canonical tile axes, DAG convexity
enforcement, and in-place mutation safety verification.

Breaks the circular dependency between ``ops/tile_block.py`` (general
multi-stage tile-block clustering) and ``ops/conv1d.py`` (1D depthwise
sliding-window state-update fusion).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from ..affine import contiguous_strides
from ..graph import (
    ComputeGraph,
    Op,
    RegionCandidate,
    op_written_storages,
    storage_roots,
)
from ..ir import (
    AxisAffine,
    AxisIndex,
    DataIndex,
    ExprIndex,
    IndexedLoad,
    IterationDomain,
    ScalarExpression,
    TensorProgram,
    TensorStore,
    TileBlockProgram,
    TileStep,
    iter_expr,
)
from .matching import (
    external_inputs_of,
    live_outputs_of,
    op_positions,
    value_bytes,
)

# Canonical inner tile axis names inside a TileBlockProgram.
TILE_K_AXIS = "tk"
TILE_V_AXIS = "tv"


@dataclass(frozen=True)
class TileBlock:
    """Semantic descriptor for a multi-stage tile-fused map/reduction/store block."""

    size_k: int
    size_v: int
    has_inplace_updates: bool = False


def canonical_strides(value_id: str, graph: ComputeGraph) -> tuple[int, ...]:
    val = graph.values[value_id]
    if val.strides is not None:
        return tuple(val.strides)
    return contiguous_strides(val.shape or ())


def has_simple_axes(loads: Sequence[IndexedLoad]) -> bool:
    for load in loads:
        for axis in load.axes:
            if isinstance(axis, (AxisAffine, DataIndex, ExprIndex)):
                return False
    return True


def has_unsupported_expr(expression: ScalarExpression | None) -> bool:
    if expression is None:
        return False
    return any(isinstance(node, AxisIndex) for node in iter_expr(expression))


def is_inplace_copy(op: Op, graph: ComputeGraph) -> bool:
    if op.attributes.get("target") != "aten.copy_.default" or len(op.operands) < 2:
        return False
    program = op.tensor_program
    if not isinstance(program, TensorProgram) or program.store.owns_storage:
        return False
    dst = graph.values.get(op.operands[0])
    src = graph.values.get(op.operands[1])
    if dst is None or src is None or dst.shape is None or src.shape is None:
        return False
    return tuple(dst.shape) == tuple(src.shape) and dst.dtype == src.dtype


def role_from_axis_map(axis_map: tuple[str, ...]) -> str:
    has_k = TILE_K_AXIS in axis_map
    has_v = TILE_V_AXIS in axis_map
    if has_k and has_v:
        return "mat_kv"
    if has_k:
        return "vec_k"
    if has_v:
        return "vec_v"
    return "scalar"


def _users_of_storage_roots(
    roots: frozenset[str],
    graph: ComputeGraph,
    storage_index: dict[str, list[str]],
) -> list[str]:
    users: list[str] = []
    seen: set[str] = set()
    for root in roots:
        for uid in storage_index.get(root, ()):
            if uid not in seen:
                seen.add(uid)
                users.append(uid)
    return users


def _build_storage_indexes(
    graph: ComputeGraph,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Map each canonical storage root ID to every op ID that reads or writes it."""
    readers: dict[str, list[str]] = {}
    writers: dict[str, list[str]] = {}
    for val in graph.values.values():
        if not val.users:
            continue
        for root in storage_roots(graph.values, val.id):
            bucket = readers.setdefault(root, [])
            for uid in val.users:
                if uid not in bucket:
                    bucket.append(uid)
    for op_id, op in graph.ops.items():
        for root in op_written_storages(graph.values, op):
            bucket = writers.setdefault(root, [])
            if op_id not in bucket:
                bucket.append(op_id)
    return readers, writers


def _op_read_storages(graph: ComputeGraph, op: Op) -> set[str]:
    roots: set[str] = set()
    for operand_id in op.operands:
        if operand_id in graph.values:
            roots.update(storage_roots(graph.values, operand_id))
    return roots


def _outgoing_dependents(
    op_id: str,
    graph: ComputeGraph,
    positions: dict[str, int],
    storage_readers: dict[str, list[str]],
    storage_writers: dict[str, list[str]],
) -> list[str]:
    """Yield downstream op IDs reachable from ``op_id`` via SSA, RAW, WAR, or WAW edges."""
    op = graph.ops[op_id]
    my_pos = positions.get(op_id, -1)
    deps: list[str] = []
    seen: set[str] = set()

    def _add(uid: str) -> None:
        if uid != op_id and uid not in seen:
            seen.add(uid)
            deps.append(uid)

    for res_id in op.results:
        for uid in graph.values[res_id].users:
            _add(uid)

    written = op_written_storages(graph.values, op)
    if written:
        for uid in _users_of_storage_roots(written, graph, storage_readers):
            if positions.get(uid, -1) > my_pos:
                _add(uid)
        for uid in _users_of_storage_roots(written, graph, storage_writers):
            if positions.get(uid, -1) > my_pos:
                _add(uid)

    read = _op_read_storages(graph, op)
    if read:
        for uid in _users_of_storage_roots(frozenset(read), graph, storage_writers):
            if positions.get(uid, -1) > my_pos:
                _add(uid)
    return deps


def enforce_convexity(block_ops: set[str], graph: ComputeGraph) -> set[str]:
    """Prune any op in ``block_ops`` reachable from ``block_ops`` via an
    external op outside ``block_ops``, guaranteeing an acyclic region DAG
    across SSA, RAW, WAR, and WAW dependence edges."""
    block = set(block_ops)
    positions = op_positions(graph)
    storage_readers, storage_writers = _build_storage_indexes(graph)

    while True:
        ext_queue: deque[str] = deque()
        ext_seen: set[str] = set()
        for op_id in block:
            for uid in _outgoing_dependents(
                op_id, graph, positions, storage_readers, storage_writers
            ):
                if uid not in block and uid not in ext_seen:
                    ext_seen.add(uid)
                    ext_queue.append(uid)

        reentered: set[str] = set()
        while ext_queue:
            uid = ext_queue.popleft()
            for next_uid in _outgoing_dependents(
                uid, graph, positions, storage_readers, storage_writers
            ):
                if next_uid in block:
                    reentered.add(next_uid)
                elif next_uid not in ext_seen:
                    ext_seen.add(next_uid)
                    ext_queue.append(next_uid)

        if not reentered:
            return block
        drop: deque[str] = deque(reentered)
        while drop:
            oid = drop.popleft()
            if oid not in block:
                continue
            block.remove(oid)
            for res_id in graph.ops[oid].results:
                for uid in graph.values[res_id].users:
                    if uid in block:
                        drop.append(uid)


def verify_inplace_mutation_safety(
    block_op_ids: set[str],
    inplace_targets: Sequence[tuple[str, str]],
    graph: ComputeGraph,
    *,
    allow_disjoint_mutators: bool = False,
) -> bool:
    """Verify every absorbed in-place mutation ``(result_id, dst_id)`` is safe:

    1. ``dst_id`` is external to ``block_op_ids``.
    2. No op outside ``block_op_ids`` mutates any storage root of ``dst_id``
       (or, when ``allow_disjoint_mutators=True``, no external op within the
       block's topological span or downstream-before-write mutates it, and no
       external op within the span mutates any storage read by the block).
    3. No external reader of ``dst_id``'s storage roots that runs before the
       in-place write depends transitively (via SSA, RAW, WAR, or WAW edges)
       on ``block_op_ids`` (preventing WAR hazards when the block runs atomically).
    """
    if not inplace_targets:
        return True
    positions = op_positions(graph)
    storage_readers, storage_writers = _build_storage_indexes(graph)

    ext_downstream: set[str] = set()
    queue: deque[str] = deque()
    for oid in block_op_ids:
        for uid in _outgoing_dependents(oid, graph, positions, storage_readers, storage_writers):
            if uid not in block_op_ids and uid not in ext_downstream:
                ext_downstream.add(uid)
                queue.append(uid)
    while queue:
        uid = queue.popleft()
        for next_uid in _outgoing_dependents(
            uid, graph, positions, storage_readers, storage_writers
        ):
            if next_uid not in block_op_ids and next_uid not in ext_downstream:
                ext_downstream.add(next_uid)
                queue.append(next_uid)

    min_block_pos = min((positions.get(oid, -1) for oid in block_op_ids), default=-1)
    max_block_pos = max((positions.get(oid, -1) for oid in block_op_ids), default=-1)
    block_read_roots: set[str] = set()
    if allow_disjoint_mutators:
        for oid in block_op_ids:
            for operand_id in graph.ops[oid].operands:
                if operand_id in graph.values:
                    block_read_roots |= storage_roots(graph.values, operand_id)

    for res_id, dst_id in inplace_targets:
        if graph.values[dst_id].producer in block_op_ids:
            return False
        dst_roots = storage_roots(graph.values, dst_id)
        write_op_id = graph.values[res_id].producer
        write_pos = positions.get(write_op_id, -1) if write_op_id is not None else -1
        for ext_id, ext_op in graph.ops.items():
            if ext_id in block_op_ids:
                continue
            ext_written = op_written_storages(graph.values, ext_op)
            if not ext_written:
                continue
            ext_pos = positions.get(ext_id, -1)
            if not allow_disjoint_mutators:
                if dst_roots & ext_written:
                    return False
            else:
                if min_block_pos < ext_pos < max_block_pos and (
                    (dst_roots | block_read_roots) & ext_written
                ):
                    return False
                if ext_id in ext_downstream and ext_pos < write_pos and (dst_roots & ext_written):
                    return False
        if write_pos >= 0:
            for reader_id in _users_of_storage_roots(dst_roots, graph, storage_readers):
                if (
                    reader_id not in block_op_ids
                    and reader_id in ext_downstream
                    and positions.get(reader_id, -1) < write_pos
                ):
                    return False
    return True


class TileBlockBuilder:
    """Shared builder that validates convexity, in-place mutation safety, and
    eliminated memory traffic before emitting a ``TileBlockProgram`` candidate."""

    def __init__(
        self,
        outer_domains: tuple[IterationDomain, ...],
        tile_domains: tuple[IterationDomain, ...],
        graph: ComputeGraph,
    ) -> None:
        self.outer_domains = outer_domains
        self.tile_domains = tile_domains
        self.graph = graph

    def build_candidate(
        self,
        ordered_ops: tuple[Op, ...],
        steps: Sequence[TileStep],
        external_loads: Sequence[IndexedLoad],
        stores: Sequence[TensorStore],
        inplace_targets: Sequence[tuple[str, str]],
        *,
        decomposition: str,
        external_inputs: tuple[str, ...] | None = None,
        live_outputs: tuple[str, ...] | None = None,
    ) -> RegionCandidate | None:
        if not ordered_ops or not steps or not stores:
            return None

        block_op_ids = {op.id for op in ordered_ops}
        if enforce_convexity(block_op_ids, self.graph) != block_op_ids:
            return None
        if not verify_inplace_mutation_safety(block_op_ids, inplace_targets, self.graph):
            return None

        if live_outputs is None:
            computed_live = live_outputs_of(ordered_ops, self.graph)
            live_outputs = tuple(
                dict.fromkeys((*computed_live, *(s.value_id for s in stores)))
            )
        live_out_set = set(live_outputs)
        stored_ids = {s.value_id for s in stores}
        if stored_ids != live_out_set:
            return None

        if external_inputs is None:
            base_ext = external_inputs_of(ordered_ops, self.graph)
            used_ext = tuple(
                dict.fromkeys(
                    (
                        *(ld.value_id for ld in external_loads),
                        *(dst_id for _, dst_id in inplace_targets),
                    )
                )
            )
            external_inputs = tuple(v for v in base_ext if v in used_ext) + tuple(
                v for v in used_ext if v not in base_ext
            )

        eliminated_ids = {
            op.results[0]
            for op in ordered_ops
            if op.results
            and op.results[0] not in live_out_set
            and isinstance(op.tensor_program, TensorProgram)
            and op.tensor_program.family != "view"
        }
        if sum(value_bytes(vid, self.graph) * 2 for vid in eliminated_ids) <= 0:
            return None

        size_k = next((d.size for d in self.tile_domains if d.axis == TILE_K_AXIS), 1)
        size_v = next((d.size for d in self.tile_domains if d.axis == TILE_V_AXIS), 1)
        program = TileBlockProgram(
            family="tile_block",
            source_target="tile_block",
            decomposition=decomposition,
            outer_domains=self.outer_domains,
            tile_domains=self.tile_domains,
            steps=tuple(steps),
            loads=tuple(external_loads),
            stores=tuple(stores),
            inplace_targets=tuple(inplace_targets),
        )
        tail_op = ordered_ops[-1]
        return RegionCandidate(
            id=f"region:{tail_op.id.removeprefix('op:')}:tile_block",
            source_op_ids=tuple(op.id for op in ordered_ops),
            external_inputs=external_inputs,
            live_outputs=live_outputs,
            tensor_program=program,
            semantics=TileBlock(
                size_k=size_k,
                size_v=size_v,
                has_inplace_updates=bool(inplace_targets),
            ),
        )


__all__ = [
    "TILE_K_AXIS",
    "TILE_V_AXIS",
    "TileBlock",
    "TileBlockBuilder",
    "canonical_strides",
    "enforce_convexity",
    "has_simple_axes",
    "has_unsupported_expr",
    "is_inplace_copy",
    "role_from_axis_map",
    "verify_inplace_mutation_safety",
]
