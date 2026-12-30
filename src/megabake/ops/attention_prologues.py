"""Decode attention prologue fusion: absorbs elementwise and per-head row-reduction
producers (RoPE, Q/K RMSNorms, scales, casts) of ``attention:q`` and
``attention:new_k`` into one-token decode attention regions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import prod
from typing import Any

from ..affine import axes_referenced, eval_affine
from ..graph import ComputeGraph, RegionCandidate, root_storage_id
from ..ir import (
    Accumulator,
    AxisAffine,
    AxisExpression,
    Binary,
    IndexedLoad,
    ScalarExpression,
    TensorProgram,
    TensorStore,
    UnsupportedLowering,
)
from .attention import Attention, Prologue, PrologueStage
from .matching import has_illegal_effects, ordered_operations
from .norm import RMSNorm
from .rope import Rope
from .tile_block_builder import enforce_convexity, verify_inplace_mutation_safety

# Maximum prologue stages absorbed per operand.
PROLOGUE_STAGES = 12


def dense_axes(store: TensorStore) -> tuple[tuple[int, int], ...] | None:
    """``(stride, size)`` per store axis when the store is dense, so that axis ``j``
    of the element at storage offset ``e`` is ``e // stride % size``; size-1 axes
    get ``(0, 1)``. ``None`` for any non-dense layout."""
    if len(store.shape) != len(store.strides):
        return None
    wide = sorted(
        (stride, size) for stride, size in zip(store.strides, store.shape) if size != 1
    )
    expected = 1
    for stride, size in wide:
        if stride != expected:
            return None
        expected *= size
    return tuple(
        (stride, size) if size != 1 else (0, 1)
        for stride, size in zip(store.strides, store.shape)
    )


def axis_value(axis: AxisExpression, coordinates: Mapping[str, int]) -> int:
    """An access axis at integer iteration coordinates."""
    try:
        return eval_affine(axis, coordinates)
    except (TypeError, ValueError) as err:
        raise UnsupportedLowering(f"prologue axis {axis!r} is data dependent") from err


def output_axes(program: TensorProgram) -> tuple[str, ...]:
    return tuple(
        domain.axis
        for domain in program.iteration_domains
        if domain.axis not in program.reduction_axes
    )


def row_axes(program: TensorProgram) -> tuple[str, ...]:
    """Output axes of a reduction stage that select its row."""
    axes: set[str] = set()
    for load in program.loads:
        used = axes_referenced(load.axes)
        if used & set(program.reduction_axes):
            axes |= used
    return tuple(axis for axis in output_axes(program) if axis in axes)


def reduction_witnesses(
    prologue: Prologue, heads: int, batch: int, head_dim: int
) -> dict[int, tuple[int, tuple[str, ...]]] | None:
    """For each reduction stage, a head dimension ``d`` and a load path from the
    last stage that reach it in bounds for every ``(batch, head)``. Returns
    ``None`` if a ``(batch, head)`` reads more than one row of a reduction stage."""
    stages = prologue.stages
    reductions = [index for index, stage in enumerate(stages) if stage.program.reduction_axes]
    if not reductions:
        return {}

    stage_out_axes = [output_axes(stage.program) for stage in stages]
    stage_dense = [dense_axes(stage.program.store) for stage in stages]
    if any(d is None for d in stage_dense):
        return None
    stage_row_axes = [
        row_axes(stage.program) if stage.program.reduction_axes else () for stage in stages
    ]
    stage_edges = [
        tuple(
            (load, stage.offsets[load.id], stage.inputs[load.id])
            for load in stage.program.loads
            if load.id in stage.inputs
            and not (axes_referenced(load.axes) & set(stage.program.reduction_axes))
        )
        for stage in stages
    ]
    last_idx = len(stages) - 1
    assert stage_dense[last_idx] is not None
    last_axes_info = tuple(zip(stage_out_axes[last_idx], stage_dense[last_idx]))
    is_bhsd = len(prologue.operand.axes) == 4 and prologue.operand.axes[2] in {0, "s", "k"}
    op_strides = prologue.operand.strides
    b_stride = op_strides[0]
    h_stride = op_strides[1] if is_bhsd else op_strides[2]
    d_stride = op_strides[3]
    base_offset = prologue.offset

    def _walk(
        index: int,
        coordinates: Mapping[str, int],
        path: tuple[str, ...],
        found: dict[int, dict[tuple[str, ...], tuple[int, ...]]],
    ) -> None:
        r_axes = stage_row_axes[index]
        if r_axes:
            found.setdefault(index, {})[path] = tuple(coordinates[axis] for axis in r_axes)
        for load, offset, target_idx in stage_edges[index]:
            values = [axis_value(axis, coordinates) for axis in load.axes]
            if load.source_shape is not None and any(
                not 0 <= value < size for value, size in zip(values, load.source_shape)
            ):
                continue
            element = offset + sum(value * stride for value, stride in zip(values, load.strides))
            target_dense = stage_dense[target_idx]
            assert target_dense is not None
            inner = {
                axis: (element // stride % size if stride else 0)
                for axis, (stride, size) in zip(stage_out_axes[target_idx], target_dense)
            }
            _walk(target_idx, inner, (*path, load.id), found)

    def _is_pure_linear_axis(axis: Any) -> bool:
        if isinstance(axis, (str, int)):
            return True
        if isinstance(axis, AxisAffine):
            return all(term.divisor == 1 and term.modulus == 0 for term in axis.terms)
        return False

    block_stride = d_stride * head_dim if d_stride > 0 and head_dim > 0 else 0
    linear_corners_ok = (
        block_stride > 0
        and base_offset % block_stride == 0
        and b_stride % block_stride == 0
        and h_stride % block_stride == 0
        and all(
            offset == 0 or offset % block_stride == 0
            for edges in stage_edges
            for _, offset, _ in edges
        )
        and all(
            _is_pure_linear_axis(axis)
            for edges in stage_edges
            for load, _, _ in edges
            for axis in load.axes
        )
    )
    b_samples = (0,) if batch <= 1 else ((0, batch - 1) if linear_corners_ok else range(batch))
    h_samples = (0,) if heads <= 1 else ((0, heads - 1) if linear_corners_ok else range(heads))

    witnesses: dict[int, set[tuple[int, tuple[str, ...]]]] = {}
    for b in b_samples:
        b_off = base_offset + b * b_stride
        for head in h_samples:
            bh_off = b_off + head * h_stride
            rows: dict[int, set[tuple[int, ...]]] = {}
            reached: dict[int, set[tuple[int, tuple[str, ...]]]] = {}
            for d in range(head_dim):
                element = bh_off + d * d_stride
                coords = {
                    axis: (element // stride % size if stride else 0)
                    for axis, (stride, size) in last_axes_info
                }
                found: dict[int, dict[tuple[str, ...], tuple[int, ...]]] = {}
                _walk(last_idx, coords, (), found)
                for index, paths in found.items():
                    rows.setdefault(index, set()).update(paths.values())
                    reached.setdefault(index, set()).update((d, path) for path in paths)
            if any(len(values) != 1 for values in rows.values()):
                return None
            for index, pairs in reached.items():
                witnesses[index] = witnesses[index] & pairs if index in witnesses else pairs
    if any(not witnesses.get(index) for index in reductions):
        return None
    return {index: min(witnesses[index]) for index in reductions}


def _prologue_units(
    graph: ComputeGraph, producers: tuple[RegionCandidate, ...]
) -> dict[str, tuple[TensorProgram, tuple[str, ...]]]:
    """Programs a prologue may absorb, keyed by the value they produce:
    recognized candidates (RoPE, RMSNorm, elementwise chains), largest first,
    then single elementwise ops."""
    units: dict[str, tuple[TensorProgram, tuple[str, ...]]] = {}
    for candidate in sorted(producers, key=lambda item: -len(item.source_op_ids)):
        program = candidate.tensor_program
        if (
            not candidate.executable
            or not isinstance(program, TensorProgram)
            or len(candidate.live_outputs) != 1
            or program.store.value_id != candidate.live_outputs[0]
        ):
            continue
        if (
            isinstance(candidate.semantics, (RMSNorm, Rope))
            or program.family in {"elementwise", "copy"}
            or program.source_target == "rms_norm"
        ):
            units.setdefault(program.store.value_id, (program, candidate.source_op_ids))
    for operation in graph.ops.values():
        program = operation.tensor_program
        if (
            isinstance(program, TensorProgram)
            and program.family in {"elementwise", "copy"}
            and len(operation.results) == 1
            and program.store.value_id == operation.results[0]
            and not has_illegal_effects(operation)
        ):
            units.setdefault(operation.results[0], (program, (operation.id,)))
    return units


def _known_storage_root(value_id: str, graph: ComputeGraph) -> str | None:
    value = graph.values.get(value_id)
    if value is None or value.storage_relation.unknown:
        return None
    return root_storage_id(graph.values, value_id)


def _has_reduction(stages: list[PrologueStage], index: int) -> bool:
    stage = stages[index]
    return bool(stage.program.reduction_axes) or any(
        _has_reduction(stages, inner) for inner in stage.inputs.values()
    )


def _is_sum(combine: ScalarExpression) -> bool:
    return (
        isinstance(combine, Binary)
        and combine.operator == "add"
        and isinstance(combine.lhs, Accumulator) != isinstance(combine.rhs, Accumulator)
    )


def _build_prologues(
    graph: ComputeGraph,
    operands: Mapping[str, IndexedLoad],
    units: Mapping[str, tuple[TensorProgram, tuple[str, ...]]],
    banned: set[str],
) -> tuple[dict[str, Prologue], dict[str, tuple[str, ...]]]:
    """One prologue per operand from absorbable producers not in ``banned``."""
    prologues: dict[str, Prologue] = {}
    absorbed: dict[str, tuple[str, ...]] = {}
    for load_id, operand in operands.items():
        stages: list[PrologueStage] = []
        index_of: dict[str, int] = {}

        def absorb(
            owner: str,
            _stages: list[PrologueStage] = stages,
            _index_of: dict[str, int] = index_of,
        ) -> int | None:
            if owner in _index_of:
                return _index_of[owner]
            unit = units.get(owner)
            if unit is None or owner in banned or owner in graph.outputs:
                return None
            program, op_ids = unit
            if (
                dense_axes(program.store) is None
                or program.store.value_id != owner
                or any(
                    not isinstance(axis, (str, int, AxisAffine))
                    for load in program.loads
                    for axis in load.axes
                )
                or (
                    program.reduction_axes
                    and (
                        program.accumulator_dtype != "torch.float32"
                        or not _is_sum(program.combine)
                        or len(program.reduction_axes) != 1
                    )
                )
            ):
                return None
            inputs: dict[str, int] = {}
            offsets: dict[str, int] = {}
            for load in program.loads:
                base = _known_storage_root(load.value_id, graph)
                inner = None if base is None else absorb(base)
                if inner is None:
                    continue
                if program.reduction_axes and _has_reduction(_stages, inner):
                    return None
                store = _stages[inner].program.store
                offset = (
                    graph.values[load.value_id].storage_offset
                    - graph.values[base].storage_offset
                )
                if (
                    load.dtype != store.dtype
                    or load.source_shape is None
                    or any(stride < 0 for stride in load.strides)
                    or offset < 0
                    or offset
                    + sum(
                        (size - 1) * stride
                        for size, stride in zip(load.source_shape, load.strides)
                    )
                    >= prod(store.shape)
                ):
                    return None
                inputs[load.id] = inner
                offsets[load.id] = offset
            if len(_stages) >= PROLOGUE_STAGES:
                return None
            _stages.append(PrologueStage(program, inputs, offsets))
            _index_of[owner] = len(_stages) - 1
            absorbed[owner] = op_ids
            return len(_stages) - 1

        owner = _known_storage_root(operand.value_id, graph)
        if owner is None or absorb(owner) is None or index_of[owner] != len(stages) - 1:
            continue
        store = stages[-1].program.store
        offset = (
            graph.values[operand.value_id].storage_offset
            - graph.values[owner].storage_offset
        )
        if (
            operand.dtype != store.dtype
            or operand.source_shape is None
            or offset
            + sum(
                (size - 1) * stride
                for size, stride in zip(operand.source_shape, operand.strides)
            )
            >= prod(store.shape)
        ):
            continue
        prologues[load_id] = Prologue(operand, tuple(stages), offset)
    return prologues, absorbed


def prologue_candidates(
    graph: ComputeGraph,
    producers: tuple[RegionCandidate, ...],
    attention_bases: tuple[RegionCandidate, ...] = (),
) -> tuple[RegionCandidate, ...]:
    """One-token decode attention (over a bounded slice of its K/V) that
    computes its query and new key from their producers (RoPE, Q/K RMSNorms,
    scales, casts) instead of materializing them."""
    units = _prologue_units(graph, producers)
    views_of: dict[str, list[str]] = {}
    for value in graph.values.values():
        owner = _known_storage_root(value.id, graph)
        if owner is not None and owner != value.id:
            views_of.setdefault(owner, []).append(value.id)

    base_list: list[RegionCandidate] = []
    for cand in attention_bases:
        prog = cand.tensor_program
        if (
            isinstance(prog, TensorProgram)
            and prog.family == "attention"
            and any(ld.id == "attention:valid_length" for ld in prog.loads)
            and isinstance(cand.semantics, Attention)
            and cand.semantics.q.source_shape is not None
            and cand.semantics.q.source_shape[
                2 if (len(cand.semantics.q.axes) == 4 and cand.semantics.q.axes[2] == "s") else 1
            ]
            == 1
        ):
            base_list.append(cand)

    found: list[RegionCandidate] = []
    for attn in base_list:
        program = attn.tensor_program
        assert isinstance(program, TensorProgram) and isinstance(attn.semantics, Attention)
        loads = list(program.loads)
        operands = {
            load.id: load for load in loads if load.id in ("attention:q", "attention:new_k")
        }
        grouping = attn.semantics.grouping
        heads = {"attention:q": grouping.query_heads, "attention:new_k": grouping.kv_heads}
        banned: set[str] = set()
        while True:
            prologues, absorbed = _build_prologues(graph, operands, units, banned)
            try:
                prologues = {
                    load_id: prologue
                    for load_id, prologue in prologues.items()
                    if reduction_witnesses(
                        prologue, heads[load_id], grouping.batch, grouping.head_dim
                    )
                    is not None
                }
            except UnsupportedLowering:
                prologues = {}
            used = {
                stage.program.store.value_id: absorbed[stage.program.store.value_id]
                for prologue in prologues.values()
                for stage in prologue.stages
            }
            members = {op_id for op_ids in used.values() for op_id in op_ids}
            members |= {
                graph.values[view].producer
                for owner in used
                for view in views_of.get(owner, ())
                if graph.values[view].producer is not None
            }
            members.update(attn.source_op_ids)
            leaking = {
                owner
                for owner in used
                if any(
                    value_id in graph.outputs
                    or any(user not in members for user in graph.values[value_id].users)
                    for value_id in (owner, *views_of.get(owner, ()))
                )
            }
            if not leaking:
                break
            banned |= leaking
        if not prologues:
            continue
        if enforce_convexity(members, graph) != members:
            continue
        if program.absorbed_scatters:
            scatter_targets = {sc.target_value_id for sc in program.absorbed_scatters}
            inplace_targets = tuple(
                (graph.ops[oid].results[0], dst_id)
                for oid in attn.source_op_ids
                if graph.ops[oid].effects.inplace_scatter
                and graph.ops[oid].results
                for dst_id in graph.ops[oid].effects.mutated_operands
                if dst_id in scatter_targets
            )
            if inplace_targets and not verify_inplace_mutation_safety(
                members, inplace_targets, graph, allow_disjoint_mutators=True
            ):
                continue

        point: dict[str, dict[str, IndexedLoad]] = {}
        for load_id, prologue in prologues.items():
            leaves = point.setdefault(load_id, {})
            for stage in prologue.stages:
                for load in stage.program.loads:
                    if load.id not in stage.inputs:
                        leaves.setdefault(
                            load.value_id, replace(load, axes=(0,) * len(load.strides))
                        )
        bound = {load.value_id for load in loads if load.id not in prologues}
        rebound = True
        for position, load in enumerate(loads):
            if load.id in prologues:
                leaf = next(
                    (item for value_id, item in point[load.id].items() if value_id not in bound),
                    None,
                )
                if leaf is None:
                    rebound = False
                    break
                loads[position] = replace(leaf, id=load.id)
                bound.add(leaf.value_id)
        if not rebound:
            continue
        for leaves in point.values():
            for value_id, load in leaves.items():
                if value_id not in bound:
                    loads.append(replace(load, id=f"prologue:{len(loads)}"))
                    bound.add(value_id)
        fused = replace(program, loads=tuple(loads))
        found.append(
            RegionCandidate(
                id=f"{attn.id}:attention_prologue",
                source_op_ids=tuple(
                    op.id
                    for op in ordered_operations(tuple(graph.ops[oid] for oid in members), graph)
                ),
                external_inputs=tuple(dict.fromkeys(load.value_id for load in fused.loads)),
                live_outputs=attn.live_outputs,
                tensor_program=fused,
                semantics=replace(attn.semantics, prologues=prologues),
            )
        )
    return tuple(found)


__all__ = [
    "PROLOGUE_STAGES",
    "axis_value",
    "dense_axes",
    "output_axes",
    "prologue_candidates",
    "reduction_witnesses",
    "row_axes",
]
