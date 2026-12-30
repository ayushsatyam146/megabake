"""Unified structural IR verifier for ``TensorProgram``, ``TileBlockProgram``,
and typed canonical programs (``SdpaProgram``, ``FlexAttentionProgram``,
``AttributeProgram``)."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from .affine import affine_bounds, axis_references
from .graph import ComputeGraph, Op
from .ir import (
    VALID_BINARY_OPERATORS,
    VALID_UNARY_OPERATORS,
    AttributeProgram,
    AxisAffine,
    AxisIndex,
    Binary,
    CanonicalProgram,
    DataIndex,
    ExprIndex,
    FlexAttentionProgram,
    LoweredProgram,
    ScalarExpression,
    SdpaProgram,
    TensorProgram,
    TileBlockProgram,
    Unary,
    UnsupportedLowering,
    Where,
    expr_has_accumulator,
    expr_load_ids,
    iter_expr,
)

VALID_TILE_STEP_ROLES = frozenset({"scalar", "vec_k", "vec_v", "mat_kv"})
VALID_TILE_STEP_KINDS = frozenset({"map", "reduce_k", "reduce_v"})


def _verify_scalar_expr(
    expr: ScalarExpression | None,
    valid_axes: Mapping[str, int],
    load_ids: set[str],
    context: str,
) -> None:
    if expr is None:
        return
    if expr_load_ids(expr) - load_ids:
        raise UnsupportedLowering(f"{context} uses an unknown load")
    for node in iter_expr(expr):
        if isinstance(node, AxisIndex) and node.axis not in valid_axes:
            raise UnsupportedLowering(f"{context} uses an unbound axis {node.axis}")
        if isinstance(node, Binary) and node.operator not in VALID_BINARY_OPERATORS:
            raise UnsupportedLowering(f"{context} uses unsupported binary op {node.operator!r}")
        if isinstance(node, Unary) and node.operator not in VALID_UNARY_OPERATORS:
            raise UnsupportedLowering(f"{context} uses unsupported unary op {node.operator!r}")


def _where_guarded_load_ids(program: TensorProgram) -> set[str]:
    guarded: set[str] = set()
    for root in (program.combine, program.post):
        if root is None:
            continue
        for node in iter_expr(root):
            if isinstance(node, Where):
                guarded |= expr_load_ids(node.true_value) | expr_load_ids(node.false_value)
    return guarded


def verify_tensor_program(
    program: TensorProgram,
    graph: ComputeGraph,
    *,
    op: Op | None = None,
) -> None:
    axes = {domain.axis: domain.size for domain in program.iteration_domains}
    if len(axes) != len(program.iteration_domains):
        raise UnsupportedLowering("tensor program has duplicate iteration axes")
    if set(program.reduction_axes) - set(axes):
        raise UnsupportedLowering("tensor program has an unbound reduction axis")
    if program.store.value_id not in graph.values:
        raise UnsupportedLowering(f"tensor program stores unknown value {program.store.value_id}")
    result = graph.values[program.store.value_id]
    expected_store_shape = program.store.target_shape or program.store.shape
    if program.store.dtype != result.dtype:
        raise UnsupportedLowering("tensor program store does not match its result metadata")
    if op is not None:
        if program.store.value_id not in op.results:
            raise UnsupportedLowering("tensor program stores a non-result value")
        if expected_store_shape != result.shape or program.store.strides != result.strides:
            raise UnsupportedLowering("tensor program store does not match its result metadata")
    elif program.family == "contraction" and result.shape is not None:
        if prod(expected_store_shape) != prod(result.shape):
            raise UnsupportedLowering("tensor program store does not match its result metadata")
    elif expected_store_shape != result.shape or (
        program.store.target_shape is None and program.store.strides != result.strides
    ):
        raise UnsupportedLowering("tensor program store does not match its result metadata")

    load_ids = {load.id for load in program.loads}
    if len(load_ids) != len(program.loads):
        raise UnsupportedLowering("tensor program has duplicate load IDs")
    if program.store.axes is not None:
        for store_axis in program.store.axes:
            if isinstance(store_axis, DataIndex):
                if store_axis.load_id not in load_ids:
                    raise UnsupportedLowering("store uses an unknown data index")
            elif isinstance(store_axis, AxisAffine):
                if set(axis_references(store_axis)) - set(axes):
                    raise UnsupportedLowering("store uses an unbound affine axis")
            elif isinstance(store_axis, ExprIndex):
                if set(axis_references(store_axis)) - set(axes):
                    raise UnsupportedLowering("store uses an unbound expr axis")
                _verify_scalar_expr(store_axis.expr, axes, load_ids, "store ExprIndex")
            elif isinstance(store_axis, str):
                if store_axis not in axes:
                    raise UnsupportedLowering(f"store uses unbound axis {store_axis}")
            elif store_axis < 0:
                raise UnsupportedLowering("store has a negative constant index")

    where_guarded = _where_guarded_load_ids(program)
    skip_affine_bounds = {"view", "concat"} if op is not None else {"view", "concat", "attention"}
    for load in program.loads:
        if load.value_id not in graph.values:
            raise UnsupportedLowering(f"tensor program loads missing value {load.value_id}")
        if op is not None and load.value_id not in op.operands:
            raise UnsupportedLowering(f"load {load.id} does not come from an operation operand")
        source = graph.values[load.value_id]
        if len(load.axes) != len(load.strides):
            raise UnsupportedLowering(f"load {load.id} rank does not match its value")
        if op is not None:
            if (
                program.family != "view" or load.source_shape is not None
            ) and len(load.axes) != len(source.shape or ()):
                raise UnsupportedLowering(f"load {load.id} rank does not match its source value")
            if source.shape is not None and source.strides is None:
                raise UnsupportedLowering(f"load {load.id} source lacks strides")
            if load.source_shape is not None and source.shape != load.source_shape:
                raise UnsupportedLowering(f"load {load.id} source shape does not match its value")
        maximum_address = 0
        for dim_idx, (axis, stride) in enumerate(zip(load.axes, load.strides)):
            if isinstance(axis, DataIndex):
                if axis.load_id not in load_ids:
                    raise UnsupportedLowering(f"load {load.id} uses an unknown data index")
                continue
            if isinstance(axis, AxisAffine):
                if set(axis_references(axis)) - set(axes):
                    raise UnsupportedLowering(f"load {load.id} uses an unbound affine axis")
                if load.id not in where_guarded and program.family not in skip_affine_bounds:
                    lo, hi = affine_bounds(axis, axes)
                    if lo < 0:
                        raise UnsupportedLowering(f"load {load.id} affine index may be negative")
                    if (
                        source.shape is not None
                        and dim_idx < len(source.shape)
                        and source.shape[dim_idx] > 0
                        and hi >= source.shape[dim_idx]
                    ):
                        raise UnsupportedLowering(
                            f"load {load.id} affine index {hi} exceeds dim {dim_idx} extent {source.shape[dim_idx]}"
                        )
                    maximum_address += hi * stride if stride >= 0 else lo * stride
                continue
            if isinstance(axis, ExprIndex):
                if set(axis_references(axis)) - set(axes):
                    raise UnsupportedLowering(f"load {load.id} uses an unbound expr axis")
                _verify_scalar_expr(axis.expr, axes, load_ids, f"load {load.id} ExprIndex")
                continue
            if isinstance(axis, str):
                if axis not in axes:
                    raise UnsupportedLowering(f"load {load.id} uses unbound axis {axis}")
                maximum_address += max(axes[axis] - 1, 0) * abs(stride)
            elif axis >= 0:
                maximum_address += axis * abs(stride)
            else:
                raise UnsupportedLowering(f"load {load.id} has a negative constant index")
        if op is not None:
            source_extent = 1
            for size, stride in zip(source.shape or (), source.strides or ()):
                source_extent += max(size - 1, 0) * abs(stride)
            if program.family != "concat" and source_extent and maximum_address >= source_extent:
                raise UnsupportedLowering(f"load {load.id} may read outside its source storage")

    data_deps: dict[str, set[str]] = {}
    for load in program.loads:
        deps: set[str] = set()
        for axis in load.axes:
            if isinstance(axis, DataIndex):
                deps.add(axis.load_id)
            elif isinstance(axis, ExprIndex):
                deps |= expr_load_ids(axis.expr)
        if deps:
            data_deps[load.id] = deps
    if data_deps:
        visiting: set[str] = set()
        visited: set[str] = set()

        def _visit_load(lid: str) -> None:
            if lid in visiting:
                raise UnsupportedLowering(f"load {lid} has a cyclic index dependency")
            if lid in visited:
                return
            visiting.add(lid)
            for dep in data_deps.get(lid, ()):
                _visit_load(dep)
            visiting.remove(lid)
            visited.add(lid)

        for lid in data_deps:
            _visit_load(lid)

    for expr in (program.init, program.combine, program.post):
        _verify_scalar_expr(expr, axes, load_ids, "tensor program")

    if program.family in {"reduction", "contraction"}:
        if not program.reduction_axes or program.init is None or program.post is None:
            raise UnsupportedLowering("reduction lacks an accumulator or result expression")
        if program.accumulator_dtype is None:
            raise UnsupportedLowering("reduction lacks an accumulator dtype")
        if program.init.dtype != program.accumulator_dtype:
            raise UnsupportedLowering("reduction initializer and accumulator dtypes differ")
        if not expr_has_accumulator(program.combine):
            raise UnsupportedLowering("reduction combine expression does not use the accumulator")
        loads_by_id = {load.id: load for load in program.loads}
        for load_id in expr_load_ids(program.post):
            if any(
                set(axis_references(axis)) & set(program.reduction_axes)
                for axis in loads_by_id[load_id].axes
            ):
                raise UnsupportedLowering("post expression depends on a reduction coordinate")
    elif program.family == "attention":
        if program.reduction_axes != ("k",) or program.init is None:
            raise UnsupportedLowering("attention lacks its reduction state")
    elif program.reduction_axes or program.init is not None or program.post is not None:
        raise UnsupportedLowering("elementwise program unexpectedly has reduction state")
    if program.family not in {"reduction", "contraction"} and expr_has_accumulator(
        program.combine
    ):
        raise UnsupportedLowering("elementwise combine expression uses the accumulator")

    for scatter in program.absorbed_scatters:
        if not {scatter.source_load_id, scatter.index_load_id} <= load_ids:
            raise UnsupportedLowering("absorbed scatter names an unknown load")
        if scatter.target_value_id == program.store.value_id:
            raise UnsupportedLowering("absorbed scatter writes the program's own output")
    for read in program.bounded_reads:
        if not {read.load_id, read.bound_load_id} <= load_ids or read.capacity < 0:
            raise UnsupportedLowering("bounded read names an unknown load")


def verify_tile_block_program(program: TileBlockProgram, graph: ComputeGraph) -> None:
    all_domains = (*program.outer_domains, *program.tile_domains)
    valid_axes = {domain.axis: domain.size for domain in all_domains}
    if len(valid_axes) != len(all_domains):
        raise UnsupportedLowering("TileBlockProgram has duplicate iteration domains")
    if any(domain.size <= 0 for domain in all_domains):
        raise UnsupportedLowering("TileBlockProgram requires positive domain sizes")
    if not program.steps:
        raise UnsupportedLowering("TileBlockProgram has no steps")
    if not program.stores:
        raise UnsupportedLowering("TileBlockProgram has no stores")
    produced: set[str] = set()
    for step in program.steps:
        if step.role not in VALID_TILE_STEP_ROLES:
            raise UnsupportedLowering(f"TileStep {step.value_id} has invalid role {step.role!r}")
        if step.kind not in VALID_TILE_STEP_KINDS:
            raise UnsupportedLowering(f"TileStep {step.value_id} has invalid kind {step.kind!r}")
        if step.external_store is not None and step.external_store.value_id not in graph.values:
            raise UnsupportedLowering(
                f"TileStep {step.value_id} external_store references unknown value"
            )
        if step.inplace_target_id is not None and step.inplace_target_id not in graph.values:
            raise UnsupportedLowering(
                f"TileStep {step.value_id} inplace_target references unknown value"
            )
        load_ids = {load.id for load in step.loads}
        if len(load_ids) != len(step.loads):
            raise UnsupportedLowering(f"TileStep {step.value_id} has duplicate load IDs")
        for load in step.loads:
            if load.value_id not in produced and load.value_id not in graph.values:
                raise UnsupportedLowering(
                    f"TileStep {step.value_id} loads unknown value {load.value_id}"
                )
            for axis in load.axes:
                if isinstance(axis, DataIndex):
                    if axis.load_id not in load_ids:
                        raise UnsupportedLowering(
                            f"TileStep {step.value_id} load {load.id} uses unknown data index"
                        )
                elif isinstance(axis, str) and axis not in valid_axes:
                    raise UnsupportedLowering(
                        f"TileStep {step.value_id} load {load.id} uses unbound axis {axis}"
                    )
                elif isinstance(axis, AxisAffine) and (
                    set(axis_references(axis)) - set(valid_axes)
                ):
                    raise UnsupportedLowering(
                        f"TileStep {step.value_id} load {load.id} uses unbound affine axis"
                    )
                elif isinstance(axis, ExprIndex):
                    if set(axis_references(axis)) - set(valid_axes):
                        raise UnsupportedLowering(
                            f"TileStep {step.value_id} load {load.id} uses unbound expr axis"
                        )
                    _verify_scalar_expr(
                        axis.expr, valid_axes, load_ids, f"TileStep {step.value_id} ExprIndex"
                    )
        for expr in (step.init, step.combine, step.post):
            _verify_scalar_expr(expr, valid_axes, load_ids, f"TileStep {step.value_id}")
        if step.kind in {"reduce_k", "reduce_v"}:
            if step.init is None or not expr_has_accumulator(step.combine):
                raise UnsupportedLowering(
                    f"TileStep {step.value_id} reduction lacks init or accumulator combine"
                )
        produced.add(step.value_id)
    for store in program.stores:
        if store.value_id not in graph.values:
            raise UnsupportedLowering(f"TileBlockProgram stores unknown value {store.value_id}")
    for result_id, target_id in program.inplace_targets:
        if result_id not in graph.values or target_id not in graph.values:
            raise UnsupportedLowering("TileBlockProgram inplace target references unknown value")


def verify_canonical_program(program: CanonicalProgram, op: Op) -> None:
    operand_ids = set(op.operands)
    if isinstance(program, SdpaProgram):
        if not {program.q, program.k, program.v} <= operand_ids:
            raise UnsupportedLowering("SDPA semantics missing q/k/v operand")
    elif isinstance(program, FlexAttentionProgram):
        if not {program.q, program.k, program.v} <= operand_ids:
            raise UnsupportedLowering("flex_attention semantics missing q/k/v operand")
        for load in (*program.score_mod_loads, *program.mask_mod_loads):
            if load.value_id not in operand_ids:
                raise UnsupportedLowering("flex_attention mod load reads a non-operand buffer")
    elif isinstance(program, AttributeProgram):
        if op.operands:
            raise UnsupportedLowering("a graph attribute reads no operands")
    else:
        raise UnsupportedLowering(f"unknown canonical program {program!r}")


def verify_program(program: LoweredProgram, graph: ComputeGraph, *, op: Op | None = None) -> None:
    if isinstance(program, TensorProgram):
        verify_tensor_program(program, graph, op=op)
    elif isinstance(program, TileBlockProgram):
        verify_tile_block_program(program, graph)
    elif op is not None:
        verify_canonical_program(program, op)

