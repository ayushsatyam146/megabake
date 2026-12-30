"""Target-agnostic semantic lowering from post-grad FX ATen/prims operations
to typed MegaBake IR (``TensorProgram``, ``SdpaProgram``, ``FlexAttentionProgram``,
``AttributeProgram``).

All structural IR verification is delegated to ``ir_verify.verify_program``;
algebraic and structural IR canonicalization lives in ``canonicalize.py``.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from .affine import affine_to_expr
from .flex_lowering import translate_flex_mod_subgraph
from .graph import ComputeGraph, LoweringStatus, Op, Value, verify_compute_graph
from .ir import (
    Accumulator,
    AttributeProgram,
    AxisAffine,
    AxisExpression,
    AxisIndex,
    AxisTerm,
    Binary,
    CanonicalProgram,
    Cast,
    Constant,
    DataIndex,
    FlexAttentionProgram,
    IndexedLoad,
    IterationDomain,
    Load,
    ScalarExpression,
    SdpaProgram,
    TensorProgram,
    TensorStore,
    Unary,
    UnsupportedLowering,
    Where,
    cast_rounding,
    reduction_identity,
)
from .ir_verify import verify_program

LoweringRule = Callable[[torch.fx.Node, Op, ComputeGraph], TensorProgram | CanonicalProgram]


# ---------------------------------------------------------------------------
# Small IR builder helpers
# ---------------------------------------------------------------------------


def _node_value(node: torch.fx.Node, graph: ComputeGraph) -> Value:
    value_id = f"value:{node.name}"
    value = graph.values.get(value_id)
    if value is None or value.source_fx_id != f"fx:{node.name}":
        raise UnsupportedLowering(f"FX node {node.name} does not have one value")
    return value


def _result_value(op: Op, graph: ComputeGraph) -> Value:
    if len(op.results) != 1:
        raise UnsupportedLowering("only single-result operations are supported")
    value = graph.values[op.results[0]]
    if value.shape is None or value.dtype is None or value.strides is None:
        raise UnsupportedLowering(f"result {value.id} lacks static tensor metadata")
    return value


def _domains(prefix: str, shape: Sequence[int]) -> tuple[IterationDomain, ...]:
    return tuple(IterationDomain(f"{prefix}{index}", size) for index, size in enumerate(shape))


def _load(value: Value, axes: Sequence[AxisExpression], index: int) -> IndexedLoad:
    if value.strides is None:
        raise UnsupportedLowering(f"value {value.id} lacks strides")
    return IndexedLoad(
        id=f"load:{index}",
        value_id=value.id,
        axes=tuple(axes),
        strides=value.strides,
        dtype=value.dtype or "",
        source_shape=value.shape,
    )


def _value_load(load: IndexedLoad) -> Load:
    return Load(load.id, load.dtype)


def _affine(*terms: AxisTerm, offset: int = 0) -> AxisAffine:
    return AxisAffine(terms, offset)


def _constant(value: float | bool) -> Constant:
    if isinstance(value, bool):
        dtype = "torch.bool"
    elif isinstance(value, int):
        dtype = "torch.int64"
    elif isinstance(value, float):
        dtype = "torch.float32"
    else:
        raise UnsupportedLowering(f"unsupported scalar constant {value!r}")
    return Constant(value=value, dtype=dtype)


def _typed_constant(value: Any, dtype: str) -> Constant:
    if not isinstance(value, (bool, int, float)):
        raise UnsupportedLowering(f"unsupported scalar constant {value!r}")
    return Constant(value=value, dtype=dtype)


def _zero(dtype: str) -> Constant:
    return Constant(value=0, dtype=dtype)


def _in_range(coord: ScalarExpression | str, start: int, end: int) -> ScalarExpression:
    """Canonical boolean predicate ``start <= coord < end`` in int64."""
    index = AxisIndex(coord, "torch.int64") if isinstance(coord, str) else coord
    return Binary(
        "logical_and",
        Binary("le", Constant(start, "torch.int64"), index, "torch.bool"),
        Binary("lt", index, Constant(end, "torch.int64"), "torch.bool"),
        "torch.bool",
    )


def _broadcast_axes(value: Value, output_shape: Sequence[int]) -> tuple[str | int, ...]:
    if value.shape is None:
        raise UnsupportedLowering(f"value {value.id} lacks a shape")
    rank_difference = len(output_shape) - len(value.shape)
    if rank_difference < 0:
        raise UnsupportedLowering(f"value {value.id} has too many dimensions to broadcast")
    axes: list[str | int] = []
    for dimension, size in enumerate(value.shape):
        output_dimension = dimension + rank_difference
        if size == 1:
            axes.append(0)
        elif size == output_shape[output_dimension]:
            axes.append(f"o{output_dimension}")
        else:
            raise UnsupportedLowering(
                f"value {value.id} cannot broadcast {size} to {output_shape[output_dimension]}"
            )
    return tuple(axes)


def _expression_argument(argument: Any, load: Load | None) -> ScalarExpression:
    if isinstance(argument, torch.fx.Node):
        if load is None:
            raise UnsupportedLowering("missing tensor load for FX node argument")
        return load
    if isinstance(argument, (int, float, bool)):
        return _constant(argument)
    raise UnsupportedLowering(f"unsupported scalar argument {argument!r}")


def _map_program(
    node: torch.fx.Node,
    result: Value,
    *,
    family: str,
    loads: Sequence[IndexedLoad],
    combine: ScalarExpression,
    decomposition: str = "none",
    domains: tuple[IterationDomain, ...] | None = None,
    owns_storage: bool = True,
    store_axes: tuple[AxisExpression, ...] | None = None,
    target_shape: tuple[int, ...] | None = None,
) -> TensorProgram:
    """Build a non-reduction ``TensorProgram`` (elementwise, view, copy, concat,
    gather, or scatter)."""
    if result.shape is None or result.strides is None:
        raise UnsupportedLowering("result lacks static shape or strides")
    iter_domains = _domains("o", result.shape) if domains is None else domains
    store_shape = tuple(domain.size for domain in iter_domains) if target_shape is not None else result.shape
    return TensorProgram(
        family=family,
        source_target=str(node.target),
        decomposition=decomposition,
        iteration_domains=iter_domains,
        reduction_axes=(),
        loads=tuple(loads),
        init=None,
        combine=combine,
        post=None,
        accumulator_dtype=None,
        store=TensorStore(
            result.id,
            store_shape,
            result.dtype or "",
            result.strides,
            owns_storage=owns_storage,
            axes=store_axes,
            target_shape=target_shape,
        ),
    )


def _elementwise_program(
    node: torch.fx.Node,
    op: Op,
    graph: ComputeGraph,
    family: str,
    build_expression: Callable[[list[Load]], ScalarExpression],
    decomposition: str = "none",
) -> TensorProgram:
    result = _result_value(op, graph)
    assert result.shape is not None
    loads: list[IndexedLoad] = []
    load_expressions: list[Load] = []
    arguments = [*node.args, *node.kwargs.values()]
    for index, argument in enumerate(arguments):
        if not isinstance(argument, torch.fx.Node):
            continue
        value = _node_value(argument, graph)
        load = _load(value, _broadcast_axes(value, result.shape), index)
        loads.append(load)
        load_expressions.append(_value_load(load))
    return _map_program(
        node,
        result,
        family=family,
        loads=loads,
        combine=build_expression(load_expressions),
        decomposition=decomposition,
    )


# ---------------------------------------------------------------------------
# Elementwise, comparison, clamp, cast, view, copy, and generator lowerers
# ---------------------------------------------------------------------------


def _binary_program(
    node: torch.fx.Node,
    op: Op,
    graph: ComputeGraph,
    operator_name: str,
    *,
    reverse: bool = False,
) -> TensorProgram:
    result = _result_value(op, graph)
    if operator_name == "div" and node.kwargs.get("rounding_mode") is not None:
        raise UnsupportedLowering(
            f"div with rounding_mode={node.kwargs['rounding_mode']!r} is not lowered"
        )
    alpha = node.kwargs.get("alpha", 1)

    def build(loads: list[Load]) -> ScalarExpression:
        if len(node.args) != 2:
            raise UnsupportedLowering("binary operation must have two positional arguments")
        left_argument, right_argument = node.args
        left = _expression_argument(left_argument, loads[0] if loads else None)
        right = _expression_argument(right_argument, loads[-1] if loads else None)
        if reverse:
            left, right = right, left
        if operator_name in {"add", "sub"} and alpha != 1:
            right = Binary("mul", right, _constant(alpha), result.dtype or "")
        return Binary(operator_name, left, right, result.dtype or "")

    return _elementwise_program(node, op, graph, "elementwise", build)


def _clamp_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    result = _result_value(op, graph)
    min_arg = node.args[1] if len(node.args) > 1 else node.kwargs.get("min")
    max_arg = node.args[2] if len(node.args) > 2 else node.kwargs.get("max")
    if isinstance(min_arg, torch.fx.Node) or isinstance(max_arg, torch.fx.Node):
        raise UnsupportedLowering("clamp with tensor bounds is not lowered")

    def build(loads: list[Load]) -> ScalarExpression:
        if not loads:
            raise UnsupportedLowering("clamp requires a tensor operand")
        expr: ScalarExpression = loads[0]
        dtype = result.dtype or ""
        if min_arg is not None:
            expr = Binary("maximum", expr, _constant(min_arg), dtype)
        if max_arg is not None:
            expr = Binary("minimum", expr, _constant(max_arg), dtype)
        return expr

    return _elementwise_program(node, op, graph, "elementwise", build)


def _unary_program(
    node: torch.fx.Node, op: Op, graph: ComputeGraph, operator_name: str
) -> TensorProgram:
    def build(loads: list[Load]) -> ScalarExpression:
        if not loads:
            raise UnsupportedLowering("unary operation has no tensor operand")
        return Unary(operator_name, loads[0], _result_value(op, graph).dtype or "")

    return _elementwise_program(node, op, graph, "elementwise", build)


def _logical_program(
    node: torch.fx.Node, op: Op, graph: ComputeGraph, operator_name: str
) -> TensorProgram:
    operands = [argument for argument in node.args if isinstance(argument, torch.fx.Node)]
    if len(operands) != 2 or any(
        _node_value(operand, graph).dtype != "torch.bool" for operand in operands
    ):
        raise UnsupportedLowering(f"{operator_name} is lowered for boolean tensors only")
    return _binary_program(node, op, graph, operator_name)


def _where_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    result = _result_value(op, graph)

    def build(loads: list[Load]) -> ScalarExpression:
        if len(node.args) != 3 or len(loads) != 3:
            raise UnsupportedLowering("where must have three tensor arguments")
        condition, true_value, false_value = loads
        return Where(condition, true_value, false_value, result.dtype or "")

    return _elementwise_program(node, op, graph, "elementwise", build)


def _cast_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    result = _result_value(op, graph)
    input_value = _node_value(node.args[0], graph)

    def build(loads: list[Load]) -> ScalarExpression:
        if not loads:
            raise UnsupportedLowering("cast has no tensor operand")
        return Cast(
            loads[0],
            result.dtype or "",
            cast_rounding(input_value.dtype or "", result.dtype or ""),
        )

    return _elementwise_program(node, op, graph, "elementwise", build, "explicit cast")


def _source_view_axes(
    node: torch.fx.Node,
    source: Value,
    result: Value,
    domains: tuple[IterationDomain, ...],
) -> tuple[AxisExpression, ...] | None:
    """Express coordinate-reindexing views directly in source coordinates so
    downstream matchers read ``load.axes`` instead of re-parsing ``fx_args``."""
    src_shape = source.shape
    out_shape = result.shape
    src_strides = source.strides
    out_strides = result.strides
    if src_shape is None or out_shape is None or src_strides is None or out_strides is None:
        return None
    src_rank = len(src_shape)
    out_rank = len(out_shape)
    target = node.target
    out_axes = [d.axis for d in domains]

    if target is torch.ops.aten.alias.default and src_rank == out_rank:
        return tuple(out_axes)
    if target is torch.ops.aten.t.default and src_rank == 2 and out_rank == 2:
        return (out_axes[1], out_axes[0])
    if target is torch.ops.aten.transpose.int and len(node.args) >= 3 and src_rank == out_rank:
        d0 = int(node.args[1]) % src_rank
        d1 = int(node.args[2]) % src_rank
        axes: list[AxisExpression] = list(out_axes)
        axes[d0], axes[d1] = axes[d1], axes[d0]
        return tuple(axes)
    if target is torch.ops.aten.permute.default and len(node.args) >= 2 and src_rank == out_rank:
        perm = [int(d) % src_rank for d in node.args[1]]
        if len(perm) == src_rank and len(set(perm)) == src_rank:
            axes = [0] * src_rank
            for out_d, src_d in enumerate(perm):
                axes[src_d] = out_axes[out_d]
            return tuple(axes)
    if target is torch.ops.aten.unsqueeze.default and len(node.args) >= 2 and out_rank == src_rank + 1:
        dim = int(node.args[1]) % out_rank
        return tuple(out_axes[:dim] + out_axes[dim + 1 :])
    if target in {
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.squeeze.default,
    }:
        if target is torch.ops.aten.squeeze.default:
            squeezed = {d for d, sz in enumerate(src_shape) if sz == 1}
        elif target is torch.ops.aten.squeeze.dim and len(node.args) >= 2:
            d = int(node.args[1]) % src_rank
            squeezed = {d} if src_shape[d] == 1 else set()
        elif target is torch.ops.aten.squeeze.dims and len(node.args) >= 2:
            squeezed = {int(d) % src_rank for d in node.args[1] if src_shape[int(d) % src_rank] == 1}
        else:
            squeezed = set()
        if src_rank - len(squeezed) == out_rank:
            axes = []
            out_i = 0
            for d in range(src_rank):
                if d in squeezed:
                    axes.append(0)
                else:
                    axes.append(out_axes[out_i])
                    out_i += 1
            return tuple(axes)
    if target is torch.ops.aten.select.int and len(node.args) >= 3 and out_rank == src_rank - 1:
        dim = int(node.args[1]) % src_rank
        idx = int(node.args[2])
        if idx < 0:
            idx += src_shape[dim]
        if 0 <= idx < src_shape[dim]:
            axes = []
            out_i = 0
            for d in range(src_rank):
                if d == dim:
                    axes.append(idx)
                else:
                    axes.append(out_axes[out_i])
                    out_i += 1
            return tuple(axes)
    if target is torch.ops.aten.slice.Tensor and len(node.args) >= 2 and src_rank == out_rank:
        dim = int(node.args[1]) % src_rank
        size = src_shape[dim]
        raw_start = node.args[2] if len(node.args) > 2 and node.args[2] is not None else 0
        raw_step = node.args[4] if len(node.args) > 4 and node.args[4] is not None else 1
        if isinstance(raw_start, int) and isinstance(raw_step, int) and raw_step >= 1:
            start = max(0, min(size, raw_start + size if raw_start < 0 else raw_start))
            axes = list(out_axes)
            if start != 0 or raw_step != 1:
                axes[dim] = AxisAffine((AxisTerm(out_axes[dim], scale=raw_step),), offset=start)
            return tuple(axes)
    if target is torch.ops.aten.expand.default and out_rank >= src_rank:
        pad = out_rank - src_rank
        axes = []
        for src_d, src_sz in enumerate(src_shape):
            out_d = src_d + pad
            if src_sz == 1 and out_shape[out_d] != 1:
                axes.append(0)
            else:
                axes.append(out_axes[out_d])
        return tuple(axes)
    return None


def _view_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    result = _result_value(op, graph)
    source = _node_value(node.args[0], graph)
    if result.shape is None or result.strides is None:
        raise UnsupportedLowering("view result lacks shape or strides")
    if source.shape is None or source.dtype != result.dtype:
        raise UnsupportedLowering("only same-dtype views are supported")
    if (
        result.storage_relation.unknown
        or result.storage_relation.storage_id != source.storage_relation.storage_id
    ):
        raise UnsupportedLowering("view result does not alias its source")
    domains = _domains("o", result.shape)
    src_axes = _source_view_axes(node, source, result, domains)
    if src_axes is not None and source.strides is not None:
        load = IndexedLoad(
            id="load:0",
            value_id=source.id,
            axes=src_axes,
            strides=source.strides,
            dtype=source.dtype or "",
            source_shape=source.shape,
        )
        decomp = "source-coordinate view map over source storage"
    else:
        offset_delta = result.storage_offset - source.storage_offset
        load_axes: list[AxisExpression] = [domain.axis for domain in domains]
        load_strides: list[int] = list(result.strides)
        if offset_delta != 0:
            folded = False
            for dim_idx in range(len(load_strides) - 1, -1, -1):
                stride = load_strides[dim_idx]
                if stride > 0 and offset_delta % stride == 0:
                    load_axes[dim_idx] = AxisAffine(
                        (AxisTerm(domains[dim_idx].axis),),
                        offset=offset_delta // stride,
                    )
                    folded = True
                    break
            if not folded:
                load_axes.append(offset_delta)
                load_strides.append(1)
        load = IndexedLoad(
            id="load:0",
            value_id=source.id,
            axes=tuple(load_axes),
            strides=tuple(load_strides),
            dtype=source.dtype or "",
        )
        decomp = "coordinate map through result strides over source storage"
    return _map_program(
        node,
        result,
        family="view",
        loads=(load,),
        combine=_value_load(load),
        decomposition=decomp,
        domains=domains,
        owns_storage=False,
    )


def _copy_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    def build(loads: list[Load]) -> ScalarExpression:
        if not loads:
            raise UnsupportedLowering("copy has no tensor operand")
        return loads[0]

    return _elementwise_program(node, op, graph, "copy", build, "materializing copy")


def _constant_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    result = _result_value(op, graph)
    value = node.args[1] if node.target is torch.ops.aten.full.default else node.args[0]
    return _map_program(
        node,
        result,
        family="elementwise",
        loads=(),
        combine=_typed_constant(value, result.dtype or ""),
        decomposition="constant generator",
    )


def _attribute_program(
    node: torch.fx.Node, op: Op, graph: ComputeGraph
) -> TensorProgram | CanonicalProgram:
    """A ``get_attr``: a traced subgraph (a flex_attention ``score_mod`` or
    ``mask_mod``) is a compile-time value with no device data; any other
    attribute must be a concrete scalar tensor."""
    module = getattr(graph.runtime_context, "graph", None)
    for name in str(node.target).split("."):
        module = getattr(module, name, None)
    if isinstance(module, torch.fx.GraphModule):
        return AttributeProgram(
            source_target=str(node.target),
            decomposition="traced subgraph read at compile time",
            attribute_name=str(node.target),
        )
    return _attribute_constant_program(node, op, graph)


def _attribute_constant_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    result = _result_value(op, graph)
    value = node.meta.get("val")
    scalar = value.item() if isinstance(value, torch.Tensor) else None
    if not isinstance(scalar, (bool, int, float)):
        source_graph = getattr(graph.runtime_context, "graph", None)
        value = getattr(source_graph, str(node.target), None)
        scalar = value.item() if isinstance(value, torch.Tensor) else None
    if not isinstance(value, torch.Tensor):
        raise UnsupportedLowering("tensor attribute value is unavailable")
    if not isinstance(scalar, (bool, int, float)):
        raise UnsupportedLowering("tensor attribute is not a concrete scalar")
    if result.shape != ():
        raise UnsupportedLowering("only scalar tensor attributes are supported")
    return _map_program(
        node,
        result,
        family="elementwise",
        loads=(),
        combine=_typed_constant(scalar, result.dtype or ""),
        decomposition="scalar tensor attribute",
    )


def _iota_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    result = _result_value(op, graph)
    length = node.args[0]
    if result.shape != (length,):
        raise UnsupportedLowering("iota result shape does not match its length")
    return _map_program(
        node,
        result,
        family="elementwise",
        loads=(),
        combine=AxisIndex(
            axis="o0",
            dtype=result.dtype or "",
            start=node.kwargs.get("start", 0),
            step=node.kwargs.get("step", 1),
        ),
        decomposition="affine axis generator",
    )


def _arange_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """Lower ``aten.arange.{default,start,start_step}`` directly to ``AxisIndex``."""
    result = _result_value(op, graph)
    if result.shape is None or len(result.shape) != 1:
        raise UnsupportedLowering("arange requires a static 1-D result shape")
    if len(node.args) == 1:
        start, step = 0, 1
    elif len(node.args) == 2:
        start, step = node.args[0], 1
    elif len(node.args) >= 3:
        start, step = node.args[0], node.args[2]
    else:
        raise UnsupportedLowering("arange expects at least end argument")
    if not isinstance(start, int) or not isinstance(step, int):
        raise UnsupportedLowering("arange lowering supports integer start/step")
    return _map_program(
        node,
        result,
        family="elementwise",
        loads=(),
        combine=AxisIndex(axis="o0", dtype=result.dtype or "", start=start, step=step),
        decomposition="affine axis generator",
    )


def _tuple_projection_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    result = _result_value(op, graph)
    result_index = node.args[1]
    if not isinstance(result_index, int) or not 0 <= result_index < len(op.operands):
        raise UnsupportedLowering("tuple projection has an invalid result index")
    source = graph.values[op.operands[result_index]]
    if source.shape is None or source.dtype != result.dtype:
        raise UnsupportedLowering("tuple projection source and result differ")
    domains = _domains("o", result.shape or ())
    load = IndexedLoad(
        id="load:0",
        value_id=source.id,
        axes=tuple(domain.axis for domain in domains),
        strides=result.strides or (),
        dtype=source.dtype or "",
    )
    return _map_program(
        node,
        result,
        family="view",
        loads=(load,),
        combine=_value_load(load),
        decomposition="pure tuple result projection",
        domains=domains,
        owns_storage=False,
    )


# ---------------------------------------------------------------------------
# Slice/select scatter, pad, copy_, and in-place / functional scatter lowerers
# ---------------------------------------------------------------------------


def _inplace_scatter_program(
    node: torch.fx.Node,
    op: Op,
    graph: ComputeGraph,
    domains: tuple[IterationDomain, ...],
    loads: tuple[IndexedLoad, ...],
    source_load: IndexedLoad,
    store_axes: tuple[AxisExpression, ...],
    decomposition: str,
) -> TensorProgram:
    """A ``scatter`` program over ``domains`` (the source elements) writing
    ``source_load``, cast to the result dtype, at ``store_axes`` of the
    mutated input's storage: no element of the base is read or copied."""
    result = _result_value(op, graph)
    expression: ScalarExpression = _value_load(source_load)
    if source_load.dtype != result.dtype:
        expression = Cast(
            expression,
            result.dtype or "",
            cast_rounding(source_load.dtype, result.dtype or ""),
        )
    return _map_program(
        node,
        result,
        family="scatter",
        loads=loads,
        combine=expression,
        decomposition=decomposition,
        domains=domains,
        owns_storage=False,
        store_axes=store_axes,
        target_shape=result.shape,
    )


def _row_scatter_program(
    node: torch.fx.Node,
    op: Op,
    graph: ComputeGraph,
    base: Value,
    scatter_dim: int,
    index: Value,
    source: Value,
) -> TensorProgram:
    """``base[..., index[i], ...] = source[..., i, ...]`` in place along
    ``scatter_dim`` for a 1-D index (``index_put`` with one index tensor,
    ``index_copy``): the iteration domain is the rows written."""
    assert base.shape is not None and index.shape is not None
    rank = len(base.shape)
    index_len = index.shape[0]
    iter_shape = tuple(index_len if dim == scatter_dim else base.shape[dim] for dim in range(rank))
    domains = _domains("o", iter_shape)
    iter_axes = tuple(domain.axis for domain in domains)
    index_load = IndexedLoad(
        id="scatter:index:0",
        value_id=index.id,
        axes=(iter_axes[scatter_dim],),
        strides=index.strides or (1,),
        dtype=index.dtype or "",
        source_shape=index.shape,
    )
    source_load = IndexedLoad(
        id="scatter:src",
        value_id=source.id,
        axes=_broadcast_axes(source, iter_shape),
        strides=source.strides or (),
        dtype=source.dtype or "",
        source_shape=source.shape,
    )
    store_axes: tuple[AxisExpression, ...] = tuple(
        DataIndex(index_load.id) if dim == scatter_dim else iter_axes[dim] for dim in range(rank)
    )
    return _inplace_scatter_program(
        node,
        op,
        graph,
        domains,
        (index_load, source_load),
        source_load,
        store_axes,
        "in-place row scatter into graph input storage",
    )


def _slice_scatter_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """``out = base`` with ``src`` written into ``base[..., start:end, ...]``.

    In place (``copy_(base, slice_scatter(base, src, ...))`` on a graph
    input) only ``src``'s elements are written, at ``start + step * i``."""
    result = _result_value(op, graph)
    assert result.shape is not None
    base, source = (_node_value(argument, graph) for argument in node.args[:2])
    rank = len(result.shape)
    dim = (node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", 0)) % rank
    size = result.shape[dim]
    start = node.args[3] if len(node.args) > 3 else node.kwargs.get("start")
    end = node.args[4] if len(node.args) > 4 else node.kwargs.get("end")
    step = node.args[5] if len(node.args) > 5 else node.kwargs.get("step", 1)
    start = 0 if start is None else max(0, min(size, start + size if start < 0 else start))
    end = size if end is None else max(0, min(size, end + size if end < 0 else end))
    if not isinstance(step, int) or step < 1:
        raise UnsupportedLowering("slice_scatter needs a positive integer step")
    if op.effects.inplace_scatter:
        if source.shape is None:
            raise UnsupportedLowering("slice_scatter source needs a static shape")
        domains = _domains("o", source.shape)
        iter_axes = tuple(domain.axis for domain in domains)
        source_load = IndexedLoad(
            "scatter:src",
            source.id,
            iter_axes,
            source.strides or (),
            source.dtype or "",
            source.shape,
        )
        store_axes: tuple[AxisExpression, ...] = tuple(
            _affine(AxisTerm(iter_axes[dim], scale=step), offset=start) if position == dim else axis
            for position, axis in enumerate(iter_axes)
        )
        return _inplace_scatter_program(
            node,
            op,
            graph,
            domains,
            (source_load,),
            source_load,
            store_axes,
            "in-place slice scatter into graph input storage",
        )
    axes = [f"o{index}" for index in range(rank)]
    base_load = _load(base, axes, 0)
    source_axes: list[AxisExpression] = list(axes)
    # Inside the slice o = start + step * j, so j = o // step - start // step.
    source_axes[dim] = _affine(AxisTerm(axes[dim], divisor=step), offset=-(start // step))
    source_load = _load(source, source_axes, 1)
    inside = _in_range(axes[dim], start, end)
    if step != 1:
        offset = Binary(
            "sub",
            AxisIndex(axes[dim], "torch.int64"),
            Constant(start, "torch.int64"),
            "torch.int64",
        )
        on_step = Binary(
            "eq",
            Binary("remainder", offset, Constant(step, "torch.int64"), "torch.int64"),
            Constant(0, "torch.int64"),
            "torch.bool",
        )
        inside = Binary("bitwise_and", inside, on_step, "torch.bool")
    expression = Where(
        inside,
        _value_load(source_load),
        _value_load(base_load),
        result.dtype or "",
    )
    return _map_program(
        node,
        result,
        family="elementwise",
        loads=(base_load, source_load),
        combine=expression,
        decomposition="select source inside the slice",
    )


def _select_scatter_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """``out = base`` with ``src`` written into ``base.select(dim, index)``."""
    result = _result_value(op, graph)
    assert result.shape is not None
    base, source = (_node_value(argument, graph) for argument in node.args[:2])
    rank = len(result.shape)
    dim, index = node.args[2] % rank, node.args[3]
    index = index + result.shape[dim] if index < 0 else index
    axes = [f"o{position}" for position in range(rank)]
    base_load = _load(base, axes, 0)
    source_load = _load(source, axes[:dim] + axes[dim + 1 :], 1)
    expression = Where(
        _in_range(axes[dim], index, index + 1),
        _value_load(source_load),
        _value_load(base_load),
        result.dtype or "",
    )
    return _map_program(
        node,
        result,
        family="elementwise",
        loads=(base_load, source_load),
        combine=expression,
        decomposition="select source at the index",
    )


def _constant_pad_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """``constant_pad_nd``: a shifted load; out-of-range reads take the fill value."""
    result = _result_value(op, graph)
    assert result.shape is not None
    source = _node_value(node.args[0], graph)
    assert source.shape is not None
    pad = node.args[1]
    fill = node.args[2] if len(node.args) > 2 else node.kwargs.get("value", 0)
    rank = len(result.shape)
    axes: list[AxisExpression] = [f"o{index}" for index in range(rank)]
    inside: ScalarExpression | None = None
    for pair in range(len(pad) // 2):
        dim = rank - 1 - pair
        low = pad[2 * pair]
        axes[dim] = _affine(AxisTerm(f"o{dim}"), offset=-low)
        within = _in_range(f"o{dim}", low, low + source.shape[dim])
        inside = within if inside is None else Binary("bitwise_and", inside, within, "torch.bool")
    load = _load(source, axes, 0)
    expression: ScalarExpression = _value_load(load)
    if inside is not None:
        # Express out-of-bounds padding explicitly with Where so IR semantics
        # stay target-independent.
        expression = Where(
            inside, expression, _typed_constant(fill, result.dtype or ""), result.dtype or ""
        )
    return _map_program(
        node,
        result,
        family="elementwise",
        loads=(load,),
        combine=expression,
        decomposition="shifted load with fill",
    )


def _functional_copy_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """``aten.copy(self, src)``: ``src`` broadcast to ``self`` and cast to its dtype."""
    result = _result_value(op, graph)
    assert result.shape is not None
    source = _node_value(node.args[1], graph)
    load = _load(source, _broadcast_axes(source, result.shape), 0)
    expression = Cast(
        _value_load(load),
        result.dtype or "",
        cast_rounding(source.dtype or "", result.dtype or ""),
    )
    return _map_program(
        node,
        result,
        family="elementwise",
        loads=(load,),
        combine=expression,
        decomposition="broadcast copy",
    )


def _state_write_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """``aten.copy_(state, src)`` on a graph input: write ``src`` into the
    input's storage. AOT keeps input mutations as these trailing copies; the
    storage-order dependencies run the write after every read of the old state.
    """
    destination = _node_value(node.args[0], graph)
    if (
        destination.storage_relation.storage_id not in graph.inputs
        and destination.id not in graph.inputs
    ):
        raise UnsupportedLowering("in-place copies are lowered into graph inputs only")
    program = _functional_copy_program(node, op, graph)
    result = _result_value(op, graph)
    if result.storage_relation.storage_id != destination.storage_relation.storage_id:
        raise UnsupportedLowering("in-place copy result does not alias its destination")
    return replace(program, store=replace(program.store, owns_storage=False))


def _index_put_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """Lower ``aten.index_put(base, indices, values, accumulate=False)``.

    Supports single-axis 1-D integer tensor indexing with leading/trailing
    ``None`` slices (e.g. Hugging Face ``StaticCache`` updates).
    """
    result = _result_value(op, graph)
    if len(node.args) < 3:
        raise UnsupportedLowering("index_put requires base, indices, and values")
    accumulate = node.args[3] if len(node.args) > 3 else node.kwargs.get("accumulate", False)
    if accumulate:
        raise UnsupportedLowering("accumulating index_put is not supported yet")
    base = _node_value(node.args[0], graph)
    raw_indices = node.args[1]
    source = _node_value(node.args[2], graph)
    if not isinstance(raw_indices, Sequence):
        raise UnsupportedLowering("index_put indices must be a sequence")
    if base.shape is None or source.shape is None or result.shape is None:
        raise UnsupportedLowering("index_put operands need static shapes")
    rank = len(base.shape)
    if len(raw_indices) > rank:
        raise UnsupportedLowering("index_put has more indices than base dimensions")
    padded_indices = [*raw_indices, *([None] * (rank - len(raw_indices)))]
    active = [(dim, idx_node) for dim, idx_node in enumerate(padded_indices) if idx_node is not None]
    if len(active) != 1 or not isinstance(active[0][1], torch.fx.Node):
        raise UnsupportedLowering(
            "index_put currently supports one 1-D integer index tensor with None slices"
        )
    scatter_dim, index_node = active[0]
    index_val = _node_value(index_node, graph)
    if (
        index_val.shape is None
        or len(index_val.shape) != 1
        or index_val.dtype not in {"torch.int32", "torch.int64"}
    ):
        raise UnsupportedLowering("index_put index tensor must be 1-D int32 or int64")
    index_len = index_val.shape[0]

    if op.effects.inplace_scatter:
        return _row_scatter_program(node, op, graph, base, scatter_dim, index_val, source)

    if index_len != 1:
        raise UnsupportedLowering(
            "functional non-mutating index_put requires a 1-element index tensor"
        )
    domains = _domains("o", result.shape)
    out_axes = [d.axis for d in domains]
    base_load = _load(base, out_axes, 0)
    idx_load = IndexedLoad(
        id="load:1",
        value_id=index_val.id,
        axes=(0,),
        strides=index_val.strides or (1,),
        dtype=index_val.dtype,
        source_shape=index_val.shape,
    )
    src_shape_expected = tuple(
        1 if dim == scatter_dim else result.shape[dim] for dim in range(rank)
    )
    src_bcast = _broadcast_axes(source, src_shape_expected)
    src_axes = tuple(0 if dim == scatter_dim else src_bcast[dim] for dim in range(rank))
    src_load = _load(source, src_axes, 2)
    src_expr: ScalarExpression = _value_load(src_load)
    if source.dtype != result.dtype:
        src_expr = Cast(
            src_expr, result.dtype or "", cast_rounding(source.dtype or "", result.dtype or "")
        )
    cond = Binary(
        "eq",
        AxisIndex(out_axes[scatter_dim], "torch.int64"),
        Cast(_value_load(idx_load), "torch.int64", "exact"),
        "torch.bool",
    )
    return _map_program(
        node,
        result,
        family="elementwise",
        loads=(base_load, idx_load, src_load),
        combine=Where(cond, src_expr, _value_load(base_load), result.dtype or ""),
        decomposition="functional single-slot index_put",
        domains=domains,
    )


def _index_copy_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """``index_copy(base, dim, index, source)`` / ``index_copy_``: rows
    ``source[.., i, ..]`` go to ``base[.., index[i], ..]``, in place into a
    graph input."""
    if len(node.args) < 4:
        raise UnsupportedLowering("index_copy requires base, dim, index and source")
    if not op.effects.inplace_scatter:
        raise UnsupportedLowering("index_copy lowers in place into graph inputs only")
    base = _node_value(node.args[0], graph)
    index = _node_value(node.args[2], graph)
    source = _node_value(node.args[3], graph)
    if base.shape is None or index.shape is None or source.shape is None:
        raise UnsupportedLowering("index_copy operands need static shapes")
    if len(index.shape) != 1 or index.dtype not in {"torch.int32", "torch.int64"}:
        raise UnsupportedLowering("index_copy index must be a 1-D integer tensor")
    dim = node.args[1] % len(base.shape)
    return _row_scatter_program(node, op, graph, base, dim, index, source)


def _scatter_src_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """``scatter(base, dim, index, src)`` / ``scatter_.src`` without a reduction:
    ``base[i0, .., index[i0, .., in], .., in] = src[i0, .., in]`` over
    ``index``'s elements, in place into a graph input."""
    if len(node.args) < 4:
        raise UnsupportedLowering("scatter requires base, dim, index and src")
    if not op.effects.inplace_scatter:
        raise UnsupportedLowering("scatter lowers in place into graph inputs only")
    base = _node_value(node.args[0], graph)
    index = _node_value(node.args[2], graph)
    source = _node_value(node.args[3], graph)
    if base.shape is None or index.shape is None or source.shape is None:
        raise UnsupportedLowering("scatter operands need static shapes")
    rank = len(base.shape)
    if (
        len(index.shape) != rank
        or len(source.shape) != rank
        or index.dtype not in {"torch.int32", "torch.int64"}
        or any(index.shape[dim] > source.shape[dim] for dim in range(rank))
    ):
        raise UnsupportedLowering("scatter index must be an integer tensor no larger than src")
    dim = node.args[1] % rank
    domains = _domains("o", index.shape)
    iter_axes = tuple(domain.axis for domain in domains)
    index_load = IndexedLoad(
        "scatter:index:0", index.id, iter_axes, index.strides or (), index.dtype or "", index.shape
    )
    source_load = IndexedLoad(
        "scatter:src", source.id, iter_axes, source.strides or (), source.dtype or "", source.shape
    )
    store_axes: tuple[AxisExpression, ...] = tuple(
        DataIndex(index_load.id) if position == dim else axis
        for position, axis in enumerate(iter_axes)
    )
    return _inplace_scatter_program(
        node,
        op,
        graph,
        domains,
        (index_load, source_load),
        source_load,
        store_axes,
        "in-place element scatter into graph input storage",
    )


# ---------------------------------------------------------------------------
# Contraction (mm / addmm / linear / bmm / convolution) lowerers
# ---------------------------------------------------------------------------


def _dtype_value(dtype_name: str) -> torch.dtype:
    dtype = getattr(torch, dtype_name.removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype):
        raise UnsupportedLowering(f"unknown dtype {dtype_name}")
    return dtype


def _accumulator_dtype(result_dtype: str, source_dtypes: Sequence[str]) -> str:
    result = _dtype_value(result_dtype)
    sources = [_dtype_value(dtype) for dtype in source_dtypes if dtype]
    if result in {torch.float16, torch.bfloat16} and any(
        dtype in {torch.float16, torch.bfloat16} for dtype in sources
    ):
        return str(torch.float32)
    if result in {torch.int8, torch.uint8} and any(
        dtype in {torch.int8, torch.uint8} for dtype in sources
    ):
        return str(torch.int32)
    return result_dtype


def _cast_load(load: Load, dtype: str) -> Cast:
    return Cast(load, dtype, cast_rounding(load.dtype, dtype))


def _contraction_post(
    accumulator_dtype: str,
    result_dtype: str,
    bias_load: IndexedLoad | None,
    beta: float = 1,
) -> ScalarExpression:
    combined: ScalarExpression = Accumulator(accumulator_dtype)
    if bias_load is not None and beta != 0:
        bias: ScalarExpression = _cast_load(_value_load(bias_load), accumulator_dtype)
        if beta != 1:
            bias = Binary("mul", bias, _constant(beta), accumulator_dtype)
        combined = Binary("add", combined, bias, accumulator_dtype)
    return Cast(combined, result_dtype, cast_rounding(accumulator_dtype, result_dtype))


def _contraction_program(
    node: torch.fx.Node,
    op: Op,
    graph: ComputeGraph,
    left: Value,
    right: Value,
    *,
    transposed_right: bool = False,
    batched: bool = False,
    bias: Value | None = None,
    alpha: float = 1,
    beta: float = 1,
) -> TensorProgram:
    """Unified 2-D (``mm``/``addmm``/``linear``) and 3-D batched (``bmm``) contraction lowerer."""
    result = _result_value(op, graph)
    expected_rank = 3 if batched else 2
    if (
        left.shape is None
        or right.shape is None
        or result.shape is None
        or len(left.shape) != expected_rank
        or len(right.shape) != expected_rank
        or len(result.shape) != expected_rank
    ):
        raise UnsupportedLowering(
            f"contraction operands and result must be static {expected_rank}-D tensors"
        )
    if batched:
        batch, rows, reduction = left.shape
        right_batch, right_reduction, columns = right.shape
        if batch != right_batch or reduction != right_reduction or result.shape != (batch, rows, columns):
            raise UnsupportedLowering("bmm operand and result shapes do not match")
        left_axes: tuple[str, ...] = ("o0", "o1", "r0")
        right_axes: tuple[str, ...] = ("o0", "r0", "o2")
        decomposition = "batched indexed multiply-accumulate with result cast"
    else:
        rows, reduction = left.shape
        logical_right = (right.shape[1], right.shape[0]) if transposed_right else right.shape
        if reduction != logical_right[0]:
            raise UnsupportedLowering("contraction reduction dimensions do not match")
        if result.shape != (rows, logical_right[1]):
            raise UnsupportedLowering("contraction result shape does not match operands")
        left_axes = ("o0", "r0")
        right_axes = ("o1", "r0") if transposed_right else ("r0", "o1")
        decomposition = "indexed multiply-accumulate with explicit result cast"

    output_domains = _domains("o", result.shape)
    reduction_domain = IterationDomain("r0", reduction)
    left_load = _load(left, left_axes, 0)
    right_load = _load(right, right_axes, 1)
    loads = [left_load, right_load]
    bias_load: IndexedLoad | None = None
    if bias is not None:
        bias_load = _load(bias, _broadcast_axes(bias, result.shape), 2)
        loads.append(bias_load)

    accumulator_dtype = _accumulator_dtype(
        result.dtype or "", [left.dtype or "", right.dtype or ""]
    )
    product: ScalarExpression = Binary(
        "mul",
        _cast_load(_value_load(left_load), accumulator_dtype),
        _cast_load(_value_load(right_load), accumulator_dtype),
        accumulator_dtype,
    )
    if alpha != 1:
        product = Binary("mul", product, _constant(alpha), accumulator_dtype)
    combine = Binary("add", Accumulator(accumulator_dtype), product, accumulator_dtype)
    post = _contraction_post(accumulator_dtype, result.dtype or "", bias_load, beta)
    return TensorProgram(
        family="contraction",
        source_target=str(node.target),
        decomposition=decomposition,
        iteration_domains=(*output_domains, reduction_domain),
        reduction_axes=("r0",),
        loads=tuple(loads),
        init=_zero(accumulator_dtype),
        combine=combine,
        post=post,
        accumulator_dtype=accumulator_dtype,
        store=TensorStore(result.id, result.shape, result.dtype or "", result.strides or (), True),
    )


def _linear_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    if len(node.args) not in {2, 3}:
        raise UnsupportedLowering("linear must have two or three arguments")
    bias_value = _node_value(node.args[2], graph) if len(node.args) == 3 else None
    return _contraction_program(
        node,
        op,
        graph,
        _node_value(node.args[0], graph),
        _node_value(node.args[1], graph),
        transposed_right=True,
        bias=bias_value,
    )


def _mm_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    if len(node.args) != 2:
        raise UnsupportedLowering("mm must have two arguments")
    return _contraction_program(
        node, op, graph, _node_value(node.args[0], graph), _node_value(node.args[1], graph)
    )


def _addmm_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    if len(node.args) != 3:
        raise UnsupportedLowering("addmm must have three arguments")
    return _contraction_program(
        node,
        op,
        graph,
        _node_value(node.args[1], graph),
        _node_value(node.args[2], graph),
        bias=_node_value(node.args[0], graph),
        alpha=node.kwargs.get("alpha", 1),
        beta=node.kwargs.get("beta", 1),
    )


def _bmm_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    if len(node.args) != 2:
        raise UnsupportedLowering("bmm must have two arguments")
    return _contraction_program(
        node,
        op,
        graph,
        _node_value(node.args[0], graph),
        _node_value(node.args[1], graph),
        batched=True,
    )


def _int_tuple(value: Any, name: str, length: int, minimum: int = 1) -> tuple[int, ...]:
    if not isinstance(value, Sequence) or len(value) != length:
        raise UnsupportedLowering(f"{name} must have {length} values")
    values = tuple(value)
    if any(not isinstance(item, int) or item < minimum for item in values):
        raise UnsupportedLowering(f"{name} values must be integers of at least {minimum}")
    return values


def _convolution_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    if len(node.args) != 9:
        raise UnsupportedLowering("convolution must have nine arguments")
    input_value = _node_value(node.args[0], graph)
    weight_value = _node_value(node.args[1], graph)
    bias_node = node.args[2]
    if input_value.shape is None or weight_value.shape is None:
        raise UnsupportedLowering("convolution operands lack static shapes")
    spatial = len(input_value.shape) - 2
    if spatial not in (1, 2) or len(weight_value.shape) != spatial + 2:
        raise UnsupportedLowering("only static 1-D and 2-D convolution is supported")
    stride = _int_tuple(node.args[3], "convolution stride", spatial)
    padding = _int_tuple(node.args[4], "convolution padding", spatial, minimum=0)
    dilation = _int_tuple(node.args[5], "convolution dilation", spatial)
    if node.args[6] or any(value for value in node.args[7]):
        raise UnsupportedLowering("transposed convolution is not supported")
    groups = node.args[8]
    if not isinstance(groups, int) or groups <= 0:
        raise UnsupportedLowering("convolution groups must be a positive integer")

    result = _result_value(op, graph)
    batch, input_channels, *input_extent = input_value.shape
    output_channels, channels_per_group, *kernel = weight_value.shape
    if input_channels != channels_per_group * groups or output_channels % groups:
        raise UnsupportedLowering("convolution groups do not match its operands")
    output_shape = (
        batch,
        output_channels,
        *(
            (extent + 2 * pad - dilate * (size - 1) - 1) // step + 1
            for extent, pad, dilate, size, step in zip(
                input_extent, padding, dilation, kernel, stride, strict=True
            )
        ),
    )
    if result.shape != output_shape:
        raise UnsupportedLowering("convolution result shape does not match its operands")

    kernel_width = kernel[-1]
    kernel_extent = math.prod(kernel)
    channels_per_output_group = output_channels // groups
    width = _affine(
        AxisTerm(f"o{spatial + 1}", scale=stride[-1]),
        AxisTerm("r0", scale=dilation[-1], modulus=kernel_width),
        offset=-padding[-1],
    )
    if spatial == 2:
        kernel_height = kernel[0]
        input_spatial: tuple[AxisAffine, ...] = (
            _affine(
                AxisTerm("o2", scale=stride[0]),
                AxisTerm("r0", scale=dilation[0], divisor=kernel_width, modulus=kernel_height),
                offset=-padding[0],
            ),
            width,
        )
        weight_spatial: tuple[AxisAffine, ...] = (
            _affine(AxisTerm("r0", divisor=kernel_width, modulus=kernel_height)),
            _affine(AxisTerm("r0", modulus=kernel_width)),
        )
    else:
        input_spatial = (width,)
        weight_spatial = (_affine(AxisTerm("r0", modulus=kernel_width)),)
    input_load = _load(
        input_value,
        (
            AxisAffine((AxisTerm("o0"),)),
            _affine(
                AxisTerm("o1", scale=channels_per_group, divisor=channels_per_output_group),
                AxisTerm("r0", divisor=kernel_extent),
            ),
            *input_spatial,
        ),
        0,
    )
    weight_load = _load(
        weight_value,
        ("o1", _affine(AxisTerm("r0", divisor=kernel_extent)), *weight_spatial),
        1,
    )
    loads = [input_load, weight_load]
    bias_load: IndexedLoad | None = None
    if bias_node is not None:
        bias_value = _node_value(bias_node, graph)
        if bias_value.shape != (output_channels,):
            raise UnsupportedLowering("convolution bias shape does not match its output channels")
        bias_load = _load(bias_value, ("o1",), 2)
        loads.append(bias_load)

    accumulator_dtype = _accumulator_dtype(
        result.dtype or "",
        [input_value.dtype or "", weight_value.dtype or ""],
    )
    input_value_expr: ScalarExpression = _cast_load(_value_load(input_load), accumulator_dtype)
    if any(p > 0 for p in padding):
        # Express out-of-bounds padding explicitly with Where so IR semantics
        # stay target-independent.
        inside: ScalarExpression | None = None
        for affine_axis, extent, pad in zip(input_spatial, input_extent, padding, strict=True):
            if pad <= 0:
                continue
            within = _in_range(affine_to_expr(affine_axis), 0, extent)
            inside = within if inside is None else Binary("bitwise_and", inside, within, "torch.bool")
        if inside is not None:
            input_value_expr = Where(
                inside, input_value_expr, _zero(accumulator_dtype), accumulator_dtype
            )
    product = Binary(
        "mul",
        input_value_expr,
        _cast_load(_value_load(weight_load), accumulator_dtype),
        accumulator_dtype,
    )
    combine = Binary("add", Accumulator(accumulator_dtype), product, accumulator_dtype)
    post = _contraction_post(accumulator_dtype, result.dtype or "", bias_load)
    output_domains = _domains("o", result.shape)
    reduction_domains = (IterationDomain("r0", channels_per_group * kernel_extent),)
    return TensorProgram(
        family="contraction",
        source_target=str(node.target),
        decomposition="indexed multiply-accumulate with padding, stride, dilation, and groups",
        iteration_domains=(*output_domains, *reduction_domains),
        reduction_axes=("r0",),
        loads=tuple(loads),
        init=_zero(accumulator_dtype),
        combine=combine,
        post=post,
        accumulator_dtype=accumulator_dtype,
        store=TensorStore(result.id, result.shape, result.dtype or "", result.strides or (), True),
    )


# ---------------------------------------------------------------------------
# Concat, gather, embedding, and index lowerers
# ---------------------------------------------------------------------------


def _normalized_dimension(dimension: int, rank: int) -> int:
    normalized = dimension + rank if dimension < 0 else dimension
    if not 0 <= normalized < rank:
        raise UnsupportedLowering(f"dimension {dimension} is invalid for rank {rank}")
    return normalized


def _concat_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    result = _result_value(op, graph)
    assert result.shape is not None
    operand_nodes = node.args[0]
    if not isinstance(operand_nodes, Sequence) or not operand_nodes:
        raise UnsupportedLowering("concat requires a nonempty operand list")
    axis = _normalized_dimension(node.args[1], len(result.shape))
    operands = tuple(_node_value(operand_node, graph) for operand_node in operand_nodes)
    if any(value.shape is None or value.strides is None for value in operands):
        raise UnsupportedLowering("concat operands need static shapes and strides")
    if any(len(value.shape or ()) != len(result.shape) for value in operands):
        raise UnsupportedLowering("concat operands must share the result rank")
    for value in operands:
        for dimension, size in enumerate(value.shape or ()):
            if dimension != axis and size != result.shape[dimension]:
                raise UnsupportedLowering("concat operand shape does not match the result")
    if sum((value.shape or ())[axis] for value in operands) != result.shape[axis]:
        raise UnsupportedLowering("concat operand extents do not cover the result")

    output_axes = tuple(f"o{index}" for index in range(len(result.shape)))
    offsets: list[int] = []
    offset = 0
    for value in operands:
        offsets.append(offset)
        offset += (value.shape or ())[axis]
    loads = tuple(
        _load(
            value,
            tuple(
                AxisAffine((AxisTerm(output_axes[dimension]),), offset=-offsets[index])
                if dimension == axis
                else output_axes[dimension]
                for dimension in range(len(output_axes))
            ),
            index,
        )
        for index, value in enumerate(operands)
    )
    expression: ScalarExpression = _value_load(loads[-1])
    for (value, load), off in reversed(list(zip(zip(operands, loads, strict=True), offsets, strict=True))):
        condition = _in_range(output_axes[axis], off, off + (value.shape or ())[axis])
        expression = Where(condition, _value_load(load), expression, result.dtype or "")
    return _map_program(
        node,
        result,
        family="concat",
        loads=loads,
        combine=expression,
        decomposition="ordered multi-source materializing copy",
    )


def _broadcast_shape(shapes: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    rank = len(shapes[0])
    if any(len(shape) != rank for shape in shapes):
        raise UnsupportedLowering("gather index tensors must have the same rank")
    result: list[int] = []
    for dimension in range(rank):
        sizes = {shape[dimension] for shape in shapes}
        if len(sizes) > 2 or (len(sizes) == 2 and 1 not in sizes):
            raise UnsupportedLowering("gather index tensors are not broadcastable")
        result.append(max(sizes))
    return tuple(result)


def _indexed_gather_program(
    node: torch.fx.Node,
    op: Op,
    graph: ComputeGraph,
    data: Value,
    index_values: tuple[Value, ...],
) -> TensorProgram:
    result = _result_value(op, graph)
    if data.shape is None or result.shape is None:
        raise UnsupportedLowering("gather operands need static shapes")
    if any(value.shape is None for value in index_values):
        raise UnsupportedLowering("gather indices need static shapes")
    if not index_values or len(index_values) > len(data.shape):
        raise UnsupportedLowering("gather index count does not match the source rank")

    index_shape = _broadcast_shape(tuple(value.shape for value in index_values if value.shape is not None))
    trailing_shape = data.shape[len(index_values) :]
    if result.shape != (*index_shape, *trailing_shape):
        raise UnsupportedLowering("gather result shape does not match its operands")

    output_axes = tuple(f"o{index}" for index in range(len(result.shape)))
    index_loads = tuple(
        IndexedLoad(
            id=f"gather:index:{index}",
            value_id=index_value.id,
            axes=_broadcast_axes(index_value, index_shape),
            strides=index_value.strides or (),
            dtype=index_value.dtype or "",
            source_shape=index_value.shape,
        )
        for index, index_value in enumerate(index_values)
    )
    data_axes: tuple[AxisExpression, ...] = (
        tuple(DataIndex(load.id) for load in index_loads) + output_axes[len(index_shape) :]
    )
    data_load = IndexedLoad(
        id="gather:data",
        value_id=data.id,
        axes=data_axes,
        strides=data.strides or (),
        dtype=data.dtype or "",
        source_shape=data.shape,
    )
    domains = tuple(IterationDomain(axis, size) for axis, size in zip(output_axes, result.shape, strict=True))
    return _map_program(
        node,
        result,
        family="gather",
        loads=(*index_loads, data_load),
        combine=_value_load(data_load),
        decomposition="source elements selected by broadcast integer indices",
        domains=domains,
    )


def _embedding_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    weight = _node_value(node.args[0], graph)
    indices = _node_value(node.args[1], graph)
    return _indexed_gather_program(node, op, graph, weight, (indices,))


def _index_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    source = _node_value(node.args[0], graph)
    index_nodes = node.args[1]
    if not isinstance(index_nodes, Sequence) or not index_nodes:
        raise UnsupportedLowering("index requires a nonempty index list")
    if any(index_node is None for index_node in index_nodes):
        raise UnsupportedLowering("index requires leading non-None tensor indices")
    return _indexed_gather_program(
        node,
        op,
        graph,
        source,
        tuple(_node_value(index_node, graph) for index_node in index_nodes),
    )


# ---------------------------------------------------------------------------
# Typed attention canonical programs (SDPA & flex_attention)
# ---------------------------------------------------------------------------


def _sdpa_canonical_program(
    node: torch.fx.Node, op: Op, graph: ComputeGraph
) -> SdpaProgram:
    """Lower ATen's decomposed SDPA tuple kernels as a typed ``SdpaProgram``;
    its ``getitem(..., 0)`` projection materializes the ``Attention`` region."""
    del op
    if len(node.args) < 3:
        raise UnsupportedLowering("SDPA expects at least query, key, and value")
    query = _node_value(node.args[0], graph)
    key = _node_value(node.args[1], graph)
    value = _node_value(node.args[2], graph)
    target_name = str(node.target)
    mask: Value | None = None
    is_causal = False
    scale: float | None = None
    dropout_p = 0.0
    if "flash_attention" in target_name:
        dropout_p = float(node.args[3]) if len(node.args) > 3 else float(node.kwargs.get("dropout_p", 0.0))
        is_causal = bool(node.args[4]) if len(node.args) > 4 else bool(node.kwargs.get("is_causal", False))
        scale = node.kwargs.get("scale")
        if isinstance(node.kwargs.get("attn_mask"), torch.fx.Node):
            mask = _node_value(node.kwargs["attn_mask"], graph)
    else:
        if len(node.args) > 3 and isinstance(node.args[3], torch.fx.Node):
            mask = _node_value(node.args[3], graph)
        dropout_p = float(node.args[5]) if len(node.args) > 5 else float(node.kwargs.get("dropout_p", 0.0))
        is_causal = bool(node.args[6]) if len(node.args) > 6 else bool(node.kwargs.get("is_causal", False))
        scale = node.kwargs.get("scale")
    if dropout_p != 0.0:
        raise UnsupportedLowering("SDPA with nonzero dropout is not supported")
    if scale is not None and not isinstance(scale, (int, float)):
        raise UnsupportedLowering("SDPA scale must be static")
    enable_gqa = bool(node.kwargs.get("enable_gqa", False)) or (
        query.shape is not None
        and key.shape is not None
        and len(query.shape) == 4
        and len(key.shape) == 4
        and query.shape[1] != key.shape[1]
    )
    return SdpaProgram(
        source_target=target_name,
        decomposition="ATen scaled dot-product attention",
        q=query.id,
        k=key.id,
        v=value.id,
        mask=None if mask is None else mask.id,
        is_causal=is_causal,
        scale=None if scale is None else float(scale),
        enable_gqa=enable_gqa,
        dropout_p=dropout_p,
    )


def _flex_submodule(node: Any, graph: ComputeGraph) -> torch.fx.GraphModule:
    """The graph of a ``score_mod`` or ``mask_mod`` (a ``get_attr`` of the traced module)."""
    module = getattr(graph.runtime_context, "graph", None)
    if not isinstance(node, torch.fx.Node) or node.op != "get_attr" or module is None:
        raise UnsupportedLowering("flex_attention mod is not a graph attribute")
    for name in str(node.target).split("."):
        module = getattr(module, name, None)
    if not isinstance(module, torch.fx.GraphModule):
        raise UnsupportedLowering("flex_attention mod graph is unavailable")
    return module


def _flex_attention_canonical_program(
    node: torch.fx.Node, op: Op, graph: ComputeGraph
) -> FlexAttentionProgram:
    """Lower ``torch.ops.higher_order.flex_attention`` into a typed
    ``FlexAttentionProgram`` with translated ``score_mod`` / ``mask_mod`` IR.

    Key-loop bound extraction runs downstream in ``ops/attention.py`` *after*
    ``canonicalize_graph`` has canonicalized the mod expressions.
    """
    del op
    if len(node.args) < 5:
        raise UnsupportedLowering("flex_attention expects q, k, v, score_mod, and block_mask")
    query = _node_value(node.args[0], graph)
    key = _node_value(node.args[1], graph)
    value = _node_value(node.args[2], graph)
    score_mod_node = node.args[3]
    block_mask = node.args[4]
    scale = node.args[5] if len(node.args) > 5 else node.kwargs.get("scale")
    if scale is not None and not isinstance(scale, (int, float)):
        raise UnsupportedLowering("flex_attention scale must be static")
    score_buffers = tuple(
        node.args[7] if len(node.args) > 7 else node.kwargs.get("score_mod_other_buffers", ())
    )
    mask_buffers = tuple(
        node.args[8] if len(node.args) > 8 else node.kwargs.get("mask_mod_other_buffers", ())
    )
    if (
        not isinstance(block_mask, (tuple, list))
        or len(block_mask) < 6
        or not isinstance(block_mask[-2], int)
    ):
        raise UnsupportedLowering("flex_attention block mask has an unknown layout")
    if query.shape is None or len(query.shape) != 4 or key.shape is None or len(key.shape) != 4:
        raise UnsupportedLowering("flex_attention needs static [B, H, S, D] query and keys")

    def buffer_values(buffers: Sequence[Any]) -> list[Any]:
        return [
            _node_value(buffer, graph) if isinstance(buffer, torch.fx.Node) else buffer
            for buffer in buffers
        ]

    mask_mod = _flex_submodule(block_mask[-1], graph)
    mask_expr, mask_loads = translate_flex_mod_subgraph(
        mask_mod, "mask", buffer_values(mask_buffers), load_prefix="attention:mask_mod"
    )
    score_expr, score_loads = translate_flex_mod_subgraph(
        _flex_submodule(score_mod_node, graph),
        "score",
        buffer_values(score_buffers),
        load_prefix="attention:score_mod",
    )
    effective_scale = float(scale) if scale is not None else float(query.shape[-1] ** -0.5)
    enable_gqa = bool(node.kwargs.get("enable_gqa", False)) or (query.shape[1] != key.shape[1])
    return FlexAttentionProgram(
        source_target=str(node.target),
        decomposition="PyTorch flex_attention HOP",
        q=query.id,
        k=key.id,
        v=value.id,
        scale=effective_scale,
        enable_gqa=enable_gqa,
        score_mod_expr=score_expr,
        score_mod_loads=score_loads,
        mask_mod_expr=mask_expr,
        mask_mod_loads=mask_loads,
    )


_SDPA_TARGETS = frozenset(
    getattr(torch.ops.aten, name).default
    for name in (
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_flash_attention_for_cpu",
        "_scaled_dot_product_cudnn_attention",
    )
    if hasattr(torch.ops.aten, name)
)


# ---------------------------------------------------------------------------
# Reduction and scan lowerers (sum / mean / amax / argmax / any / cumsum)
# ---------------------------------------------------------------------------


def _normalized_dims(dims: Any, rank: int) -> tuple[int, ...]:
    if dims is None:
        return tuple(range(rank))
    if isinstance(dims, int):
        values = [dims]
    elif isinstance(dims, Sequence):
        values = list(dims)
    else:
        raise UnsupportedLowering(f"unsupported reduction dimensions {dims!r}")
    normalized = [dimension + rank if dimension < 0 else dimension for dimension in values]
    if len(set(normalized)) != len(normalized) or any(
        dimension < 0 or dimension >= rank for dimension in normalized
    ):
        raise UnsupportedLowering(f"invalid reduction dimensions {dims!r}")
    return tuple(normalized)


def _reduction_axes_and_shape(
    source_shape: tuple[int, ...],
    dims: tuple[int, ...],
    keepdim: bool,
) -> tuple[list[str | int], tuple[int, ...]]:
    axes: list[str | int] = []
    output_dimension = 0
    for dimension in range(len(source_shape)):
        if dimension in dims:
            axes.append(f"r{dims.index(dimension)}")
        elif keepdim:
            axes.append(f"o{dimension}")
        else:
            axes.append(f"o{output_dimension}")
            output_dimension += 1
    expected_shape = (
        tuple(1 if dimension in dims else size for dimension, size in enumerate(source_shape))
        if keepdim
        else tuple(size for dimension, size in enumerate(source_shape) if dimension not in dims)
    )
    return axes, expected_shape


def _reduction_program(
    node: torch.fx.Node,
    op: Op,
    graph: ComputeGraph,
    is_mean: bool,
    operator_name: str = "add",
    accumulator_dtype: str | None = None,
    post: ScalarExpression | None = None,
) -> TensorProgram:
    if not node.args:
        raise UnsupportedLowering("reduction has no arguments")
    source = _node_value(node.args[0], graph)
    result = _result_value(op, graph)
    if source.shape is None or result.shape is None:
        raise UnsupportedLowering("reduction operands need static shapes")
    raw_dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    dims = _normalized_dims(raw_dims, len(source.shape))
    keepdim = bool(node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim", False))
    output_domains = _domains("o", result.shape)
    reduction_domains = tuple(
        IterationDomain(f"r{index}", source.shape[dimension])
        for index, dimension in enumerate(dims)
    )
    if not dims:
        raise UnsupportedLowering("empty reduction is not supported")
    if operator_name == "maximum" and any(source.shape[dimension] == 0 for dimension in dims):
        raise UnsupportedLowering("amax requires a nonempty reduction extent")

    axes, expected_output_shape = _reduction_axes_and_shape(source.shape, dims, keepdim)
    if result.shape != expected_output_shape:
        raise UnsupportedLowering("reduction output shape does not match its dimensions")

    load = _load(source, axes, 0)
    if accumulator_dtype is None:
        if operator_name == "add":
            accumulator_dtype = _accumulator_dtype(result.dtype or "", [source.dtype or ""])
        else:
            accumulator_dtype = result.dtype or ""
    accumulator_load = _cast_load(_value_load(load), accumulator_dtype)
    combine = Binary(
        operator_name,
        Accumulator(accumulator_dtype),
        accumulator_load,
        accumulator_dtype,
    )
    reduction_size = math.prod(domain.size for domain in reduction_domains)
    decomposition = "ordered add reduction"
    result_dtype = result.dtype or accumulator_dtype
    if post is None and is_mean:
        mean_value: ScalarExpression = Binary(
            "div",
            Cast(
                Accumulator(accumulator_dtype),
                accumulator_dtype,
                cast_rounding(accumulator_dtype, accumulator_dtype),
            ),
            _constant(reduction_size),
            accumulator_dtype,
        )
        post = (
            Cast(mean_value, result_dtype, cast_rounding(accumulator_dtype, result_dtype))
            if result_dtype != accumulator_dtype
            else mean_value
        )
        decomposition = "sum divided by the reduction extent"
    elif post is None:
        post = Cast(
            Accumulator(accumulator_dtype),
            result_dtype,
            cast_rounding(accumulator_dtype, result_dtype),
        )
        decomposition = (
            "ordered maximum reduction" if operator_name == "maximum" else "ordered add reduction"
        )
    return TensorProgram(
        family="reduction",
        source_target=str(node.target),
        decomposition=decomposition,
        iteration_domains=(*output_domains, *reduction_domains),
        reduction_axes=tuple(domain.axis for domain in reduction_domains),
        loads=(load,),
        init=reduction_identity(accumulator_dtype, operator_name),
        combine=combine,
        post=post,
        accumulator_dtype=accumulator_dtype,
        store=TensorStore(result.id, result.shape, result.dtype or "", result.strides or (), True),
    )


def _cumsum_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """``cumsum(x, dim)``: ``out[.., i, ..] = sum(x[.., j, ..] for j <= i)``."""
    if len(node.args) < 2:
        raise UnsupportedLowering("cumsum requires an input and a dimension")
    source = _node_value(node.args[0], graph)
    result = _result_value(op, graph)
    if source.shape is None or result.shape is None or source.shape != result.shape:
        raise UnsupportedLowering("cumsum operands need one static shape")
    rank = len(source.shape)
    if rank == 0:
        raise UnsupportedLowering("cumsum of a 0-d tensor is a copy")
    dim = node.args[1] % rank
    output_domains = _domains("o", result.shape)
    reduction = IterationDomain("r0", source.shape[dim])
    axes = [f"o{index}" if index != dim else "r0" for index in range(rank)]
    load = _load(source, axes, 0)
    result_dtype = result.dtype or ""
    accumulator_dtype = _accumulator_dtype(result_dtype, [source.dtype or ""])
    inside = Binary(
        "le", AxisIndex("r0", "torch.int64"), AxisIndex(f"o{dim}", "torch.int64"), "torch.bool"
    )
    combine = Binary(
        "add",
        Accumulator(accumulator_dtype),
        Where(
            inside,
            _cast_load(_value_load(load), accumulator_dtype),
            _zero(accumulator_dtype),
            accumulator_dtype,
        ),
        accumulator_dtype,
    )
    post = Cast(
        Accumulator(accumulator_dtype),
        result_dtype,
        cast_rounding(accumulator_dtype, result_dtype),
    )
    return TensorProgram(
        family="reduction",
        source_target=str(node.target),
        decomposition="ordered add reduction over the elements up to each one",
        iteration_domains=(*output_domains, reduction),
        reduction_axes=(reduction.axis,),
        loads=(load,),
        init=_zero(accumulator_dtype),
        combine=combine,
        post=post,
        accumulator_dtype=accumulator_dtype,
        store=TensorStore(result.id, result.shape, result_dtype, result.strides or (), True),
    )


def _amax_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    return _reduction_program(node, op, graph, is_mean=False, operator_name="maximum")


# Float32 holds each of these exactly, so comparing in Float32 orders them as
# torch does; wider and integer types would round.
_ARGMAX_SOURCE_DTYPES = frozenset({"torch.float16", "torch.bfloat16", "torch.float32"})


def _argmax_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    """``aten.argmax.default(self, dim, keepdim)`` over one dimension."""
    if not node.args:
        raise UnsupportedLowering("argmax requires an input tensor")
    source = _node_value(node.args[0], graph)
    result = _result_value(op, graph)
    if source.shape is None or result.shape is None:
        raise UnsupportedLowering("argmax operands need static shapes")
    if source.dtype not in _ARGMAX_SOURCE_DTYPES:
        raise UnsupportedLowering(f"argmax compares {source.dtype} values inexactly in Float32")
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    keepdim = bool(node.args[2] if len(node.args) > 2 else node.kwargs.get("keepdim", False))
    if dim is None:
        if len(source.shape) != 1:
            raise UnsupportedLowering("argmax over a flattened multi-axis tensor is not supported")
        dim = 0
    (dim,) = _normalized_dims(dim, len(source.shape))
    if source.shape[dim] <= 0:
        raise UnsupportedLowering("argmax requires a nonempty reduction extent")
    if not result.shape:
        raise UnsupportedLowering("argmax with a zero-dimensional result is not supported")
    axes, expected_shape = _reduction_axes_and_shape(source.shape, (dim,), keepdim)
    if result.shape != expected_shape or result.dtype != "torch.int64":
        raise UnsupportedLowering("argmax result metadata does not match its input")
    output_domains = _domains("o", result.shape)
    reduction_domain = IterationDomain("r0", source.shape[dim])
    load = _load(source, axes, 0)
    index_dtype = "torch.int64"
    return TensorProgram(
        family="reduction",
        source_target=str(node.target),
        decomposition="argmax keeping the lowest index of equal values",
        iteration_domains=(*output_domains, reduction_domain),
        reduction_axes=("r0",),
        loads=(load,),
        init=_zero(index_dtype),
        combine=Binary(
            "argmax",
            Accumulator(index_dtype),
            _cast_load(_value_load(load), "torch.float32"),
            index_dtype,
        ),
        post=Cast(Accumulator(index_dtype), index_dtype, cast_rounding(index_dtype, index_dtype)),
        accumulator_dtype=index_dtype,
        store=TensorStore(result.id, result.shape, result.dtype, result.strides or (), True),
    )


def _any_program(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
    source = _node_value(node.args[0], graph)
    if source.dtype != "torch.bool":
        raise UnsupportedLowering("any.dim currently supports boolean tensors")
    return _reduction_program(
        node,
        op,
        graph,
        is_mean=False,
        accumulator_dtype="torch.int32",
        post=Binary("lt", _zero("torch.int32"), Accumulator("torch.int32"), "torch.bool"),
    )


# ---------------------------------------------------------------------------
# Declarative ATen / prims / HOP lowering dispatch table
# ---------------------------------------------------------------------------


def _bind_binary(operator_name: str, *, reverse: bool = False) -> LoweringRule:
    def _rule(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
        return _binary_program(node, op, graph, operator_name, reverse=reverse)

    return _rule


def _bind_unary(operator_name: str) -> LoweringRule:
    def _rule(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
        return _unary_program(node, op, graph, operator_name)

    return _rule


def _bind_logical(operator_name: str) -> LoweringRule:
    def _rule(node: torch.fx.Node, op: Op, graph: ComputeGraph) -> TensorProgram:
        return _logical_program(node, op, graph, operator_name)

    return _rule


_BINARY_TABLE: tuple[tuple[Any, str, bool], ...] = (
    (torch.ops.aten.add.Tensor, "add", False),
    (torch.ops.aten.add.Scalar, "add", False),
    (torch.ops.aten.sub.Tensor, "sub", False),
    (torch.ops.aten.sub.Scalar, "sub", False),
    (torch.ops.aten.rsub.Scalar, "sub", True),
    (torch.ops.aten.mul.Tensor, "mul", False),
    (torch.ops.aten.mul.Scalar, "mul", False),
    (torch.ops.aten.div.Tensor, "div", False),
    (torch.ops.aten.div.Scalar, "div", False),
    (torch.ops.aten.pow.Tensor_Scalar, "pow", False),
    (torch.ops.aten.bitwise_and.Tensor, "bitwise_and", False),
    (torch.ops.aten.bitwise_or.Tensor, "bitwise_or", False),
    (torch.ops.aten.bitwise_xor.Tensor, "bitwise_xor", False),
    (torch.ops.aten.eq.Tensor, "eq", False),
    (torch.ops.aten.ne.Tensor, "ne", False),
    (torch.ops.aten.lt.Tensor, "lt", False),
    (torch.ops.aten.le.Tensor, "le", False),
    (torch.ops.aten.gt.Tensor, "gt", False),
    (torch.ops.aten.ge.Tensor, "ge", False),
    (torch.ops.aten.eq.Scalar, "eq", False),
    (torch.ops.aten.ne.Scalar, "ne", False),
    (torch.ops.aten.lt.Scalar, "lt", False),
    (torch.ops.aten.le.Scalar, "le", False),
    (torch.ops.aten.gt.Scalar, "gt", False),
    (torch.ops.aten.ge.Scalar, "ge", False),
    (torch.ops.aten.maximum.default, "maximum", False),
    (torch.ops.aten.minimum.default, "minimum", False),
    (torch.ops.aten.clamp_min.default, "maximum", False),
    (torch.ops.aten.clamp_max.default, "minimum", False),
)

_UNARY_NAMES = (
    "relu",
    "neg",
    "logical_not",
    "abs",
    "sigmoid",
    "tanh",
    "rsqrt",
    "exp",
    "cos",
    "sin",
    "sqrt",
    "reciprocal",
    "exp2",
    "expm1",
    "log",
    "log1p",
    "log2",
    "erf",
    "floor",
    "ceil",
    "trunc",
)

_VIEW_TARGETS = (
    torch.ops.aten.select.int,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.alias.default,
    torch.ops.aten.view.dtype,
    torch.ops.aten.reshape.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.t.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.permute.default,
)

LOWERERS: dict[Any, LoweringRule] = {
    **{target: _bind_binary(op_name, reverse=rev) for target, op_name, rev in _BINARY_TABLE},
    **{getattr(torch.ops.aten, name).default: _bind_unary(name) for name in _UNARY_NAMES},
    **{
        getattr(torch.ops.aten, name).default: _bind_logical(name)
        for name in ("logical_and", "logical_or", "logical_xor")
    },
    **dict.fromkeys(_VIEW_TARGETS, _view_program),
    torch.ops.aten.where.self: _where_program,
    torch.ops.aten.clamp.default: _clamp_program,
    torch.ops.aten.slice_scatter.default: _slice_scatter_program,
    torch.ops.aten.select_scatter.default: _select_scatter_program,
    torch.ops.aten.constant_pad_nd.default: _constant_pad_program,
    torch.ops.aten.copy.default: _functional_copy_program,
    torch.ops.aten.copy_.default: _state_write_program,
    torch.ops.aten.index_put.default: _index_put_program,
    torch.ops.aten.index_put_.default: _index_put_program,
    torch.ops.aten._unsafe_index_put: _index_put_program,
    torch.ops.aten.cumsum.default: _cumsum_program,
    torch.ops.aten.index_copy.default: _index_copy_program,
    torch.ops.aten.index_copy_.default: _index_copy_program,
    torch.ops.aten.scatter.src: _scatter_src_program,
    torch.ops.aten.scatter_.src: _scatter_src_program,
    torch.ops.aten._to_copy.default: _cast_program,
    torch.ops.aten.to.dtype: _cast_program,
    torch.ops.prims.convert_element_type.default: _cast_program,
    torch.ops.aten.clone.default: _copy_program,
    torch.ops.aten.lift_fresh_copy.default: _copy_program,
    torch.ops.aten.mm.default: _mm_program,
    torch.ops.aten.bmm.default: _bmm_program,
    torch.ops.aten.addmm.default: _addmm_program,
    torch.ops.aten.linear.default: _linear_program,
    torch.ops.aten.convolution.default: _convolution_program,
    torch.ops.aten.sum.dim_IntList: lambda node, op, graph: _reduction_program(
        node, op, graph, False
    ),
    torch.ops.aten.mean.dim: lambda node, op, graph: _reduction_program(node, op, graph, True),
    torch.ops.aten.sum.default: lambda node, op, graph: _reduction_program(node, op, graph, False),
    torch.ops.aten.mean.default: lambda node, op, graph: _reduction_program(node, op, graph, True),
    torch.ops.aten.amax.default: _amax_program,
    torch.ops.aten.argmax.default: _argmax_program,
    torch.ops.aten.any.dim: _any_program,
    operator.getitem: _tuple_projection_program,
    torch.ops.aten.cat.default: _concat_program,
    torch.ops.aten.embedding.default: _embedding_program,
    torch.ops.aten.index.Tensor: _index_program,
    torch.ops.aten.full.default: _constant_program,
    torch.ops.aten.scalar_tensor.default: _constant_program,
    torch.ops.prims.iota.default: _iota_program,
    torch.ops.aten.arange.default: _arange_program,
    torch.ops.aten.arange.start: _arange_program,
    torch.ops.aten.arange.start_step: _arange_program,
    **dict.fromkeys(_SDPA_TARGETS, _sdpa_canonical_program),
    "flex_attention": _flex_attention_canonical_program,
}
if hasattr(torch.ops.aten, "_unsafe_index_put") and hasattr(
    torch.ops.aten._unsafe_index_put, "default"
):
    LOWERERS[torch.ops.aten._unsafe_index_put.default] = _index_put_program
if hasattr(torch.ops, "higher_order") and hasattr(torch.ops.higher_order, "flex_attention"):
    LOWERERS[torch.ops.higher_order.flex_attention] = _flex_attention_canonical_program


# ---------------------------------------------------------------------------
# Entry points: lower_semantics & dump_lowering_graph
# ---------------------------------------------------------------------------


def lower_semantics(graph: ComputeGraph) -> ComputeGraph:
    """Lower every FX op in ``graph`` into a verified ``TensorProgram`` or
    typed canonical program, recording typed ``LoweringStatus`` per op."""
    lowered_ops: dict[str, Op] = {}
    for op_id, operation in graph.ops.items():
        source_id = operation.source_fx_ids[0]
        node = graph.source_nodes[source_id]
        target = node.target
        rule = (
            _attribute_program
            if node.op == "get_attr"
            else LOWERERS.get(target) or LOWERERS.get(str(target))
        )
        declared_effects = (
            target is torch.ops.aten.copy_.default or operation.effects.inplace_scatter
        )
        unsupported_effects = not declared_effects and operation.effects.has_side_effects
        reasons: list[str] = []
        if rule is None:
            reasons.append(f"missing lowering rule for FX target {target}")
        if unsupported_effects:
            reasons.append("unsupported effects; device planning is blocked")
        if reasons:
            reason = "; ".join(reasons)
            program: TensorProgram | CanonicalProgram | None = None
        else:
            try:
                program = rule(node, operation, graph)
                verify_program(program, graph, op=operation)
                reason = ""
            except UnsupportedLowering as error:
                program = None
                reason = f"unsupported lowering for FX target {target}: {error}"
        lowered_ops[op_id] = replace(
            operation,
            tensor_program=program,
            lowering=LoweringStatus(known=program is not None, reason=reason),
        )
    lowered = replace(graph, ops=lowered_ops)
    verify_compute_graph(lowered)
    return lowered


def dump_lowering_graph(graph: ComputeGraph, path: str | Path) -> Path:
    known = sum(op.tensor_program is not None for op in graph.ops.values())
    lines = [
        "# LoweringGraph",
        (
            f"values={len(graph.values)} operations={len(graph.ops)} "
            f"known={known} unknown={len(graph.ops) - known} "
            f"inputs={len(graph.inputs)} outputs={len(graph.outputs)}"
        ),
        "",
        "## Operations",
    ]
    for operation in graph.ops.values():
        program = operation.tensor_program
        lines.append(
            f"{operation.id} source={list(operation.source_fx_ids)} "
            f"target={operation.attributes.get('target')} "
            f"operands={list(operation.operands)} "
            f"results={list(operation.results)} "
            f"family={program.family if program is not None else None} "
            f"known={operation.lowering.known} "
            f"reason={operation.lowering.reason!r}"
        )

    lines.extend(["", "## Tensor Programs"])
    for operation in graph.ops.values():
        program = operation.tensor_program
        if program is None:
            continue
        if isinstance(program, (SdpaProgram, FlexAttentionProgram, AttributeProgram)):
            lines.extend(
                [
                    f"### {operation.id}",
                    f"source_target={program.source_target}",
                    f"decomposition={program.decomposition}",
                    f"program={program!r}",
                    "",
                ]
            )
            continue
        if isinstance(program, TensorProgram):
            lines.extend(
                [
                    f"### {operation.id}",
                    f"source_target={program.source_target}",
                    f"decomposition={program.decomposition}",
                    f"iteration_domains={list(program.iteration_domains)!r}",
                    f"reduction_axes={list(program.reduction_axes)}",
                    f"loads={list(program.loads)!r}",
                    f"init={program.init!r}",
                    f"combine={program.combine!r}",
                    f"post={program.post!r}",
                    f"accumulator_dtype={program.accumulator_dtype}",
                    f"store={program.store!r}",
                    "",
                ]
            )
            continue
        lines.extend([f"### {operation.id}", f"program={program!r}", ""])

    lines.extend(
        [
            "## Inputs",
            *[str(value_id) for value_id in graph.inputs],
            "",
            "## Outputs",
            *[str(value_id) for value_id in graph.outputs],
            "",
            "## Output Reconstruction",
            repr(graph.output_reconstruction),
            "",
        ]
    )
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


__all__ = [
    "LOWERERS",
    "UnsupportedLowering",
    "dump_lowering_graph",
    "lower_semantics",
]
