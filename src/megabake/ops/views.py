"""Canonical view, slice, cast, iota, and scalar-constant queries over ``ComputeGraph``.

Reads lowered ``TensorProgram`` IR (``AxisIndex``, ``AxisAffine``, ``Cast``,
``Constant``, ``Binary``) directly so semantic matchers stay free of raw FX
argument parsing.
"""

from __future__ import annotations

from math import prod

from ..graph import ComputeGraph, Op
from ..ir import AxisAffine, AxisIndex, Binary, Cast, Constant, Load, TensorProgram
from .matching import matches_target, producer_of, producing_view


def slice_bounds(op: Op, shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    """Return normalized ``(dim, start, end, step)`` for a slice op over ``shape``."""
    if not matches_target(op, "aten.slice.Tensor") or not shape:
        return None
    prog = op.tensor_program
    if (
        isinstance(prog, TensorProgram)
        and prog.family == "view"
        and len(prog.loads) == 1
        and prog.loads[0].source_shape == shape
        and len(prog.store.shape) == len(shape)
    ):
        load = prog.loads[0]
        for dim, (src_len, out_len, ax) in enumerate(zip(shape, prog.store.shape, load.axes)):
            if isinstance(ax, AxisAffine) and len(ax.terms) == 1:
                step = ax.terms[0].scale
                start = ax.offset
                end = min(src_len, start + out_len * step)
                return dim, start, end, step
            if src_len != out_len and isinstance(ax, str):
                return dim, 0, out_len, 1
    fx_args = tuple(op.attributes.get("fx_args", ()))
    if len(fx_args) < 2 or not isinstance(fx_args[1], int):
        return None
    dim = fx_args[1] % len(shape)
    dim_len = shape[dim]
    start = fx_args[2] if len(fx_args) > 2 and fx_args[2] is not None else 0
    end = fx_args[3] if len(fx_args) > 3 and fx_args[3] is not None else dim_len
    step = fx_args[4] if len(fx_args) > 4 and fx_args[4] is not None else 1
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (start, end, step)):
        return None
    if step < 1:
        return None
    if start < 0:
        start += dim_len
    if end < 0:
        end += dim_len
    start = max(0, min(start, dim_len))
    end = max(0, min(end, dim_len))
    return dim, start, end, step


def is_zero_offset_prefix_slice(op: Op, graph: ComputeGraph | None = None) -> bool:
    """True when ``op`` is a slice starting at index 0 with unit step and non-empty extent."""
    if not matches_target(op, "aten.slice.Tensor"):
        return False
    if graph is not None and op.operands:
        src = graph.values.get(op.operands[0])
        if src is not None and src.shape is not None:
            bounds = slice_bounds(op, src.shape)
            return bounds is not None and bounds[1] == 0 and bounds[3] == 1 and bounds[2] > 0
    prog = op.tensor_program
    if (
        isinstance(prog, TensorProgram)
        and prog.family == "view"
        and len(prog.loads) == 1
        and prog.loads[0].source_shape is not None
    ):
        return all(isinstance(ax, str) for ax in prog.loads[0].axes) and all(
            d > 0 for d in prog.store.shape
        )
    args = op.attributes.get("fx_args", ())
    start = args[2] if len(args) > 2 else 0
    step = args[4] if len(args) > 4 else 1
    return start in (None, 0) and step in (None, 1)


def is_cast_op(op: Op) -> bool:
    """Whether ``op`` is a pure single-operand elementwise type conversion."""
    if len(op.operands) != 1:
        return False
    prog = op.tensor_program
    if (
        isinstance(prog, TensorProgram)
        and prog.family == "elementwise"
        and not prog.reduction_axes
        and len(prog.loads) == 1
        and isinstance(prog.combine, Cast)
        and isinstance(prog.combine.operand, Load)
    ):
        return True
    return matches_target(op, "prims.convert_element_type.default")


def is_transparent_passthrough(
    op: Op,
    *,
    graph: ComputeGraph | None = None,
    allow_copy: bool = False,
    allow_cast: bool = False,
    allow_view_dtype: bool = False,
    allow_prefix_slice: bool = False,
    require_alias: bool = False,
) -> bool:
    """Whether ``op`` is a single-operand shape/storage passthrough under the given flags."""
    if len(op.operands) != 1:
        return False
    if matches_target(op, "aten.slice.Tensor"):
        if not allow_prefix_slice or not is_zero_offset_prefix_slice(op, graph):
            return False
    if allow_view_dtype and matches_target(op, "aten.view.dtype"):
        if graph is None or not op.results:
            return False
        in_val = graph.values.get(op.operands[0])
        out_val = graph.values.get(op.results[0])
        if in_val is None or out_val is None or in_val.shape != out_val.shape:
            return False
        return in_val.dtype == out_val.dtype or (
            {in_val.dtype, out_val.dtype} <= {"torch.bool", "torch.uint8"}
        )
    if allow_cast and is_cast_op(op):
        return True
    prog = op.tensor_program
    if not isinstance(prog, TensorProgram):
        return False
    if require_alias and prog.store.owns_storage:
        return False
    families = {"view", "copy"} if allow_copy else {"view"}
    return prog.family in families


def unwrap_views(
    value_id: str,
    graph: ComputeGraph,
    *,
    allow_copy: bool = False,
    allow_cast: bool = False,
    allow_view_dtype: bool = False,
    allow_prefix_slice: bool = False,
    require_single_user: bool = False,
    require_alias: bool = False,
) -> tuple[str, tuple[Op, ...]]:
    """Follow transparent view/copy/cast/prefix-slice chains back to their root value."""
    ops: list[Op] = []
    current = value_id
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        if require_single_user and (
            len(graph.values[current].users) != 1 or current in graph.outputs
        ):
            break
        op = producer_of(current, graph)
        if op is None or not is_transparent_passthrough(
            op,
            graph=graph,
            allow_copy=allow_copy,
            allow_cast=allow_cast,
            allow_view_dtype=allow_view_dtype,
            allow_prefix_slice=allow_prefix_slice,
            require_alias=require_alias,
        ):
            break
        ops.append(op)
        current = op.operands[0]
    return current, tuple(ops)


def is_input_or_view(value_id: str | None, graph: ComputeGraph) -> bool:
    """Whether ``value_id`` is a graph input or a pure view chain of one."""
    if value_id is None:
        return False
    root, _ = unwrap_views(value_id, graph)
    return root in graph.inputs


def _iota_op_params(op: Op) -> tuple[int, int, int] | None:
    """Return ``(length, start, step)`` from lowered ``AxisIndex`` IR."""
    prog = op.tensor_program
    if (
        isinstance(prog, TensorProgram)
        and prog.family == "elementwise"
        and not prog.loads
        and isinstance(prog.combine, AxisIndex)
        and len(prog.iteration_domains) == 1
    ):
        return (prog.iteration_domains[0].size, prog.combine.start, prog.combine.step)
    return None


def is_iota_value(value_id: str, length: int | None, graph: ComputeGraph) -> bool:
    """Whether ``value_id`` is ``arange(0, length)`` through views, casts, and ``+ 0``."""
    current = value_id
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        op = producer_of(current, graph)
        if op is None:
            return False
        params = _iota_op_params(op)
        if params is not None:
            op_len, start, step = params
            return start == 0 and step == 1 and (length is None or op_len == length)
        if is_transparent_passthrough(op, graph=graph, allow_copy=True, allow_cast=True):
            current = op.operands[0]
            continue
        return False
    return False


def scalar_constant(value_id: str, graph: ComputeGraph) -> int | float | bool | None:
    """Scalar value of a constant-filled tensor through views, copies and casts."""
    cur = value_id
    seen: set[str] = set()
    while cur not in seen:
        seen.add(cur)
        val = graph.values.get(cur)
        if val is None or val.shape is None:
            return None
        if prod(val.shape) == 1 and is_iota_value(cur, 1, graph):
            return 0
        op = producer_of(cur, graph)
        if op is None:
            return None
        prog = op.tensor_program
        if isinstance(prog, TensorProgram) and isinstance(prog.combine, Constant):
            const = prog.combine.value
            return const if isinstance(const, (bool, int, float)) else None
        if is_transparent_passthrough(op, graph=graph, allow_copy=True, allow_cast=True):
            cur = op.operands[0]
            continue
        return None
    return None


def unwrap_single_element_scalar(value_id: str, graph: ComputeGraph) -> tuple[str, int] | None:
    """Trace a 1-element integer tensor back through views, casts, and ``+ c``/``- c``
    offsets in lowered IR to its root 1-element integer tensor."""
    offset = 0
    current = value_id
    seen: set[str] = set()
    while current not in seen:
        seen.add(current)
        val = graph.values.get(current)
        if val is None or val.shape is None or prod(val.shape) != 1:
            return None
        if current in graph.inputs and val.dtype in {"torch.int32", "torch.int64"}:
            return current, offset
        op = producer_of(current, graph)
        if op is None:
            return (current, offset) if val.dtype in {"torch.int32", "torch.int64"} else None
        if is_transparent_passthrough(op, graph=graph, allow_copy=True, allow_cast=True):
            current = op.operands[0]
            continue
        prog = op.tensor_program
        if (
            isinstance(prog, TensorProgram)
            and prog.family == "elementwise"
            and isinstance(prog.combine, Binary)
            and prog.combine.operator in {"add", "sub"}
        ):
            comb = prog.combine
            loads_by_id = {ld.id: ld.value_id for ld in prog.loads}
            if (
                isinstance(comb.lhs, Load)
                and isinstance(comb.rhs, Constant)
                and isinstance(comb.rhs.value, int)
                and not isinstance(comb.rhs.value, bool)
            ):
                offset += -comb.rhs.value if comb.operator == "sub" else comb.rhs.value
                current = loads_by_id[comb.lhs.load_id]
                continue
            if (
                comb.operator in {"add", "sub"}
                and isinstance(comb.lhs, Load)
                and isinstance(comb.rhs, Load)
            ):
                lhs_vid = loads_by_id[comb.lhs.load_id]
                rhs_vid = loads_by_id[comb.rhs.load_id]
                rhs_const = scalar_constant(rhs_vid, graph)
                if isinstance(rhs_const, int) and not isinstance(rhs_const, bool):
                    offset += -rhs_const if comb.operator == "sub" else rhs_const
                    current = lhs_vid
                    continue
                if comb.operator == "add":
                    lhs_const = scalar_constant(lhs_vid, graph)
                    if isinstance(lhs_const, int) and not isinstance(lhs_const, bool):
                        offset += lhs_const
                        current = rhs_vid
                        continue
        if val.dtype in {"torch.int32", "torch.int64"}:
            return current, offset
        return None
    return None


__all__ = [
    "is_cast_op",
    "is_input_or_view",
    "is_iota_value",
    "is_transparent_passthrough",
    "is_zero_offset_prefix_slice",
    "producing_view",
    "scalar_constant",
    "slice_bounds",
    "unwrap_single_element_scalar",
    "unwrap_views",
]
