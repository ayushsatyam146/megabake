from __future__ import annotations

import os
import re
import textwrap
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from math import prod
from typing import Any

from ...graph import DTYPE_BYTES, Region
from ...ir import (
    expression_referenced_axes,
    reduced_row_axes,  # noqa: F401  (re-exported for bodies.cuda.contraction)
    worker_rounds,
    Accumulator,
    AxisAffine,
    AxisIndex,
    Binary,
    Cast,
    Constant,
    DataIndex,
    ExprIndex,
    IndexedLoad,
    Load,
    ScalarExpression,
    TensorProgram,
    Unary,
    Where,
)
from ...ops import GemmEpilogue, ScalarChain
from ..interface import (
    BodyConfig,
    CandidateSet,
    CompletionContract,
    LayoutContract,
    MemoryContract,
    ParticipantContract,
    PipelineContract,
    ProviderRejection,
    ResourceEvidence,
    RecomputeContract,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    SyncContract,
    TargetFacts,
    TensorLayout,
    TileContract,
    access_effects,
    validate_body_config,
    widened_participants,
)


@dataclass(frozen=True)
class GeneratedMapBody:
    """A device-callable map body and its required work-iterator encoding."""

    source: str
    function_name: str = "run"
    threads_per_cta: int = 128
    tile_elements: int = 128
    tile_count: int = 1
    # Work-iterator stride between tiles (``GeneratedBody.work_step``).
    work_step: int = 1
    work_iterator_dtype: str = "torch.int64"
    work_iterator_encoding: str = "one flat output-tile base index per tile"
    arguments: tuple[str, ...] = (
        "work_iterator",
        "tensor_bindings",
        "scratch",
        "epilogue",
    )


@dataclass(frozen=True)
class GeneratedReductionBody:
    """A device-callable reduction body and its work-iterator encoding."""

    source: str
    function_name: str = "run"
    threads_per_cta: int = 128
    reduction_tile: int = 128
    tile_count: int = 1
    # Work-iterator stride between tiles (``GeneratedBody.work_step``).
    work_step: int = 1
    scratch_elements: int = 4
    phase_floats: int = 0
    phase_counters: int = 0
    work_iterator_dtype: str = "torch.int64"
    work_iterator_encoding: str = "one flat output index per CTA"
    scratch_encoding: str = "scratch[block, warp] holds one accumulator partial per warp"
    phases: tuple[str, ...] = ("thread_partial", "warp_partial", "cta_merge", "epilogue")
    arguments: tuple[str, ...] = (
        "work_iterator",
        "tensor_bindings",
        "scratch",
        "epilogue",
    )


@dataclass(frozen=True)
class GeneratedContractionBody:
    """A device-callable baseline contraction and its work-iterator encoding."""

    source: str
    function_name: str = "run"
    threads_per_cta: int = 128
    output_tile_elements: int = 128
    reduction_chunk: int = 32
    tile_count: int = 1
    # Work-iterator stride between tiles (``GeneratedBody.work_step``).
    work_step: int = 1
    work_iterator_dtype: str = "torch.int64"
    work_iterator_encoding: str = "one flat output-tile base index per CTA; thread adds its lane"
    phases: tuple[str, ...] = (
        "output_tile",
        "bounded_reduction",
        "epilogue",
    )
    arguments: tuple[str, ...] = (
        "work_iterator",
        "tensor_bindings",
        "scratch",
        "epilogue",
    )


@dataclass(frozen=True)
class _TypedExpression:
    code: str
    dtype: str


class UnsupportedMapBody(ValueError):
    pass


UnsupportedReductionBody = UnsupportedMapBody
UnsupportedContractionBody = UnsupportedMapBody


_HOISTED_LOADS: ContextVar[Mapping[str, str] | None] = ContextVar(
    "megabake_hoisted_loads", default=None
)

_CUTLASS_TYPES = {
    "torch.bool": "cutlass.Boolean",
    "torch.int8": "cutlass.Int8",
    "torch.int16": "cutlass.Int16",
    "torch.int32": "cutlass.Int32",
    "torch.int64": "cutlass.Int64",
    "torch.float16": "cutlass.Float16",
    "torch.bfloat16": "cutlass.BFloat16",
    "torch.float32": "cutlass.Float32",
    "torch.float64": "cutlass.Float64",
}

_BINARY_SYMBOLS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "bitwise_and": "&",
    # Integer coordinates only; float remainder follows Python and differs.
    "remainder": "%",
    "bitwise_or": "|",
    "bitwise_xor": "^",
    # Logical operators are lowered for boolean operands only.
    "logical_and": "&",
    "logical_or": "|",
    "logical_xor": "^",
    "eq": "==",
    "ne": "!=",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
}
_ARITHMETIC = frozenset({"add", "sub", "mul", "div"})
_HALF_DTYPES = frozenset({"torch.bfloat16", "torch.float16"})


def emit_map_body(program: TensorProgram, config: BodyConfig) -> GeneratedMapBody:
    _validate_map_body(program, config)

    threads = config.participants.participating_threads
    axis_coordinates = {
        domain.axis: f"o{index}" for index, domain in enumerate(program.iteration_domains)
    }
    input_value_ids = tuple(dict.fromkeys(load.value_id for load in program.loads))
    binding_indices = {value_id: index for index, value_id in enumerate(input_value_ids)}
    load_indices = {load.id: binding_indices[load.value_id] for load in program.loads}
    # Bind each load once so deep expressions stay within the DSL
    # preprocessor's recursion limit.
    hoisted_names = {load.id: f"load_{index}" for index, load in enumerate(program.loads)}
    index_load_ids = {
        axis.load_id for load in program.loads for axis in load.axes if isinstance(axis, DataIndex)
    } | {
        axis.load_id
        for axis in (program.store.axes or ())
        if isinstance(axis, DataIndex)
    }
    ordered_loads = sorted(program.loads, key=lambda load: load.id not in index_load_ids)
    is_scatter = program.store.axes is not None
    # Each thread covers MAP_ELEMENTS_PER_THREAD elements of a tile, strided by
    # the CTA size. Every element's loads are issued before any store, so a
    # tile costs one round of memory latency; a store between them would
    # serialize the loads (the pointers may alias). Coordinates wrap modulo
    # each axis, so an element past the end loads in bounds; only its store
    # is guarded.
    elements = MAP_ELEMENTS_PER_THREAD
    tile_elements = threads * elements
    domain_shape = tuple(domain.size for domain in program.iteration_domains)
    domain_strides = _contiguous_domain_strides(domain_shape) if is_scatter else program.store.strides
    load_lines = ""
    value_lines = ""
    store_lines = ""
    for element in range(elements):
        names = {axis: f"{name}_{element}" for axis, name in axis_coordinates.items()}
        hoisted = {load_id: f"{name}_{element}" for load_id, name in hoisted_names.items()}
        index = f"linear_{element}"
        load_lines += f"        {index} = base + {element * threads}\n"
        load_lines += f"        remainder_{element} = {index}\n"
        coordinates = _coordinate_lines(
            domain_shape, domain_strides, f"remainder_{element}"
        )
        load_lines += re.sub(r"\bo(\d+)\b", rf"o\1_{element}", coordinates).replace(
            "            ", "        "
        )
        for load in ordered_loads:
            if load.id not in index_load_ids:
                load_lines += (
                    _gather_bounds_lines(load, hoisted)
                    .replace("            ", "        ", 1)
                    .replace("\n            ", "\n        ")
                )
            load_lines += (
                f"        {hoisted[load.id]} = "
                f"{_load_access(load, load_indices[load.id], program.loads, names).code}\n"
            )
        if is_scatter:
            load_lines += (
                _scatter_bounds_lines(program.store, hoisted, f"{index} < output_count")
                .replace("            ", "        ", 1)
                .replace("\n            ", "\n        ")
            )
        token = _HOISTED_LOADS.set(hoisted)
        try:
            value = _emit_expression(program.combine, load_indices, names, program.loads)
        finally:
            _HOISTED_LOADS.reset(token)
        value = _cast_expression(value, program.store.dtype)
        value_lines += f"        value_{element} = {value.code}\n"
        if is_scatter:
            output_index = ", ".join(
                hoisted[axis.load_id]
                if isinstance(axis, DataIndex)
                else _axis_code(axis, names, program.loads)
                for axis in (program.store.axes or ())
            ) or "0"
        else:
            output_index = (
                ", ".join(names[domain.axis] for domain in program.iteration_domains) or "0"
            )
        store_lines += (
            f"        if {index} < output_count:\n"
            f"            output[{output_index}] = value_{element}\n"
        )

    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    trap_import = "from megabake.bodies.cuda.runtime_ops import trap_if\n" if index_load_ids else ""
    element_count = 1
    for size in domain_shape:
        element_count *= size
    count_expr = str(element_count) if is_scatter else "cute.size(output)"
    source = f"""import cutlass
import cutlass.cute as cute
{trap_import}

@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch,
    epilogue,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    output = tensor_bindings[{len(input_value_ids)}]
    output_count = {count_expr}
    for tile in cutlass.range(block, cute.size(work_iterator), workers):
        base = work_iterator[tile] + thread
{load_lines}{value_lines}{store_lines}"""
    tile_count = (element_count + tile_elements - 1) // tile_elements
    return GeneratedMapBody(
        source=source,
        threads_per_cta=threads,
        tile_elements=tile_elements,
        tile_count=tile_count,
        work_step=tile_elements,
    )


def emit_reduction_body(
    program: TensorProgram,
    config: BodyConfig,
    *,
    workers: int | None = None,
    wait_block: int | None = None,
    publish_tile: bool = False,
) -> GeneratedReductionBody:
    _validate_reduction_body(program, config)
    if _ordered_reduction_operator(program.combine) == "argmax":
        return _emit_argmax_reduction_body(program, config, workers=workers)

    threads = config.participants.participating_threads
    warps = threads // 32
    output_domains = [
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    ]
    reduction_domain = next(
        domain for domain in program.iteration_domains if domain.axis in program.reduction_axes
    )
    axis_coordinates = {domain.axis: f"o{index}" for index, domain in enumerate(output_domains)}
    reduction_coordinate = f"r{program.reduction_axes.index(reduction_domain.axis)}"
    input_value_ids = tuple(dict.fromkeys(load.value_id for load in program.loads))
    binding_indices = {value_id: index for index, value_id in enumerate(input_value_ids)}
    load_indices = {load.id: binding_indices[load.value_id] for load in program.loads}

    accumulator = _emit_expression(program.init, load_indices, axis_coordinates, program.loads)
    combine = _emit_expression(
        program.combine,
        load_indices,
        {**axis_coordinates, reduction_domain.axis: reduction_coordinate},
        program.loads,
    )
    assert program.post is not None
    post = _emit_expression(program.post, load_indices, axis_coordinates, program.loads)

    coordinate_lines = _coordinate_lines(program.store.shape, program.store.strides, "output_index")
    output_coordinates = ", ".join(axis_coordinates[domain.axis] for domain in output_domains)
    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    accumulator_type = _cutlass_type(program.accumulator_dtype or "")
    reduction_operator = _ordered_reduction_operator(program.combine)
    # Output axes that only the post-reduction expression reads (the feature
    # axis of a norm) share one row reduction: reduce each row once, then let
    # every thread write that row's outputs.
    reduced_axes = _expression_axes(program.combine, program.loads)
    if reduced_axes is not None:
        reduced_axes |= _expression_axes(program.init, program.loads) or set()
    row_domains = [
        domain for domain in output_domains if reduced_axes is None or domain.axis in reduced_axes
    ]
    post_domains = [domain for domain in output_domains if domain not in row_domains]
    warp_reduction = (
        "cute.arch.warp_reduction(accumulator, lambda left, right: cute.arch.fmax(left, right, nan=True))"
        if reduction_operator == "maximum"
        else "cute.arch.warp_reduction_sum(accumulator)"
    )
    merge_partial = (
        "accumulator = cute.arch.fmax(accumulator, scratch[block, warp_index], nan=True)"
        if reduction_operator == "maximum"
        else "accumulator = accumulator + scratch[block, warp_index]"
    )
    if post_domains:
        publish_count = (
            -(-prod(d.size for d in post_domains) // config.sync.publish_block_elements)
            if publish_tile and config.sync.publish_block_elements > 0
            else 0
        )
        return _emit_row_reduction_body(
            program,
            threads,
            row_domains,
            post_domains,
            axis_coordinates,
            reduction_coordinate,
            reduction_domain,
            input_value_ids,
            load_indices,
            accumulator,
            combine,
            reduction_operator,
            wait_count=wait_block or 0,
            publish_count=publish_count,
        )
    source = f"""import cutlass
import cutlass.cute as cute


@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch: cute.Tensor,
    epilogue,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    warp = thread // 32
    lane = thread % 32
    warps = {warps}
    output = tensor_bindings[{len(input_value_ids)}]
    output_count = cute.size(output)
    for tile in cutlass.range(block, cute.size(work_iterator), workers):
        output_index = work_iterator[tile]
        if output_index < output_count:
{coordinate_lines}            accumulator = {accumulator_type}({accumulator.code})
            for reduction_index in {_strided_range("thread", reduction_domain.size, threads)}:
                {reduction_coordinate} = reduction_index
                accumulator = {combine.code}
            warp_partial = {warp_reduction}
            if lane == 0:
                scratch[block, warp] = warp_partial
            cute.arch.sync_threads()
            accumulator = {accumulator_type}({accumulator.code})
            for warp_index in cutlass.range_constexpr(warps):
                {merge_partial}
            value = {post.code}
            if thread == 0:
                output[{output_coordinates}] = value
            if tile + workers < cute.size(work_iterator):
                cute.arch.sync_threads()
"""
    output_count = 1
    for size in program.store.shape:
        output_count *= size
    return GeneratedReductionBody(
        source=source,
        threads_per_cta=threads,
        reduction_tile=threads,
        tile_count=output_count,
        scratch_elements=warps,
    )


# Key bits below an argmax value: 0xFFFFFFFF - index, so the lower index of
# two equal values has the larger key.
_ARGMAX_INDEX_MASK = 0xFFFFFFFF


def _try_vectorized_argmax(
    program: TensorProgram,
    compared: ScalarExpression,
    threads: int,
    chunk_size: int,
    output_domains: Sequence[Any],
    reduction_domain: Any,
    axis_coordinates: Mapping[str, str],
    reduction_coordinate: str,
    load_indices: Mapping[str, int],
) -> tuple[int, str, str] | None:
    """128-bit vectorized, 4-way unrolled inner loop for contiguous argmax."""
    if _contains_axis_index(compared):
        return None
    used_loads = _referenced_load_ids(compared)
    output_axis_set = {domain.axis for domain in output_domains}
    domain_sizes = {domain.axis: domain.size for domain in program.iteration_domains}
    reduce_axis = reduction_domain.axis
    width = reduction_domain.size

    scalar_loads: list[IndexedLoad] = []
    vector_groups: list[IndexedLoad] = []
    group_by_key: dict[tuple[Any, ...], int] = {}
    load_to_group: dict[str, int] = {}

    for load in program.loads:
        if load.id not in used_loads:
            continue
        if all(
            isinstance(axis, int) or (isinstance(axis, str) and axis in output_axis_set)
            for axis in load.axes
        ):
            scalar_loads.append(load)
            continue
        if (
            load.dtype not in {"torch.bfloat16", "torch.float16", "torch.float32"}
            or not load.axes
            or load.axes[-1] != reduce_axis
            or load.strides[-1] != 1
            or load.source_shape is None
            or len(load.source_shape) != len(load.axes)
            or load.source_shape[-1] != width
        ):
            return None
        vec_candidate = 8 if load.dtype in {"torch.bfloat16", "torch.float16"} else 4
        for axis, size, stride in zip(
            load.axes[:-1], load.source_shape[:-1], load.strides[:-1], strict=True
        ):
            if stride < 0:
                return None
            if isinstance(axis, int):
                if not 0 <= axis < size or (axis * stride) % vec_candidate != 0:
                    return None
            elif isinstance(axis, str) and axis in output_axis_set:
                if domain_sizes[axis] != size or (size > 1 and stride % vec_candidate != 0):
                    return None
            else:
                return None
        key = (load.value_id, tuple(load.axes[:-1]), tuple(load.strides), load.dtype)
        if key not in group_by_key:
            group_by_key[key] = len(vector_groups)
            vector_groups.append(load)
        load_to_group[load.id] = group_by_key[key]

    if not vector_groups or len({ld.dtype for ld in vector_groups}) != 1:
        return None
    vec = 8 if vector_groups[0].dtype in {"torch.bfloat16", "torch.float16"} else 4
    if width < vec or width % vec != 0 or chunk_size % vec != 0:
        return None

    pad = "                "
    lines: list[str] = []
    scalar_hoisted: dict[str, str] = {}
    for idx, load in enumerate(scalar_loads):
        name = f"_amax_scalar_{idx}"
        access = _load_access(load, load_indices[load.id], program.loads, axis_coordinates).code
        lines.append(f"{pad}{name} = {access}\n")
        scalar_hoisted[load.id] = name

    for g, load in enumerate(vector_groups):
        terms: list[str] = []
        for axis, stride in zip(load.axes[:-1], load.strides[:-1], strict=True):
            if stride == 0:
                continue
            if isinstance(axis, int):
                if axis != 0:
                    terms.append(f"cutlass.Int64({axis * stride})")
            else:
                terms.append(f"cutlass.Int64({axis_coordinates[axis]}) * {stride}")
        row_off = " + ".join(terms) if terms else "cutlass.Int64(0)"
        lines.append(f"{pad}_amax_row_off_{g} = {row_off}\n")

    hoisted = {
        **scalar_hoisted,
        **{lid: f"_amax_val_{load_to_group[lid]}" for lid in used_loads if lid in load_to_group},
    }
    token = _HOISTED_LOADS.set(hoisted)
    try:
        vec_value = _cast_expression(
            _emit_expression(
                compared,
                load_indices,
                {**axis_coordinates, reduction_coordinate: "reduction_index"},
                program.loads,
            ),
            "torch.float32",
        )
    finally:
        _HOISTED_LOADS.reset(token)

    stride_elems = threads * vec
    vec_steps = max(1, -(-chunk_size // stride_elems))
    unroll_vecs = min(4, vec_steps)
    outer_step = stride_elems * unroll_vecs
    outer_trips = -(-chunk_size // outer_step)
    outer_unroll = ", unroll_full=True" if outer_trips <= 4 else ""
    elem_t = _cutlass_type(vector_groups[0].dtype)
    last_vec_start = width - vec
    mask = _ARGMAX_INDEX_MASK

    lines.append(f"{pad}for _base_step in cutlass.range(0, {chunk_size}, {outer_step}{outer_unroll}):\n")
    bpad = pad + "    "
    for u in range(unroll_vecs):
        lines.append(f"{bpad}_idx_{u} = start + _base_step + {u * stride_elems} + thread * {vec}\n")
        lines.append(f"{bpad}_clamped_{u} = _idx_{u}\n")
        lines.append(f"{bpad}if _clamped_{u} > {last_vec_start}:\n")
        lines.append(f"{bpad}    _clamped_{u} = cutlass.Int32({last_vec_start})\n")
        for g, load in enumerate(vector_groups):
            b_idx = load_indices[load.id]
            lines.append(
                f"{bpad}_amax_vec_{g}_{u} = cute.make_tensor("
                f"cute.make_ptr({elem_t}, (tensor_bindings[{b_idx}].iterator + (_amax_row_off_{g} + cutlass.Int64(_clamped_{u}))).toint(), "
                f"cute.AddressSpace.gmem, assumed_align=16), cute.make_layout({vec})).load()\n"
            )
    for u in range(unroll_vecs):
        lines.append(f"{bpad}if _idx_{u} < stop:\n")
        lines.append(f"{bpad}    for _v in cutlass.range_constexpr({vec}):\n")
        lines.append(f"{bpad}        reduction_index = _idx_{u} + _v\n")
        lines.append(f"{bpad}        {reduction_coordinate} = reduction_index\n")
        for g in range(len(vector_groups)):
            lines.append(f"{bpad}        _amax_val_{g} = _amax_vec_{g}_{u}[_v]\n")
        lines.append(f"{bpad}        bits = f32_to_bits({vec_value.code})\n")
        lines.append(f"{bpad}        if (bits & cutlass.Int32(0x7FFFFFFF)) > cutlass.Int32(0x7F800000):\n")
        lines.append(f"{bpad}            bits = cutlass.Int32(0x7FC00000)\n")
        lines.append(f"{bpad}        if bits == cutlass.Int32({-(2**31)}):\n")
        lines.append(f"{bpad}            bits = cutlass.Int32(0)\n")
        lines.append(f"{bpad}        if bits < cutlass.Int32(0):\n")
        lines.append(f"{bpad}            bits = bits ^ cutlass.Int32(0x7FFFFFFF)\n")
        lines.append(
            f"{bpad}        key = (cutlass.Int64(bits) << 32) | (cutlass.Int64({mask}) - cutlass.Int64(reduction_index))\n"
        )
        lines.append(f"{bpad}        if key > best:\n")
        lines.append(f"{bpad}            best = key\n")

    vec_bindings = sorted({load_indices[load.id] for load in vector_groups})
    ptr_ors = " | ".join(f"tensor_bindings[{b}].iterator.toint()" for b in vec_bindings)
    align_init = (
        "    _misaligned = cute.arch.make_warp_uniform(\n"
        f"        (({ptr_ors}) & cutlass.Int64(15)).to(cutlass.Int32)\n"
        "    )\n"
    )
    return vec, align_init, "".join(lines)


def _emit_argmax_reduction_body(
    program: TensorProgram, config: BodyConfig, *, workers: int | None = None
) -> GeneratedReductionBody:
    """One output row per CTA, matching ``torch.argmax``: a NaN beats every
    number, equal values (+0.0 and -0.0 included) keep the lowest index.

    Each (value, index) packs into one Int64 key whose signed order is that
    order: the value's Float32 bits made order-preserving above (NaN made
    the largest, -0.0 made +0.0), ``0xFFFFFFFF - index`` below. Threads, warps
    and the CTA then reduce with an integer maximum, and the index is
    unpacked from the winning key."""
    threads = config.participants.participating_threads
    warps = threads // 32
    output_domains = [
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    ]
    reduction_domain = next(
        domain for domain in program.iteration_domains if domain.axis in program.reduction_axes
    )
    axis_coordinates = {domain.axis: f"o{index}" for index, domain in enumerate(output_domains)}
    reduction_coordinate = f"r{program.reduction_axes.index(reduction_domain.axis)}"
    input_value_ids = tuple(dict.fromkeys(load.value_id for load in program.loads))
    binding_indices = {value_id: index for index, value_id in enumerate(input_value_ids)}
    load_indices = {load.id: binding_indices[load.value_id] for load in program.loads}
    # The compared value is combine's non-accumulator operand, so a fused
    # producer (ops.prologue) is evaluated, not skipped.
    assert isinstance(program.combine, Binary)
    compared = (
        program.combine.rhs
        if _expression_has_accumulator(program.combine.lhs)
        else program.combine.lhs
    )
    value = _cast_expression(
        _emit_expression(
            compared,
            load_indices,
            {**axis_coordinates, reduction_domain.axis: reduction_coordinate},
            program.loads,
        ),
        "torch.float32",
    )
    output_count = 1
    for size in program.store.shape:
        output_count *= size
    probe_vec = _try_vectorized_argmax(
        program,
        compared,
        threads,
        reduction_domain.size,
        output_domains,
        reduction_domain,
        axis_coordinates,
        reduction_coordinate,
        load_indices,
    )
    vec_width = probe_vec[0] if probe_vec is not None else 1
    min_split_elems = max(256, threads * vec_width)
    splits = 1
    if workers is not None and reduction_domain.size >= 4096 and output_count < workers:
        splits = min(workers // output_count, -(-reduction_domain.size // min_split_elems))
    if splits > 1 and vec_width > 1:
        chunk_size = -(-reduction_domain.size // (splits * vec_width)) * vec_width
        splits = -(-reduction_domain.size // chunk_size)
    else:
        chunk_size = -(-reduction_domain.size // splits)
    vec_argmax = (
        _try_vectorized_argmax(
            program,
            compared,
            threads,
            chunk_size,
            output_domains,
            reduction_domain,
            axis_coordinates,
            reduction_coordinate,
            load_indices,
        )
        if vec_width > 1
        else None
    )
    # The coordinates peel a copy: the split body still indexes its row's
    # partial slots and arrival counter by ``output_index`` afterwards.
    coordinate_lines = "            output_rest = output_index\n" + _coordinate_lines(
        program.store.shape, program.store.strides, "output_rest"
    )
    output_coordinates = ", ".join(axis_coordinates[domain.axis] for domain in output_domains)
    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    output_type = _cutlass_type(program.store.dtype)
    mask = _ARGMAX_INDEX_MASK
    if splits > 1:
        unroll = ", unroll_full=True" if -(-chunk_size // threads) <= _UNROLL_ITERATIONS else ""
        scalar_split_loop = (
            f"            for step_idx in cutlass.range(thread, {chunk_size}, {threads}{unroll}):\n"
            "                reduction_index = start + step_idx\n"
            "                if reduction_index < stop:\n"
            f"                    {reduction_coordinate} = reduction_index\n"
            f"                    bits = f32_to_bits({value.code})\n"
            "                    if (bits & cutlass.Int32(0x7FFFFFFF)) > cutlass.Int32(0x7F800000):\n"
            "                        bits = cutlass.Int32(0x7FC00000)\n"
            f"                    if bits == cutlass.Int32({-(2**31)}):\n"
            "                        bits = cutlass.Int32(0)\n"
            "                    if bits < cutlass.Int32(0):\n"
            "                        bits = bits ^ cutlass.Int32(0x7FFFFFFF)\n"
            f"                    key = (cutlass.Int64(bits) << 32) | (cutlass.Int64({mask}) - cutlass.Int64(reduction_index))\n"
            "                    if key > best:\n"
            "                        best = key\n"
        )
        if vec_argmax is not None:
            _, align_init, vec_loop = vec_argmax
            split_reduce_loop = (
                "            if _misaligned == 0:\n"
                f"{vec_loop}"
                "            else:\n"
                f"{textwrap.indent(scalar_split_loop, '    ')}"
            )
        else:
            align_init = ""
            split_reduce_loop = scalar_split_loop
        source = f"""import cutlass
import cutlass.cute as cute
from megabake.bodies.cuda.runtime_ops import bits_to_f32, f32_to_bits


@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch: cute.Tensor,
    epilogue,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    floats, counters, float_base, counter_base = epilogue
    warp = thread // 32
    lane = thread % 32
    output = tensor_bindings[{len(input_value_ids)}]
    output_count = cute.size(output)
{align_init}    for tile in cutlass.range(block, cute.size(work_iterator), workers):
        item = cutlass.Int32(work_iterator[tile])
        output_index = item // {splits}
        split = item % {splits}
        if output_index < output_count:
{coordinate_lines}            start = split * {chunk_size}
            stop = start + {chunk_size}
            if stop > {reduction_domain.size}:
                stop = cutlass.Int32({reduction_domain.size})
            best = cutlass.Int64({-(2**63)})
{split_reduce_loop}
            best = cute.arch.warp_reduction_max(best)
            if lane == 0:
                scratch[block, warp] = best
            cute.arch.sync_threads()
            if thread == 0:
                cta_best = scratch[block, 0]
                for warp_index in cutlass.range_constexpr(1, {warps}):
                    partial = scratch[block, warp_index]
                    if partial > cta_best:
                        cta_best = partial
                slot = float_base + (output_index * {splits} + split) * 2
                low_i32 = (cta_best & cutlass.Int64(0xFFFFFFFF)).to(cutlass.Int32)
                high_i32 = (cta_best >> 32).to(cutlass.Int32)
                cute.arch.store(floats.iterator + slot, bits_to_f32(low_i32), cop="cg")
                cute.arch.store(floats.iterator + slot + 1, bits_to_f32(high_i32), cop="cg")
                cute.arch.fence_acq_rel_gpu()
                arrived = cute.arch.atomic_add(
                    counters.iterator + counter_base + output_index,
                    cutlass.Int32(1),
                    sem="acq_rel",
                    scope="gpu",
                )
                # The last split to arrive merges the row's partials.
                scratch[block, {warps}] = cutlass.Int64(0)
                if arrived == cutlass.Int32({splits - 1}):
                    scratch[block, {warps}] = cutlass.Int64(1)
            cute.arch.sync_threads()
            if scratch[block, {warps}] != cutlass.Int64(0):
                # Every thread of the last CTA reads its share of the
                # partials; warps, then the CTA, reduce them.
                cute.arch.fence_acq_rel_gpu()
                first_slot = float_base + output_index * {splits * 2}
                row_best = cutlass.Int64({-(2**63)})
                for s in cutlass.range(thread, {splits}, {threads}):
                    lo = f32_to_bits(cute.arch.load(floats.iterator + first_slot + s * 2, cutlass.Float32, cop="cg")).to(cutlass.Int64) & cutlass.Int64(0xFFFFFFFF)
                    hi = f32_to_bits(cute.arch.load(floats.iterator + first_slot + s * 2 + 1, cutlass.Float32, cop="cg")).to(cutlass.Int64)
                    cand = (hi << 32) | lo
                    if cand > row_best:
                        row_best = cand
                row_best = cute.arch.warp_reduction_max(row_best)
                cute.arch.sync_threads()
                if lane == 0:
                    scratch[block, warp] = row_best
                cute.arch.sync_threads()
                if thread == 0:
                    row_best = scratch[block, 0]
                    for warp_index in cutlass.range_constexpr(1, {warps}):
                        partial = scratch[block, warp_index]
                        if partial > row_best:
                            row_best = partial
                    output[{output_coordinates}] = (cutlass.Int64({mask}) - (row_best & cutlass.Int64({mask}))).to({output_type})
                    cute.arch.atomic_exch(
                        counters.iterator + counter_base + output_index,
                        cutlass.Int32(0),
                        sem="relaxed",
                        scope="gpu",
                    )
            if tile + workers < cute.size(work_iterator):
                cute.arch.sync_threads()
"""
        return GeneratedReductionBody(
            source=source,
            threads_per_cta=threads,
            reduction_tile=threads,
            tile_count=output_count * splits,
            # Each warp's best, then the CTA's merge flag.
            scratch_elements=warps + 1,
            phase_floats=output_count * splits * 2,
            phase_counters=output_count,
        )
    scalar_single_loop = (
        f"            for reduction_index in {_strided_range('thread', reduction_domain.size, threads)}:\n"
        f"                {reduction_coordinate} = reduction_index\n"
        f"                bits = f32_to_bits({value.code})\n"
        "                if (bits & cutlass.Int32(0x7FFFFFFF)) > cutlass.Int32(0x7F800000):\n"
        "                    bits = cutlass.Int32(0x7FC00000)\n"
        f"                if bits == cutlass.Int32({-(2**31)}):\n"
        "                    bits = cutlass.Int32(0)\n"
        "                if bits < cutlass.Int32(0):\n"
        "                    bits = bits ^ cutlass.Int32(0x7FFFFFFF)\n"
        f"                key = (cutlass.Int64(bits) << 32) | (cutlass.Int64({mask}) - cutlass.Int64(reduction_index))\n"
        "                if key > best:\n"
        "                    best = key\n"
    )
    if vec_argmax is not None:
        _, align_init, vec_loop = vec_argmax
        single_reduce_loop = (
            f"            start = cutlass.Int32(0)\n"
            f"            stop = cutlass.Int32({reduction_domain.size})\n"
            "            if _misaligned == 0:\n"
            f"{vec_loop}"
            "            else:\n"
            f"{textwrap.indent(scalar_single_loop, '    ')}"
        )
    else:
        align_init = ""
        single_reduce_loop = scalar_single_loop
    source = f"""import cutlass
import cutlass.cute as cute
from megabake.bodies.cuda.runtime_ops import f32_to_bits


@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch: cute.Tensor,
    epilogue,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    warp = thread // 32
    lane = thread % 32
    output = tensor_bindings[{len(input_value_ids)}]
    output_count = cute.size(output)
{align_init}    for tile in cutlass.range(block, cute.size(work_iterator), workers):
        output_index = work_iterator[tile]
        if output_index < output_count:
{coordinate_lines}            best = cutlass.Int64({-(2**63)})
{single_reduce_loop}
            best = cute.arch.warp_reduction_max(best)
            if lane == 0:
                scratch[block, warp] = best
            cute.arch.sync_threads()
            if thread == 0:
                best = scratch[block, 0]
                for warp_index in cutlass.range_constexpr(1, {warps}):
                    partial = scratch[block, warp_index]
                    if partial > best:
                        best = partial
                output[{output_coordinates}] = (cutlass.Int64({mask}) - (best & cutlass.Int64({mask}))).to({output_type})
            if tile + workers < cute.size(work_iterator):
                cute.arch.sync_threads()
"""
    return GeneratedReductionBody(
        source=source,
        threads_per_cta=threads,
        reduction_tile=threads,
        tile_count=output_count,
        scratch_elements=warps,
    )


_expression_axes = expression_referenced_axes


# Elements each thread of a map body covers per tile (see emit_map_body).
MAP_ELEMENTS_PER_THREAD = 4


def single_cta_rounds(program: TensorProgram, threads: int) -> int:
    """Rounds of dependent memory latency one CTA spends running every tile
    of a map or reduction body: map tiles, or reduced rows."""
    return worker_rounds(program, threads, MAP_ELEMENTS_PER_THREAD)


# Strided per-thread loops with at most this many iterations unroll fully, so
# their independent loads are in flight together instead of one per trip.
_UNROLL_ITERATIONS = 16


def _strided_range(start: str, size: int, threads: int) -> str:
    """``cutlass.range`` over ``start, start + threads, ...`` below ``size``."""
    unroll = ", unroll_full=True" if -(-size // threads) <= _UNROLL_ITERATIONS else ""
    return f"cutlass.range({start}, {size}, {threads}{unroll})"


def _row_major_lines(
    domains: Sequence[Any], names: Mapping[str, str], value: str, indent: str
) -> str:
    # Each coordinate comes straight from the index; a remainder variable
    # reassigned once per axis sends the DSL preprocessor into unbounded
    # recursion at three axes.
    lines = []
    stride = 1
    for domain in reversed(domains):
        lines.append(f"{indent}{names[domain.axis]} = ({value} // {stride}) % {domain.size}")
        stride *= domain.size
    return "\n".join(lines) + "\n"


def _contains_axis_index(expression: ScalarExpression | None) -> bool:
    if expression is None or isinstance(expression, (Constant, Load, Accumulator)):
        return False
    if isinstance(expression, AxisIndex):
        return True
    if isinstance(expression, (Unary, Cast)):
        return _contains_axis_index(expression.operand)
    if isinstance(expression, Binary):
        return _contains_axis_index(expression.lhs) or _contains_axis_index(expression.rhs)
    if isinstance(expression, Where):
        return (
            _contains_axis_index(expression.condition)
            or _contains_axis_index(expression.true_value)
            or _contains_axis_index(expression.false_value)
        )
    return True


def _referenced_load_ids(expression: ScalarExpression | None) -> set[str]:
    found: set[str] = set()
    pending = [expression] if expression is not None else []
    while pending:
        node = pending.pop()
        if isinstance(node, Load):
            found.add(node.load_id)
        elif isinstance(node, (Unary, Cast)):
            pending.append(node.operand)
        elif isinstance(node, Binary):
            pending.extend((node.lhs, node.rhs))
        elif isinstance(node, Where):
            pending.extend((node.condition, node.true_value, node.false_value))
    return found


def _try_vectorized_row_reduction(
    program: TensorProgram,
    threads: int,
    row_domains: Sequence[Any],
    post_domains: Sequence[Any],
    axis_coordinates: Mapping[str, str],
    reduction_domain: Any,
    load_indices: Mapping[str, int],
    warp_reduction: str,
    merge_partial: str,
) -> tuple[str, str] | None:
    """128-bit vectorized single-read body for contiguous row reductions."""
    output_axes = [
        domain.axis
        for domain in program.iteration_domains
        if domain.axis not in program.reduction_axes
    ]
    if len(post_domains) != 1 or not output_axes:
        return None
    post_domain = post_domains[0]
    post_axis = post_domain.axis
    reduce_axis = reduction_domain.axis
    width = reduction_domain.size
    store = program.store
    if (
        output_axes[-1] != post_axis
        or post_domain.size != width
        or store.axes is not None
        or store.dtype not in {"torch.bfloat16", "torch.float16", "torch.float32"}
        or len(store.strides) != len(output_axes)
        or store.strides[-1] != 1
    ):
        return None
    vec = 8 if store.dtype in {"torch.bfloat16", "torch.float16"} else 4
    if width < vec or width % vec != 0:
        return None
    if any(
        size > 1 and stride % vec != 0
        for size, stride in zip(store.shape[:-1], store.strides[:-1], strict=True)
    ):
        return None
    if (
        _contains_axis_index(program.init)
        or _contains_axis_index(program.combine)
        or _contains_axis_index(program.post)
    ):
        return None

    init_loads = _referenced_load_ids(program.init)
    combine_loads = _referenced_load_ids(program.combine)
    post_loads = _referenced_load_ids(program.post)
    used_loads = init_loads | combine_loads | post_loads
    row_axis_set = {domain.axis for domain in row_domains}
    domain_sizes = {domain.axis: domain.size for domain in program.iteration_domains}

    scalar_loads: list[IndexedLoad] = []
    vector_groups: list[IndexedLoad] = []
    group_by_key: dict[tuple[Any, ...], int] = {}
    load_to_group: dict[str, int] = {}

    for load in program.loads:
        if load.id not in used_loads:
            continue
        if all(isinstance(axis, int) or axis in row_axis_set for axis in load.axes):
            scalar_loads.append(load)
            continue
        if load.id in init_loads:
            return None
        if (
            load.dtype not in {"torch.bfloat16", "torch.float16", "torch.float32"}
            or not load.axes
            or load.axes[-1] not in {reduce_axis, post_axis}
            or load.strides[-1] != 1
            or load.source_shape is None
            or len(load.source_shape) != len(load.axes)
            or load.source_shape[-1] != width
        ):
            return None
        for axis, size, stride in zip(
            load.axes[:-1], load.source_shape[:-1], load.strides[:-1], strict=True
        ):
            if stride < 0:
                return None
            if isinstance(axis, int):
                if not 0 <= axis < size or (axis * stride) % vec != 0:
                    return None
            elif isinstance(axis, str) and axis in row_axis_set:
                if domain_sizes[axis] != size or (size > 1 and stride % vec != 0):
                    return None
            else:
                return None
        key = (load.value_id, tuple(load.axes[:-1]), tuple(load.strides), load.dtype)
        if key not in group_by_key:
            group_by_key[key] = len(vector_groups)
            vector_groups.append(load)
        load_to_group[load.id] = group_by_key[key]

    vectors = width // vec
    vec_steps = -(-vectors // threads)
    if not vector_groups or vec_steps * len(vector_groups) > 12:
        return None

    pad = "                "
    lines: list[str] = []
    scalar_hoisted: dict[str, str] = {}
    for idx, load in enumerate(scalar_loads):
        name = f"_row_scalar_{idx}"
        access = _load_access(load, load_indices[load.id], program.loads, axis_coordinates).code
        lines.append(f"{pad}{name} = {access}\n")
        scalar_hoisted[load.id] = name

    def row_offset_expr(axes: Sequence[Any], strides: Sequence[int]) -> str:
        terms: list[str] = []
        for axis, stride in zip(axes, strides, strict=True):
            if stride == 0:
                continue
            if isinstance(axis, int):
                if axis != 0:
                    terms.append(f"cutlass.Int64({axis * stride})")
            else:
                terms.append(f"cutlass.Int64({axis_coordinates[axis]}) * {stride}")
        return " + ".join(terms) if terms else "cutlass.Int64(0)"

    for g, load in enumerate(vector_groups):
        lines.append(f"{pad}_g{g}_row_off = {row_offset_expr(load.axes[:-1], load.strides[:-1])}\n")
    lines.append(
        f"{pad}_out_row_off = {row_offset_expr(output_axes[:-1], store.strides[:-1])}\n"
    )

    for step in range(vec_steps):
        partial = (step + 1) * threads > vectors
        lines.append(f"{pad}_vec_idx_{step} = thread + {step * threads}\n")
        if partial:
            lines.append(f"{pad}_clamped_vec_{step} = _vec_idx_{step}\n")
            lines.append(f"{pad}if _clamped_vec_{step} >= {vectors}:\n")
            lines.append(f"{pad}    _clamped_vec_{step} = cutlass.Int32({vectors - 1})\n")
            lines.append(f"{pad}_vec_col_{step} = cutlass.Int64(_clamped_vec_{step}) * {vec}\n")
        else:
            lines.append(f"{pad}_vec_col_{step} = cutlass.Int64(_vec_idx_{step}) * {vec}\n")
        for g, load in enumerate(vector_groups):
            elem_t = _cutlass_type(load.dtype)
            align_b = min(16, vec * _dtype_bytes(load.dtype))
            b_idx = load_indices[load.id]
            loaded = (
                f"cute.make_tensor("
                f"cute.make_ptr({elem_t}, (tensor_bindings[{b_idx}].iterator + (_g{g}_row_off + _vec_col_{step})).toint(), "
                f"cute.AddressSpace.gmem, assumed_align={align_b}), cute.make_layout({vec})).load()"
            )
            if partial:
                # A partial step reads the vector in two guarded branches (the
                # reduction, then the output). An element taken from a loaded
                # TensorSSA is cached on it, so the output branch would reuse
                # a value created inside the reduction branch, which CuTe's
                # IR verifier rejects ("does not dominate this use"). Register
                # fragments are indexed afresh at every use.
                lines.append(f"{pad}_g{g}_vec_{step} = cute.make_rmem_tensor(cute.make_layout({vec}), {elem_t})\n")
                lines.append(f"{pad}_g{g}_vec_{step}.store({loaded})\n")
            else:
                lines.append(f"{pad}_g{g}_vec_{step} = {loaded}\n")

    token = _HOISTED_LOADS.set(scalar_hoisted)
    try:
        vec_init = _emit_expression(program.init, load_indices, axis_coordinates, program.loads)
    finally:
        _HOISTED_LOADS.reset(token)

    combine_hoisted = {
        **scalar_hoisted,
        **{lid: f"_r_val_{load_to_group[lid]}" for lid in combine_loads if lid in load_to_group},
    }
    token = _HOISTED_LOADS.set(combine_hoisted)
    try:
        vec_combine = _emit_expression(
            program.combine,
            load_indices,
            {**axis_coordinates, reduce_axis: "_vec_r"},
            program.loads,
        )
    finally:
        _HOISTED_LOADS.reset(token)

    post_hoisted = {
        **scalar_hoisted,
        **{lid: f"_p_val_{load_to_group[lid]}" for lid in post_loads if lid in load_to_group},
    }
    inv_defs: list[tuple[str, str, str]] = []

    def _hoist_post_invariants(expr: ScalarExpression) -> ScalarExpression:
        """Replace maximal subexpressions of ``post`` that depend only on
        ``accumulator`` / constants / row-scalars (e.g. ``rsqrt(mean + eps)``)
        with synthetic loads hoisted before the per-element vector loop."""
        if isinstance(expr, (Constant, Load, Accumulator)):
            return expr
        used = _referenced_load_ids(expr)
        if not (used & set(load_to_group)):
            # Non-trivial loop-invariant subexpression (Unary/Binary/Cast/Where
            # referencing accumulator/scalars only): hoist once per row.
            token_inv = _HOISTED_LOADS.set(scalar_hoisted)
            try:
                emitted = _emit_expression(
                    expr, load_indices, {**axis_coordinates, post_axis: "_vec_p"}, program.loads
                )
            finally:
                _HOISTED_LOADS.reset(token_inv)
            inv_id = f"__row_inv_{len(inv_defs)}"
            inv_defs.append((inv_id, emitted.code, emitted.dtype))
            post_hoisted[inv_id] = inv_id
            return Load(inv_id, emitted.dtype)
        if isinstance(expr, Unary):
            return replace(expr, operand=_hoist_post_invariants(expr.operand))
        if isinstance(expr, Cast):
            return replace(expr, operand=_hoist_post_invariants(expr.operand))
        if isinstance(expr, Binary):
            return replace(
                expr,
                lhs=_hoist_post_invariants(expr.lhs),
                rhs=_hoist_post_invariants(expr.rhs),
            )
        if isinstance(expr, Where):
            return replace(
                expr,
                condition=_hoist_post_invariants(expr.condition),
                true_value=_hoist_post_invariants(expr.true_value),
                false_value=_hoist_post_invariants(expr.false_value),
            )
        return expr

    hoisted_post = _hoist_post_invariants(program.post)
    post_load_indices = {**load_indices, **{inv_id: -1 for inv_id, _, _ in inv_defs}}
    post_all_loads = (
        *program.loads,
        *(IndexedLoad(inv_id, inv_id, (), (), inv_dtype) for inv_id, _, inv_dtype in inv_defs),
    )
    token = _HOISTED_LOADS.set(post_hoisted)
    try:
        vec_post = _cast_expression(
            _emit_expression(
                hoisted_post,
                post_load_indices,
                {**axis_coordinates, post_axis: "_vec_p"},
                post_all_loads,
            ),
            store.dtype,
        )
    finally:
        _HOISTED_LOADS.reset(token)

    accumulator_type = _cutlass_type(program.accumulator_dtype or "")
    combine_groups = sorted({load_to_group[lid] for lid in combine_loads if lid in load_to_group})
    post_groups = sorted({load_to_group[lid] for lid in post_loads if lid in load_to_group})
    lines.append(f"{pad}accumulator = {accumulator_type}({vec_init.code})\n")
    for step in range(vec_steps):
        partial = (step + 1) * threads > vectors
        spad = pad + ("    " if partial else "")
        if partial:
            lines.append(f"{pad}if _vec_idx_{step} < {vectors}:\n")
        lines.append(f"{spad}for _v in cutlass.range_constexpr({vec}):\n")
        for g in combine_groups:
            lines.append(f"{spad}    _r_val_{g} = _g{g}_vec_{step}[_v]\n")
        lines.append(f"{spad}    accumulator = {vec_combine.code}\n")

    lines.append(f"{pad}warp_partial = {warp_reduction}\n")
    lines.append(f"{pad}if lane == 0:\n")
    lines.append(f"{pad}    scratch[block, warp] = warp_partial\n")
    lines.append(f"{pad}cute.arch.sync_threads()\n")
    lines.append(f"{pad}accumulator = {accumulator_type}({vec_init.code})\n")
    lines.append(f"{pad}for warp_index in cutlass.range_constexpr(warps):\n")
    lines.append(f"{pad}    {merge_partial}\n")
    for inv_id, inv_code, _ in inv_defs:
        lines.append(f"{pad}{inv_id} = {inv_code}\n")

    out_elem_t = _cutlass_type(store.dtype)
    out_align = min(16, vec * _dtype_bytes(store.dtype))
    for step in range(vec_steps):
        partial = (step + 1) * threads > vectors
        lines.append(
            f"{pad}_out_vec_{step} = cute.make_rmem_tensor(cute.make_layout({vec}), {out_elem_t})\n"
        )
        spad = pad + ("    " if partial else "")
        if partial:
            lines.append(f"{pad}if _vec_idx_{step} < {vectors}:\n")
        lines.append(f"{spad}for _v in cutlass.range_constexpr({vec}):\n")
        for g in post_groups:
            lines.append(f"{spad}    _p_val_{g} = _g{g}_vec_{step}[_v]\n")
        lines.append(f"{spad}    _out_vec_{step}[_v] = {vec_post.code}\n")
        lines.append(
            f"{spad}cute.make_tensor("
            f"cute.make_ptr({out_elem_t}, (output.iterator + (_out_row_off + _vec_col_{step})).toint(), "
            f"cute.AddressSpace.gmem, assumed_align={out_align}), cute.make_layout({vec})).store(_out_vec_{step}.load())\n"
        )

    vec_bindings = sorted({load_indices[load.id] for load in vector_groups})
    ptr_ors = " | ".join(
        [*(f"tensor_bindings[{b}].iterator.toint()" for b in vec_bindings), "output.iterator.toint()"]
    )
    align_init = (
        "    _misaligned = cute.arch.make_warp_uniform(\n"
        f"        (({ptr_ors}) & cutlass.Int64(15)).to(cutlass.Int32)\n"
        "    )\n"
    )
    return align_init, "".join(lines)


def _emit_row_reduction_body(
    program: TensorProgram,
    threads: int,
    row_domains: Sequence[Any],
    post_domains: Sequence[Any],
    axis_coordinates: Mapping[str, str],
    reduction_coordinate: str,
    reduction_domain: Any,
    input_value_ids: Sequence[str],
    load_indices: Mapping[str, int],
    accumulator: Any,
    combine: Any,
    reduction_operator: str,
    wait_count: int = 0,
    publish_count: int = 0,
) -> GeneratedReductionBody:
    warps = threads // 32
    # Bind each post-reduction load once, as map bodies do: several bounds-
    # checked loads in one statement inside these loops exceed the DSL
    # preprocessor's recursion limit.
    post_load_ids = []
    pending = [program.post]
    while pending:
        node = pending.pop()
        if isinstance(node, Load):
            post_load_ids.append(node.load_id)
        elif isinstance(node, (Unary, Cast)):
            pending.append(node.operand)
        elif isinstance(node, Binary):
            pending.extend((node.lhs, node.rhs))
        elif isinstance(node, Where):
            pending.extend((node.condition, node.true_value, node.false_value))
    hoisted_names = {
        load_id: f"post_load_{index}" for index, load_id in enumerate(dict.fromkeys(post_load_ids))
    }
    load_lines = "".join(
        f"                {name} = "
        f"{_load_access(load, load_indices[load.id], program.loads, axis_coordinates).code}\n"
        for load in program.loads
        for name in (hoisted_names.get(load.id),)
        if name is not None
    )
    token = _HOISTED_LOADS.set(hoisted_names)
    try:
        post = _emit_expression(program.post, load_indices, axis_coordinates, program.loads)
    finally:
        _HOISTED_LOADS.reset(token)
    row_count = prod(domain.size for domain in row_domains)
    post_count = prod(domain.size for domain in post_domains)
    output_coordinates = ", ".join(
        axis_coordinates[domain.axis]
        for domain in program.iteration_domains
        if domain.axis not in program.reduction_axes
    )
    post_steps = -(-post_count // threads)
    # Loads of the output loop that the reduction does not feed: issued before
    # the reduction, so a row costs one round of memory latency, not two (the
    # norm weight of an RMS norm is otherwise first read after the reduction).
    early_loads = ""
    if post_steps <= _UNROLL_ITERATIONS:
        # Straight-line output loop: every step's loads first, then every
        # step's stores, so the loads are in flight together; a store before
        # a later load would serialize them (the pointers may alias).
        early_loads, post_loop = _staged_post_lines(
            program,
            threads,
            post_steps,
            post_count,
            post_domains,
            axis_coordinates,
            hoisted_names,
            load_indices,
        )
    else:
        post_loop = (
            f"            for post_index in {_strided_range('thread', post_count, threads)}:\n"
            f"{_row_major_lines(post_domains, axis_coordinates, 'post_index', '                ')}"
            f"{load_lines}"
            f"                output[{output_coordinates}] = {post.code}\n"
        )
    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    accumulator_type = _cutlass_type(program.accumulator_dtype or "")
    warp_reduction = (
        "cute.arch.warp_reduction(accumulator, lambda left, right: cute.arch.fmax(left, right, nan=True))"
        if reduction_operator == "maximum"
        else "cute.arch.warp_reduction_sum(accumulator)"
    )
    merge_partial = (
        "accumulator = cute.arch.fmax(accumulator, scratch[block, warp_index], nan=True)"
        if reduction_operator == "maximum"
        else "accumulator = accumulator + scratch[block, warp_index]"
    )
    scalar_body = (
        f"{early_loads}"
        f"            accumulator = {accumulator_type}({accumulator.code})\n"
        f"            for reduction_index in {_strided_range('thread', reduction_domain.size, threads)}:\n"
        f"                {reduction_coordinate} = reduction_index\n"
        f"                accumulator = {combine.code}\n"
        f"            warp_partial = {warp_reduction}\n"
        "            if lane == 0:\n"
        "                scratch[block, warp] = warp_partial\n"
        "            cute.arch.sync_threads()\n"
        f"            accumulator = {accumulator_type}({accumulator.code})\n"
        "            for warp_index in cutlass.range_constexpr(warps):\n"
        f"                {merge_partial}\n"
        f"{post_loop}"
    )
    vectorized = _try_vectorized_row_reduction(
        program,
        threads,
        row_domains,
        post_domains,
        axis_coordinates,
        reduction_domain,
        load_indices,
        warp_reduction,
        merge_partial,
    )
    if vectorized is not None:
        align_init, vec_body = vectorized
        row_body = (
            "            if _misaligned == 0:\n"
            f"{vec_body}"
            "            else:\n"
            f"{textwrap.indent(scalar_body, '    ')}"
        )
    else:
        align_init = ""
        row_body = scalar_body
    if wait_count > 0 and publish_count > 0:
        epilogue_unpack = "    counters, pub_flag, pub_base, wait_flag, wait_base = epilogue\n"
    elif wait_count > 0:
        epilogue_unpack = "    counters, wait_flag, wait_base = epilogue\n"
    elif publish_count > 0:
        epilogue_unpack = "    counters, pub_flag, pub_base = epilogue\n"
    else:
        epilogue_unpack = ""
    wait_lines = (
        f"    if wait_flag >= cutlass.Int32(2):\n"
        f"        _wt = wait_flag - cutlass.Int32(1)\n"
        f"        if warp == 0:\n"
        f"            for _wb in cutlass.range(0, {wait_count}, 32, unroll=1):\n"
        f"                _wi = _wb + lane\n"
        f"                _ws = _wt\n"
        f"                if _wi < {wait_count}:\n"
        f"                    _ws = cute.arch.load(\n"
        f"                        counters.iterator + wait_base + _wi,\n"
        f"                        cutlass.Int32,\n"
        f"                        sem=\"acquire\",\n"
        f"                        scope=\"gpu\",\n"
        f"                    )\n"
        f"                while cute.arch.vote_any_sync((_wi < {wait_count}) & (_ws < _wt)):\n"
        f"                    if _wi < {wait_count}:\n"
        f"                        _ws = cute.arch.load(\n"
        f"                            counters.iterator + wait_base + _wi,\n"
        f"                            cutlass.Int32,\n"
        f"                            sem=\"acquire\",\n"
        f"                            scope=\"gpu\",\n"
        f"                        )\n"
        f"        cute.arch.sync_threads()\n"
        if wait_count > 0
        else ""
    )
    publish_lines = (
        f"            if pub_flag == cutlass.Int32(1):\n"
        f"                cute.arch.sync_threads()\n"
        f"                for _pc in cutlass.range(thread, {publish_count}, {threads}, unroll=1):\n"
        f"                    _p_slot = (_pc + block) % {publish_count}\n"
        f"                    cute.arch.red(\n"
        f"                        counters.iterator + pub_base + _p_slot,\n"
        f"                        cutlass.Int32(1),\n"
        f"                        op=\"add\",\n"
        f"                        dtype=\"s32\",\n"
        f"                        sem=\"release\",\n"
        f"                        scope=\"gpu\",\n"
        f"                    )\n"
        if publish_count > 0
        else ""
    )
    source = f"""import cutlass
import cutlass.cute as cute


@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch: cute.Tensor,
    epilogue,
):
    # One CTA tile per reduced row: the reduction runs once and every thread
    # then evaluates the post-reduction expression for that row's outputs.
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    warp = thread // 32
    lane = thread % 32
    warps = {warps}
    output = tensor_bindings[{len(input_value_ids)}]
{epilogue_unpack}{align_init}{wait_lines}    for tile in cutlass.range(block, cute.size(work_iterator), workers):
        row_index = work_iterator[tile]
        if row_index < {row_count}:
{_row_major_lines(row_domains, axis_coordinates, "row_index", "            ")}{row_body}{publish_lines}            if tile + workers < cute.size(work_iterator):
                cute.arch.sync_threads()
"""
    return GeneratedReductionBody(
        source=source,
        threads_per_cta=threads,
        reduction_tile=threads,
        tile_count=row_count,
        scratch_elements=warps,
    )


def _staged_post_lines(
    program: TensorProgram,
    threads: int,
    steps: int,
    post_count: int,
    post_domains: Sequence[Any],
    axis_coordinates: Mapping[str, str],
    hoisted_names: Mapping[str, str],
    load_indices: Mapping[str, int],
) -> tuple[str, str]:
    """The row reduction's output loop, unrolled at generation time: its
    loads, which do not depend on the reduction, and its stores.

    Step ``s`` covers ``thread + s * threads``. Coordinates wrap modulo each
    axis, so the loads of a step past the end stay in bounds; only its store
    is guarded.
    """
    loads_by_id = {load.id: load for load in program.loads}
    output_axes = [
        domain.axis
        for domain in program.iteration_domains
        if domain.axis not in program.reduction_axes
    ]
    post_axes = {domain.axis for domain in post_domains}
    load_lines: list[str] = []
    store_lines: list[str] = []
    for step in range(steps):
        names = {
            axis: f"{name}_{step}" if axis in post_axes else name
            for axis, name in axis_coordinates.items()
        }
        index = f"post_index_{step}"
        load_lines.append(f"            {index} = thread + {step * threads}\n")
        load_lines.append(_row_major_lines(post_domains, names, index, "            "))
        step_names = {load_id: f"{name}_{step}" for load_id, name in hoisted_names.items()}
        for load_id, name in step_names.items():
            access = _load_access(
                loads_by_id[load_id], load_indices[load_id], program.loads, names
            ).code
            load_lines.append(f"            {name} = {access}\n")
        token = _HOISTED_LOADS.set(step_names)
        try:
            value = _emit_expression(program.post, load_indices, names, program.loads)
        finally:
            _HOISTED_LOADS.reset(token)
        coordinates = ", ".join(names[axis] for axis in output_axes)
        guard = (step + 1) * threads > post_count
        if guard:
            store_lines.append(f"            if {index} < {post_count}:\n")
            store_lines.append(f"                output[{coordinates}] = {value.code}\n")
        else:
            store_lines.append(f"            output[{coordinates}] = {value.code}\n")
    return "".join(load_lines), "".join(store_lines)


def emit_contraction_body(program: TensorProgram, config: BodyConfig) -> GeneratedContractionBody:
    _validate_contraction_body(program, config)

    threads = config.participants.participating_threads
    reduction_chunk = config.tiles.reduction_tile[0]
    output_domains = [
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    ]
    reduction_domain = next(
        domain for domain in program.iteration_domains if domain.axis in program.reduction_axes
    )
    axis_coordinates = {domain.axis: f"o{index}" for index, domain in enumerate(output_domains)}
    reduction_coordinate = f"r{program.reduction_axes.index(reduction_domain.axis)}"
    load_indices = {load.id: index for index, load in enumerate(program.loads)}

    accumulator = _emit_expression(program.init, load_indices, axis_coordinates, program.loads)
    combine = _emit_expression(
        program.combine,
        load_indices,
        {**axis_coordinates, reduction_domain.axis: reduction_coordinate},
        program.loads,
    )
    assert program.post is not None
    post = _emit_expression(program.post, load_indices, axis_coordinates, program.loads)

    coordinate_lines = _coordinate_lines(program.store.shape, program.store.strides)
    output_coordinates = ", ".join(axis_coordinates[domain.axis] for domain in output_domains)
    binding_type = ", ".join("cute.Tensor" for _ in range(len(program.loads) + 1))
    accumulator_type = _cutlass_type(program.accumulator_dtype or "")
    output_cutlass_type = _cutlass_type(program.store.dtype)
    source = f"""import cutlass
import cutlass.cute as cute


@cute.kernel
def run(
    work_iterator: cute.Tensor,
    tensor_bindings: tuple[{binding_type}],
    scratch,
    epilogue,
):
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    workers, _, _ = cute.arch.grid_dim()
    output = tensor_bindings[{len(program.loads)}]
    output_count = cute.size(output)
    for tile in cutlass.range(block, cute.size(work_iterator), workers):
        linear_index = work_iterator[tile] + thread
        if linear_index < output_count:
{coordinate_lines}            accumulator = {accumulator_type}({accumulator.code})
            for reduction_base in cutlass.range(0, {reduction_domain.size}, {reduction_chunk}):
                for reduction_offset in cutlass.range({reduction_chunk}):
                    reduction_index = reduction_base + reduction_offset
                    if reduction_index < {reduction_domain.size}:
                        {reduction_coordinate} = reduction_index
                        accumulator = {combine.code}
            stored_value = {output_cutlass_type}({post.code})
            output[{output_coordinates}] = stored_value
"""
    element_count = 1
    for size in program.store.shape:
        element_count *= size
    tile_count = (element_count + threads - 1) // threads
    return GeneratedContractionBody(
        source=source,
        threads_per_cta=threads,
        output_tile_elements=threads,
        reduction_chunk=reduction_chunk,
        tile_count=tile_count,
        work_step=threads,
    )


def _validate_map_body(program: TensorProgram, config: BodyConfig) -> None:
    validate_body_config(config)
    if program.family not in {"elementwise", "copy", "gather", "concat", "scatter"}:
        raise UnsupportedMapBody(
            f"map body generator supports elementwise, copy, gather, and scatter, not {program.family}"
        )
    if config.semantic.operation_family != program.family:
        raise UnsupportedMapBody("body config and tensor program families differ")
    if program.reduction_axes or program.init is not None or program.post is not None:
        raise UnsupportedMapBody("map body generator does not support reduction state")
    if program.accumulator_dtype is not None:
        raise UnsupportedMapBody("map body generator does not support an accumulator")

    threads = config.participants.participating_threads
    if threads <= 0:
        raise UnsupportedMapBody("map body requires participating threads")
    if config.tiles.cta_shape != (threads,) + (1,) * (len(program.iteration_domains) - 1):
        raise UnsupportedMapBody("map body requires a flat one-element-per-thread tile")
    if config.tiles.work_partition != "one output element per thread":
        raise UnsupportedMapBody("map body requires one output element per thread")
    if config.scratch.owner != "none" or config.scratch.size_bytes != 0:
        raise UnsupportedMapBody("map body does not use scratch")

    if any(size <= 0 for size in program.store.shape):
        raise UnsupportedMapBody("map body requires positive output extents")
    if any(stride < 0 for stride in program.store.strides):
        raise UnsupportedMapBody("negative output strides are not supported")

    if program.store.axes is not None:
        _validate_scatter_layouts(program, config)
    else:
        _validate_body_layouts(program, config, program.iteration_domains)


def _contiguous_domain_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    stride = 1
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    return tuple(reversed(strides))


def _validate_scatter_layouts(program: TensorProgram, config: BodyConfig) -> None:
    expected_input_ids = {load.value_id for load in program.loads}
    if set(config.layouts.inputs) != expected_input_ids:
        raise UnsupportedMapBody("scatter input layouts do not match tensor program loads")
    if set(config.layouts.outputs) != {program.store.value_id}:
        raise UnsupportedMapBody("scatter output layouts do not match tensor program store")
    target_shape = program.store.target_shape or program.store.shape
    output_layout = config.layouts.outputs[program.store.value_id]
    if (
        output_layout.strides != tuple(program.store.strides)
        or output_layout.dtype != program.store.dtype
        or output_layout.shape != tuple(target_shape)
    ):
        raise UnsupportedMapBody("scatter output layout does not match target tensor")


def _scatter_bounds_lines(
    store: Any, hoisted_names: Mapping[str, str], active_guard: str
) -> str:
    lines = ""
    target_shape = store.target_shape or store.shape
    for position, axis in enumerate(store.axes or ()):
        if not isinstance(axis, DataIndex):
            continue
        index = hoisted_names[axis.load_id]
        size = target_shape[position]
        lines += f"            trap_if(({active_guard}) and ({index} < 0 or {index} >= {size}))\n"
    return lines


def _validate_reduction_body(program: TensorProgram, config: BodyConfig) -> None:
    validate_body_config(config)
    # shortcut: one reduction axis and ordered addition or maximum only
    if program.family != "reduction":
        raise UnsupportedReductionBody(
            f"reduction body generator supports reduction, not {program.family}"
        )
    if config.semantic.operation_family != program.family:
        raise UnsupportedReductionBody("body config and tensor program families differ")
    if len(program.reduction_axes) != 1:
        raise UnsupportedReductionBody("reduction body generator supports one reduction axis")
    if program.init is None or program.post is None or program.accumulator_dtype is None:
        raise UnsupportedReductionBody("reduction body requires complete reduction state")
    operator_kind = _ordered_reduction_operator(program.combine)
    if operator_kind not in {"add", "maximum", "argmax"}:
        raise UnsupportedReductionBody(
            "reduction body generator supports ordered addition, maximum or argmax"
        )
    if operator_kind == "maximum" and program.accumulator_dtype != "torch.float32":
        raise UnsupportedReductionBody("maximum reduction requires a float32 accumulator")
    if operator_kind == "argmax":
        if program.accumulator_dtype != "torch.int64":
            raise UnsupportedReductionBody("argmax reduction requires an int64 accumulator")
        extent = next(
            domain.size
            for domain in program.iteration_domains
            if domain.axis in program.reduction_axes
        )
        if extent >= 2**31:
            raise UnsupportedReductionBody("argmax indices must fit the key's low 32 bits")
    if program.init.dtype != program.accumulator_dtype:
        raise UnsupportedReductionBody("initializer and accumulator dtypes differ")

    threads = config.participants.participating_threads
    warps = threads // 32
    if threads <= 0 or threads % 32:
        raise UnsupportedReductionBody("reduction body requires whole warps")
    if config.tiles.cta_shape != (threads,) + (1,) * (
        len(program.iteration_domains) - len(program.reduction_axes) - 1
    ):
        raise UnsupportedReductionBody("reduction body requires one CTA per output row")
    if config.tiles.work_partition != "one output row per CTA":
        raise UnsupportedReductionBody("reduction body requires one output row per CTA")
    if config.tiles.reduction_tile != (threads,):
        raise UnsupportedReductionBody("reduction body requires one reduction strip per thread")
    if config.scratch.owner != "cta" or config.scratch.size_bytes < warps * _dtype_bytes(
        program.accumulator_dtype
    ):
        raise UnsupportedReductionBody("reduction body lacks warp-partial scratch")

    output_domains = tuple(
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    )
    if not output_domains or any(domain.size <= 0 for domain in output_domains):
        raise UnsupportedReductionBody("reduction body requires a nonempty output row")
    if any(domain.size <= 0 for domain in program.iteration_domains):
        raise UnsupportedReductionBody("reduction body requires a nonempty reduction extent")
    if any(stride < 0 for stride in program.store.strides):
        raise UnsupportedReductionBody("negative output strides are not supported")

    _validate_body_layouts(program, config, output_domains)


def _validate_contraction_body(program: TensorProgram, config: BodyConfig) -> None:
    validate_body_config(config)
    if program.family != "contraction":
        raise UnsupportedContractionBody(
            f"contraction body generator supports contraction, not {program.family}"
        )
    if config.semantic.operation_family != program.family:
        raise UnsupportedContractionBody("body config and tensor program families differ")
    if len(program.reduction_axes) != 1:
        raise UnsupportedContractionBody("contraction body generator supports one reduction axis")
    if program.init is None or program.post is None or program.accumulator_dtype is None:
        raise UnsupportedContractionBody("contraction body requires complete reduction state")
    if not _is_add_reduction(program.combine):
        raise UnsupportedContractionBody(
            "contraction body generator supports ordered multiply-accumulate"
        )
    if program.init.dtype != program.accumulator_dtype:
        raise UnsupportedContractionBody("initializer and accumulator dtypes differ")

    threads = config.participants.participating_threads
    if threads <= 0:
        raise UnsupportedContractionBody("contraction body requires participating threads")
    output_domains = tuple(
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    )
    if config.tiles.cta_shape != (threads,) + (1,) * (len(output_domains) - 1):
        raise UnsupportedContractionBody(
            "contraction body requires a flat one-output-element-per-thread tile"
        )
    if config.tiles.work_partition != "one output element per thread":
        raise UnsupportedContractionBody("contraction body requires one output element per thread")
    if (
        not config.tiles.reduction_tile
        or config.tiles.reduction_tile[0] <= 0
        or len(config.tiles.reduction_tile) != 1
    ):
        raise UnsupportedContractionBody("contraction body requires one positive reduction chunk")
    if config.scratch.owner != "none" or config.scratch.size_bytes != 0:
        raise UnsupportedContractionBody("contraction body does not use scratch")

    if not program.store.shape or any(size <= 0 for size in program.store.shape):
        raise UnsupportedContractionBody(
            "contraction body requires a nonempty positive-rank output"
        )
    if any(domain.size <= 0 for domain in program.iteration_domains):
        raise UnsupportedContractionBody(
            "contraction body requires a nonempty positive reduction extent"
        )
    if any(stride < 0 for stride in program.store.strides):
        raise UnsupportedContractionBody("negative output strides are not supported")

    _validate_body_layouts(program, config, output_domains)


def _validate_body_layouts(
    program: TensorProgram,
    config: BodyConfig,
    output_domains: tuple,
) -> None:
    expected_input_ids = {load.value_id for load in program.loads}
    if set(config.layouts.inputs) != expected_input_ids:
        raise UnsupportedMapBody("body input layouts do not match tensor program loads")
    if set(config.layouts.outputs) != {program.store.value_id}:
        raise UnsupportedMapBody("body output layouts do not match tensor program store")

    output_layout = config.layouts.outputs[program.store.value_id]
    if (
        output_layout.axes != tuple(domain.axis for domain in output_domains)
        or output_layout.strides != tuple(program.store.strides)
        or output_layout.dtype != program.store.dtype
    ):
        raise UnsupportedMapBody("body output layout does not match tensor program")

    loads_by_value: dict[str, list[Any]] = {}
    for load in program.loads:
        loads_by_value.setdefault(load.value_id, []).append(load)
    for load in program.loads:
        layout = config.layouts.inputs[load.value_id]
        if layout.strides != tuple(load.strides) or layout.dtype != load.dtype:
            raise UnsupportedMapBody("body input layout does not match tensor program")
        primary_load = loads_by_value[load.value_id][0]
        if load is primary_load and layout.axes != primary_load.axes:
            raise UnsupportedMapBody("body input layout does not match tensor program")
        if any(
            other.source_shape != load.source_shape
            or other.strides != load.strides
            or other.dtype != load.dtype
            for other in loads_by_value[load.value_id]
        ):
            raise UnsupportedMapBody(
                "repeated loads of one value must share shape, strides, and dtype"
            )
        if any(stride < 0 for stride in load.strides):
            raise UnsupportedMapBody("negative input strides are not supported")


def _is_add_reduction(expression: ScalarExpression) -> bool:
    if not isinstance(expression, Binary) or expression.operator != "add":
        return False
    left = _expression_has_accumulator(expression.lhs)
    right = _expression_has_accumulator(expression.rhs)
    return left != right


def _ordered_reduction_operator(expression: ScalarExpression) -> str | None:
    if not isinstance(expression, Binary):
        return None
    left = _expression_has_accumulator(expression.lhs)
    right = _expression_has_accumulator(expression.rhs)
    return expression.operator if left != right else None


def _maximum_code(left: str, right: str) -> str:
    return f"cute.arch.fmax({left}, {right}, nan=True)"


def _constant_code(value: float | bool) -> str:
    if isinstance(value, float) and value == float("-inf"):
        return 'float("-inf")'
    return repr(value)


def _expression_has_accumulator(expression: ScalarExpression) -> bool:
    if isinstance(expression, Accumulator):
        return True
    if isinstance(expression, Binary):
        return _expression_has_accumulator(expression.lhs) or _expression_has_accumulator(
            expression.rhs
        )
    if isinstance(expression, Unary):
        return _expression_has_accumulator(expression.operand)
    if isinstance(expression, Cast):
        return _expression_has_accumulator(expression.operand)
    if isinstance(expression, Where):
        return any(
            _expression_has_accumulator(value)
            for value in (expression.condition, expression.true_value, expression.false_value)
        )
    return False


def _coordinate_lines(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    value: str = "linear_index",
) -> str:
    if len(shape) != len(strides):
        raise UnsupportedMapBody("output shape and strides do not match")
    lines: list[str] = []
    remainder = value
    axes = sorted(
        range(len(shape)),
        key=lambda index: (strides[index] == 0, strides[index], index),
    )
    for position, index in enumerate(axes):
        size = shape[index]
        coordinate = f"o{index}"
        lines.append(f"            {coordinate} = {remainder} % {size}\n")
        if position < len(axes) - 1:
            lines.append(f"            {remainder} = {remainder} // {size}\n")
    return "".join(lines)


def _emit_expression(
    expression: ScalarExpression,
    load_indices: Mapping[str, int],
    axis_coordinates: Mapping[str, str],
    loads: tuple,
) -> _TypedExpression:
    if isinstance(expression, Load):
        index = load_indices.get(expression.load_id)
        if index is None:
            raise UnsupportedMapBody(f"unknown load {expression.load_id}")
        load = next(candidate for candidate in loads if candidate.id == expression.load_id)
        hoisted = (_HOISTED_LOADS.get() or {}).get(expression.load_id)
        if hoisted is not None:
            return _TypedExpression(hoisted, load.dtype)
        return _load_access(load, index, loads, axis_coordinates)

    if isinstance(expression, Constant):
        return _TypedExpression(
            f"{_cutlass_type(expression.dtype)}({_constant_code(expression.value)})",
            expression.dtype,
        )
    if isinstance(expression, Accumulator):
        name = "accumulator" if expression.index == 0 else f"accumulator_{expression.index}"
        return _TypedExpression(name, expression.dtype)
    if isinstance(expression, AxisIndex):
        coordinate = axis_coordinates.get(expression.axis)
        if coordinate is None:
            raise UnsupportedMapBody(f"unknown axis {expression.axis}")
        return _cast_expression(_TypedExpression(coordinate, "torch.int64"), expression.dtype)
    if isinstance(expression, Unary):
        operand = _cast_expression(
            _emit_expression(expression.operand, load_indices, axis_coordinates, loads),
            expression.dtype,
        )
        return _TypedExpression(_unary_code(expression.operator, operand), expression.dtype)
    if isinstance(expression, Binary):
        left = _emit_expression(expression.lhs, load_indices, axis_coordinates, loads)
        right = _emit_expression(expression.rhs, load_indices, axis_coordinates, loads)
        if expression.operator in {"eq", "ne", "lt", "le", "gt", "ge"}:
            comparison_dtype = _comparison_dtype(left.dtype, right.dtype)
            left = _cast_expression(left, comparison_dtype)
            right = _cast_expression(right, comparison_dtype)
        else:
            left = _cast_expression(left, expression.dtype)
            right = _cast_expression(right, expression.dtype)
        if expression.operator == "pow":
            rhs_unwrapped = expression.rhs
            while isinstance(rhs_unwrapped, Cast):
                rhs_unwrapped = rhs_unwrapped.operand
            if isinstance(rhs_unwrapped, Constant) and rhs_unwrapped.value in (2, 2.0):
                if expression.dtype in _HALF_DTYPES:
                    left_f32 = _cast_expression(left, "torch.float32")
                    return _cast_expression(
                        _TypedExpression(f"({left_f32.code} * {left_f32.code})", "torch.float32"),
                        expression.dtype,
                    )
                code = f"({left.code} * {left.code})"
            else:
                code = f"cute.pow({left.code}, {right.code})"
        elif expression.operator == "maximum":
            code = _maximum_code(left.code, right.code)
        elif expression.operator == "minimum":
            code = f"cute.arch.fmin({left.code}, {right.code}, nan=True)"
        else:
            symbol = _BINARY_SYMBOLS.get(expression.operator)
            if symbol is None:
                raise UnsupportedMapBody(f"unsupported binary operator {expression.operator}")
            if expression.dtype in _HALF_DTYPES and expression.operator in _ARITHMETIC:
                # PyTorch computes half-precision arithmetic in float32 and
                # rounds each result. Doing the same keeps every source
                # rounding point when operations are fused, where native half
                # arithmetic could contract a multiply-add and skip one.
                left = _cast_expression(left, "torch.float32")
                right = _cast_expression(right, "torch.float32")
                return _cast_expression(
                    _TypedExpression(f"({left.code} {symbol} {right.code})", "torch.float32"),
                    expression.dtype,
                )
            code = f"({left.code} {symbol} {right.code})"
        return _TypedExpression(code, expression.dtype)
    if isinstance(expression, Where):
        condition = _emit_expression(expression.condition, load_indices, axis_coordinates, loads)
        condition = _cast_expression(condition, "torch.bool")
        true_value = _cast_expression(
            _emit_expression(expression.true_value, load_indices, axis_coordinates, loads),
            expression.dtype,
        )
        false_value = _cast_expression(
            _emit_expression(expression.false_value, load_indices, axis_coordinates, loads),
            expression.dtype,
        )
        # Parenthesized as a whole: a select nested in a larger expression
        # must not absorb its neighbours (`a if c else b * x`).
        return _TypedExpression(
            f"(({true_value.code}) if ({condition.code}) else ({false_value.code}))",
            expression.dtype,
        )
    if isinstance(expression, Cast):
        return _cast_expression(
            _emit_expression(expression.operand, load_indices, axis_coordinates, loads),
            expression.dtype,
        )
    raise UnsupportedMapBody(f"unsupported scalar expression {expression!r}")


def _gather_bounds_lines(load: Any, hoisted_names: Mapping[str, str]) -> str:
    # Out-of-range gathers trap inside the workload kernel, matching the
    # device-side assert of the eager source instead of a per-call host check.
    # The index is per lane, so the warp votes first (see trap_if).
    lines = ""
    for position, axis in enumerate(load.axes):
        if not isinstance(axis, DataIndex) or load.source_shape is None:
            continue
        index = hoisted_names[axis.load_id]
        size = load.source_shape[position]
        lines += f"            trap_if({index} < 0 or {index} >= {size})\n"
    return lines


def _load_access(
    load: Any,
    index: int,
    loads: tuple,
    axis_coordinates: Mapping[str, str],
) -> _TypedExpression:
    coordinates = []
    bounds = []
    for axis in load.axes:
        coordinate = _axis_code(axis, axis_coordinates, loads)
        coordinates.append(coordinate)
        if load.source_shape is not None and not isinstance(axis, DataIndex):
            size = load.source_shape[len(coordinates) - 1]
            bounds.append(f"0 <= ({coordinate}) < {size}")
    coordinate_code = ", ".join(coordinates) or "0"
    access = f"tensor_bindings[{index}][{coordinate_code}]"
    if bounds:
        zero = f"{_cutlass_type(load.dtype)}(0)"
        access = f"({access} if {' and '.join(bounds)} else {zero})"
    return _TypedExpression(access, load.dtype)


def binding_indices(loads: Sequence[Any]) -> dict[str, int]:
    """Each load's ``tensor_bindings`` index: loads of one value share the
    binding, in first-load order (``codegen`` binds a program's distinct
    input values in that order)."""
    values = tuple(dict.fromkeys(load.value_id for load in loads))
    return {load.id: values.index(load.value_id) for load in loads}


def _axis_code(axis: Any, axis_coordinates: Mapping[str, str], loads: tuple) -> str:
    if isinstance(axis, str):
        return axis_coordinates[axis]
    if isinstance(axis, int):
        return str(axis)
    if isinstance(axis, DataIndex):
        indices = binding_indices(loads)
        for candidate in loads:
            if candidate.id == axis.load_id:
                return _load_access(candidate, indices[candidate.id], loads, axis_coordinates).code
        raise UnsupportedMapBody(f"unknown data index {axis.load_id}")
    if isinstance(axis, ExprIndex):
        value = _emit_expression(axis.expr, binding_indices(loads), axis_coordinates, loads)
        return _cast_expression(value, "torch.int64").code
    if not isinstance(axis, AxisAffine):
        raise UnsupportedMapBody(f"unsupported indexed axis {axis!r}")
    code = str(axis.offset)
    for term in axis.terms:
        coordinate = axis_coordinates[term.axis]
        if term.divisor != 1:
            coordinate = f"({coordinate} // {term.divisor})"
        if term.modulus:
            coordinate = f"({coordinate} % {term.modulus})"
        if term.scale != 1:
            coordinate = f"({coordinate} * {term.scale})"
        code = f"{code} + {coordinate}"
    return f"({code})"


def _unary_code(operator: str, operand: _TypedExpression) -> str:
    if operator == "relu":
        zero = f"{_cutlass_type(operand.dtype)}(0)"
        return f"(({operand.code}) if (({operand.code}) > {zero}) else {zero})"
    if operator == "neg":
        return f"(-({operand.code}))"
    if operator == "logical_not":
        false = f"{_cutlass_type(operand.dtype)}(False)"
        return f"(({operand.code}) == {false})"
    function = _UNARY_FUNCTIONS.get(operator)
    if function is None:
        raise UnsupportedMapBody(f"unsupported unary operator {operator}")
    if operand.dtype in _HALF_DTYPES:
        # PyTorch's opmath: half-precision math runs in float32 and rounds once.
        widened = _cast_expression(operand, "torch.float32")
        return _cast_expression(
            _TypedExpression(_unary_function_code(function, widened), "torch.float32"),
            operand.dtype,
        ).code
    return _unary_function_code(function, operand)


_UNARY_FUNCTIONS = {
    "abs": "cute.abs",
    "sigmoid": "sigmoid",
    "reciprocal": "reciprocal",
    "tanh": "cute.tanh",
    "rsqrt": "cute.rsqrt",
    "sqrt": "cute.sqrt",
    "exp": "cute.exp",
    "exp2": "cute.math.exp2",
    "expm1": "cute.math.expm1",
    "log": "cute.math.log",
    "log1p": "cute.math.log1p",
    "log2": "cute.math.log2",
    "erf": "cute.math.erf",
    "floor": "cute.math.floor",
    "ceil": "cute.math.ceil",
    "trunc": "cute.math.trunc",
    "cos": "cute.cos",
    "sin": "cute.sin",
}


def _unary_function_code(function: str, operand: _TypedExpression) -> str:
    one = f"{_cutlass_type(operand.dtype)}(1.0)"
    if function == "sigmoid":
        return f"({one} / ({one} + cute.exp(-({operand.code}))))"
    if function == "reciprocal":
        return f"({one} / ({operand.code}))"
    return f"{function}({operand.code})"


def _cast_expression(value: _TypedExpression, dtype: str) -> _TypedExpression:
    cutlass_type = _cutlass_type(dtype)
    if value.dtype == dtype:
        return value
    return _TypedExpression(f"({value.code}).to({cutlass_type})", dtype)


def _cutlass_type(dtype: str) -> str:
    try:
        return _CUTLASS_TYPES[dtype]
    except KeyError as error:
        raise UnsupportedMapBody(f"unsupported dtype {dtype}") from error


def _comparison_dtype(left: str, right: str) -> str:
    if left == right:
        return left
    if _is_float(left) and _is_float(right):
        if {left, right} == {"torch.float16", "torch.bfloat16"}:
            return "torch.float32"
        return _larger_float(left, right)
    if _is_float(left):
        return left
    if _is_float(right):
        return right
    if left == "torch.bool":
        return right
    if right == "torch.bool":
        return left
    return _larger_integer(left, right)


def _is_float(dtype: str) -> bool:
    return dtype in {
        "torch.float16",
        "torch.bfloat16",
        "torch.float32",
        "torch.float64",
    }


def _float_rank(dtype: str) -> int:
    return ["torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"].index(dtype)


def _integer_rank(dtype: str) -> int:
    return ["torch.bool", "torch.int8", "torch.int16", "torch.int32", "torch.int64"].index(dtype)


def _larger_float(left: str, right: str) -> str:
    return left if _float_rank(left) > _float_rank(right) else right


def _larger_integer(left: str, right: str) -> str:
    return left if _integer_rank(left) > _integer_rank(right) else right


def _dtype_bytes(dtype: str) -> int:
    try:
        return DTYPE_BYTES[dtype]
    except KeyError as error:
        raise UnsupportedReductionBody(f"unsupported dtype {dtype}") from error


# Program families whose generated bodies cost a few rounds of dependent
# memory latency per tile or reduced row (single_cta_rounds).
_LATENCY_ROUND_FAMILIES = frozenset({"elementwise", "copy", "reduction", "gather", "concat"})


class GenericBodyProvider:
    provider_name = "generic"

    def describe_work(self, program: TensorProgram, config: BodyConfig, ctx: Any) -> Any:
        """Latency-bound work: one CTA's rounds for a map or reduction, else
        one round per item."""
        from ..catalog import generic_phase_work

        rounds = (
            single_cta_rounds(program, ctx.threads_per_worker)
            if program.family in _LATENCY_ROUND_FAMILIES
            else ctx.items
        )
        return generic_phase_work(program, config, ctx, rounds=rounds)

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        if not policy.allow_generic:
            return CandidateSet(
                (), (ProviderRejection(self.provider_name, "generic providers disabled"),)
            )
        if not region.tensor_programs:
            return CandidateSet(
                (),
                (ProviderRejection(self.provider_name, "region has no tensor program"),),
            )
        if len(region.tensor_programs) != 1:
            return CandidateSet(
                (),
                (
                    ProviderRejection(
                        self.provider_name, "multi-program regions are not supported yet"
                    ),
                ),
            )

        program = region.tensor_programs[0]
        family = program.family
        if family == "view":
            return CandidateSet(
                (),
                (ProviderRejection(self.provider_name, "aliasing view needs no device body"),),
            )
        if isinstance(region.semantics, GemmEpilogue):
            # The fused region only pays off in a tuned GEMM body; without one
            # the planner keeps the unfused GEMM and its consumers.
            return CandidateSet(
                (),
                (
                    ProviderRejection(
                        self.provider_name, "GEMM epilogue fusion needs a tuned GEMM body"
                    ),
                ),
            )
        if family not in {
            "elementwise",
            "copy",
            "gather",
            "concat",
            "scatter",
            "reduction",
            "contraction",
        }:
            return CandidateSet(
                (),
                (ProviderRejection(self.provider_name, f"unsupported program family {family}"),),
            )

        return CandidateSet((generic_config(region, program),), ())

    def emit(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        wait_block: int | None = None,
        publish_tile: bool = False,
    ) -> GeneratedMapBody | GeneratedReductionBody | GeneratedContractionBody:
        if program.family in {"elementwise", "copy", "gather", "concat", "scatter"}:
            return emit_map_body(program, config)
        if program.family == "reduction":
            return emit_reduction_body(
                program, config, workers=workers, wait_block=wait_block, publish_tile=publish_tile
            )
        if program.family == "contraction":
            return emit_contraction_body(program, config)
        raise UnsupportedMapBody(f"no generic body emits {program.family} programs")

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig:
        participants = widened_participants(config, threads)
        output_domains = tuple(
            domain
            for domain in program.iteration_domains
            if domain.axis not in program.reduction_axes
        )
        cta_shape = (threads,) + (1,) * max(len(output_domains) - 1, 0)
        if program.family in {"elementwise", "copy", "gather", "concat", "scatter", "contraction"}:
            return replace(
                config, participants=participants, tiles=replace(config.tiles, cta_shape=cta_shape)
            )
        if program.family == "reduction":
            accumulator_size = DTYPE_BYTES[program.accumulator_dtype or ""]
            return replace(
                config,
                participants=participants,
                tiles=replace(config.tiles, cta_shape=cta_shape, reduction_tile=(threads,)),
                scratch=replace(
                    config.scratch,
                    size_bytes=max(config.scratch.size_bytes, (threads // 32) * accumulator_size),
                ),
            )
        raise UnsupportedMapBody(f"cannot widen generic {program.family} bodies")


def generic_config(region: Region, program: Any) -> BodyConfig:
    """The generic body contract for ``program``; tuned providers that run a
    generic-shaped body start from it."""
    output_axes = tuple(
        domain.axis
        for domain in program.iteration_domains
        if domain.axis not in program.reduction_axes
    )
    is_reduction = program.family == "reduction"
    is_contraction = program.family == "contraction"
    is_fused_chain = isinstance(region.semantics, ScalarChain)
    threads = 128
    warp_count = threads // 32
    scratch_bytes = warp_count * DTYPE_BYTES[program.accumulator_dtype] if is_reduction else 0
    barriers = ("cta_reduction",) if is_reduction else ()
    cta_shape = (128,) + (1,) * max(len(output_axes) - 1, 0)
    completion = CompletionContract(
        outputs_ready="assigned output elements are stored when run returns",
        scratch_reusable="scratch is reusable after the CTA reduction barrier"
        if is_reduction
        else "scratch is reusable when run returns",
        register_fragments="none",
    )
    evidence = (
        ResourceEvidence(
            measured=False,
            source="generated CuTe reduction; composition informed by Mirage primitive-body and Hopper norm tasks",
            revision="mirage@f9eb70c254acefc9f3667b2a973d0dcf25471fce; task-07",
            resources={"threads": threads, "shared_bytes": scratch_bytes},
            measurements={},
        )
        if is_reduction
        else ResourceEvidence(
            measured=False,
            source=(
                "generated CuTe indexed contraction; accumulation and epilogue "
                "structure informed by Mirage forloop-accum and threadblock epilogues"
            ),
            revision="mirage@f9eb70c254acefc9f3667b2a973d0dcf25471fce; task-08",
            resources={
                "threads": threads,
                "shared_bytes": scratch_bytes,
                "reduction_chunk": 32,
            },
            measurements={},
        )
        if is_contraction
        else ResourceEvidence(
            measured=False,
            source="generated baseline contract",
            revision="task-05",
            resources={"threads": threads, "shared_bytes": scratch_bytes},
            measurements=(
                {"fusion_saved_bytes": region.semantics.saved_bytes} if is_fused_chain else {}
            ),
        )
    )
    row_sync = SyncContract()
    if (
        is_reduction
        and len(output_axes) >= 2
        and len(program.reduction_axes) == 1
        and len(program.store.shape) >= 2
        and program.store.shape[-1] % 64 == 0
        and _ordered_reduction_operator(program.combine) != "argmax"
    ):
        reduced_axes = _expression_axes(program.combine, program.loads)
        if reduced_axes is not None:
            reduced_axes |= _expression_axes(program.init, program.loads) or set()
        if reduced_axes is not None and output_axes[-1] not in reduced_axes:
            row_sync = SyncContract(
                publish_block_elements=64,
                supports_counted_wait=True,
                wait_mechanism="self",
                supports_dual_count=True,
            )
    return BodyConfig(
        provider=GenericBodyProvider.provider_name,
        name=f"generic_{program.family}_fused" if is_fused_chain else f"generic_{program.family}",
        semantic=SemanticContract(
            operation_family=program.family,
            source_op_ids=region.source_op_ids,
            numerical_policy="source_semantics",
            expression_hooks=("vector_chain",) if is_fused_chain else (),
            access_effects=access_effects(program),
        ),
        layouts=_layouts(program),
        tiles=TileContract(
            cta_shape=cta_shape,
            cluster_shape=(1,) * len(cta_shape),
            work_partition=(
                "one output row per CTA" if is_reduction else "one output element per thread"
            ),
            mma_family=None,
            reduction_tile=(threads,) if is_reduction else (32,) if is_contraction else (),
        ),
        participants=ParticipantContract(
            participating_threads=threads,
            waiting_threads=threads,
            warp_roles=("worker",) * (threads // 32),
            registers_per_thread=32,
        ),
        pipeline=PipelineContract(
            stage_count=1,
            barriers=barriers,
            async_operations=(),
            drain_rule="no asynchronous pipeline to drain",
        ),
        scratch=ScratchContract(
            owner="cta" if is_reduction else "none",
            size_bytes=scratch_bytes,
            alignment_bytes=16,
        ),
        completion=completion,
        evidence=evidence,
        sync=row_sync,
        # Every CTA can run a small map or reduction by itself, so the
        # schedule may fold it into the next interval
        # (schedule._fold_small_intervals decides which families and sizes).
        recompute=RecomputeContract(
            allow_worker_recompute=True, elements_per_thread=MAP_ELEMENTS_PER_THREAD
        ),
        # With MEGABAKE_ADD_RESIDUAL=1 a contraction's pure residual add
        # shares the residual's storage: each thread reads its output
        # element's residual before it stores the same element.
        memory=MemoryContract(
            inplace_output_accumulation=(
                is_contraction and os.environ.get("MEGABAKE_ADD_RESIDUAL") == "1"
            )
        ),
    )


def _layouts(program: Any, alignment_bytes: int | None = None) -> LayoutContract:
    domain_sizes = {domain.axis: domain.size for domain in program.iteration_domains}
    inputs: dict[str, TensorLayout] = {}
    for load in program.loads:
        if load.value_id in inputs:
            continue
        inputs[load.value_id] = TensorLayout(
            dtype=load.dtype,
            axes=tuple(load.axes),
            strides=tuple(load.strides),
            alignment_bytes=alignment_bytes or DTYPE_BYTES[load.dtype],
            shape=(
                tuple(load.source_shape)
                if load.source_shape is not None
                else tuple(1 if isinstance(axis, int) else domain_sizes[axis] for axis in load.axes)
            ),
        )
    store = program.store
    output_axes = tuple(
        domain.axis
        for domain in program.iteration_domains
        if domain.axis not in program.reduction_axes
    )
    store_axes = tuple(store.axes) if store.axes is not None else output_axes
    store_shape = tuple(store.target_shape) if store.target_shape is not None else tuple(store.shape)
    outputs = {
        store.value_id: TensorLayout(
            dtype=store.dtype,
            axes=store_axes,
            strides=tuple(store.strides),
            alignment_bytes=alignment_bytes or DTYPE_BYTES[store.dtype],
            shape=store_shape,
        )
    }
    return LayoutContract(inputs, outputs)
