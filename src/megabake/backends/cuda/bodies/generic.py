"""Cross-architecture generic CuTe DSL body provider (maps, reductions, contractions).

Implements ``GenericBodyProvider`` with ``plan_body(...) -> BodyPlan`` as the
single source of truth consumed identically by planning/costing and emission.
Preserves all fast paths: 128-bit vectorized maps, single-read vectorized row
reductions (RMSNorm/LayerNorm/softmax), coalesced 2D outer-axis reductions,
128-bit vectorized and split-CTA Int64 argmax, scatters, gathers, and baseline
contractions.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import Any

from ....affine import contiguous_strides
from ....graph import DTYPE_BYTES, Region
from ....ir import (
    AxisAffine,
    Binary,
    DataIndex,
    ExprIndex,
    IndexedLoad,
    IterationDomain,
    ScalarExpression,
    TensorProgram,
    expr_has_accumulator,
    expr_load_ids,
    expression_referenced_axes,
    reduced_row_axes,
)
from ....ops.elementwise import ScalarChain
from ....ops.gemm import GemmEpilogue
from ....schedule import worker_rounds
from ...interface import (
    BodyConfig,
    BodyPlan,
    CandidateSet,
    LayoutContract,
    MemoryContract,
    ParticipantContract,
    PipelineContract,
    ProviderRejection,
    RecomputeContract,
    ResourceEvidence,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    TensorLayout,
    TileContract,
    validate_body_config,
)
from ..interface import TargetFacts, widened_participants
from ..runtime.primitives import format_jit_body
from .expr_emit import (
    DEFAULT_UNROLL_ITERATIONS,
    TypedExpression,
    UnsupportedExpression,
    cast_expression,
    contains_axis_index,
    coordinate_lines,
    cutlass_dtype,
    dtype_bytes,
    emit_axis_expr,
    emit_expression,
    emit_load_access,
    emit_load_offset,
    gather_bounds_lines,
    is_add_reduction,
    ordered_reduction_operator,
    row_major_lines,
    scatter_bounds_lines,
    strided_range,
)
from .vector_emit import (
    ARGMAX_NEG_INF_KEY,
    alignment_bool_init,
    alignment_mask_init,
    emit_argmax_key_update,
    emit_cta_max_reduce_lines,
    emit_cta_reduce,
    emit_split_argmax_merge,
    emit_split_argmax_store_partial,
    gmem_vec_offset_tensor,
    unpack_argmax_index_expr,
)
from .writer import CodeWriter

# Elements each thread of a scalar map body covers per tile.
MAP_ELEMENTS_PER_THREAD = 4

# Program families whose generated bodies cost a few rounds of dependent
# memory latency per tile or reduced row (single_cta_rounds).
_LATENCY_ROUND_FAMILIES = frozenset({"elementwise", "copy", "reduction", "gather", "concat"})
_MAP_FAMILIES = frozenset({"elementwise", "copy", "gather", "concat", "scatter"})
_SUPPORTED_FAMILIES = _MAP_FAMILIES | frozenset({"reduction", "contraction"})

UnsupportedMapBody = UnsupportedExpression
UnsupportedReductionBody = UnsupportedExpression
UnsupportedContractionBody = UnsupportedExpression


@dataclass(frozen=True)
class GeneratedGenericBody:
    """Device-callable generic CuTe DSL body implementing ``GeneratedBody``."""

    source: str
    threads_per_worker: int = 128
    tile_count: int = 1
    work_step: int = 1
    scratch_elements: int = 0
    phase_floats: int = 0
    phase_counters: int = 0


# --------------------------------------------------------------------------
# Single-source-of-truth planning dataclasses (shared by plan_body & emit)


@dataclass(frozen=True)
class _VectorMapPlan:
    vec: int
    inner_axis: str
    inner_size: int
    total_vecs: int
    tile_vecs: int
    tile_elements: int
    tile_count: int
    vec_loads: frozenset[str]
    bcast_loads: frozenset[str]


@dataclass(frozen=True)
class _MapPlan:
    vectorized: _VectorMapPlan | None
    tile_elements: int
    tile_count: int


@dataclass(frozen=True)
class _ArgmaxVectorPlan:
    vec: int
    scalar_loads: tuple[IndexedLoad, ...]
    vector_groups: tuple[IndexedLoad, ...]
    load_to_group: Mapping[str, int]


@dataclass(frozen=True)
class _ArgmaxPlan:
    compared: ScalarExpression
    output_domains: tuple[IterationDomain, ...]
    reduction_domain: IterationDomain
    output_count: int
    vec_plan: _ArgmaxVectorPlan | None
    splits: int
    chunk_size: int
    tile_count: int
    scratch_elements: int
    phase_floats: int
    phase_counters: int


@dataclass(frozen=True)
class _ReductionPlan:
    operator: str
    output_domains: tuple[IterationDomain, ...]
    reduction_domain: IterationDomain
    row_domains: tuple[IterationDomain, ...]
    post_domains: tuple[IterationDomain, ...]
    outer_tile_v: int | None
    argmax: _ArgmaxPlan | None
    tile_count: int
    scratch_elements: int
    phase_floats: int
    phase_counters: int


@dataclass(frozen=True)
class _ContractionPlan:
    reduction_chunk: int
    tile_count: int


# --------------------------------------------------------------------------
# Single-source-of-truth planning helpers


def _plan_vectorized_map(program: TensorProgram, threads: int) -> _VectorMapPlan | None:
    """Determine whether ``program`` qualifies for the 128-bit vectorized map fast path."""
    if program.store.axes is not None or not program.iteration_domains:
        return None
    if program.store.dtype not in DTYPE_BYTES or program.store.dtype == "torch.bool":
        return None
    out_bytes = DTYPE_BYTES[program.store.dtype]
    if out_bytes not in (2, 4):
        return None
    domain_shape = tuple(domain.size for domain in program.iteration_domains)
    domain_axes = tuple(domain.axis for domain in program.iteration_domains)
    out_strides = program.store.strides
    if len(out_strides) != len(domain_shape) or out_strides[-1] != 1:
        return None
    inner_axis = domain_axes[-1]
    inner_size = domain_shape[-1]

    vec_loads: set[str] = set()
    bcast_loads: set[str] = set()
    max_vec = 16 // out_bytes
    for load in program.loads:
        if load.strides is None or len(load.axes) != len(load.strides):
            return None
        if any(isinstance(ax, (DataIndex, ExprIndex)) for ax in load.axes):
            return None
        inner_positions: list[int] = []
        for pos, ax in enumerate(load.axes):
            if ax == inner_axis:
                inner_positions.append(pos)
            elif isinstance(ax, AxisAffine) and any(t.axis == inner_axis for t in ax.terms):
                return None
        if not inner_positions:
            bcast_loads.add(load.id)
            continue
        if len(inner_positions) != 1 or load.strides[inner_positions[0]] != 1:
            return None
        if load.dtype not in DTYPE_BYTES or load.dtype == "torch.bool":
            return None
        in_bytes = DTYPE_BYTES[load.dtype]
        if in_bytes not in (2, 4):
            return None
        max_vec = min(max_vec, 16 // in_bytes)
        vec_loads.add(load.id)

    vec = max_vec
    if vec < 4 or inner_size % vec != 0 or any(st % vec != 0 for st in out_strides[:-1]):
        return None
    for load in program.loads:
        if load.id not in vec_loads:
            continue
        for ax, st in zip(load.axes, load.strides, strict=True):
            if ax == inner_axis:
                continue
            if isinstance(ax, int):
                if (ax * st) % vec != 0:
                    return None
            elif st % vec != 0:
                return None

    total_vecs = prod(domain_shape) // vec
    if total_vecs < 32:
        return None
    tile_vecs = threads
    tile_elements = tile_vecs * vec
    tile_count = (total_vecs + tile_vecs - 1) // tile_vecs
    return _VectorMapPlan(
        vec=vec,
        inner_axis=inner_axis,
        inner_size=inner_size,
        total_vecs=total_vecs,
        tile_vecs=tile_vecs,
        tile_elements=tile_elements,
        tile_count=tile_count,
        vec_loads=frozenset(vec_loads),
        bcast_loads=frozenset(bcast_loads),
    )


def _plan_map(program: TensorProgram, threads: int) -> _MapPlan:
    vec_plan = _plan_vectorized_map(program, threads)
    if vec_plan is not None:
        return _MapPlan(
            vectorized=vec_plan,
            tile_elements=vec_plan.tile_elements,
            tile_count=vec_plan.tile_count,
        )
    domain_shape = tuple(domain.size for domain in program.iteration_domains) or (1,)
    element_count = prod(domain_shape)
    tile_elements = threads * MAP_ELEMENTS_PER_THREAD
    tile_count = (element_count + tile_elements - 1) // tile_elements
    return _MapPlan(vectorized=None, tile_elements=tile_elements, tile_count=tile_count)


def _analyze_vectorized_argmax(
    program: TensorProgram,
    compared: ScalarExpression,
    output_domains: Sequence[IterationDomain],
    reduction_domain: IterationDomain,
) -> _ArgmaxVectorPlan | None:
    """Analyze whether argmax's compared expression qualifies for 128-bit vector loads."""
    if contains_axis_index(compared):
        return None
    used_loads = expr_load_ids(compared)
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
    if width < vec or width % vec != 0:
        return None
    return _ArgmaxVectorPlan(
        vec=vec,
        scalar_loads=tuple(scalar_loads),
        vector_groups=tuple(vector_groups),
        load_to_group=load_to_group,
    )


def _plan_argmax(
    program: TensorProgram,
    threads: int,
    output_domains: tuple[IterationDomain, ...],
    reduction_domain: IterationDomain,
    *,
    workers: int | None = None,
) -> _ArgmaxPlan:
    """Single canonical argmax tiling/split plan (fixes Accumulator wrapping bug)."""
    assert isinstance(program.combine, Binary)
    compared = (
        program.combine.rhs
        if expr_has_accumulator(program.combine.lhs)
        else program.combine.lhs
    )
    warps = threads // 32
    output_count = prod(program.store.shape) if program.store.shape else 1
    vec_plan = _analyze_vectorized_argmax(program, compared, output_domains, reduction_domain)
    vec_width = vec_plan.vec if vec_plan is not None else 1
    min_split_elems = max(256, threads * vec_width)
    splits = 1
    if workers is not None and reduction_domain.size >= 4096 and output_count < workers:
        splits = min(workers // output_count, -(-reduction_domain.size // min_split_elems))
    if splits > 1 and vec_width > 1:
        chunk_size = -(-reduction_domain.size // (splits * vec_width)) * vec_width
        splits = -(-reduction_domain.size // chunk_size)
    else:
        chunk_size = -(-reduction_domain.size // splits)
    if vec_plan is not None and chunk_size % vec_plan.vec != 0:
        vec_plan = None
    if splits > 1:
        return _ArgmaxPlan(
            compared=compared,
            output_domains=output_domains,
            reduction_domain=reduction_domain,
            output_count=output_count,
            vec_plan=vec_plan,
            splits=splits,
            chunk_size=chunk_size,
            tile_count=output_count * splits,
            scratch_elements=warps + 1,
            phase_floats=output_count * splits * 2,
            phase_counters=output_count,
        )
    return _ArgmaxPlan(
        compared=compared,
        output_domains=output_domains,
        reduction_domain=reduction_domain,
        output_count=output_count,
        vec_plan=vec_plan,
        splits=1,
        chunk_size=chunk_size,
        tile_count=output_count,
        scratch_elements=warps,
        phase_floats=0,
        phase_counters=0,
    )


def _outer_reduction_tile_v(
    program: TensorProgram,
    threads: int,
    *,
    workers: int | None = None,
) -> int | None:
    """Coalesced 2D tile width along the contiguous trailing output axis for a
    non-innermost reduction (e.g. ``sum(S * k, dim=-2)`` on ``[B, H, K, V]``)."""
    if (
        program.family != "reduction"
        or program.store.axes is not None
        or len(program.reduction_axes) != 1
        or threads < 32
        or threads % 32 != 0
    ):
        return None
    reduction_operator = ordered_reduction_operator(program.combine)
    if reduction_operator not in {"add", "maximum"}:
        return None
    output_domains = [
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    ]
    if not output_domains:
        return None
    reduced_axes = expression_referenced_axes(program.combine, program.loads)
    if reduced_axes is not None:
        reduced_axes |= expression_referenced_axes(program.init, program.loads) or set()
    if any(
        domain.size > 1 and reduced_axes is not None and domain.axis not in reduced_axes
        for domain in output_domains
    ):
        return None
    v_domain = output_domains[-1]
    v_axis = v_domain.axis
    v_size = v_domain.size
    if v_size < 16 or not program.store.strides or program.store.strides[-1] != 1:
        return None
    reduce_axis = program.reduction_axes[0]
    combine_loads = expr_load_ids(program.combine)
    has_coalesced_outer_load = any(
        load.id in combine_loads
        and len(load.axes) >= 2
        and load.axes[-1] == v_axis
        and load.strides[-1] == 1
        and reduce_axis in load.axes[:-1]
        for load in program.loads
    )
    if not has_coalesced_outer_load:
        return None
    outer_rows = prod(domain.size for domain in output_domains[:-1])
    tiles_32 = outer_rows * -(-v_size // 32)
    tiles_16 = outer_rows * -(-v_size // 16)
    target_workers = workers or 64
    if v_size >= 32 and (tiles_32 >= target_workers or tiles_16 == tiles_32):
        return 32
    return 16


def _plan_reduction(
    program: TensorProgram, threads: int, *, workers: int | None = None
) -> _ReductionPlan:
    warps = threads // 32
    output_domains = tuple(
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    )
    reduction_domain = next(
        domain for domain in program.iteration_domains if domain.axis in program.reduction_axes
    )
    operator = ordered_reduction_operator(program.combine) or ""
    if operator == "argmax":
        amax = _plan_argmax(program, threads, output_domains, reduction_domain, workers=workers)
        return _ReductionPlan(
            operator=operator,
            output_domains=output_domains,
            reduction_domain=reduction_domain,
            row_domains=output_domains,
            post_domains=(),
            outer_tile_v=None,
            argmax=amax,
            tile_count=amax.tile_count,
            scratch_elements=amax.scratch_elements,
            phase_floats=amax.phase_floats,
            phase_counters=amax.phase_counters,
        )

    reduced_axes = expression_referenced_axes(program.combine, program.loads)
    if reduced_axes is not None:
        reduced_axes |= expression_referenced_axes(program.init, program.loads) or set()
    row_domains = tuple(
        domain
        for domain in output_domains
        if domain.size == 1 or reduced_axes is None or domain.axis in reduced_axes
    )
    post_domains = tuple(domain for domain in output_domains if domain not in row_domains)
    if post_domains:
        tile_count = prod(domain.size for domain in row_domains) if row_domains else 1
        return _ReductionPlan(
            operator=operator,
            output_domains=output_domains,
            reduction_domain=reduction_domain,
            row_domains=row_domains,
            post_domains=post_domains,
            outer_tile_v=None,
            argmax=None,
            tile_count=tile_count,
            scratch_elements=warps,
            phase_floats=0,
            phase_counters=0,
        )

    outer_tile_v = _outer_reduction_tile_v(program, threads, workers=workers)
    if outer_tile_v is not None:
        outer_rows = prod(domain.size for domain in output_domains[:-1])
        v_size = output_domains[-1].size
        tile_count = outer_rows * -(-v_size // outer_tile_v)
        return _ReductionPlan(
            operator=operator,
            output_domains=output_domains,
            reduction_domain=reduction_domain,
            row_domains=output_domains,
            post_domains=(),
            outer_tile_v=outer_tile_v,
            argmax=None,
            tile_count=tile_count,
            scratch_elements=threads,
            phase_floats=0,
            phase_counters=0,
        )

    output_count = prod(program.store.shape) if program.store.shape else 1
    return _ReductionPlan(
        operator=operator,
        output_domains=output_domains,
        reduction_domain=reduction_domain,
        row_domains=output_domains,
        post_domains=(),
        outer_tile_v=None,
        argmax=None,
        tile_count=output_count,
        scratch_elements=warps,
        phase_floats=0,
        phase_counters=0,
    )


def plan_generic_body(
    program: TensorProgram,
    config: BodyConfig,
    *,
    workers: int | None = None,
) -> BodyPlan:
    """Single source of truth for generic body tiling, work_step, and scratch bytes."""
    threads = config.participants.participating_threads
    family = program.family
    if family in _MAP_FAMILIES:
        map_plan = _plan_map(program, threads)
        return BodyPlan(
            tile_count=map_plan.tile_count,
            threads_per_worker=threads,
            scratch_bytes=0,
            work_step=map_plan.tile_elements,
            details=map_plan,
        )
    if family == "reduction":
        red_plan = _plan_reduction(program, threads, workers=workers)
        acc_bytes = DTYPE_BYTES.get(program.accumulator_dtype or "", 4)
        return BodyPlan(
            tile_count=red_plan.tile_count,
            threads_per_worker=threads,
            scratch_bytes=red_plan.scratch_elements * acc_bytes,
            work_step=1,
            details=red_plan,
        )
    if family == "contraction":
        element_count = prod(program.store.shape) if program.store.shape else 1
        tile_count = (element_count + threads - 1) // threads
        chunk = config.tiles.reduction_tile[0] if config.tiles.reduction_tile else 32
        return BodyPlan(
            tile_count=tile_count,
            threads_per_worker=threads,
            scratch_bytes=0,
            work_step=threads,
            details=_ContractionPlan(reduction_chunk=chunk, tile_count=tile_count),
        )
    raise UnsupportedMapBody(f"no generic body plans {family} programs")


# --------------------------------------------------------------------------
# Map emitters


def _emit_vectorized_map_body(
    program: TensorProgram,
    threads: int,
    vec_plan: _VectorMapPlan,
    input_value_ids: tuple[str, ...],
    load_indices: Mapping[str, int],
) -> GeneratedGenericBody:
    """Emit a 128-bit vectorized map body with runtime pointer-alignment fallback."""
    vec = vec_plan.vec
    inner_axis = vec_plan.inner_axis
    inner_size = vec_plan.inner_size
    inner_vecs = inner_size // vec
    domain_shape = tuple(domain.size for domain in program.iteration_domains)
    domain_axes = tuple(domain.axis for domain in program.iteration_domains)
    out_strides = program.store.strides
    out_bytes = DTYPE_BYTES[program.store.dtype]
    out_ct = cutlass_dtype(program.store.dtype)
    out_align = min(16, vec * out_bytes)

    axis_coords = {ax: f"o{i}" for i, ax in enumerate(domain_axes)}
    outer_shape = domain_shape[:-1]
    outer_axes = domain_axes[:-1]
    coord_lines = (
        f"            _rem = v_idx\n"
        f"            {axis_coords[inner_axis]}_v0 = (_rem % {inner_vecs}) * {vec}\n"
        f"            _rem = _rem // {inner_vecs}\n"
    )
    for i in range(len(outer_axes) - 1, -1, -1):
        ax = outer_axes[i]
        sz = outer_shape[i]
        if i == 0:
            coord_lines += f"            {axis_coords[ax]} = _rem\n"
        else:
            coord_lines += (
                f"            {axis_coords[ax]} = _rem % {sz}\n"
                f"            _rem = _rem // {sz}\n"
            )

    base_coords = {**axis_coords, inner_axis: f"{axis_coords[inner_axis]}_v0"}
    out_off = emit_load_offset(domain_axes, out_strides, base_coords)

    align_checks: list[tuple[str, int]] = [("output.iterator.toint()", out_align)]
    seen_vec_bindings: set[tuple[int, int]] = set()
    for load in program.loads:
        if load.id in vec_plan.vec_loads:
            b_idx = load_indices[load.id]
            in_align = min(16, vec * DTYPE_BYTES[load.dtype])
            if (b_idx, in_align) not in seen_vec_bindings:
                seen_vec_bindings.add((b_idx, in_align))
                align_checks.append((f"tensor_bindings[{b_idx}].iterator.toint()", in_align))

    vec_load_lines = ""
    vec_names: dict[str, str] = {}
    bcast_names: dict[str, str] = {}
    for l_idx, load in enumerate(program.loads):
        if load.id in vec_plan.bcast_loads:
            bname = f"_bcast_{l_idx}"
            bcast_names[load.id] = bname
            access = emit_load_access(
                load, load_indices[load.id], program.loads, base_coords
            ).code
            vec_load_lines += f"            {bname} = {access}\n"
        else:
            vname = f"_vload_{l_idx}"
            vec_names[load.id] = vname
            b_idx = load_indices[load.id]
            in_ct = cutlass_dtype(load.dtype)
            in_align = min(16, vec * DTYPE_BYTES[load.dtype])
            ld_off = emit_load_offset(load.axes, load.strides, base_coords)
            tensor_expr = gmem_vec_offset_tensor(
                in_ct, f"tensor_bindings[{b_idx}].iterator", ld_off, vec, align_bytes=in_align
            )
            vec_load_lines += f"            {vname} = {tensor_expr}.load()\n"

    vec_compute_lines = ""
    for k in range(vec):
        lane_coords = {**axis_coords, inner_axis: f"({axis_coords[inner_axis]}_v0 + {k})"}
        load_exprs = {
            **{lid: f"{vn}[{k}]" for lid, vn in vec_names.items()},
            **bcast_names,
        }
        val = cast_expression(
            emit_expression(
                program.combine,
                load_indices,
                lane_coords,
                program.loads,
                load_exprs=load_exprs,
            ),
            program.store.dtype,
        )
        vec_compute_lines += f"            _out_v[{k}] = {val.code}\n"

    vec_store_line = (
        f"            "
        f"{gmem_vec_offset_tensor(out_ct, 'output.iterator', out_off, vec, align_bytes=out_align)}"
        ".store(_out_v.load())\n"
    )

    scalar_lines = ""
    for k in range(vec):
        lane_coords = {**axis_coords, inner_axis: f"({axis_coords[inner_axis]}_v0 + {k})"}
        hoisted_s: dict[str, str] = {}
        for l_idx, load in enumerate(program.loads):
            sname = f"_sl_{l_idx}_{k}"
            hoisted_s[load.id] = sname
            access = emit_load_access(
                load, load_indices[load.id], program.loads, lane_coords
            ).code
            scalar_lines += f"            {sname} = {access}\n"
        val = cast_expression(
            emit_expression(
                program.combine,
                load_indices,
                lane_coords,
                program.loads,
                load_exprs=hoisted_s,
            ),
            program.store.dtype,
        )
        out_idx_str = ", ".join(lane_coords[ax] for ax in domain_axes)
        scalar_lines += f"            output[{out_idx_str}] = {val.code}\n"

    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    align_init = alignment_bool_init("_vec_aligned", align_checks, indent="    ")
    source = format_jit_body(
        f"    # Vectorized 128-bit map body (vec={vec}, inner={inner_size}, total_vecs={vec_plan.total_vecs})\n"
        f"    output = tensor_bindings[{len(input_value_ids)}]\n"
        f"{align_init}"
        f"    _out_v = cute.make_rmem_tensor(cute.make_layout({vec}), {out_ct})\n"
        f"    for tile in cutlass.range(block, {vec_plan.tile_count}, workers):\n"
        f"        v_idx = cutlass.Int64(tile) * {vec_plan.tile_vecs} + thread\n"
        f"        if v_idx < {vec_plan.total_vecs}:\n"
        f"{coord_lines}"
        "            if _vec_aligned:\n"
        f"{textwrap.indent(vec_load_lines + vec_compute_lines + vec_store_line, '    ')}"
        "            else:\n"
        f"{textwrap.indent(scalar_lines, '    ')}",
        binding_type=binding_type,
    )
    return GeneratedGenericBody(
        source=source,
        threads_per_worker=threads,
        tile_count=vec_plan.tile_count,
        work_step=vec_plan.tile_elements,
    )


def emit_map_body(
    program: TensorProgram,
    config: BodyConfig,
    *,
    plan: _MapPlan | None = None,
) -> GeneratedGenericBody:
    """Emit a vectorized or batched-scalar map body for ``program``."""
    _validate_map_body(program, config)

    threads = config.participants.participating_threads
    map_plan = plan if plan is not None else _plan_map(program, threads)
    axis_coordinates = {
        domain.axis: f"o{index}" for index, domain in enumerate(program.iteration_domains)
    }
    input_value_ids = tuple(dict.fromkeys(load.value_id for load in program.loads))
    binding_indices = {value_id: index for index, value_id in enumerate(input_value_ids)}
    load_indices = {load.id: binding_indices[load.value_id] for load in program.loads}

    if map_plan.vectorized is not None:
        return _emit_vectorized_map_body(
            program, threads, map_plan.vectorized, input_value_ids, load_indices
        )

    hoisted_names = {load.id: f"load_{index}" for index, load in enumerate(program.loads)}
    index_load_ids = {
        axis.load_id for load in program.loads for axis in load.axes if isinstance(axis, DataIndex)
    } | {
        axis.load_id for axis in (program.store.axes or ()) if isinstance(axis, DataIndex)
    }
    ordered_loads = sorted(program.loads, key=lambda load: load.id not in index_load_ids)
    is_scatter = program.store.axes is not None
    elements = MAP_ELEMENTS_PER_THREAD
    tile_elements = map_plan.tile_elements
    domain_shape = tuple(domain.size for domain in program.iteration_domains)
    domain_strides = (
        contiguous_strides(domain_shape) if is_scatter else program.store.strides
    )

    load_lines = ""
    value_lines = ""
    store_lines = ""
    for element in range(elements):
        names = {axis: f"{name}_{element}" for axis, name in axis_coordinates.items()}
        hoisted = {load_id: f"{name}_{element}" for load_id, name in hoisted_names.items()}
        index = f"linear_{element}"
        load_lines += f"        {index} = base + {element * threads}\n"
        load_lines += f"        remainder_{element} = {index}\n"
        load_lines += coordinate_lines(
            domain_shape,
            domain_strides,
            f"remainder_{element}",
            suffix=f"_{element}",
            indent="        ",
        )
        for load in ordered_loads:
            if load.id not in index_load_ids:
                load_lines += gather_bounds_lines(load, hoisted, indent="        ")
            # For data-indexed gather loads, pass already-hoisted index loads explicitly.
            idx_exprs = (
                {lid: hoisted[lid] for lid in index_load_ids if lid in hoisted}
                if load.id not in index_load_ids
                else None
            )
            access = emit_load_access(
                load,
                load_indices[load.id],
                program.loads,
                names,
                load_exprs=idx_exprs,
            ).code
            load_lines += f"        {hoisted[load.id]} = {access}\n"
        if is_scatter:
            load_lines += scatter_bounds_lines(
                program.store, hoisted, f"{index} < output_count", indent="        "
            )
        value = cast_expression(
            emit_expression(
                program.combine, load_indices, names, program.loads, load_exprs=hoisted
            ),
            program.store.dtype,
        )
        value_lines += f"        value_{element} = {value.code}\n"
        if is_scatter:
            output_index = (
                ", ".join(
                    hoisted[axis.load_id]
                    if isinstance(axis, DataIndex)
                    else emit_axis_expr(axis, names, program.loads, load_exprs=hoisted)
                    for axis in (program.store.axes or ())
                )
                or "0"
            )
        else:
            output_index = (
                ", ".join(names[domain.axis] for domain in program.iteration_domains) or "0"
            )
        store_lines += (
            f"        if {index} < output_count:\n"
            f"            output[{output_index}] = value_{element}\n"
        )

    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    element_count = prod(domain_shape) if domain_shape else 1
    count_expr = str(element_count) if is_scatter else "cute.size(output)"
    source = format_jit_body(
        f"    output = tensor_bindings[{len(input_value_ids)}]\n"
        f"    output_count = {count_expr}\n"
        f"    for tile in cutlass.range(block, {map_plan.tile_count}, workers):\n"
        f"        base = (cutlass.Int64(tile) * {tile_elements}) + thread\n"
        f"{load_lines}{value_lines}{store_lines}",
        binding_type=binding_type,
    )
    return GeneratedGenericBody(
        source=source,
        threads_per_worker=threads,
        tile_count=map_plan.tile_count,
        work_step=tile_elements,
    )


# --------------------------------------------------------------------------
# Reduction emitters (argmax, row-norm/softmax, coalesced 2D outer, plain)


def _emit_vectorized_argmax_loop(
    program: TensorProgram,
    amax: _ArgmaxPlan,
    threads: int,
    axis_coordinates: Mapping[str, str],
    reduction_coordinate: str,
    load_indices: Mapping[str, int],
) -> tuple[str, str]:
    """Emit the 128-bit vectorized, 4-way unrolled inner loop for contiguous argmax."""
    vec_plan = amax.vec_plan
    assert vec_plan is not None
    vec = vec_plan.vec
    width = amax.reduction_domain.size
    chunk_size = amax.chunk_size
    used_loads = expr_load_ids(amax.compared)

    pad = "                "
    lines: list[str] = []
    scalar_hoisted: dict[str, str] = {}
    for idx, load in enumerate(vec_plan.scalar_loads):
        name = f"_amax_scalar_{idx}"
        access = emit_load_access(
            load, load_indices[load.id], program.loads, axis_coordinates
        ).code
        lines.append(f"{pad}{name} = {access}\n")
        scalar_hoisted[load.id] = name

    for g, load in enumerate(vec_plan.vector_groups):
        row_off = emit_load_offset(load.axes[:-1], load.strides[:-1], axis_coordinates)
        lines.append(f"{pad}_amax_row_off_{g} = {row_off}\n")

    hoisted = {
        **scalar_hoisted,
        **{
            lid: f"_amax_val_{vec_plan.load_to_group[lid]}"
            for lid in used_loads
            if lid in vec_plan.load_to_group
        },
    }
    vec_value = cast_expression(
        emit_expression(
            amax.compared,
            load_indices,
            {**axis_coordinates, reduction_coordinate: "reduction_index"},
            program.loads,
            load_exprs=hoisted,
        ),
        "torch.float32",
    )

    stride_elems = threads * vec
    vec_steps = max(1, -(-chunk_size // stride_elems))
    unroll_vecs = min(4, vec_steps)
    outer_step = stride_elems * unroll_vecs
    outer_trips = -(-chunk_size // outer_step)
    outer_unroll = ", unroll_full=True" if outer_trips <= 4 else ""
    elem_t = cutlass_dtype(vec_plan.vector_groups[0].dtype)
    last_vec_start = width - vec

    lines.append(
        f"{pad}for _base_step in cutlass.range(0, {chunk_size}, {outer_step}{outer_unroll}):\n"
    )
    bpad = pad + "    "
    for u in range(unroll_vecs):
        lines.append(f"{bpad}_idx_{u} = start + _base_step + {u * stride_elems} + thread * {vec}\n")
        lines.append(f"{bpad}_clamped_{u} = _idx_{u}\n")
        lines.append(f"{bpad}if _clamped_{u} > {last_vec_start}:\n")
        lines.append(f"{bpad}    _clamped_{u} = cutlass.Int32({last_vec_start})\n")
        for g, load in enumerate(vec_plan.vector_groups):
            b_idx = load_indices[load.id]
            tensor_expr = gmem_vec_offset_tensor(
                elem_t,
                f"tensor_bindings[{b_idx}].iterator",
                f"_amax_row_off_{g} + cutlass.Int64(_clamped_{u})",
                vec,
                align_bytes=16,
            )
            lines.append(f"{bpad}_amax_vec_{g}_{u} = {tensor_expr}.load()\n")
    for u in range(unroll_vecs):
        lines.append(f"{bpad}if _idx_{u} < stop:\n")
        lines.append(f"{bpad}    for _v in cutlass.range_constexpr({vec}):\n")
        lines.append(f"{bpad}        reduction_index = _idx_{u} + _v\n")
        lines.append(f"{bpad}        {reduction_coordinate} = reduction_index\n")
        for g in range(len(vec_plan.vector_groups)):
            lines.append(f"{bpad}        _amax_val_{g} = _amax_vec_{g}_{u}[_v]\n")
        for line in emit_argmax_key_update(bpad + "        ", vec_value.code, "reduction_index"):
            lines.append(f"{line}\n")

    vec_bindings = sorted({load_indices[load.id] for load in vec_plan.vector_groups})
    align_init = alignment_mask_init(
        "_misaligned",
        [f"tensor_bindings[{b}].iterator.toint()" for b in vec_bindings],
        align_bytes=16,
        indent="    ",
        to_int32=True,
    )
    return align_init, "".join(lines)


def _emit_argmax_reduction_body(
    program: TensorProgram,
    threads: int,
    amax: _ArgmaxPlan,
) -> GeneratedGenericBody:
    """Emit IEEE-754 total-order Int64 argmax (single-CTA or split-CTA)."""
    warps = threads // 32
    axis_coordinates = {
        domain.axis: f"o{index}" for index, domain in enumerate(amax.output_domains)
    }
    reduction_coordinate = f"r{program.reduction_axes.index(amax.reduction_domain.axis)}"
    input_value_ids = tuple(dict.fromkeys(load.value_id for load in program.loads))
    binding_indices = {value_id: index for index, value_id in enumerate(input_value_ids)}
    load_indices = {load.id: binding_indices[load.value_id] for load in program.loads}

    value = cast_expression(
        emit_expression(
            amax.compared,
            load_indices,
            {**axis_coordinates, amax.reduction_domain.axis: reduction_coordinate},
            program.loads,
        ),
        "torch.float32",
    )
    coord_lines = "            output_rest = output_index\n" + coordinate_lines(
        program.store.shape, program.store.strides, "output_rest"
    )
    output_coordinates = ", ".join(axis_coordinates[domain.axis] for domain in amax.output_domains)
    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    output_type = cutlass_dtype(program.store.dtype)

    if amax.vec_plan is not None:
        align_init, vec_loop = _emit_vectorized_argmax_loop(
            program, amax, threads, axis_coordinates, reduction_coordinate, load_indices
        )
    else:
        align_init, vec_loop = "", ""

    if amax.splits > 1:
        unroll = (
            ", unroll_full=True"
            if -(-amax.chunk_size // threads) <= DEFAULT_UNROLL_ITERATIONS
            else ""
        )
        key_lines = "\n".join(
            emit_argmax_key_update("                    ", value.code, "reduction_index")
        )
        scalar_split_loop = (
            f"            for step_idx in cutlass.range(thread, {amax.chunk_size}, {threads}{unroll}):\n"
            "                reduction_index = start + step_idx\n"
            "                if reduction_index < stop:\n"
            f"                    {reduction_coordinate} = reduction_index\n"
            f"{key_lines}\n"
        )
        if amax.vec_plan is not None:
            split_reduce_loop = (
                "            if _misaligned == 0:\n"
                f"{vec_loop}"
                "            else:\n"
                f"{textwrap.indent(scalar_split_loop, '    ')}"
            )
        else:
            split_reduce_loop = scalar_split_loop

        cta_reduce = "\n".join(
            emit_cta_max_reduce_lines("            ", "best", warps, result_var="cta_best")
            + emit_split_argmax_store_partial(
                "                ",
                "cta_best",
                f"float_base + (output_index * {amax.splits} + split) * 2",
                prefix="",
            )
            + emit_split_argmax_merge(
                "            ",
                counter_index_expr="counter_base + output_index",
                expected_splits_expr=f"cutlass.Int32({amax.splits})",
                first_slot_expr=f"float_base + output_index * {amax.splits * 2}",
                smem_var="scratch",
                flag_index=warps,
                threads=threads,
                warps=warps,
                store_winner_stmt=(
                    f"output[{output_coordinates}] = "
                    f"{unpack_argmax_index_expr('row_best', output_type)}"
                ),
                best_var="row_best",
                prefix="_am_",
            )
        )
        source = format_jit_body(
            "    floats, counters, float_base, counter_base = epilogue\n"
            "    warp = thread // 32\n"
            "    lane = thread % 32\n"
            f"    output = tensor_bindings[{len(input_value_ids)}]\n"
            "    output_count = cute.size(output)\n"
            f"{align_init}"
            f"    for tile in cutlass.range(block, {amax.tile_count}, workers):\n"
            "        item = cutlass.Int32((cutlass.Int64(tile) * 1))\n"
            f"        output_index = item // {amax.splits}\n"
            f"        split = item % {amax.splits}\n"
            "        if output_index < output_count:\n"
            f"{coord_lines}"
            f"            start = split * {amax.chunk_size}\n"
            f"            stop = start + {amax.chunk_size}\n"
            f"            if stop > {amax.reduction_domain.size}:\n"
            f"                stop = cutlass.Int32({amax.reduction_domain.size})\n"
            f"            best = cutlass.Int64({ARGMAX_NEG_INF_KEY})\n"
            f"{split_reduce_loop}"
            f"{cta_reduce}\n"
            f"            if tile + workers < {amax.tile_count}:\n"
            "                cute.arch.sync_threads()\n",
            binding_type=binding_type,
        )
        return GeneratedGenericBody(
            source=source,
            threads_per_worker=threads,
            tile_count=amax.tile_count,
            work_step=1,
            scratch_elements=amax.scratch_elements,
            phase_floats=amax.phase_floats,
            phase_counters=amax.phase_counters,
        )

    key_lines = "\n".join(emit_argmax_key_update("                ", value.code, "reduction_index"))
    scalar_single_loop = (
        f"            for reduction_index in {strided_range('thread', amax.reduction_domain.size, threads)}:\n"
        f"                {reduction_coordinate} = reduction_index\n"
        f"{key_lines}\n"
    )
    if amax.vec_plan is not None:
        single_reduce_loop = (
            "            start = cutlass.Int32(0)\n"
            f"            stop = cutlass.Int32({amax.reduction_domain.size})\n"
            "            if _misaligned == 0:\n"
            f"{vec_loop}"
            "            else:\n"
            f"{textwrap.indent(scalar_single_loop, '    ')}"
        )
    else:
        single_reduce_loop = scalar_single_loop

    cta_reduce = "\n".join(emit_cta_max_reduce_lines("            ", "best", warps))
    source = format_jit_body(
        "    warp = thread // 32\n"
        "    lane = thread % 32\n"
        f"    output = tensor_bindings[{len(input_value_ids)}]\n"
        "    output_count = cute.size(output)\n"
        f"{align_init}"
        f"    for tile in cutlass.range(block, {amax.output_count}, workers):\n"
        "        output_index = (cutlass.Int64(tile) * 1)\n"
        "        if output_index < output_count:\n"
        f"{coord_lines}"
        f"            best = cutlass.Int64({ARGMAX_NEG_INF_KEY})\n"
        f"{single_reduce_loop}"
        f"{cta_reduce}\n"
        f"                output[{output_coordinates}] = {unpack_argmax_index_expr('best', output_type)}\n"
        f"            if tile + workers < {amax.output_count}:\n"
        "                cute.arch.sync_threads()\n",
        binding_type=binding_type,
    )
    return GeneratedGenericBody(
        source=source,
        threads_per_worker=threads,
        tile_count=amax.tile_count,
        work_step=1,
        scratch_elements=amax.scratch_elements,
    )


def _try_vectorized_row_reduction(
    program: TensorProgram,
    threads: int,
    row_domains: Sequence[IterationDomain],
    post_domains: Sequence[IterationDomain],
    axis_coordinates: Mapping[str, str],
    reduction_domain: IterationDomain,
    load_indices: Mapping[str, int],
    warp_reduction: str,
    merge_partial: str,
) -> tuple[str, str] | None:
    """128-bit vectorized single-read body for contiguous row reductions (RMSNorm/softmax)."""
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
        contains_axis_index(program.init)
        or contains_axis_index(program.combine)
        or contains_axis_index(program.post)
    ):
        return None

    init_loads = expr_load_ids(program.init)
    combine_loads = expr_load_ids(program.combine)
    post_loads = expr_load_ids(program.post)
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
                if not (stride == 0 and size >= 1) and (
                    domain_sizes[axis] != size or (size > 1 and stride % vec != 0)
                ):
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
        access = emit_load_access(
            load, load_indices[load.id], program.loads, axis_coordinates
        ).code
        lines.append(f"{pad}{name} = {access}\n")
        scalar_hoisted[load.id] = name

    for g, load in enumerate(vector_groups):
        row_off = emit_load_offset(load.axes[:-1], load.strides[:-1], axis_coordinates)
        lines.append(f"{pad}_g{g}_row_off = {row_off}\n")
    out_row_off = emit_load_offset(output_axes[:-1], store.strides[:-1], axis_coordinates)
    lines.append(f"{pad}_out_row_off = {out_row_off}\n")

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
            elem_t = cutlass_dtype(load.dtype)
            align_b = min(16, vec * dtype_bytes(load.dtype))
            b_idx = load_indices[load.id]
            loaded = (
                gmem_vec_offset_tensor(
                    elem_t,
                    f"tensor_bindings[{b_idx}].iterator",
                    f"_g{g}_row_off + _vec_col_{step}",
                    vec,
                    align_bytes=align_b,
                )
                + ".load()"
            )
            if partial:
                # Store partial-step vectors into an rmem fragment so both guarded
                # branches (reduction & output) dominate cleanly in CuTe MLIR IR.
                lines.append(
                    f"{pad}_g{g}_vec_{step} = cute.make_rmem_tensor(cute.make_layout({vec}), {elem_t})\n"
                )
                lines.append(f"{pad}_g{g}_vec_{step}.store({loaded})\n")
            else:
                lines.append(f"{pad}_g{g}_vec_{step} = {loaded}\n")

    assert program.init is not None and program.post is not None
    vec_init = emit_expression(
        program.init, load_indices, axis_coordinates, program.loads, load_exprs=scalar_hoisted
    )
    combine_hoisted = {
        **scalar_hoisted,
        **{lid: f"_r_val_{load_to_group[lid]}" for lid in combine_loads if lid in load_to_group},
    }
    vec_combine = emit_expression(
        program.combine,
        load_indices,
        {**axis_coordinates, reduce_axis: "_vec_r"},
        program.loads,
        load_exprs=combine_hoisted,
    )
    post_hoisted = {
        **scalar_hoisted,
        **{lid: f"_p_val_{load_to_group[lid]}" for lid in post_loads if lid in load_to_group},
    }
    vec_post = cast_expression(
        emit_expression(
            program.post,
            load_indices,
            {**axis_coordinates, post_axis: "_vec_p"},
            program.loads,
            load_exprs=post_hoisted,
        ),
        store.dtype,
    )

    accumulator_type = cutlass_dtype(program.accumulator_dtype or "")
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

    lines.extend(
        f"{line}\n"
        for line in emit_cta_reduce(
            "accumulator",
            ordered_reduction_operator(program.combine) or "add",
            vec_init.code,
            accumulator_type,
            indent=pad,
        )
    )

    out_elem_t = cutlass_dtype(store.dtype)
    out_align = min(16, vec * dtype_bytes(store.dtype))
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
        store_tensor = gmem_vec_offset_tensor(
            out_elem_t,
            "output.iterator",
            f"_out_row_off + _vec_col_{step}",
            vec,
            align_bytes=out_align,
        )
        lines.append(f"{spad}{store_tensor}.store(_out_vec_{step}.load())\n")

    vec_bindings = sorted({load_indices[load.id] for load in vector_groups})
    align_init = alignment_mask_init(
        "_misaligned",
        [*(f"tensor_bindings[{b}].iterator.toint()" for b in vec_bindings), "output.iterator.toint()"],
        align_bytes=16,
        indent="    ",
        to_int32=True,
    )
    return align_init, "".join(lines)


def _staged_post_lines(
    program: TensorProgram,
    threads: int,
    steps: int,
    post_count: int,
    post_domains: Sequence[IterationDomain],
    axis_coordinates: Mapping[str, str],
    hoisted_names: Mapping[str, str],
    load_indices: Mapping[str, int],
) -> tuple[str, str]:
    """Unroll row-reduction post loads before the reduction and stores afterwards."""
    assert program.post is not None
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
        load_lines.append(row_major_lines(post_domains, names, index, "            "))
        step_names = {load_id: f"{name}_{step}" for load_id, name in hoisted_names.items()}
        for load_id, name in step_names.items():
            access = emit_load_access(
                loads_by_id[load_id], load_indices[load_id], program.loads, names
            ).code
            load_lines.append(f"            {name} = {access}\n")
        value = emit_expression(
            program.post, load_indices, names, program.loads, load_exprs=step_names
        )
        coordinates = ", ".join(names[axis] for axis in output_axes)
        guard = (step + 1) * threads > post_count
        if guard:
            store_lines.append(f"            if {index} < {post_count}:\n")
            store_lines.append(f"                output[{coordinates}] = {value.code}\n")
        else:
            store_lines.append(f"            output[{coordinates}] = {value.code}\n")
    return "".join(load_lines), "".join(store_lines)


def _emit_row_reduction_body(
    program: TensorProgram,
    threads: int,
    red_plan: _ReductionPlan,
    axis_coordinates: Mapping[str, str],
    reduction_coordinate: str,
    input_value_ids: Sequence[str],
    load_indices: Mapping[str, int],
    accumulator: TypedExpression,
    combine: TypedExpression,
) -> GeneratedGenericBody:
    assert program.post is not None
    warps = threads // 32
    post_load_ids = tuple(
        dict.fromkeys(
            load.id for load in program.loads if load.id in expr_load_ids(program.post)
        )
    )
    hoisted_names = {load_id: f"post_load_{index}" for index, load_id in enumerate(post_load_ids)}
    load_lines = "".join(
        f"                {name} = "
        f"{emit_load_access(load, load_indices[load.id], program.loads, axis_coordinates).code}\n"
        for load in program.loads
        for name in (hoisted_names.get(load.id),)
        if name is not None
    )
    post = emit_expression(
        program.post, load_indices, axis_coordinates, program.loads, load_exprs=hoisted_names
    )
    row_count = red_plan.tile_count
    post_count = prod(domain.size for domain in red_plan.post_domains)
    output_coordinates = ", ".join(
        axis_coordinates[domain.axis]
        for domain in program.iteration_domains
        if domain.axis not in program.reduction_axes
    )
    post_steps = -(-post_count // threads)
    early_loads = ""
    if post_steps <= DEFAULT_UNROLL_ITERATIONS:
        early_loads, post_loop = _staged_post_lines(
            program,
            threads,
            post_steps,
            post_count,
            red_plan.post_domains,
            axis_coordinates,
            hoisted_names,
            load_indices,
        )
    else:
        post_loop = (
            f"            for post_index in {strided_range('thread', post_count, threads)}:\n"
            f"{row_major_lines(red_plan.post_domains, axis_coordinates, 'post_index', '                ')}"
            f"{load_lines}"
            f"                output[{output_coordinates}] = {post.code}\n"
        )
    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    accumulator_type = cutlass_dtype(program.accumulator_dtype or "")
    cta_reduce_code = "".join(
        f"{line}\n"
        for line in emit_cta_reduce(
            "accumulator",
            red_plan.operator,
            accumulator.code,
            accumulator_type,
            indent="            ",
        )
    )
    scalar_body = (
        f"{early_loads}"
        f"            accumulator = {accumulator_type}({accumulator.code})\n"
        f"            for reduction_index in {strided_range('thread', red_plan.reduction_domain.size, threads)}:\n"
        f"                {reduction_coordinate} = reduction_index\n"
        f"                accumulator = {combine.code}\n"
        f"{cta_reduce_code}"
        f"{post_loop}"
    )
    vectorized = _try_vectorized_row_reduction(
        program,
        threads,
        red_plan.row_domains,
        red_plan.post_domains,
        axis_coordinates,
        red_plan.reduction_domain,
        load_indices,
        "",
        "",
    )
    w = CodeWriter(initial_level=1)
    w.line("# One CTA tile per reduced row: the reduction runs once and every thread")
    w.line("# then evaluates the post-reduction expression for that row's outputs.")
    w.line("warp = thread // 32")
    w.line("lane = thread % 32")
    w.line(f"warps = {warps}")
    w.line(f"output = tensor_bindings[{len(input_value_ids)}]")
    if vectorized is not None:
        align_init, vec_body = vectorized
        w.raw_dedented(align_init)
    with (
        w.block(f"for tile in cutlass.range(block, {row_count}, workers):"),
    ):
        w.line("row_index = (cutlass.Int64(tile) * 1)")
        with w.block(f"if row_index < {row_count}:"):
            w.raw_dedented(row_major_lines(red_plan.row_domains, axis_coordinates, "row_index", ""))
            if vectorized is not None:
                with w.block("if _misaligned == 0:"):
                    w.raw_dedented(vec_body)
                with w.block("else:"):
                    w.raw_dedented(scalar_body)
            else:
                w.raw_dedented(scalar_body)
            with w.block(f"if tile + workers < {row_count}:"):
                w.line("cute.arch.sync_threads()")
    source = format_jit_body(w.render(), binding_type=binding_type)
    return GeneratedGenericBody(
        source=source,
        threads_per_worker=threads,
        tile_count=row_count,
        work_step=1,
        scratch_elements=warps,
    )


def _emit_outer_reduction_body(
    program: TensorProgram,
    threads: int,
    red_plan: _ReductionPlan,
    axis_coordinates: Mapping[str, str],
    reduction_coordinate: str,
    input_value_ids: Sequence[str],
    accumulator: TypedExpression,
    combine: TypedExpression,
    post: TypedExpression,
) -> GeneratedGenericBody:
    """Coalesced 2D outer reduction over a strided K axis and contiguous trailing V axis."""
    assert red_plan.outer_tile_v is not None
    tile_v = red_plan.outer_tile_v
    k_threads = threads // tile_v
    outer_domains = red_plan.output_domains[:-1]
    v_domain = red_plan.output_domains[-1]
    v_axis_name = axis_coordinates[v_domain.axis]
    v_size = v_domain.size
    v_tiles = -(-v_size // tile_v)
    tile_count = red_plan.tile_count
    output_coordinates = ", ".join(axis_coordinates[d.axis] for d in red_plan.output_domains)
    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    accumulator_type = cutlass_dtype(program.accumulator_dtype or "")
    merge_partial = (
        "accumulator = cute.arch.fmax(accumulator, scratch[k_slot * tile_v + tv], nan=True)"
        if red_plan.operator == "maximum"
        else "accumulator = accumulator + scratch[k_slot * tile_v + tv]"
    )
    w = CodeWriter(initial_level=1)
    w.line(f"# Coalesced 2D outer reduction (tile_v={tile_v}, k_threads={k_threads})")
    w.line(f"tile_v = {tile_v}")
    w.line(f"k_threads = {k_threads}")
    w.line("tv = thread % tile_v")
    w.line("tk = thread // tile_v")
    w.line(f"output = tensor_bindings[{len(input_value_ids)}]")
    with w.block(f"for tile in cutlass.range(block, {tile_count}, workers):"):
        w.line("tile_id = (cutlass.Int64(tile) * 1)")
        with w.block(f"if tile_id < {tile_count}:"):
            w.line(f"v_tile = tile_id % {v_tiles}")
            w.line(f"outer_index = tile_id // {v_tiles}")
            if outer_domains:
                w.raw_dedented(row_major_lines(outer_domains, axis_coordinates, "outer_index", ""))
            w.line(f"{v_axis_name} = v_tile * tile_v + tv")
            w.line(f"accumulator = {accumulator_type}({accumulator.code})")
            with (
                w.block(f"if {v_axis_name} < {v_size}:"),
                w.block(
                    f"for reduction_index in {strided_range('tk', red_plan.reduction_domain.size, k_threads)}:"
                ),
            ):
                w.line(f"{reduction_coordinate} = reduction_index")
                w.line(f"accumulator = {combine.code}")
            w.line("scratch[tk * tile_v + tv] = accumulator")
            w.line("cute.arch.sync_threads()")
            with w.block(f"if tk == 0 and {v_axis_name} < {v_size}:"):
                w.line("accumulator = scratch[tv]")
                with w.block("for k_slot in cutlass.range_constexpr(1, k_threads):"):
                    w.line(merge_partial)
                w.line(f"output[{output_coordinates}] = {post.code}")
            with w.block(f"if tile + workers < {tile_count}:"):
                w.line("cute.arch.sync_threads()")
    source = format_jit_body(w.render(), binding_type=binding_type)
    return GeneratedGenericBody(
        source=source,
        threads_per_worker=threads,
        tile_count=tile_count,
        work_step=1,
        scratch_elements=threads,
    )


def emit_reduction_body(
    program: TensorProgram,
    config: BodyConfig,
    *,
    workers: int | None = None,
    plan: _ReductionPlan | None = None,
) -> GeneratedGenericBody:
    """Emit a generic reduction body using the canonical ``_ReductionPlan``."""
    _validate_reduction_body(program, config)

    threads = config.participants.participating_threads
    warps = threads // 32
    red_plan = plan if plan is not None else _plan_reduction(program, threads, workers=workers)
    if red_plan.argmax is not None:
        return _emit_argmax_reduction_body(program, threads, red_plan.argmax)

    axis_coordinates = {
        domain.axis: f"o{index}" for index, domain in enumerate(red_plan.output_domains)
    }
    reduction_coordinate = f"r{program.reduction_axes.index(red_plan.reduction_domain.axis)}"
    input_value_ids = tuple(dict.fromkeys(load.value_id for load in program.loads))
    binding_indices = {value_id: index for index, value_id in enumerate(input_value_ids)}
    load_indices = {load.id: binding_indices[load.value_id] for load in program.loads}

    assert program.init is not None and program.post is not None
    accumulator = emit_expression(program.init, load_indices, axis_coordinates, program.loads)
    combine = emit_expression(
        program.combine,
        load_indices,
        {**axis_coordinates, red_plan.reduction_domain.axis: reduction_coordinate},
        program.loads,
    )
    if red_plan.post_domains:
        return _emit_row_reduction_body(
            program,
            threads,
            red_plan,
            axis_coordinates,
            reduction_coordinate,
            input_value_ids,
            load_indices,
            accumulator,
            combine,
        )

    post = emit_expression(program.post, load_indices, axis_coordinates, program.loads)
    if red_plan.outer_tile_v is not None:
        return _emit_outer_reduction_body(
            program,
            threads,
            red_plan,
            axis_coordinates,
            reduction_coordinate,
            input_value_ids,
            accumulator,
            combine,
            post,
        )

    coord_lines = coordinate_lines(program.store.shape, program.store.strides, "output_index")
    output_coordinates = ", ".join(axis_coordinates[d.axis] for d in red_plan.output_domains)
    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    accumulator_type = cutlass_dtype(program.accumulator_dtype or "")
    warp_reduction = (
        "cute.arch.warp_reduction(accumulator, lambda left, right: cute.arch.fmax(left, right, nan=True))"
        if red_plan.operator == "maximum"
        else "cute.arch.warp_reduction_sum(accumulator)"
    )
    merge_partial = (
        "accumulator = cute.arch.fmax(accumulator, scratch[warp_index], nan=True)"
        if red_plan.operator == "maximum"
        else "accumulator = accumulator + scratch[warp_index]"
    )
    output_count = red_plan.tile_count
    source = format_jit_body(
        "    warp = thread // 32\n"
        "    lane = thread % 32\n"
        f"    warps = {warps}\n"
        f"    output = tensor_bindings[{len(input_value_ids)}]\n"
        "    output_count = cute.size(output)\n"
        f"    for tile in cutlass.range(block, {output_count}, workers):\n"
        "        output_index = (cutlass.Int64(tile) * 1)\n"
        "        if output_index < output_count:\n"
        f"{coord_lines}"
        f"            accumulator = {accumulator_type}({accumulator.code})\n"
        f"            for reduction_index in {strided_range('thread', red_plan.reduction_domain.size, threads)}:\n"
        f"                {reduction_coordinate} = reduction_index\n"
        f"                accumulator = {combine.code}\n"
        f"            warp_partial = {warp_reduction}\n"
        "            if lane == 0:\n"
        "                scratch[warp] = warp_partial\n"
        "            cute.arch.sync_threads()\n"
        f"            accumulator = {accumulator_type}({accumulator.code})\n"
        "            for warp_index in cutlass.range_constexpr(warps):\n"
        f"                {merge_partial}\n"
        f"            value = {post.code}\n"
        "            if thread == 0:\n"
        f"                output[{output_coordinates}] = value\n"
        f"            if tile + workers < {output_count}:\n"
        "                cute.arch.sync_threads()\n",
        binding_type=binding_type,
    )
    return GeneratedGenericBody(
        source=source,
        threads_per_worker=threads,
        tile_count=output_count,
        work_step=1,
        scratch_elements=warps,
    )


# --------------------------------------------------------------------------
# Generic baseline contraction emitter


def emit_contraction_body(
    program: TensorProgram,
    config: BodyConfig,
    *,
    plan: _ContractionPlan | None = None,
) -> GeneratedGenericBody:
    """Emit a baseline thread-per-output-element CuTe contraction body."""
    _validate_contraction_body(program, config)

    threads = config.participants.participating_threads
    reduction_chunk = (
        plan.reduction_chunk if plan is not None else config.tiles.reduction_tile[0]
    )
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

    assert program.init is not None and program.post is not None
    accumulator = emit_expression(program.init, load_indices, axis_coordinates, program.loads)
    combine = emit_expression(
        program.combine,
        load_indices,
        {**axis_coordinates, reduction_domain.axis: reduction_coordinate},
        program.loads,
    )
    post = emit_expression(program.post, load_indices, axis_coordinates, program.loads)

    coord_lines = coordinate_lines(program.store.shape, program.store.strides)
    output_coordinates = ", ".join(axis_coordinates[domain.axis] for domain in output_domains)
    binding_type = ", ".join("cute.Tensor" for _ in range(len(input_value_ids) + 1))
    accumulator_type = cutlass_dtype(program.accumulator_dtype or "")
    output_cutlass_type = cutlass_dtype(program.store.dtype)
    tile_count = (
        plan.tile_count
        if plan is not None
        else (prod(program.store.shape) + threads - 1) // threads
    )
    source = format_jit_body(
        f"    output = tensor_bindings[{len(input_value_ids)}]\n"
        "    output_count = cute.size(output)\n"
        f"    for tile in cutlass.range(block, {tile_count}, workers):\n"
        f"        linear_index = (cutlass.Int64(tile) * {threads}) + thread\n"
        "        if linear_index < output_count:\n"
        f"{coord_lines}"
        f"            accumulator = {accumulator_type}({accumulator.code})\n"
        f"            for reduction_base in cutlass.range(0, {reduction_domain.size}, {reduction_chunk}):\n"
        f"                for reduction_offset in cutlass.range({reduction_chunk}):\n"
        "                    reduction_index = reduction_base + reduction_offset\n"
        f"                    if reduction_index < {reduction_domain.size}:\n"
        f"                        {reduction_coordinate} = reduction_index\n"
        f"                        accumulator = {combine.code}\n"
        f"            stored_value = {output_cutlass_type}({post.code})\n"
        f"            output[{output_coordinates}] = stored_value\n",
        binding_type=binding_type,
    )
    return GeneratedGenericBody(
        source=source,
        threads_per_worker=threads,
        tile_count=tile_count,
        work_step=threads,
    )


# --------------------------------------------------------------------------
# Contract validation


def _validate_map_body(program: TensorProgram, config: BodyConfig) -> None:
    validate_body_config(config)
    if program.family not in _MAP_FAMILIES:
        raise UnsupportedMapBody(
            f"map body generator supports elementwise, copy, gather, concat, and scatter, not {program.family}"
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
    expected_tile = (threads,) + (1,) * max(len(program.iteration_domains) - 1, 0)
    if config.tiles.worker_tile_shape != expected_tile:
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


def _validate_reduction_body(program: TensorProgram, config: BodyConfig) -> None:
    validate_body_config(config)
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
    operator_kind = ordered_reduction_operator(program.combine)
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
    if threads <= 0 or threads % 32:
        raise UnsupportedReductionBody("reduction body requires whole warps")
    output_domains = tuple(
        domain for domain in program.iteration_domains if domain.axis not in program.reduction_axes
    )
    expected_tile = (threads,) + (1,) * max(len(output_domains) - 1, 0)
    if config.tiles.worker_tile_shape != expected_tile:
        raise UnsupportedReductionBody("reduction body requires one CTA per output row")
    if config.tiles.work_partition != "one output row per CTA":
        raise UnsupportedReductionBody("reduction body requires one output row per CTA")
    if config.tiles.reduction_tile != (threads,):
        raise UnsupportedReductionBody("reduction body requires one reduction strip per thread")
    min_scratch_elems = _reduction_min_scratch_elements(program, threads)
    if config.scratch.owner != "cta" or config.scratch.size_bytes < min_scratch_elems * dtype_bytes(
        program.accumulator_dtype
    ):
        raise UnsupportedReductionBody("reduction body lacks warp-partial scratch")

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
    if not is_add_reduction(program.combine):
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
    expected_tile = (threads,) + (1,) * max(len(output_domains) - 1, 0)
    if config.tiles.worker_tile_shape != expected_tile:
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
    output_domains: tuple[IterationDomain, ...],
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

    loads_by_value: dict[str, list[IndexedLoad]] = {}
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


# --------------------------------------------------------------------------
# Provider, layouts, and config construction


def single_cta_rounds(program: TensorProgram, threads: int) -> int:
    """Rounds of dependent memory latency one CTA spends running every tile."""
    return worker_rounds(program, threads, MAP_ELEMENTS_PER_THREAD)


def layouts_for_program(program: Any, alignment_bytes: int | None = None) -> LayoutContract:
    """Build a ``LayoutContract`` from a ``TensorProgram``."""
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
                else tuple(
                    1 if isinstance(axis, int) else domain_sizes[axis] for axis in load.axes
                )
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


def _reduction_min_scratch_elements(program: TensorProgram, threads: int) -> int:
    """Minimum CTA scratch element count for ``program`` at ``threads``.

    Splittable argmax (reduction extent >= 4096) reserves ``warps + 1`` Int64
    elements so ``split_arrive_is_last`` can broadcast its completion flag at
    ``scratch[warps]`` without colliding with warp partials ``scratch[0:warps]``.
    """
    if _outer_reduction_tile_v(program, threads) is not None:
        return threads
    warps = threads // 32
    if ordered_reduction_operator(program.combine) == "argmax":
        extent = next(
            (
                domain.size
                for domain in program.iteration_domains
                if domain.axis in program.reduction_axes
            ),
            0,
        )
        if extent >= 4096:
            return warps + 1
    return warps


def generic_config(region: Region, program: TensorProgram) -> BodyConfig:
    """Construct the canonical generic ``BodyConfig`` for ``program``."""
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
    scratch_count = _reduction_min_scratch_elements(program, threads) if is_reduction else 0
    scratch_bytes = (
        scratch_count * DTYPE_BYTES[program.accumulator_dtype or "torch.float32"]
        if is_reduction
        else 0
    )
    barriers = ("cta_reduction",) if is_reduction else ()
    worker_tile = (threads,) + (1,) * max(len(output_axes) - 1, 0)
    evidence = ResourceEvidence(
        measured=False,
        source=f"generated CuTe generic {program.family} body",
        revision="generic_v2",
        resources={
            "threads": threads,
            "shared_bytes": scratch_bytes,
            **({"reduction_chunk": 32} if is_contraction else {}),
        },
        measurements=(
            {"fusion_saved_bytes": region.semantics.saved_bytes} if is_fused_chain else {}
        ),
    )
    return BodyConfig(
        provider=GenericBodyProvider.provider_name,
        name=f"generic_{program.family}_fused" if is_fused_chain else f"generic_{program.family}",
        semantic=SemanticContract(
            operation_family=program.family,
            source_op_ids=region.source_op_ids,
            numerical_policy="source_semantics",
        ),
        layouts=layouts_for_program(program),
        tiles=TileContract(
            worker_tile_shape=worker_tile,
            group_shape=(1,) * len(worker_tile),
            work_partition=(
                "one output row per CTA" if is_reduction else "one output element per thread"
            ),
            accelerator_op_family=None,
            reduction_tile=(threads,) if is_reduction else (32,) if is_contraction else (),
        ),
        participants=ParticipantContract(
            participating_threads=threads,
            waiting_threads=threads,
            participant_roles=("worker",) * warp_count,
            private_state_per_thread=32,
        ),
        pipeline=PipelineContract(
            stage_count=1,
            barriers=barriers,
        ),
        scratch=ScratchContract(
            owner="cta" if is_reduction else "none",
            size_bytes=scratch_bytes,
            alignment_bytes=16,
            memory_space="smem",
        ),
        evidence=evidence,
        recompute=RecomputeContract(
            allow_worker_recompute=(
                program.store.owns_storage
                and not (
                    is_reduction
                    and ordered_reduction_operator(program.combine) in {"argmax", "argmin"}
                    and prod(
                        domain.size
                        for domain in program.iteration_domains
                        if domain.axis in program.reduction_axes
                    )
                    >= 4096
                )
            ),
            elements_per_thread=MAP_ELEMENTS_PER_THREAD,
        ),
        memory=MemoryContract(inplace_output_accumulation=is_contraction),
    )


class GenericBodyProvider:
    """Universal cross-architecture CuTe DSL provider for TensorPrograms."""

    provider_name = "generic"

    def describe_work(self, program: TensorProgram, config: BodyConfig, ctx: Any) -> Any:
        """Latency-bound work: one CTA's rounds for a map or reduction, else one per item."""
        from ..planning.costmodel import generic_phase_work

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
                (), (ProviderRejection(self.provider_name, "region has no tensor program"),)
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
        if not isinstance(program, TensorProgram):
            return CandidateSet(
                (),
                (ProviderRejection(self.provider_name, "generic provider requires TensorProgram"),),
            )
        family = program.family
        if family == "view":
            return CandidateSet(
                (),
                (ProviderRejection(self.provider_name, "aliasing view needs no device body"),),
            )
        if isinstance(region.semantics, GemmEpilogue):
            return CandidateSet(
                (),
                (
                    ProviderRejection(
                        self.provider_name, "GEMM epilogue fusion needs a tuned GEMM body"
                    ),
                ),
            )
        if family not in _SUPPORTED_FAMILIES:
            return CandidateSet(
                (),
                (ProviderRejection(self.provider_name, f"unsupported program family {family}"),),
            )
        return CandidateSet((generic_config(region, program),), ())

    def plan_body(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        **options: Any,
    ) -> BodyPlan:
        return plan_generic_body(program, config, workers=workers)

    def emit(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        **options: Any,
    ) -> GeneratedGenericBody:
        plan = self.plan_body(program, config, workers=workers)
        if program.family in _MAP_FAMILIES:
            assert isinstance(plan.details, _MapPlan)
            return emit_map_body(program, config, plan=plan.details)
        if program.family == "reduction":
            assert isinstance(plan.details, _ReductionPlan)
            return emit_reduction_body(program, config, workers=workers, plan=plan.details)
        if program.family == "contraction":
            assert isinstance(plan.details, _ContractionPlan)
            return emit_contraction_body(program, config, plan=plan.details)
        raise UnsupportedMapBody(f"no generic body emits {program.family} programs")

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig:
        participants = widened_participants(config, threads)
        output_domains = tuple(
            domain
            for domain in program.iteration_domains
            if domain.axis not in program.reduction_axes
        )
        worker_tile = (threads,) + (1,) * max(len(output_domains) - 1, 0)
        if program.family in _MAP_FAMILIES | {"contraction"}:
            return replace(
                config,
                participants=participants,
                tiles=replace(config.tiles, worker_tile_shape=worker_tile),
            )
        if program.family == "reduction":
            accumulator_size = DTYPE_BYTES[program.accumulator_dtype or "torch.float32"]
            min_elements = _reduction_min_scratch_elements(program, threads)
            return replace(
                config,
                participants=participants,
                tiles=replace(
                    config.tiles,
                    worker_tile_shape=worker_tile,
                    reduction_tile=(threads,),
                ),
                scratch=replace(
                    config.scratch,
                    size_bytes=max(config.scratch.size_bytes, min_elements * accumulator_size),
                ),
            )
        raise UnsupportedMapBody(f"cannot widen generic {program.family} bodies")


__all__ = [
    "MAP_ELEMENTS_PER_THREAD",
    "GeneratedGenericBody",
    "GenericBodyProvider",
    "UnsupportedContractionBody",
    "UnsupportedMapBody",
    "UnsupportedReductionBody",
    "emit_contraction_body",
    "emit_map_body",
    "emit_reduction_body",
    "generic_config",
    "layouts_for_program",
    "plan_generic_body",
    "reduced_row_axes",
    "single_cta_rounds",
]
