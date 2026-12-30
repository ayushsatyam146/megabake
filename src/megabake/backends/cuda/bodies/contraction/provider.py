"""Universal cross-architecture warp-row contraction provider (sm80..sm121).

Implements ``UniversalContractionProvider`` (provider ``contraction``) with
ZERO imports from arch-specific ``bodies/sm90/*`` or ``bodies/sm100/*``.
Derives all shared-memory limits from ``TargetFacts.max_shared_memory_per_cta``
and ``config.quack_gemm_enabled()``, and exposes ``plan_body(...) -> BodyPlan``
as the single source of truth shared by scheduling, costing, and code emission.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from .....graph import Region
from .....ir import AxisAffine, TensorProgram, reduced_row_axes
from ....interface import (
    BodyConfig,
    BodyPlan,
    CandidateSet,
    MemoryContract,
    ParticipantContract,
    PipelineContract,
    ProviderRejection,
    ResourceEvidence,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    SyncContract,
    TileContract,
)
from ...config import (
    counted_gemv_enabled,
    gemv_enabled,
    gemv_paired_enabled,
    quack_gemm_enabled,
)
from ...interface import TargetFacts, widened_participants
from ..expr_emit import (
    HALF_DTYPES,
    binding_indices,
    cast_expression,
    cutlass_dtype,
    emit_expression,
    ordered_reduction_operator,
)
from ..generic import layouts_for_program
from .gemm_common import paired_contraction

PROVIDER_NAME = "contraction"
WARP_ROW_THREADS = 256
WARP_ROW_WARPS = WARP_ROW_THREADS // 32
WARP_ROW_MAX_ROWS = 3
WARP_ROW_PAIRED_MAX_ROWS = 2
WARP_ROW_VECTORS = 2
WARP_ROW_MIN_STAGES = 2
WARP_ROW_MAX_STAGES = 3
WARP_ROW_MAX_SHARED_BYTES = 72 * 1024
WARP_ROW_PARTITION_MAX_ROWS = 16
_DEFAULT_CTA_SMEM_BYTES = 228 * 1024


@dataclass(frozen=True)
class GeneratedContractionBody:
    """Device-callable warp-row contraction body implementing ``GeneratedBody``."""

    source: str
    threads_per_worker: int = WARP_ROW_THREADS
    tile_count: int = 1
    work_step: int = 1
    scratch_elements: int = 0
    phase_floats: int = 0
    phase_counters: int = 0


@dataclass(frozen=True)
class WarpRowPlan:
    """Single source of truth for warp-row contraction geometry and staging."""

    mode: str  # "balanced_1wave" | "balanced_multipass" | "tiled"
    threads: int
    warps: int
    columns: int
    reduction: int
    eff_reduction: int
    is_paired: bool
    ways: int
    rows_per_warp: int
    columns_per_tile: int
    vectors: int
    stages: int
    wpr: int
    eff_split_k: int
    groups: int
    n_ctas: int
    num_passes: int
    vec_align: int
    step_elements: int
    steps: int
    k_tail: bool
    chunk: int
    chunk_steps: int
    chunks: int
    direct_ldg: bool
    ring_elements: int
    x_elements: int
    tile_count: int
    scratch_elements: int
    phase_floats: int
    phase_counters: int


# --------------------------------------------------------------------------
# Hardware-derived SMEM, stage, vector, and tile-width sizing


def warp_row_max_shared_bytes(target: TargetFacts | None = None) -> int:
    """Maximum SMEM budget for a warp-row body derived from ``target``."""
    cta_smem = target.max_shared_memory_per_cta if target is not None else _DEFAULT_CTA_SMEM_BYTES
    if quack_gemm_enabled() and cta_smem > WARP_ROW_MAX_SHARED_BYTES + 48 * 1024:
        return ((cta_smem - 48 * 1024) // 4096) * 4096
    return min(WARP_ROW_MAX_SHARED_BYTES, max(32 * 1024, cta_smem - 16 * 1024))


def warp_row_max_rows(target: TargetFacts | None = None, threads: int = WARP_ROW_THREADS) -> int:
    stage_row_bytes = threads * WARP_ROW_MAX_STAGES * WARP_ROW_VECTORS * 16
    return max(WARP_ROW_MAX_ROWS, warp_row_max_shared_bytes(target) // stage_row_bytes)


def warp_row_counted_bytes(target: TargetFacts | None = None) -> int:
    cta_smem = target.max_shared_memory_per_cta if target is not None else _DEFAULT_CTA_SMEM_BYTES
    budget = warp_row_max_shared_bytes(target)
    if quack_gemm_enabled():
        if cta_smem >= 192 * 1024:
            return max(budget, ((cta_smem - 20 * 1024) // 4096) * 4096)
        return budget
    return min(68 * 1024, budget)


def warp_row_free_cta_max_rows(
    target: TargetFacts | None = None, threads: int = WARP_ROW_THREADS
) -> int:
    """Maximum rows/warp for a counted consumer running on free CTAs."""
    min_stage_row_bytes = threads * WARP_ROW_MIN_STAGES * WARP_ROW_VECTORS * 16
    return max(
        WARP_ROW_MAX_ROWS,
        (warp_row_counted_bytes(target) - 16 * 1024) // min_stage_row_bytes,
    )


def warp_row_single_chunk_max(target: TargetFacts | None = None) -> int:
    """Single-chunk activation limit (16-bit elements) derived from SMEM capacity."""
    return 32768 if warp_row_max_shared_bytes(target) >= 160 * 1024 else 16384


def warp_row_enabled() -> bool:
    return gemv_enabled()


def warp_row_paired_enabled() -> bool:
    return gemv_paired_enabled()


def is_warp_row_body(body: BodyConfig) -> bool:
    """True for a single-row CUDA-core warp-row contraction config."""
    return (
        body.provider == PROVIDER_NAME
        and body.tiles.accelerator_op_family is None
        and body.tiles.worker_tile_shape[0] == 1
    )


def reduction_size(program: TensorProgram) -> int:
    return next(
        domain.size for domain in program.iteration_domains if domain.axis in program.reduction_axes
    )


def paired(program: TensorProgram) -> bool:
    return paired_contraction(program)


def warp_row_vectors(
    rows: int, ways: int, target: TargetFacts | None = None, threads: int = WARP_ROW_THREADS
) -> int:
    two = threads * WARP_ROW_MIN_STAGES * rows * ways * 2 * 16
    return WARP_ROW_VECTORS if two <= warp_row_max_shared_bytes(target) else 1


def warp_row_x_chunk() -> int:
    return 2048


def x_chunk(step_elements: int) -> int:
    return max(step_elements, warp_row_x_chunk() // step_elements * step_elements)


def x_elements_for(reduction: int, vectors: int) -> int:
    chunk = x_chunk(256 * vectors)
    return -(-reduction // chunk) * chunk


def ring_bytes(
    threads: int,
    stages: int,
    rows_per_warp: int,
    ways: int,
    vectors: int = WARP_ROW_VECTORS,
) -> int:
    return threads * stages * rows_per_warp * ways * vectors * 16


def body_bytes(
    threads: int, stages: int, rows_per_warp: int, ways: int, vectors: int, reduction: int
) -> int:
    return (
        ring_bytes(threads, stages, rows_per_warp, ways, vectors)
        + x_elements_for(reduction, vectors) * 2
    )


def warp_row_stages(
    reduction: int,
    rows: int,
    ways: int,
    threads: int = WARP_ROW_THREADS,
    vectors: int = WARP_ROW_VECTORS,
    target: TargetFacts | None = None,
    max_shared_bytes: int | None = None,
) -> int:
    max_shared = (
        max_shared_bytes if max_shared_bytes is not None else warp_row_max_shared_bytes(target)
    )
    max_stages = 4 if max_shared > WARP_ROW_MAX_SHARED_BYTES else WARP_ROW_MAX_STAGES
    steps = -(-reduction // (256 * vectors))
    stages = max(WARP_ROW_MIN_STAGES, min(max_stages, steps))
    while stages > 1 and body_bytes(threads, stages, rows, ways, vectors, reduction) > max_shared:
        stages -= 1
    return stages


def config_vectors(config: BodyConfig) -> int:
    match = re.search(r"_v(\d+)(?:_|$)", config.name)
    return int(match.group(1)) if match else WARP_ROW_VECTORS


def warp_row_columns(
    columns: int,
    workers: int,
    paired_: bool,
    target: TargetFacts | None = None,
    threads: int = WARP_ROW_THREADS,
) -> int:
    warps = threads // 32
    if paired_:
        limit = WARP_ROW_PAIRED_MAX_ROWS
    elif (
        columns > workers * warps * WARP_ROW_MAX_ROWS * 4
        and warp_row_max_shared_bytes(target) > WARP_ROW_MAX_SHARED_BYTES
    ):
        limit = 4
    else:
        limit = WARP_ROW_MAX_ROWS
    per_warp = -(-columns // (workers * warps))
    return warps * max(1, min(limit, per_warp))


def interval_warp_row_columns(
    columns: list[int],
    workers: int,
    paired_: bool = False,
    max_rows: int | None = None,
    target: TargetFacts | None = None,
    threads: int = WARP_ROW_THREADS,
) -> int | None:
    warps = threads // 32
    limit = max_rows or (
        WARP_ROW_PAIRED_MAX_ROWS if paired_ else warp_row_max_rows(target, threads=threads)
    )
    for per_warp in range(1, limit + 1):
        tile = warps * per_warp
        if sum(-(-count // tile) for count in columns) <= workers:
            return tile
    return None


def _config_name(
    columns: int,
    stages: int,
    is_paired: bool,
    epilogue: bool,
    vectors: int = WARP_ROW_VECTORS,
) -> str:
    return (
        f"contraction_r{columns}_s{stages}"
        + (f"_v{vectors}" if vectors != WARP_ROW_VECTORS else "")
        + ("_paired" if is_paired else "")
        + ("_epilogue" if epilogue else "")
    )


def warp_row_with_columns(
    config: BodyConfig,
    columns: int,
    max_rows: int | None = None,
    target: TargetFacts | None = None,
    max_shared_bytes: int | None = None,
) -> BodyConfig:
    threads = config.participants.participating_threads
    warps = threads // 32
    is_paired = "_paired" in config.name
    limit = max_rows or (
        WARP_ROW_PAIRED_MAX_ROWS if is_paired else warp_row_max_rows(target, threads=threads)
    )
    per_warp = max(1, min(limit, columns // warps))
    columns = per_warp * warps
    reduction = config.tiles.reduction_tile[0]
    ways = 2 if is_paired else 1
    vectors = warp_row_vectors(per_warp, ways, target=target, threads=threads)
    stages = warp_row_stages(
        reduction,
        per_warp,
        ways,
        threads,
        vectors,
        target=target,
        max_shared_bytes=max_shared_bytes,
    )
    epilogue = config.name.endswith("_epilogue")
    return replace(
        config,
        name=_config_name(columns, stages, is_paired, epilogue, vectors),
        tiles=replace(
            config.tiles,
            worker_tile_shape=(1, columns),
            work_partition=f"{columns} output columns per CTA, {per_warp} per warp",
        ),
        pipeline=replace(config.pipeline, stage_count=stages),
        scratch=replace(
            config.scratch,
            size_bytes=body_bytes(threads, stages, per_warp, ways, vectors, reduction),
        ),
        sync=replace(config.sync, publish_block_elements=columns),
    )


def warp_row_counted_stages(
    config: BodyConfig, target: TargetFacts | None = None
) -> BodyConfig:
    threads = config.participants.participating_threads
    per_warp = config.tiles.worker_tile_shape[1] // (threads // 32)
    is_paired = "_paired" in config.name
    ways = 2 if is_paired else 1
    vectors = config_vectors(config)
    reduction = config.tiles.reduction_tile[0]
    steps = -(-reduction // (256 * vectors))
    stages = config.pipeline.stage_count
    max_counted = warp_row_counted_bytes(target)
    while (
        stages < steps
        and body_bytes(threads, stages + 1, per_warp, ways, vectors, reduction) <= max_counted
    ):
        stages += 1
    if stages <= config.pipeline.stage_count:
        return config
    return replace(
        config,
        name=_config_name(
            config.tiles.worker_tile_shape[1],
            stages,
            is_paired,
            config.name.endswith("_epilogue"),
            vectors,
        ),
        pipeline=replace(config.pipeline, stage_count=stages),
        scratch=replace(
            config.scratch,
            size_bytes=body_bytes(threads, stages, per_warp, ways, vectors, reduction),
        ),
    )


def warp_row_max_legal_rows(
    ways: int, reduction: int, max_smem: int, threads: int = WARP_ROW_THREADS
) -> int:
    best = 1
    for rows in range(1, 33):
        for vec in (WARP_ROW_VECTORS, 1):
            if body_bytes(threads, WARP_ROW_MIN_STAGES, rows, ways, vec, reduction) <= max_smem:
                best = rows
                break
        else:
            break
    return best


def warp_row_wave_candidates(
    columns: int,
    ways: int,
    reduction: int,
    active_workers: int,
    max_smem: int,
    *,
    threads: int = WARP_ROW_THREADS,
) -> tuple[int, ...]:
    warps = threads // 32
    max_r = warp_row_max_legal_rows(ways, reduction, max_smem, threads=threads)
    best_by_waves: dict[int, int] = {}
    for r in range(1, max_r + 1):
        tiles = -(-columns // (warps * r))
        waves = -(-tiles // max(1, active_workers))
        best_by_waves.setdefault(waves, r)
    return tuple(sorted(set(best_by_waves.values()))) or (1,)


def norm_staging_enabled(override: bool | None = None) -> bool:
    return bool(override) if override is not None else False


def fusable_norm(norm: TensorProgram, program: TensorProgram) -> str | None:
    """Return why row reduction ``norm`` cannot fold into activation staging, or None."""
    if norm.family != "reduction" or norm.post is None or len(norm.reduction_axes) != 1:
        return "not a row reduction with a post expression"
    if ordered_reduction_operator(norm.combine) != "add":
        return "only summed statistics fold"
    rows = reduced_row_axes(norm)
    if rows is None:
        return "data-dependent indices"
    reduction = reduction_size(program)
    (reduced,) = [domain for domain in norm.iteration_domains if domain.axis in norm.reduction_axes]
    outputs = [domain for domain in norm.iteration_domains if domain.axis not in norm.reduction_axes]
    features = [domain for domain in outputs if domain.axis not in rows]
    if reduced.size != reduction or any(domain.size != 1 for domain in outputs if domain.axis in rows):
        return "the norm must reduce one row of the contraction's K"
    if [domain.size for domain in features if domain.size != 1] != [reduction]:
        return "the norm's output must be one row of K features"
    if norm.store.dtype != program.loads[0].dtype:
        return "the norm must store the activation's dtype"
    if reduction > warp_row_single_chunk_max() or reduction % 8:
        return "the activation must be staged in one chunk"
    return None


# --------------------------------------------------------------------------
# Post expression & residual preload helpers (stateless, explicit load_exprs)


def residual_preload_info(program: TensorProgram, weights: int) -> tuple[str, int] | None:
    """Return ``(load_id, binding_index)`` when post reads one contiguous 1D ``o1`` operand."""
    extra = program.loads[1 + weights :]
    if len(extra) != 1:
        return None
    load = extra[0]
    if not load.axes or load.axes[-1] != "o1" or not load.strides or load.strides[-1] != 1:
        return None
    if load.source_shape is None or len(load.source_shape) != len(load.axes):
        return None
    if any(ax != "o1" and ax != "o0" and ax != 0 for ax in load.axes[:-1]):
        return None
    if any(sz != 1 for sz in load.source_shape[:-1]):
        return None
    if load.source_shape[-1] != program.store.shape[1]:
        return None
    indices = binding_indices(program.loads)
    return load.id, indices[load.id]


def post_code(
    program: TensorProgram,
    coordinates: tuple[str, ...] = ("o0", "o1"),
    load_exprs: dict[str, str] | None = None,
) -> str:
    if program.post is None:
        element = (
            cutlass_dtype(program.store.dtype)
            if program.store.dtype in HALF_DTYPES
            else "cutlass.Float32"
        )
        return f"accumulator.to({element})"
    value = emit_expression(
        program.post,
        binding_indices(program.loads),
        {name: name for name in coordinates},
        tuple(program.loads),
        load_exprs=load_exprs,
    )
    return cast_expression(value, program.store.dtype).code


def _epilogue_operand_rejection(
    program: TensorProgram, weights: int, coordinates: tuple[str, ...]
) -> str | None:
    for load in program.loads[1 + weights :]:
        for axis in load.axes:
            references = (
                (axis,)
                if isinstance(axis, str)
                else tuple(term.axis for term in axis.terms)
                if isinstance(axis, AxisAffine)
                else ()
                if isinstance(axis, int)
                else None
            )
            if references is None or not set(references) <= set(coordinates):
                return "epilogue operands must be indexed by the output coordinates"
    return None


def warp_row_rejection(
    program: TensorProgram, target: TargetFacts, policy: SelectionPolicy
) -> str | None:
    if program.family != "contraction":
        return "provider supports contraction only"
    if policy.mode != "decode" or not policy.table_launch:
        return "warp-row contractions run decode table launches"
    if not target.supports_cp_async:
        return "warp-row contractions stream weights with cp.async (sm80+)"
    is_paired = paired(program)
    if is_paired and not warp_row_paired_enabled():
        return "paired warp-row contractions are off (MEGABAKE_GEMV_PAIRED=0)"
    if len(program.store.shape) != 2 or program.store.shape[0] != 1:
        return "warp-row contractions take one output row"
    columns = program.store.shape[1]
    if program.store.strides != (columns, 1):
        return "warp-row contractions store a contiguous row"
    weight_count = 3 if is_paired else 2
    if len(program.loads) < weight_count:
        return "contraction is missing operands"
    dtypes = {load.dtype for load in program.loads[:weight_count]}
    if len(dtypes) != 1 or next(iter(dtypes)) not in HALF_DTYPES:
        return "warp-row contractions read BF16 or FP16 operands of one type"
    if program.store.dtype not in HALF_DTYPES or program.accumulator_dtype != "torch.float32":
        return "warp-row contractions store BF16/FP16 from an FP32 accumulator"
    reduction = reduction_size(program)
    if reduction % 8:
        return "K must be a multiple of 8 (16-byte vectors)"
    left, right = program.loads[:2]
    left_strides = dict(zip(left.axes, left.strides, strict=True))
    right_strides = dict(zip(right.axes, right.strides, strict=True))
    if left_strides.get("r0") != 1 or set(left_strides) - {"o0", "r0"}:
        return "activation must be K-contiguous"
    if (
        right_strides.get("r0") != 1
        or "o1" not in right_strides
        or set(right_strides) - {"o1", "r0"}
    ):
        return "weights must be [N, K] with K contiguous"
    if right_strides["o1"] % 8:
        return "weight rows must be 16-byte aligned"
    if is_paired:
        second = program.loads[2]
        if dict(zip(second.axes, second.strides, strict=True)) != right_strides:
            return "paired weights must share a layout"
    reason = _epilogue_operand_rejection(program, weight_count - 1, ("o0", "o1"))
    if reason is not None:
        return reason
    try:
        post_code(program)
    except Exception as error:  # noqa: BLE001
        return f"post expression is not supported: {error}"
    return None


# --------------------------------------------------------------------------
# Single-source-of-truth WarpRowPlan construction


def plan_grouped_warp_row_body(
    programs: Sequence[TensorProgram],
    config: BodyConfig,
    workers: int,
    *,
    norm: TensorProgram | None = None,
    target: TargetFacts | None = None,
    max_shared_bytes: int | None = None,
    argmax_fused: bool = False,
) -> WarpRowPlan:
    """Plan a balanced multi-pass warp-row body for single or grouped ``[Q, K, V]`` programs."""
    num_sibs = len(programs)
    rep = programs[0]
    is_paired = num_sibs == 1 and paired(rep)
    ways = 2 if is_paired else 1
    threads = config.participants.participating_threads
    warps = threads // 32
    reduction = reduction_size(rep)
    total_cols = sum(p.store.shape[1] for p in programs)

    if num_sibs > 1:
        total_warps = workers * warps
        max_total_rows = total_cols // total_warps + (1 if total_cols % total_warps else 0)
        smem_budget = (
            max_shared_bytes if max_shared_bytes is not None else warp_row_max_shared_bytes(target)
        )
        max_r_cap = 4
        if 4 < max_total_rows <= 8:
            cand_vecs = warp_row_vectors(max_total_rows, 1, target=target, threads=threads)
            if (
                body_bytes(threads, WARP_ROW_MIN_STAGES, max_total_rows, 1, cand_vecs, reduction)
                <= smem_budget
            ):
                max_r_cap = max_total_rows
        num_passes = max(1, -(-max_total_rows // max_r_cap))
        pass_r = -(-max_total_rows // num_passes)
        vec_align = 1
        vectors = warp_row_vectors(pass_r, 1, target=target, threads=threads)
        grouped_smem_cap = max_shared_bytes
        if pass_r > 4:
            ring_cap = 104 * 1024 + x_elements_for(reduction, vectors) * 2
            grouped_smem_cap = (
                min(grouped_smem_cap, ring_cap) if grouped_smem_cap is not None else ring_cap
            )
        stages = warp_row_stages(
            reduction,
            pass_r,
            1,
            threads,
            vectors,
            target=target,
            max_shared_bytes=grouped_smem_cap,
        )
    else:
        pass_r = config.tiles.worker_tile_shape[1] // warps
        vec_align = (
            pass_r
            if (pass_r in {2, 4} and total_cols % pass_r == 0 and total_cols >= workers * pass_r)
            else 1
        )
        total_units = total_cols // vec_align
        max_cta_u = total_units // workers + (1 if total_units % workers else 0)
        max_warp_rows = -(-max_cta_u // warps) * vec_align
        num_passes = max(1, -(-max_warp_rows // pass_r))
        vectors = config_vectors(config)
        stages = config.pipeline.stage_count
        if max_shared_bytes is not None:
            stages = min(
                stages,
                warp_row_stages(
                    reduction,
                    pass_r,
                    ways,
                    threads,
                    vectors,
                    target=target,
                    max_shared_bytes=max_shared_bytes,
                ),
            )

    step_elements = 256 * vectors
    steps = -(-reduction // step_elements)
    k_tail = reduction % step_elements != 0
    slots = pass_r * ways * vectors
    direct_ldg = (
        num_sibs > 1
        and num_passes == 1
        and steps <= 4
        and stages >= steps
        and pass_r <= 3
        and not k_tail
    )
    ring_elements = 0 if direct_ldg else threads * stages * slots * 8
    x_elements = x_elements_for(reduction, vectors)
    scratch_elements = max(
        (ring_elements + x_elements) // 2 + (warps if norm is not None else 0),
        (warps + 1) * 2 if argmax_fused else 0,
    )
    return WarpRowPlan(
        mode="balanced_multipass",
        threads=threads,
        warps=warps,
        columns=total_cols,
        reduction=reduction,
        eff_reduction=reduction,
        is_paired=is_paired,
        ways=ways,
        rows_per_warp=pass_r,
        columns_per_tile=pass_r * warps,
        vectors=vectors,
        stages=stages,
        wpr=1,
        eff_split_k=1,
        groups=warps,
        n_ctas=workers,
        num_passes=num_passes,
        vec_align=vec_align,
        step_elements=step_elements,
        steps=steps,
        k_tail=k_tail,
        chunk=reduction,
        chunk_steps=steps,
        chunks=1,
        direct_ldg=direct_ldg,
        ring_elements=ring_elements,
        x_elements=x_elements,
        tile_count=workers,
        scratch_elements=scratch_elements,
        phase_floats=2 * max(1, workers) if argmax_fused else 0,
        phase_counters=1 if argmax_fused else 0,
    )


def _plan_balanced_1wave(
    program: TensorProgram,
    config: BodyConfig,
    workers: int,
    *,
    wait_block: int = 0,
    norm: TensorProgram | None = None,
    target: TargetFacts | None = None,
    turnstile_wait: bool = False,
    max_shared_bytes: int | None = None,
    split_k: int = 1,
) -> WarpRowPlan:
    threads = config.participants.participating_threads
    warps = threads // 32
    columns = program.store.shape[1]
    reduction = reduction_size(program)
    use_split_k = (
        split_k > 1
        and workers % split_k == 0
        and not wait_block
        and norm is None
        and reduction % (split_k * 8) == 0
    )
    eff_split_k = split_k if use_split_k else 1
    n_ctas = workers // eff_split_k if use_split_k else workers
    eff_reduction = reduction // eff_split_k if use_split_k else reduction
    cta_base = columns // n_ctas
    cta_rem = columns % n_ctas
    max_cta_rows = cta_base + (1 if cta_rem else 0)
    max_r_1 = -(-max_cta_rows // warps)
    wpr = 1
    smem_cap_1w = (
        min(
            max_shared_bytes,
            warp_row_counted_bytes(target)
            if (wait_block or turnstile_wait)
            else warp_row_max_shared_bytes(target),
        )
        if max_shared_bytes is not None
        else (
            warp_row_counted_bytes(target)
            if (wait_block or turnstile_wait)
            else warp_row_max_shared_bytes(target)
        )
    )
    if (
        not use_split_k
        and norm is None
        and not wait_block
        and warps >= 8
        and eff_reduction >= 512
        and eff_reduction % 8 == 0
    ):
        for cand_wpr in (4, 2):
            if warps % cand_wpr != 0 or eff_reduction < cand_wpr * 256:
                continue
            groups_c = warps // cand_wpr
            max_r_c = -(-max_cta_rows // groups_c)
            vecs_c = warp_row_vectors(max_r_c, 1, target=target, threads=threads)
            red_bytes_c = groups_c * max_r_c * cand_wpr * 4
            fits_c = (
                1 <= max_r_c <= WARP_ROW_PARTITION_MAX_ROWS
                and body_bytes(threads, WARP_ROW_MIN_STAGES, max_r_c, 1, vecs_c, eff_reduction)
                + red_bytes_c
                <= smem_cap_1w
            )
            imbalance_gain = (
                max_cta_rows > 0
                and max_r_1 * warps > max_cta_rows
                and (max_r_c * groups_c) / max_cta_rows
                < (max_r_1 * warps) / max_cta_rows - 0.10
            )
            under_subscribed = 0 < max_cta_rows <= groups_c
            if fits_c and (
                (cand_wpr == 2 and (threads >= 512 or imbalance_gain or under_subscribed))
                or (cand_wpr == 4 and under_subscribed and eff_reduction >= 1024)
            ):
                wpr = cand_wpr
                break

    groups = warps // wpr
    max_r = -(-max_cta_rows // groups)
    vectors = warp_row_vectors(max_r, 1, target=target, threads=threads)
    if (
        vectors > 1
        and eff_reduction % (wpr * 256 * vectors) != 0
        and eff_reduction < wpr * 256 * vectors * 2
    ):
        vectors = 1
    red_bytes = groups * max_r * wpr * 4 if wpr > 1 else 0
    eff_smem_limit = (
        max(0, max_shared_bytes - red_bytes)
        if max_shared_bytes is not None
        else max(0, smem_cap_1w - red_bytes)
    )
    step_elements = (wpr * 256) * vectors
    steps = -(-eff_reduction // step_elements)
    want_single_chunk_x = not wait_block and norm is None and 12288 < eff_reduction <= 24576
    x_reserve_bytes = (
        (-(-eff_reduction // step_elements) * step_elements) * 2 if want_single_chunk_x else 0
    )
    stages = warp_row_stages(
        eff_reduction,
        max_r,
        1,
        threads,
        vectors,
        target=target,
        max_shared_bytes=(
            max(0, eff_smem_limit - x_reserve_bytes)
            if x_reserve_bytes
            and body_bytes(threads, WARP_ROW_MIN_STAGES, max_r, 1, vectors, eff_reduction)
            + x_reserve_bytes
            <= eff_smem_limit
            else eff_smem_limit
        ),
    )
    stages = max(1, min(stages, steps))
    if wait_block or turnstile_wait:
        max_counted = (
            min(max_shared_bytes, warp_row_counted_bytes(target))
            if max_shared_bytes is not None
            else warp_row_counted_bytes(target)
        ) - red_bytes
        ring_budget = (
            max_counted - x_reserve_bytes
            if x_reserve_bytes
            and body_bytes(threads, stages, max_r, 1, vectors, eff_reduction) + x_reserve_bytes
            <= max_counted
            else max_counted
        )
        while (
            stages < steps
            and body_bytes(threads, stages + 1, max_r, 1, vectors, eff_reduction) <= ring_budget
        ):
            stages += 1

    k_tail = eff_reduction % step_elements != 0
    slots = max_r * vectors
    ring_elements = threads * stages * slots * 8
    chunk = x_chunk(step_elements)
    if wait_block and max_r > warp_row_max_rows(target, threads=threads):
        chunk = max(step_elements, 512 // step_elements * step_elements)
    elif (
        not wait_block
        and norm is None
        and (
            eff_reduction <= 12288
            or (
                eff_reduction <= 24576
                and ring_elements * 2
                + red_bytes
                + (-(-eff_reduction // step_elements) * step_elements) * 2
                <= eff_smem_limit
            )
        )
    ):
        chunk = -(-eff_reduction // step_elements) * step_elements
    chunk_steps = chunk // step_elements
    chunks = -(-eff_reduction // chunk)
    x_elements = -(-eff_reduction // chunk) * chunk
    direct_ldg = (
        not use_split_k
        and wpr == 1
        and chunks == 1
        and steps <= 4
        and stages >= steps
        and max_r <= 3
        and eff_reduction % 8 == 0
    )
    if direct_ldg:
        ring_elements = 0
    scratch_elements = max(
        (ring_elements + x_elements) // 2
        + (groups * max_r * wpr if wpr > 1 else 0)
        + (warps if norm is not None else 0),
        2 if use_split_k else 0,
    )
    return WarpRowPlan(
        mode="balanced_1wave",
        threads=threads,
        warps=warps,
        columns=columns,
        reduction=reduction,
        eff_reduction=eff_reduction,
        is_paired=False,
        ways=1,
        rows_per_warp=max_r,
        columns_per_tile=max_r * groups,
        vectors=vectors,
        stages=stages,
        wpr=wpr,
        eff_split_k=eff_split_k,
        groups=groups,
        n_ctas=n_ctas,
        num_passes=1,
        vec_align=1,
        step_elements=step_elements,
        steps=steps,
        k_tail=k_tail,
        chunk=chunk,
        chunk_steps=chunk_steps,
        chunks=chunks,
        direct_ldg=direct_ldg,
        ring_elements=ring_elements,
        x_elements=x_elements,
        tile_count=workers,
        scratch_elements=scratch_elements,
        phase_floats=eff_split_k * columns if use_split_k else 0,
        phase_counters=n_ctas if use_split_k else 0,
    )


def plan_warp_row_body(
    program: TensorProgram,
    config: BodyConfig,
    *,
    workers: int | None = None,
    wait_block: int = 0,
    publish_tile: bool = False,
    norm: TensorProgram | None = None,
    target: TargetFacts | None = None,
    turnstile_wait: bool = False,
    max_shared_bytes: int | None = None,
    argmax_fused: bool = False,
    split_k: int = 1,
) -> WarpRowPlan:
    """Single source of truth choosing the warp-row execution mode, tile count,
    stage count, chunking, and scratch size."""
    is_paired = paired(program)
    ways = 2 if is_paired else 1
    threads = config.participants.participating_threads
    warps = threads // 32
    columns_per_tile = config.tiles.worker_tile_shape[1]
    rows = columns_per_tile // warps
    stages = config.pipeline.stage_count
    vectors = config_vectors(config)
    columns = program.store.shape[1]
    reduction = reduction_size(program)
    if max_shared_bytes is not None:
        stages = min(
            stages,
            warp_row_stages(
                reduction,
                rows,
                ways,
                threads,
                vectors,
                target=target,
                max_shared_bytes=max_shared_bytes,
            ),
        )
    tiles = -(-columns // columns_per_tile)

    if (
        workers is not None
        and workers > 1
        and not publish_tile
        and not wait_block
        and tiles > workers
        and tiles % workers != 0
        and reduction <= warp_row_single_chunk_max(target)
        and (is_paired or columns > workers * columns_per_tile)
    ):
        return plan_grouped_warp_row_body(
            [program],
            config,
            workers,
            norm=norm,
            target=target,
            max_shared_bytes=max_shared_bytes,
            argmax_fused=argmax_fused,
        )

    if (
        workers is not None
        and workers > 1
        and not is_paired
        and not publish_tile
        and not argmax_fused
        and columns > columns_per_tile
        and (tiles != workers or columns % columns_per_tile != 0 or split_k > 1)
    ):
        eff_split_k = (
            split_k
            if (
                split_k > 1
                and workers % split_k == 0
                and not wait_block
                and norm is None
                and reduction % (split_k * 8) == 0
            )
            else 1
        )
        n_ctas = workers // eff_split_k
        eff_red = reduction // eff_split_k
        max_r = -(-columns // (n_ctas * warps))
        row_cap = (
            WARP_ROW_PARTITION_MAX_ROWS
            if (wait_block or eff_split_k > 1)
            else warp_row_max_rows(target, threads=threads)
        )
        smem_limit = (
            min(
                max_shared_bytes,
                warp_row_counted_bytes(target)
                if (wait_block or eff_split_k > 1)
                else warp_row_max_shared_bytes(target),
            )
            if max_shared_bytes is not None
            else (
                warp_row_counted_bytes(target)
                if (wait_block or eff_split_k > 1)
                else warp_row_max_shared_bytes(target)
            )
        )
        if (
            1 <= max_r <= row_cap
            and body_bytes(
                threads,
                WARP_ROW_MIN_STAGES,
                max_r,
                1,
                warp_row_vectors(max_r, 1, target=target, threads=threads),
                eff_red,
            )
            <= smem_limit
        ):
            return _plan_balanced_1wave(
                program,
                config,
                workers,
                wait_block=wait_block,
                norm=norm,
                target=target,
                turnstile_wait=turnstile_wait,
                max_shared_bytes=max_shared_bytes,
                split_k=eff_split_k,
            )

    step_elements = 256 * vectors
    steps = -(-reduction // step_elements)
    k_tail = reduction % step_elements != 0
    slots = rows * ways * vectors
    ring_elements = threads * stages * slots * 8
    chunk = x_chunk(step_elements)
    if wait_block and workers is not None and tiles <= workers:
        chunk = max(step_elements, 512 // step_elements * step_elements)
    elif not wait_block and norm is not None and reduction <= warp_row_single_chunk_max(target):
        chunk = -(-reduction // step_elements) * step_elements
    chunk_steps = chunk // step_elements
    chunks = -(-reduction // chunk)
    x_elements = max(x_elements_for(reduction, vectors), -(-reduction // chunk) * chunk)
    scratch_elements = max(
        (ring_elements + x_elements) // 2 + (warps if norm is not None else 0),
        (warps + 1) * 2 if argmax_fused else 0,
    )
    phase_floats = (
        2 * max(1, min(workers, tiles) if workers is not None else tiles) if argmax_fused else 0
    )
    return WarpRowPlan(
        mode="tiled",
        threads=threads,
        warps=warps,
        columns=columns,
        reduction=reduction,
        eff_reduction=reduction,
        is_paired=is_paired,
        ways=ways,
        rows_per_warp=rows,
        columns_per_tile=columns_per_tile,
        vectors=vectors,
        stages=stages,
        wpr=1,
        eff_split_k=1,
        groups=warps,
        n_ctas=tiles,
        num_passes=1,
        vec_align=1,
        step_elements=step_elements,
        steps=steps,
        k_tail=k_tail,
        chunk=chunk,
        chunk_steps=chunk_steps,
        chunks=chunks,
        direct_ldg=False,
        ring_elements=ring_elements,
        x_elements=x_elements,
        tile_count=tiles,
        scratch_elements=scratch_elements,
        phase_floats=phase_floats,
        phase_counters=1 if argmax_fused else 0,
    )


# --------------------------------------------------------------------------
# Config builder & UniversalContractionProvider


def warp_row_config(
    region: Region,
    program: TensorProgram,
    workers: int,
    threads: int = WARP_ROW_THREADS,
    target: TargetFacts | None = None,
) -> BodyConfig:
    can_wait = counted_gemv_enabled()
    is_paired = paired(program)
    ways = 2 if is_paired else 1
    columns_per_tile = warp_row_columns(
        program.store.shape[1], workers, is_paired, target=target, threads=threads
    )
    per_warp = columns_per_tile // (threads // 32)
    reduction = reduction_size(program)
    vectors = warp_row_vectors(per_warp, ways, target=target, threads=threads)
    stages = warp_row_stages(reduction, per_warp, ways, threads, vectors, target=target)
    epilogue = len(program.loads) > (3 if is_paired else 2)
    scratch_bytes = body_bytes(threads, stages, per_warp, ways, vectors, reduction)
    return BodyConfig(
        selection_preference=-2,
        provider=PROVIDER_NAME,
        name=_config_name(columns_per_tile, stages, is_paired, epilogue, vectors),
        semantic=SemanticContract(
            operation_family="contraction",
            source_op_ids=region.source_op_ids,
            numerical_policy="source_semantics",
        ),
        layouts=layouts_for_program(program, alignment_bytes=16),
        tiles=TileContract(
            worker_tile_shape=(1, columns_per_tile),
            group_shape=(1, 1),
            work_partition=f"{columns_per_tile} output columns per CTA, {per_warp} per warp",
            accelerator_op_family=None,
            reduction_tile=(reduction,),
        ),
        participants=ParticipantContract(
            participating_threads=threads,
            waiting_threads=threads,
            participant_roles=("warp_row",) * (threads // 32),
            private_state_per_thread=64,
        ),
        pipeline=PipelineContract(
            stage_count=stages,
            barriers=(),
        ),
        scratch=ScratchContract(
            owner="cta",
            size_bytes=scratch_bytes,
            alignment_bytes=128 if (target is not None and target.supports_tma) else 16,
            memory_space="smem",
        ),
        evidence=ResourceEvidence(
            measured=False,
            source="warp-row cp.async contraction (bodies/contraction/provider.py)",
            revision="contraction_v2",
            resources={"threads": threads, "shared_bytes": scratch_bytes},
            measurements={},
        ),
        sync=SyncContract(
            publish_block_elements=columns_per_tile,
            supports_counted_wait=can_wait,
            wait_mechanism="self" if can_wait else "none",
        ),
        memory=MemoryContract(inplace_output_accumulation=True),
    )


class UniversalContractionProvider:
    """Pure CuTe-DSL warp-row contractions for every CUDA target (sm80..sm121)."""

    provider_name = PROVIDER_NAME

    def describe_work(self, program: TensorProgram, config: BodyConfig, ctx: Any) -> Any:
        from ...planning.costmodel import gemm_work

        tree = ctx.tree
        items = max(1, ctx.items)
        if (
            is_warp_row_body(config)
            and not paired(program)
            and ctx.workers > 1
            and program.store.shape
        ):
            columns = program.store.shape[1]
            warps = max(1, config.participants.participating_threads // 32)
            max_r = -(-columns // (ctx.workers * warps))
            if 1 <= max_r <= warp_row_max_rows():
                items = min(ctx.workers, columns)
        return gemm_work(
            ctx.region_id,
            tree,
            tiles=items,
            tile_bytes=ctx.bytes_moved / items,
            tile_flops=ctx.flops / items,
            staged=False,
        )

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        def reject(reason: str) -> CandidateSet:
            return CandidateSet((), (ProviderRejection(self.provider_name, reason),))

        if not policy.allow_tuned:
            return reject("tuned providers disabled")
        if not region.tensor_programs or len(region.tensor_programs) != 1:
            return reject("region has no single tensor program")
        program = region.tensor_programs[0]
        if not isinstance(program, TensorProgram) or program.family != "contraction":
            return reject("provider supports contraction only")
        if program.store.shape and program.store.shape[0] == 1 and len(program.store.shape) == 2:
            if not warp_row_enabled():
                return reject("warp-row contractions are off (MEGABAKE_GEMV=0)")
            reason = warp_row_rejection(program, target, policy)
            if reason is not None:
                return reject(reason)
            wr_threads = int(
                getattr(policy.target_options, "warp_row_threads", WARP_ROW_THREADS)
                or WARP_ROW_THREADS
            )
            return CandidateSet(
                (
                    warp_row_config(
                        region,
                        program,
                        target.multiprocessor_count,
                        threads=wr_threads,
                        target=target,
                    ),
                ),
                (),
            )
        return reject("provider supports single-row (M=1) 2-D contractions only")

    def plan_body(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        wait_block: int = 0,
        publish_tile: bool = False,
        norm: TensorProgram | None = None,
        target: TargetFacts | None = None,
        turnstile_wait: bool = False,
        max_shared_bytes: int | None = None,
        argmax_fused: bool = False,
        split_k: int = 1,
        **options: Any,
    ) -> BodyPlan:
        plan = plan_warp_row_body(
            program,
            config,
            workers=workers,
            wait_block=wait_block,
            publish_tile=publish_tile,
            norm=norm,
            target=target,
            turnstile_wait=turnstile_wait,
            max_shared_bytes=max_shared_bytes,
            argmax_fused=argmax_fused,
            split_k=split_k,
        )
        return BodyPlan(
            tile_count=plan.tile_count,
            threads_per_worker=plan.threads,
            scratch_bytes=plan.scratch_elements * 4,
            work_step=1,
            details=plan,
        )

    def emit(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        wait_block: int = 0,
        publish_tile: bool = False,
        norm: TensorProgram | None = None,
        target: TargetFacts | None = None,
        turnstile_wait: bool = False,
        epilogue_only_turnstile: bool = False,
        max_shared_bytes: int | None = None,
        argmax_fused: bool = False,
        split_k: int = 1,
        **options: Any,
    ) -> GeneratedContractionBody:
        from .emit import emit_warp_row_body

        return emit_warp_row_body(
            program,
            config,
            wait_block=wait_block,
            publish_tile=publish_tile,
            norm=norm,
            workers=workers,
            target=target,
            turnstile_wait=turnstile_wait,
            epilogue_only_turnstile=epilogue_only_turnstile,
            max_shared_bytes=max_shared_bytes,
            argmax_fused=argmax_fused,
            split_k=split_k,
        )

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig:
        old_warps = config.participants.participating_threads // 32
        new_warps = threads // 32
        if new_warps > old_warps:
            per_warp = max(1, config.tiles.worker_tile_shape[1] // new_warps)
        else:
            per_warp = config.tiles.worker_tile_shape[1] // old_warps
        widened = replace(config, participants=widened_participants(config, threads))
        return warp_row_with_columns(
            widened,
            per_warp * new_warps,
            max_shared_bytes=max(config.scratch.size_bytes, 16 * 1024),
        )


__all__ = [
    "PROVIDER_NAME",
    "WARP_ROW_MAX_ROWS",
    "WARP_ROW_MAX_SHARED_BYTES",
    "WARP_ROW_MAX_STAGES",
    "WARP_ROW_MIN_STAGES",
    "WARP_ROW_PAIRED_MAX_ROWS",
    "WARP_ROW_PARTITION_MAX_ROWS",
    "WARP_ROW_THREADS",
    "WARP_ROW_VECTORS",
    "WARP_ROW_WARPS",
    "GeneratedContractionBody",
    "UniversalContractionProvider",
    "WarpRowPlan",
    "body_bytes",
    "config_vectors",
    "fusable_norm",
    "interval_warp_row_columns",
    "is_warp_row_body",
    "norm_staging_enabled",
    "paired",
    "plan_grouped_warp_row_body",
    "plan_warp_row_body",
    "post_code",
    "reduction_size",
    "residual_preload_info",
    "ring_bytes",
    "warp_row_columns",
    "warp_row_config",
    "warp_row_counted_bytes",
    "warp_row_counted_stages",
    "warp_row_enabled",
    "warp_row_free_cta_max_rows",
    "warp_row_max_legal_rows",
    "warp_row_max_rows",
    "warp_row_max_shared_bytes",
    "warp_row_paired_enabled",
    "warp_row_rejection",
    "warp_row_single_chunk_max",
    "warp_row_stages",
    "warp_row_vectors",
    "warp_row_wave_candidates",
    "warp_row_with_columns",
    "warp_row_x_chunk",
    "x_chunk",
    "x_elements_for",
]
