"""Universal contraction bodies in pure CuTe DSL, for every CUDA target from
sm80 to sm121 (``UniversalContractionProvider``, provider ``contraction``).

Regime 1, decode (one output row, ``M == 1``): a warp-row contraction.
``out[0, n] = post(sum_k x[k] * W[n, k])`` with ``W`` in ``nn.Linear``'s own
``[N, K]`` layout (K contiguous). Each warp of the CTA owns ``R`` output
columns (a CTA tile is ``8 R`` columns at 256 threads), so no cross-warp
reduction or CTA barrier sits between the loads and the epilogue. Every lane
streams 16-byte weight vectors with ``cp.async`` (``CopyG2SOp``, cache mode
GLOBAL: L2 only, no L1 allocation) into its own slots of an ``S``-stage ring
in the phase's shared-memory slice, ``V`` vectors per row and stage, and
consumes a stage ``S - 1`` commits behind the newest. The copies keep their
bytes out of registers, so a warp keeps ``S * V * R`` 16-byte loads in flight
without a register scoreboard stall. Each lane reads back only the slots it
filled, so a stage needs no barrier: ``cp.async.wait_group`` orders a
thread's own copies. Lanes reduce by shuffles; lane 0 evaluates the program's
post expression (rounding, bias, residual add, a paired gate * up) per row.

Measured standalone against the CTA-split GEMV it replaces (``sm90/gemv``),
H200, kernel time less a 1.1 us launch floor (2026-11-30): 16384 x 2048
24.4 -> 17.0 us (57 -> 82% of HBM SOL, R=4 S=2 V=2), 2048 x 8192 12.5 ->
9.3 us (R=2 S=3 V=2), 3072 x 2048 6.0 -> 4.2 us.

A counted consumer (``schedule._count_gemm_inputs``) waits, per K step and
lane, on the counters of the activation blocks its vectors read before it
reads them; its weight stages are already in flight. A producer publishes one
counter per CTA tile of columns once the tile is stored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any

from ...graph import Region
from ...ir import TensorProgram
from ..interface import (
    BodyConfig,
    CandidateSet,
    CompletionContract,
    MemoryContract,
    ParticipantContract,
    PipelineContract,
    ProviderRejection,
    ResourceEvidence,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    SyncContract,
    TargetFacts,
    TileContract,
    access_effects,
    widened_participants,
)

PROVIDER_NAME = "contraction"
WARP_ROW_THREADS = 256
WARP_ROW_WARPS = WARP_ROW_THREADS // 32
# Output columns per warp (1-3) and per paired warp (1-2: two weight rows each).
WARP_ROW_MAX_ROWS = 3
WARP_ROW_PAIRED_MAX_ROWS = 2
# 16-byte vectors per lane, row and stage, and the stage bounds.
WARP_ROW_VECTORS = 2
WARP_ROW_MIN_STAGES = 2
WARP_ROW_MAX_STAGES = 3
# Shared memory one warp-row body may take: the producer ring sizes itself
# from what generic bodies leave free (72 KiB for G0). On quack launches,
# _WorkerScratch unions with _gemm_scratch, unlocking 144 KiB and R=7 so
# B=1 projections run in 1.00 wave with 3 cp.async stages.
WARP_ROW_MAX_SHARED_BYTES = 72 * 1024


def warp_row_max_shared_bytes(target: TargetFacts | None = None) -> int:
    explicit = os.environ.get("MEGABAKE_WARP_ROW_MAX_SHARED_BYTES")
    if explicit is not None:
        return int(explicit)
    from .sm90.quack_gemm import quack_gemm_enabled

    cta_smem = target.max_shared_memory_per_cta if target is not None else 228 * 1024
    if quack_gemm_enabled("decode") and cta_smem > WARP_ROW_MAX_SHARED_BYTES + 48 * 1024:
        # Unioned _WorkerScratch/_gemm_scratch leaves the CTA's opt-in SMEM
        # minus ~48 KiB of kernel/runtime metadata and alignment headroom.
        return ((cta_smem - 48 * 1024) // 4096) * 4096
    return min(WARP_ROW_MAX_SHARED_BYTES, max(32 * 1024, cta_smem - 16 * 1024))


def warp_row_max_rows(target: TargetFacts | None = None) -> int:
    explicit = os.environ.get("MEGABAKE_WARP_ROW_MAX_ROWS")
    if explicit is not None:
        return int(explicit)
    # Rows per warp whose WARP_ROW_MAX_STAGES 2-vector ring fits available SMEM
    # (256 threads * 3 stages * 2 vecs * 16 B = 24 KiB per row/warp).
    stage_row_bytes = WARP_ROW_THREADS * WARP_ROW_MAX_STAGES * WARP_ROW_VECTORS * 16
    return max(WARP_ROW_MAX_ROWS, warp_row_max_shared_bytes(target) // stage_row_bytes)


def warp_row_counted_bytes(target: TargetFacts | None = None) -> int:
    explicit = os.environ.get("MEGABAKE_WARP_ROW_COUNTED_BYTES")
    if explicit is not None:
        return int(explicit)
    from .sm90.quack_gemm import quack_gemm_enabled

    budget = warp_row_max_shared_bytes(target)
    return budget if quack_gemm_enabled("decode") else min(68 * 1024, budget)


def warp_row_free_cta_max_rows(target: TargetFacts | None = None) -> int:
    """Maximum rows/warp for a counted consumer running on CTAs left free by
    decode attention: derived from the 2-stage ring + 16 KiB activation budget."""
    min_stage_row_bytes = WARP_ROW_THREADS * WARP_ROW_MIN_STAGES * WARP_ROW_VECTORS * 16
    return max(WARP_ROW_MAX_ROWS, (warp_row_counted_bytes(target) - 16 * 1024) // min_stage_row_bytes)

_ELEMENT_TYPES = {"torch.bfloat16": "cutlass.BFloat16", "torch.float16": "cutlass.Float16"}


# Single-chunk activation limit for uncounted warp-row bodies (folded RMSNorm,
# QKV sibling grouping, balanced paired gate+up). 8192 BF16 elements = 16 KiB,
# fitting comfortably inside Hopper SMEM while generalizing to 3B-70B models.
WARP_ROW_SINGLE_CHUNK_MAX = int(os.environ.get("MEGABAKE_WARP_ROW_X_CHUNK", "8192"))


def warp_row_enabled() -> bool:
    """On by default. ``MEGABAKE_GEMV=0`` turns off CUDA-core decode GEMVs."""
    return (
        os.environ.get("MEGABAKE_GEMV", "1") != "0"
        and os.environ.get("MEGABAKE_CONTRACTION_GEMV", "1") == "1"
    )


def warp_row_paired_enabled() -> bool:
    """Paired (gate + up) decode projections as warp-row bodies: on unless
    ``MEGABAKE_CONTRACTION_PAIRED=0``, or ``MEGABAKE_GEMV_PAIRED=0`` when the
    former is unset (the legacy switch keeps paired GEMMs on tensor cores)."""
    value = os.environ.get("MEGABAKE_CONTRACTION_PAIRED")
    if value is not None:
        return value == "1"
    return os.environ.get("MEGABAKE_GEMV_PAIRED", "1") != "0"


def is_warp_row_body(body: BodyConfig) -> bool:
    """A one-output-row CUDA-core body whose CTA tile is ``cta_shape[1]``
    output columns: the legacy GEMV or a regime-1 contraction."""
    return (
        body.provider in {"gemv", PROVIDER_NAME}
        and body.tiles.mma_family is None
        and body.tiles.cta_shape[0] == 1
    )


@dataclass(frozen=True)
class GeneratedContractionBody:
    source: str
    function_name: str = "run"
    threads_per_cta: int = WARP_ROW_THREADS
    tile_count: int = 1
    work_step: int = 1
    scratch_elements: int = 0
    work_iterator_dtype: str = "torch.int64"
    work_iterator_encoding: str = "one output-column tile index per CTA"
    arguments: tuple[str, ...] = ("work_iterator", "tensor_bindings", "scratch", "epilogue")


def _reduction_size(program: TensorProgram) -> int:
    return next(
        domain.size for domain in program.iteration_domains if domain.axis in program.reduction_axes
    )


def paired(program: TensorProgram) -> bool:
    from .sm90.gemm import paired_contraction

    return paired_contraction(program)


# Rows per warp of a consumer that a partitioned interval runs on its own
# CTAs (codegen._partition_counted_intervals): one tile per CTA, so its whole
# K loop overlaps the producer.
WARP_ROW_PARTITION_MAX_ROWS = 16


def warp_row_vectors(rows: int, ways: int, target: TargetFacts | None = None) -> int:
    """16-byte vectors per lane, row and stage: two while the ring of
    WARP_ROW_MIN_STAGES fits warp_row_max_shared_bytes(), else one."""
    two = WARP_ROW_THREADS * WARP_ROW_MIN_STAGES * rows * ways * 2 * 16
    return WARP_ROW_VECTORS if two <= warp_row_max_shared_bytes(target) else 1


def warp_row_stages(
    reduction: int,
    rows: int,
    ways: int,
    threads: int = WARP_ROW_THREADS,
    vectors: int = WARP_ROW_VECTORS,
    target: TargetFacts | None = None,
    max_shared_bytes: int | None = None,
) -> int:
    """Stages of the ring: up to max_stages while there are steps to
    fill them and the body (ring and staged activation) fits its
    shared-memory bound. Counting the activation keeps a wide-K body (Qwen3-
    4B's 9,728-wide down projection: 20 KiB of activation) next to a table
    GEMM's staging within the SM's shared memory."""
    max_shared = max_shared_bytes if max_shared_bytes is not None else warp_row_max_shared_bytes(target)
    max_stages = 4 if max_shared > WARP_ROW_MAX_SHARED_BYTES else WARP_ROW_MAX_STAGES
    steps = -(-reduction // (256 * vectors))
    stages = max(WARP_ROW_MIN_STAGES, min(max_stages, steps))
    while stages > 1 and _body_bytes(threads, stages, rows, ways, vectors, reduction) > max_shared:
        stages -= 1
    return stages


def _ring_bytes(threads: int, stages: int, rows_per_warp: int, ways: int, vectors: int = WARP_ROW_VECTORS) -> int:
    return threads * stages * rows_per_warp * ways * vectors * 16


# The activation is staged into shared memory in chunks of this many
# elements (each a whole number of K steps): one counted wait, copy and CTA
# barrier per chunk, instead of a counter acquire and a dependent global load
# of x on every warp's every K step (8192-K down projections: 16 steps).
# MEGABAKE_WARP_ROW_X_CHUNK overrides it for experiments (16384: one chunk
# for every K up to 16,384, a single wait and barrier before the K loop).
WARP_ROW_X_CHUNK = int(os.environ.get("MEGABAKE_WARP_ROW_X_CHUNK", "2048"))


def _x_chunk(step_elements: int) -> int:
    return max(step_elements, WARP_ROW_X_CHUNK // step_elements * step_elements)


def _x_elements(reduction: int, vectors: int) -> int:
    chunk = _x_chunk(256 * vectors)
    return -(-reduction // chunk) * chunk


def _body_bytes(
    threads: int, stages: int, rows_per_warp: int, ways: int, vectors: int, reduction: int
) -> int:
    """Shared memory of a regime-1 body: its weight ring, then the staged
    activation (16-bit elements)."""
    return _ring_bytes(threads, stages, rows_per_warp, ways, vectors) + _x_elements(reduction, vectors) * 2


def config_vectors(config: BodyConfig) -> int:
    """The vectors per lane, row and stage of a regime-1 config (its ``_v``
    name suffix; WARP_ROW_VECTORS without one)."""
    import re

    match = re.search(r"_v(\d+)(?:_|$)", config.name)
    return int(match.group(1)) if match else WARP_ROW_VECTORS


def warp_row_columns(
    columns: int, workers: int, paired_: bool, target: TargetFacts | None = None
) -> int:
    """CTA tile columns: about one round of tiles over the SMs, a multiple of
    the warp count, at most R columns per warp."""
    warps = WARP_ROW_WARPS
    if paired_:
        limit = WARP_ROW_PAIRED_MAX_ROWS
    elif "MEGABAKE_WARP_ROW_MAX_ROWS" in os.environ:
        limit = int(os.environ["MEGABAKE_WARP_ROW_MAX_ROWS"])
    elif (
        columns > workers * warps * WARP_ROW_MAX_ROWS * 4
        and warp_row_max_shared_bytes(target) > WARP_ROW_MAX_SHARED_BYTES
    ):
        # Multi-wave projections amortize tile-loop overhead with 4 rows/warp
        # when unioned shared memory accommodates the wider stage ring.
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
) -> int | None:
    """Tile columns for independent warp-row bodies sharing one barrier
    interval (q, k and v), so their tiles together fit one round over the
    CTAs; None when no row count in bounds fits."""
    limit = max_rows or (WARP_ROW_PAIRED_MAX_ROWS if paired_ else warp_row_max_rows(target))
    for per_warp in range(1, limit + 1):
        tile = WARP_ROW_WARPS * per_warp
        if sum(-(-count // tile) for count in columns) <= workers:
            return tile
    return None


def warp_row_with_columns(
    config: BodyConfig,
    columns: int,
    max_rows: int | None = None,
    target: TargetFacts | None = None,
) -> BodyConfig:
    """``config`` with ``columns`` output columns per CTA tile (at most
    ``max_rows`` per warp; the regime's bound by default)."""
    threads = config.participants.participating_threads
    warps = threads // 32
    is_paired = "_paired" in config.name
    limit = max_rows or (WARP_ROW_PAIRED_MAX_ROWS if is_paired else warp_row_max_rows(target))
    per_warp = max(1, min(limit, columns // warps))
    columns = per_warp * warps
    reduction = config.tiles.reduction_tile[0]
    ways = 2 if is_paired else 1
    vectors = warp_row_vectors(per_warp, ways, target=target)
    stages = warp_row_stages(reduction, per_warp, ways, threads, vectors, target=target)
    epilogue = config.name.endswith("_epilogue")
    return replace(
        config,
        name=_name(columns, stages, is_paired, epilogue, vectors),
        tiles=replace(
            config.tiles,
            cta_shape=(1, columns),
            work_partition=f"{columns} output columns per CTA, {per_warp} per warp",
        ),
        pipeline=replace(config.pipeline, stage_count=stages),
        scratch=replace(
            config.scratch,
            size_bytes=_body_bytes(threads, stages, per_warp, ways, vectors, reduction),
        ),
        sync=replace(config.sync, publish_block_elements=columns),
    )


# A counted consumer (down after gate.up, o after attention) issues its ring
# before its activation is ready, so the weights it holds in flight stream
# while the producer runs. Its body (ring and staged activation) takes up
# to this many shared bytes (MEGABAKE_WARP_ROW_COUNTED_BYTES; 0 keeps the
# regular stages), up to the whole tile's K steps: the paired gate.up's
# size, so the scratch union does not grow next to a table GEMM's own
# staging (Llama-3.2-1B's LM head: 148 KiB). o (K = 2048) then holds its
# whole tile in flight while the attention runs.
WARP_ROW_COUNTED_BYTES = int(os.environ.get("MEGABAKE_WARP_ROW_COUNTED_BYTES", str(68 * 1024)))


def warp_row_counted_stages(
    config: BodyConfig, target: TargetFacts | None = None
) -> BodyConfig:
    """``config`` with a counted consumer's deeper ring (see
    WARP_ROW_COUNTED_BYTES); unchanged when that adds no stage."""
    threads = config.participants.participating_threads
    per_warp = config.tiles.cta_shape[1] // (threads // 32)
    is_paired = "_paired" in config.name
    ways = 2 if is_paired else 1
    vectors = config_vectors(config)
    reduction = config.tiles.reduction_tile[0]
    steps = -(-reduction // (256 * vectors))
    stages = config.pipeline.stage_count
    max_counted = warp_row_counted_bytes(target)
    while (
        stages < steps
        and _body_bytes(threads, stages + 1, per_warp, ways, vectors, reduction) <= max_counted
    ):
        stages += 1
    if stages <= config.pipeline.stage_count:
        return config
    return replace(
        config,
        name=_name(config.tiles.cta_shape[1], stages, is_paired, config.name.endswith("_epilogue"), vectors),
        pipeline=replace(config.pipeline, stage_count=stages),
        scratch=replace(
            config.scratch,
            size_bytes=_body_bytes(threads, stages, per_warp, ways, vectors, reduction),
        ),
    )


def _name(
    columns: int, stages: int, is_paired: bool, epilogue: bool, vectors: int = WARP_ROW_VECTORS
) -> str:
    return (
        f"contraction_r{columns}_s{stages}"
        + (f"_v{vectors}" if vectors != WARP_ROW_VECTORS else "")
        + ("_paired" if is_paired else "")
        + ("_epilogue" if epilogue else "")
    )


def warp_row_rejection(program: TensorProgram, target: TargetFacts, policy: SelectionPolicy) -> str | None:
    """Why regime 1 does not take ``program``, or None."""

    if program.family != "contraction":
        return "provider supports contraction only"
    if policy.mode != "decode" or not policy.table_launch:
        return "warp-row contractions run decode table launches"
    if not target.supports_cp_async:
        return "warp-row contractions stream weights with cp.async (sm80+)"
    is_paired = paired(program)
    if is_paired and not warp_row_paired_enabled():
        return "paired warp-row contractions are off (MEGABAKE_CONTRACTION_PAIRED=0)"
    if len(program.store.shape) != 2 or program.store.shape[0] != 1:
        return "warp-row contractions take one output row"
    columns = program.store.shape[1]
    if program.store.strides != (columns, 1):
        return "warp-row contractions store a contiguous row"
    weight_count = 3 if is_paired else 2
    if len(program.loads) < weight_count:
        return "contraction is missing operands"
    dtypes = {load.dtype for load in program.loads[:weight_count]}
    if len(dtypes) != 1 or next(iter(dtypes)) not in _ELEMENT_TYPES:
        return "warp-row contractions read BF16 or FP16 operands of one type"
    if program.store.dtype not in _ELEMENT_TYPES or program.accumulator_dtype != "torch.float32":
        return "warp-row contractions store BF16/FP16 from an FP32 accumulator"
    reduction = _reduction_size(program)
    if reduction % 8:
        return "K must be a multiple of 8 (16-byte vectors)"
    left, right = program.loads[:2]
    left_strides = dict(zip(left.axes, left.strides, strict=True))
    right_strides = dict(zip(right.axes, right.strides, strict=True))
    if left_strides.get("r0") != 1 or set(left_strides) - {"o0", "r0"}:
        return "activation must be K-contiguous"
    if right_strides.get("r0") != 1 or "o1" not in right_strides or set(right_strides) - {"o1", "r0"}:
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
        _post_code(program)
    except Exception as error:  # noqa: BLE001 - any unsupported expression rejects the body
        return f"post expression is not supported: {error}"
    return None


def _epilogue_operand_rejection(program: TensorProgram, weights: int, coordinates: tuple[str, ...]) -> str | None:
    """Why the post expression's extra operands (bias, residual) cannot be
    read per output element, or None: each must be indexed by the output
    coordinates only. The epilogue itself is the post expression, evaluated
    per output element by these bodies on every target (no swapAB GEMM
    epilogue machinery involved)."""
    from ...ir import AxisAffine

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


def _binding_indices(program: TensorProgram) -> dict[str, int]:
    """Load id -> index into the body's tensor bindings, which hold each input
    value once in first-load order, then the output (codegen's slots)."""
    values = list(dict.fromkeys(load.value_id for load in program.loads))
    return {load.id: values.index(load.value_id) for load in program.loads}


def _post_code(program: TensorProgram, coordinates: tuple[str, ...] = ("o0", "o1")) -> str:
    from .generic import _cast_expression, _emit_expression

    if program.post is None:
        # A plain product: the accumulator in the store dtype.
        element = _ELEMENT_TYPES.get(program.store.dtype, "cutlass.Float32")
        return f"accumulator.to({element})"
    value = _emit_expression(
        program.post,
        _binding_indices(program),
        {name: name for name in coordinates},
        tuple(program.loads),
    )
    return _cast_expression(value, program.store.dtype).code


def warp_row_max_legal_rows(
    ways: int, reduction: int, max_smem: int, threads: int = WARP_ROW_THREADS
) -> int:
    """Largest rows/warp whose minimum-stage (2-stage) ring + staged activation
    fits ``max_smem`` (no arbitrary R<=3 / paired R<=2 cap)."""
    best = 1
    for rows in range(1, 33):
        # Compute directly against max_smem using 2-vec or 1-vec fallback.
        for vec in (WARP_ROW_VECTORS, 1):
            if _body_bytes(threads, WARP_ROW_MIN_STAGES, rows, ways, vec, reduction) <= max_smem:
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
    """Legal wave-transition rows/warp points (every ``R`` that strictly lowers
    ``ceil(columns / (8 * R * active_workers))`` plus R=1..2 baselines)."""
    warps = threads // 32
    max_r = warp_row_max_legal_rows(ways, reduction, max_smem, threads=threads)
    best_by_waves: dict[int, int] = {}
    for r in range(1, max_r + 1):
        tiles = -(-columns // (warps * r))
        waves = -(-tiles // max(1, active_workers))
        best_by_waves.setdefault(waves, r)
    # Keep smallest R achieving each distinct wave count (maximizes pipeline stages per CTA).
    points = sorted(set(best_by_waves.values()))
    return tuple(points) or (1,)


def norm_staging_enabled(override: bool | None = None) -> bool:
    """Whether to fold a recomputed RMSNorm into warp-row activation staging.

    Explicit ``MEGABAKE_NORM_STAGING`` env overrides; otherwise uses the
    declarative planner/autotuner ``override`` when supplied.
    """
    explicit = os.environ.get("MEGABAKE_NORM_STAGING")
    if explicit is not None:
        return explicit == "1"
    return bool(override) if override is not None else False


def fusable_norm(norm: TensorProgram, program: TensorProgram) -> str | None:
    """Why the row reduction ``norm`` (an RMSNorm: a sum over the row, then
    a per-feature post expression) cannot be computed by ``program``'s
    warp-row body while it stages its activation, or None."""
    from .generic import _ordered_reduction_operator, reduced_row_axes

    if norm.family != "reduction" or norm.post is None or len(norm.reduction_axes) != 1:
        return "not a row reduction with a post expression"
    if _ordered_reduction_operator(norm.combine) != "add":
        return "only summed statistics fold"
    rows = reduced_row_axes(norm)
    if rows is None:
        return "data-dependent indices"
    reduction = _reduction_size(program)
    (reduced,) = [domain for domain in norm.iteration_domains if domain.axis in norm.reduction_axes]
    outputs = [domain for domain in norm.iteration_domains if domain.axis not in norm.reduction_axes]
    features = [domain for domain in outputs if domain.axis not in rows]
    if reduced.size != reduction or any(domain.size != 1 for domain in outputs if domain.axis in rows):
        return "the norm must reduce one row of the contraction's K"
    if [domain.size for domain in features if domain.size != 1] != [reduction]:
        return "the norm's output must be one row of K features"
    if norm.store.dtype != program.loads[0].dtype:
        return "the norm must store the activation's dtype"
    if reduction > WARP_ROW_SINGLE_CHUNK_MAX or reduction % 8:
        return "the activation must be staged in one chunk"
    return None


def _stage_normalized_activation(
    norm: TensorProgram, base: int, threads: int, offset: int, partials: str, element: str
) -> list[str]:
    """The norm's output row computed into the staged activation, then a CTA
    barrier: each thread sums its share of the row (the norm's combine),
    warps and then the CTA add the sums, and each thread stores the post
    expression of its features, rounded to the activation dtype. The norm's
    inputs are ``tensor_bindings[base ...]``. The barriers are CTA-uniform
    (the caller runs this on a CTA's first tile)."""
    from .generic import _cast_expression, _emit_expression, reduced_row_axes

    rows = reduced_row_axes(norm) or set()
    (reduced,) = [domain for domain in norm.iteration_domains if domain.axis in norm.reduction_axes]
    reduction = reduced.size
    inputs = list(dict.fromkeys(load.value_id for load in norm.loads))
    load_indices = {load.id: base + inputs.index(load.value_id) for load in norm.loads}
    coordinates = {}
    for domain in norm.iteration_domains:
        if domain.axis == reduced.axis or (domain.axis not in rows and domain.size != 1):
            coordinates[domain.axis] = "norm_k"
        else:
            coordinates[domain.axis] = "norm_zero"
    from .generic import _HOISTED_LOADS, _load_access

    # Each load is bound to a name first: inlined into one statement, the
    # bounds-checked loads exceed the DSL preprocessor's recursion limit.
    hoisted = {load.id: f"norm_load_{index}" for index, load in enumerate(norm.loads)}
    reduce_loads = [load for load in norm.loads if load.id in _expression_load_ids(norm.combine)]
    post_loads = [load for load in norm.loads if load.id in _expression_load_ids(norm.post)]

    def bind(loads) -> list[str]:
        return [
            f"{hoisted[load.id]} = {_load_access(load, load_indices[load.id], norm.loads, coordinates).code}"
            for load in loads
        ]

    token = _HOISTED_LOADS.set(hoisted)
    try:
        init = _emit_expression(norm.init, load_indices, coordinates, norm.loads)
        combine = _emit_expression(norm.combine, load_indices, coordinates, norm.loads)
        post = _cast_expression(_emit_expression(norm.post, load_indices, coordinates, norm.loads), norm.store.dtype)
    finally:
        _HOISTED_LOADS.reset(token)
    unroll = ", unroll_full=True" if -(-reduction // threads) <= 16 else ""
    indent = "            "
    scalar_lines = [
        f"{indent}norm_zero = cutlass.Int32(0)",
        f"{indent}norm_total = {_cast_expression(init, 'torch.float32').code}",
        f"{indent}for norm_k in cutlass.range(thread, {reduction}, {threads}{unroll}):",
        *(f"{indent}    {line}" for line in bind(reduce_loads)),
        f"{indent}    accumulator = norm_total",
        f"{indent}    norm_total = {_cast_expression(combine, 'torch.float32').code}",
        f"{indent}norm_total = cute.arch.warp_reduction_sum(norm_total)",
        f"{indent}if lane == 0:",
        f"{indent}    {partials}[warp] = norm_total",
        f"{indent}cute.arch.sync_threads()",
        f"{indent}accumulator = {partials}[0]",
        f"{indent}for norm_warp in cutlass.range_constexpr(1, {threads // 32}):",
        f"{indent}    accumulator = accumulator + {partials}[norm_warp]",
        f"{indent}for norm_k in cutlass.range(thread, {reduction}, {threads}{unroll}):",
        *(f"{indent}    {line}" for line in bind(post_loads)),
        f"{indent}    norm_value = {post.code}",
        f"{indent}    cute.make_tensor(ring + {offset} + norm_k, cute.make_layout(1))[0] = norm_value.to({element})",
        f"{indent}cute.arch.sync_threads()",
    ]

    # Fast 128-bit vectorized path: load each reduction input ONCE as 8-element
    # 16-byte vectors into registers (eliminating the second GMEM pass over x),
    # load post-only inputs (e.g. gamma) as 16-byte vectors, and store the
    # normalized activation to SMEM with 128-bit stores.
    n_vecs = -(-reduction // (threads * 8))
    can_vec = (
        os.environ.get("MEGABAKE_NORM_VEC", "1") == "1"
        and norm.store.dtype in _ELEMENT_TYPES
        and reduction % 8 == 0
        and 1 <= n_vecs <= 4
        and all(
            load.dtype == norm.store.dtype
            and load.strides
            and load.strides[-1] == 1
            and load.source_shape is not None
            and load.source_shape[-1] == reduction
            and all(sz == 1 for sz in load.source_shape[:-1])
            and not any(isinstance(ax, tuple) for ax in load.axes)
            and load.axes[-1] in {reduced.axis, *(d.axis for d in norm.iteration_domains if d.axis not in rows and d.size == reduction)}
            for load in norm.loads
        )
    )
    if not can_vec:
        return scalar_lines

    reduce_value_ids = list(dict.fromkeys(load.value_id for load in reduce_loads))
    post_only_value_ids = list(
        dict.fromkeys(load.value_id for load in post_loads if load.value_id not in reduce_value_ids)
    )
    all_value_ids = [*reduce_value_ids, *post_only_value_ids]
    val_slot = {vid: base + inputs.index(vid) for vid in all_value_ids}
    align_expr = " | ".join(f"tensor_bindings[{val_slot[vid]}].iterator.toint()" for vid in all_value_ids)
    # Emit expressions with vectorized hoisted names bound per vector element _nj.
    vec_hoisted = {load.id: f"_nv_{inputs.index(load.value_id)}[_nj]" for load in norm.loads}
    token = _HOISTED_LOADS.set(vec_hoisted)
    try:
        v_combine = _emit_expression(norm.combine, load_indices, coordinates, norm.loads)
        v_post = _cast_expression(_emit_expression(norm.post, load_indices, coordinates, norm.loads), norm.store.dtype)
    finally:
        _HOISTED_LOADS.reset(token)

    v_indent = indent + "    "
    vec_lines = [
        f"{indent}_norm_misaligned = cute.arch.make_warp_uniform(({align_expr}) & cutlass.Int64(15))",
        f"{indent}if _norm_misaligned == cutlass.Int64(0):",
        f"{v_indent}norm_total = {_cast_expression(init, 'torch.float32').code}",
    ]
    exact_fit = reduction % (threads * 8) == 0
    for v_idx in range(n_vecs):
        k_expr = f"({v_idx * threads} + thread) * 8" if v_idx > 0 else "thread * 8"
        if not exact_fit:
            for vid in reduce_value_ids:
                idx = inputs.index(vid)
                vec_lines.append(f"{v_indent}_nv_{idx}_v{v_idx} = cute.make_rmem_tensor(cute.make_layout(8), {element}).load()")
            vec_lines.append(f"{v_indent}if {k_expr} < {reduction}:")
            b_ind = v_indent + "    "
        else:
            b_ind = v_indent
        for vid in reduce_value_ids:
            idx = inputs.index(vid)
            slot_i = val_slot[vid]
            vec_lines.append(
                f"{b_ind}_nv_{idx}_v{v_idx} = cute.make_tensor(cute.make_ptr({element}, "
                f"(tensor_bindings[{slot_i}].iterator + cutlass.Int64({k_expr})).toint(), "
                f"cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()"
            )
            vec_lines.append(f"{b_ind}_nv_{idx} = _nv_{idx}_v{v_idx}")
        vec_lines.append(f"{b_ind}for _nj in cutlass.range_constexpr(8):")
        vec_lines.append(f"{b_ind}    accumulator = norm_total")
        vec_lines.append(f"{b_ind}    norm_total = {_cast_expression(v_combine, 'torch.float32').code}")
    vec_lines.extend([
        f"{v_indent}norm_total = cute.arch.warp_reduction_sum(norm_total)",
        f"{v_indent}if lane == 0:",
        f"{v_indent}    {partials}[warp] = norm_total",
        f"{v_indent}cute.arch.sync_threads()",
        f"{v_indent}accumulator = {partials}[0]",
        f"{v_indent}for norm_warp in cutlass.range_constexpr(1, {threads // 32}):",
        f"{v_indent}    accumulator = accumulator + {partials}[norm_warp]",
    ])
    for v_idx in range(n_vecs):
        k_expr = f"({v_idx * threads} + thread) * 8" if v_idx > 0 else "thread * 8"
        if not exact_fit:
            vec_lines.append(f"{v_indent}if {k_expr} < {reduction}:")
            b_ind = v_indent + "    "
        else:
            b_ind = v_indent
        for vid in reduce_value_ids:
            idx = inputs.index(vid)
            vec_lines.append(f"{b_ind}_nv_{idx} = _nv_{idx}_v{v_idx}")
        for vid in post_only_value_ids:
            idx = inputs.index(vid)
            slot_i = val_slot[vid]
            vec_lines.append(
                f"{b_ind}_nv_{idx} = cute.make_tensor(cute.make_ptr({element}, "
                f"(tensor_bindings[{slot_i}].iterator + cutlass.Int64({k_expr})).toint(), "
                f"cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)).load()"
            )
        vec_lines.append(f"{b_ind}_nout = cute.make_rmem_tensor(cute.make_layout(8), {element})")
        vec_lines.append(f"{b_ind}for _nj in cutlass.range_constexpr(8):")
        vec_lines.append(f"{b_ind}    _nout[_nj] = ({v_post.code}).to({element})")
        vec_lines.append(
            f"{b_ind}cute.make_tensor(cute.make_ptr({element}, (ring + {offset} + {k_expr}).toint(), "
            f"cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8)).store(_nout.load())"
        )
    vec_lines.append(f"{v_indent}cute.arch.sync_threads()")
    vec_lines.append(f"{indent}else:")
    vec_lines.extend(f"    {line}" for line in scalar_lines)
    return vec_lines


def _expression_load_ids(expression) -> set[str]:
    """The load ids an expression reads."""
    from ...ir import Binary, Cast, Load, Unary, Where

    ids: set[str] = set()
    pending = [expression]
    while pending:
        node = pending.pop()
        if isinstance(node, Load):
            ids.add(node.load_id)
        elif isinstance(node, (Unary, Cast)):
            pending.append(node.operand)
        elif isinstance(node, Binary):
            pending.extend((node.lhs, node.rhs))
        elif isinstance(node, Where):
            pending.extend((node.condition, node.true_value, node.false_value))
    return ids


def _turnstile_wait_lines(indent: str) -> list[str]:
    """Wait on the preceding interval's turnstile counter AFTER weight
    ``cp.async`` stages are already in flight, hiding barrier and straggler
    latency behind HBM weight streaming."""
    return [
        f"{indent}if ts_wait_epoch != cutlass.Int32(0):",
        f"{indent}    if thread == 0:",
        f'{indent}        while cute.arch.load(ts_counters.iterator + ts_slot, cutlass.Int32, sem="acquire", scope="gpu") < ts_wait_epoch:',
        f"{indent}            pass",
        f"{indent}    cute.arch.sync_threads()",
    ]


def _fma_dot_lines(acc: str, x_var: str, w_expr: str, indent: str) -> list[str]:
    """8-element BF16/FP16 -> FP32 dot product."""
    return [
        f"{indent}{acc} = {acc} + ({x_var} * {w_expr}.load().to(cutlass.Float32)).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)",
    ]


def _emit_balanced_1wave_warp_row_body(
    program: TensorProgram,
    config: BodyConfig,
    workers: int,
    wait_block: int = 0,
    norm: TensorProgram | None = None,
    producer_light_ctas: int = 0,
    light_extra_rows: int = 0,
    target: TargetFacts | None = None,
    turnstile_wait: bool = False,
    max_shared_bytes: int | None = None,
) -> GeneratedContractionBody:
    """CTA-contiguous 1.00-wave regime-1 body: spreads ``columns`` in contiguous
    per-CTA slices across all ``workers`` CTAs (preserving L2/DRAM row locality
    while balancing bytes per CTA). When ``producer_light_ctas > 0`` and
    ``light_extra_rows > 0`` (a counted consumer following an uneven multi-wave
    producer), the first ``producer_light_ctas`` CTAs (which ran one fewer
    producer tile) absorb ``light_extra_rows`` more rows so total bytes across
    the producer+consumer interval are balanced across all CTAs."""
    threads = config.participants.participating_threads
    warps = threads // 32
    columns = program.store.shape[1]
    use_comp = (
        producer_light_ctas > 0
        and producer_light_ctas < workers
        and light_extra_rows > 0
    )
    if use_comp:
        heavy_ctas = workers - producer_light_ctas
        base_heavy = (columns - producer_light_ctas * light_extra_rows) // workers
        if base_heavy < warps:
            use_comp = False
        else:
            c_light_base = base_heavy + light_extra_rows
            rem_total = columns - producer_light_ctas * c_light_base - heavy_ctas * base_heavy
            light_rem = min(producer_light_ctas, rem_total)
            heavy_rem = max(0, rem_total - producer_light_ctas)
            max_cta_rows = c_light_base + (1 if light_rem else 0)
            min_cta_rows = base_heavy
    if not use_comp:
        cta_base = columns // workers
        cta_rem = columns % workers
        max_cta_rows = cta_base + (1 if cta_rem else 0)
        min_cta_rows = cta_base
    max_r = -(-max_cta_rows // warps)
    min_r = min_cta_rows // warps
    rem = max_r != min_r
    reduction = _reduction_size(program)
    vectors = warp_row_vectors(max_r, 1, target=target)
    stages = warp_row_stages(
        reduction, max_r, 1, threads, vectors, target=target, max_shared_bytes=max_shared_bytes
    )
    step_elements = 256 * vectors
    steps = -(-reduction // step_elements)
    if wait_block or turnstile_wait:
        max_counted = (
            min(max_shared_bytes, warp_row_counted_bytes(target))
            if max_shared_bytes is not None
            else warp_row_counted_bytes(target)
        )
        while (
            stages < steps
            and _body_bytes(threads, stages + 1, max_r, 1, vectors, reduction) <= max_counted
        ):
            stages += 1
    k_tail = reduction % step_elements != 0
    element = _ELEMENT_TYPES[program.loads[0].dtype]
    indices = _binding_indices(program)
    left, right = program.loads[:2]
    x_index, w_index = indices[left.id], indices[right.id]
    row_stride = dict(zip(right.axes, right.strides, strict=True))["o1"]
    output_index = len(set(indices.values()))
    norm_inputs = len(dict.fromkeys(load.value_id for load in norm.loads)) if norm is not None else 0
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1 + norm_inputs))
    slots = max_r * vectors
    ring_elements = threads * stages * slots * 8
    chunk = _x_chunk(step_elements)
    if (
        wait_block
        and "MEGABAKE_WARP_ROW_X_CHUNK" not in os.environ
        and max_r > warp_row_max_rows(target)
    ):
        chunk = max(step_elements, 512 // step_elements * step_elements)
    elif (
        not wait_block
        and norm is None
        and "MEGABAKE_WARP_ROW_X_CHUNK" not in os.environ
        and reduction <= 8192
        and reduction % step_elements == 0
    ):
        chunk = reduction
    chunk_steps = chunk // step_elements
    chunks = -(-reduction // chunk)
    x_elements = -(-reduction // chunk) * chunk

    def gvec(base: str, offset: str) -> str:
        return (
            f"cute.make_tensor(cute.make_ptr({element}, ({base} + {offset}).toint(), "
            "cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8))"
        )

    def svec(offset: str) -> str:
        return (
            f"cute.make_tensor(cute.make_ptr({element}, (ring + {offset}).toint(), "
            "cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8))"
        )

    def slot(stage: str, v: int, r: int) -> str:
        index = v * max_r + r
        return f"((({stage}) * {slots} + {index}) * {threads} + thread) * 8"

    inline_rows = max_r > 8

    def issue(stage: str, step: str, indent: str) -> list[str]:
        out = []
        for v in range(vectors):
            column = f"({step}) * {step_elements} + {v * 256} + lane * 8"
            guard = indent
            if k_tail:
                out.append(f"{indent}if {column} < {reduction}:")
                guard = indent + "    "
            for r in range(max_r):
                r_guard = guard
                if rem and r >= min_r:
                    out.append(f"{guard}if {r} < r_cnt:")
                    r_guard = guard + "    "
                row_expr = (
                    f"cutlass.Int64(cutlass.min(n0 + cutlass.Int32({r}), cutlass.Int32({columns - 1})))"
                    if inline_rows
                    else f"row_{r}"
                )
                out.append(
                    f"{r_guard}cute.copy(copy_atom, "
                    + gvec("w_base", f"{row_expr} * {row_stride} + cutlass.Int64({column})")
                    + ", "
                    + svec(slot(stage, v, r))
                    + ")"
                )
        out.append(f"{indent}cute.arch.cp_async_commit_group()")
        return out

    if use_comp:
        light_total = producer_light_ctas * c_light_base + light_rem
        lines: list[str] = [
            "    cta_n = cutlass.Int32(0)",
            "    cta_start = cutlass.Int32(0)",
            f"    if block < {producer_light_ctas}:",
            f"        cta_n = cutlass.Int32({c_light_base})",
            f"        cta_start = block * {c_light_base} + cutlass.Int32({light_rem})",
            f"        if block < {light_rem}:",
            f"            cta_n = cutlass.Int32({c_light_base + 1})",
            f"            cta_start = block * {c_light_base + 1}",
            "    else:",
            f"        hb = block - cutlass.Int32({producer_light_ctas})",
            f"        cta_n = cutlass.Int32({base_heavy})",
            f"        cta_start = cutlass.Int32({light_total}) + hb * {base_heavy} + cutlass.Int32({heavy_rem})",
            f"        if hb < {heavy_rem}:",
            f"            cta_n = cutlass.Int32({base_heavy + 1})",
            f"            cta_start = cutlass.Int32({light_total}) + hb * {base_heavy + 1}",
        ]
    else:
        lines = [
            f"    cta_n = cutlass.Int32({cta_base})",
            f"    cta_start = block * {cta_base} + cutlass.Int32({cta_rem})",
            f"    if block < {cta_rem}:",
            f"        cta_n = cutlass.Int32({cta_base + 1})",
            f"        cta_start = block * {cta_base + 1}",
        ]
    lines += [
        f"    w_base_r = cta_n // {warps}",
        f"    w_rem = cta_n - w_base_r * {warps}",
        "    r_cnt = w_base_r",
        "    n0 = cta_start + warp * w_base_r + w_rem",
        "    if warp < w_rem:",
        "        r_cnt = w_base_r + cutlass.Int32(1)",
        "        n0 = cta_start + warp * (w_base_r + cutlass.Int32(1))",
    ]
    direct_ldg = (
        os.environ.get("MEGABAKE_WARP_ROW_DIRECT_LDG", "1") == "1"
        and chunks == 1
        and steps <= 4
        and stages >= steps
        and max_r <= 3
        and not k_tail
    )
    if direct_ldg:
        ring_elements = 0
    if not inline_rows:
        for r in range(max_r):
            lines.append(f"    row_{r} = cutlass.Int64(n0 + {r})")
            if rem and r >= min_r:
                lines.append(f"    if {r} >= r_cnt:")
                lines.append(f"        row_{r} = cutlass.Int64({columns - 1})")
    if direct_ldg:
        for st in range(steps):
            for v in range(vectors):
                column = f"{st * step_elements + v * 256} + lane * 8"
                for r in range(max_r):
                    lines.append(
                        f"    wreg_{st}_{v}_{r} = "
                        + gvec("w_base", f"row_{r} * {row_stride} + cutlass.Int64({column})")
                        + ".load()"
                    )
    else:
        for stage in range(stages):
            if stage < steps:
                lines += issue(str(stage), str(stage), "    ")
            else:
                lines.append("    cute.arch.cp_async_commit_group()")
        lines.append("    stage = cutlass.Int32(0)")
    if turnstile_wait:
        lines += _turnstile_wait_lines("    ")
    for r in range(max_r):
        lines.append(f"    acc0_{r} = cutlass.Float32(0.0)")
    runtime_chunks = chunks > 1 and norm is None and reduction % chunk == 0
    if runtime_chunks:
        lines.append(f"    for c_idx in cutlass.range(0, {chunks}, unroll=1):")
        lines += [
            s[4:]
            for s in _stage_activation(
                f"c_idx * {chunk}",
                chunk,
                threads,
                ring_elements,
                wait_block,
                reduction,
                gvec,
                svec,
            )
        ]
        lines.append(f"        first_step = c_idx * {chunk_steps}")
        lines.append(f"        for step in cutlass.range(first_step, first_step + {chunk_steps}, unroll=1):")
        lines.append(f"            cute.arch.cp_async_wait_group({stages - 1})")
        for v in range(vectors):
            column = f"step * {step_elements} + {v * 256} + lane * 8"
            indent = "            "
            if k_tail:
                lines.append(f"{indent}if {column} < {reduction}:")
                indent += "    "
            lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
            for r in range(max_r):
                r_ind = indent
                if rem and r >= min_r:
                    lines.append(f"{indent}if {r} < r_cnt:")
                    r_ind = indent + "    "
                lines += _fma_dot_lines(f"acc0_{r}", f"x_{v}", svec(slot("stage", v, r)), r_ind)
        lines.append(f"            if step + {stages} < {steps}:")
        lines += issue("stage", f"step + {stages}", "                ")
        lines.append("            else:")
        lines.append("                cute.arch.cp_async_commit_group()")
        lines.append("            stage = stage + cutlass.Int32(1)")
        lines.append(f"            if stage == cutlass.Int32({stages}):")
        lines.append("                stage = cutlass.Int32(0)")
    else:
        for c in range(chunks):
            first_step, stop_step = c * chunk_steps, min((c + 1) * chunk_steps, steps)
            if norm is not None:
                if chunks != 1 or wait_block:
                    raise ValueError("a folded norm needs a single-chunk, uncounted activation")
                lines += [
                    s[8:]
                    for s in _stage_normalized_activation(
                        norm, output_index + 1, threads, ring_elements, "norm_partials", element
                    )
                ]
            else:
                lines += [
                    s[8:]
                    for s in _stage_activation(
                        c * chunk,
                        min(chunk, reduction - c * chunk),
                        threads,
                        ring_elements,
                        wait_block,
                        reduction,
                        gvec,
                        svec,
                    )
                ]
            if direct_ldg:
                for st in range(first_step, stop_step):
                    for v in range(vectors):
                        column = f"{st * step_elements + v * 256} + lane * 8"
                        lines.append(f"    x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
                        for r in range(max_r):
                            r_ind = "    "
                            if rem and r >= min_r:
                                lines.append(f"    if {r} < r_cnt:")
                                r_ind = "        "
                            lines.append(
                                f"{r_ind}acc0_{r} = acc0_{r} + (x_{v} * wreg_{st}_{v}_{r}.to(cutlass.Float32)).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)"
                            )
            elif chunks == 1 and steps == stages and steps <= 4:
                for st in range(steps):
                    lines.append(f"    cute.arch.cp_async_wait_group({stages - 1 - st})")
                    for v in range(vectors):
                        column = f"{st * step_elements + v * 256} + lane * 8"
                        indent = "    "
                        if k_tail:
                            lines.append(f"{indent}if {column} < {reduction}:")
                            indent += "    "
                        lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
                        for r in range(max_r):
                            r_ind = indent
                            if rem and r >= min_r:
                                lines.append(f"{indent}if {r} < r_cnt:")
                                r_ind = indent + "    "
                            lines += _fma_dot_lines(f"acc0_{r}", f"x_{v}", svec(slot(str(st), v, r)), r_ind)
            else:
                lines.append(f"    for step in cutlass.range({first_step}, {stop_step}, unroll=1):")
                lines.append(f"        cute.arch.cp_async_wait_group({stages - 1})")
                for v in range(vectors):
                    column = f"step * {step_elements} + {v * 256} + lane * 8"
                    indent = "        "
                    if k_tail:
                        lines.append(f"{indent}if {column} < {reduction}:")
                        indent += "    "
                    lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
                    for r in range(max_r):
                        r_ind = indent
                        if rem and r >= min_r:
                            lines.append(f"{indent}if {r} < r_cnt:")
                            r_ind = indent + "    "
                        lines += _fma_dot_lines(f"acc0_{r}", f"x_{v}", svec(slot("stage", v, r)), r_ind)
                lines.append(f"        if step + {stages} < {steps}:")
                lines += issue("stage", f"step + {stages}", "            ")
                lines.append("        else:")
                lines.append("            cute.arch.cp_async_commit_group()")
                lines.append("        stage = stage + cutlass.Int32(1)")
                lines.append(f"        if stage == cutlass.Int32({stages}):")
                lines.append("            stage = cutlass.Int32(0)")
    if not direct_ldg and not (not runtime_chunks and chunks == 1 and steps == stages and steps <= 4):
        lines.append("    cute.arch.cp_async_wait_group(0)")
    for r in range(max_r):
        if rem and r >= min_r:
            lines.append(f"    if {r} < r_cnt:")
            lines.append(f"        acc0_{r} = cute.arch.warp_reduction_sum(acc0_{r})")
        else:
            lines.append(f"    acc0_{r} = cute.arch.warp_reduction_sum(acc0_{r})")
    lines.append("    if lane == 0:")
    post = _post_code(program)
    for r in range(max_r):
        lines.append(f"        if {r} < r_cnt:")
        lines.append(f"            o1 = n0 + {r}")
        lines.append(f"            accumulator = acc0_{r}")
        lines.append("            o0 = cutlass.Int32(0)")
        lines.append(f"            stored = {post}")
        lines.append("            cute.make_tensor(output.iterator + o1, cute.make_layout(1))[0] = stored")
    body = "\n".join(lines)
    norm_init = (
        f"    norm_partials = cute.make_tensor(scratch.iterator + {(ring_elements + x_elements) // 2}, "
        f"cute.make_layout({warps}))\n"
        if norm is not None
        else ""
    )
    if wait_block and turnstile_wait:
        counted_unpack = "    counters, wait_mode, wait_base, ts_slot, ts_wait_epoch = epilogue\n    ts_counters = counters\n"
    elif wait_block:
        counted_unpack = "    counters, wait_mode, wait_base = epilogue\n"
    elif turnstile_wait:
        counted_unpack = "    ts_counters, ts_slot, ts_wait_epoch = epilogue\n"
    else:
        counted_unpack = ""
    source = f'''import cutlass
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
    output = tensor_bindings[{output_index}]
    x_base = tensor_bindings[{x_index}].iterator
    w_base = tensor_bindings[{w_index}].iterator
{norm_init}    lane = thread % 32
    warp = thread // 32
    ring = cute.recast_ptr(scratch.iterator, dtype={element})
    copy_atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        {element},
        num_bits_per_copy=128,
    )
{counted_unpack}{body}
'''
    return GeneratedContractionBody(
        source=source,
        threads_per_cta=threads,
        tile_count=workers,
        scratch_elements=(ring_elements + x_elements) // 2 + (warps if norm is not None else 0),
    )


def emit_grouped_warp_row_body(
    programs: list[TensorProgram],
    config: BodyConfig,
    workers: int,
    norm: TensorProgram | None = None,
    turnstile_wait: bool = False,
    max_shared_bytes: int | None = None,
) -> GeneratedContractionBody:
    """Compact horizontal sibling grouping for B=1 warp-row contractions
    (e.g. [Q, K, V]) sharing one activation x (and optional folded RMSNorm).
    Issues pass-0 cp.async before staging x/norm (overlapping staging behind
    HBM latency) and cross-pass pipelines across passes of at most 4 rows/warp."""
    threads = config.participants.participating_threads
    warps = threads // 32
    total_warps = workers * warps
    col_counts = [p.store.shape[1] for p in programs]
    prefixes = []
    acc_prefix = 0
    for c in col_counts:
        prefixes.append(acc_prefix)
        acc_prefix += c
    total_cols = acc_prefix
    base_rows = total_cols // total_warps
    rem_warps = total_cols % total_warps
    max_total_rows = base_rows + (1 if rem_warps else 0)
    max_r_cap = 4
    num_passes = max(1, -(-max_total_rows // max_r_cap))
    pass_r = -(-max_total_rows // num_passes)
    rep = programs[0]
    reduction = _reduction_size(rep)
    vectors = warp_row_vectors(pass_r, 1)
    stages = warp_row_stages(
        reduction, pass_r, 1, threads, vectors, max_shared_bytes=max_shared_bytes
    )
    step_elements = 256 * vectors
    steps = -(-reduction // step_elements)
    k_tail = reduction % step_elements != 0
    element = _ELEMENT_TYPES[rep.loads[0].dtype]
    row_stride = dict(zip(rep.loads[1].axes, rep.loads[1].strides, strict=True))["o1"]
    num_sibs = len(programs)
    norm_inputs = len(dict.fromkeys(load.value_id for load in norm.loads)) if norm is not None else 0
    # Bindings: 0 = x, 1..2*S = (w_0, o_0, w_1, o_1, ...), then norm inputs.
    norm_base = 1 + 2 * num_sibs
    binding_type = ", ".join("cute.Tensor" for _ in range(norm_base + norm_inputs))
    slots = pass_r * vectors
    ring_elements = threads * stages * slots * 8
    x_elements = _x_elements(reduction, vectors)

    def gvec(base: str, offset: str) -> str:
        return (
            f"cute.make_tensor(cute.make_ptr({element}, ({base} + {offset}).toint(), "
            "cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8))"
        )

    def svec(offset: str) -> str:
        return (
            f"cute.make_tensor(cute.make_ptr({element}, (ring + {offset}).toint(), "
            "cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8))"
        )

    def slot(stage: str, v: int, r: int) -> str:
        index = v * pass_r + r
        return f"((({stage}) * {slots} + {index}) * {threads} + thread) * 8"

    def issue(stage: str, step: str, indent: str, prefix: str = "") -> list[str]:
        out = []
        for v in range(vectors):
            column = f"({step}) * {step_elements} + {v * 256} + lane * 8"
            guard = indent
            if k_tail:
                out.append(f"{indent}if {column} < {reduction}:")
                guard = indent + "    "
            for r in range(pass_r):
                out.append(f"{guard}if {prefix}valid_{r}:")
                out.append(
                    f"{guard}    cute.copy(copy_atom, "
                    f"cute.make_tensor(cute.make_ptr({element}, {prefix}row_addr_{r} + cutlass.Int64({column}) * 2, "
                    "cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8)), "
                    + svec(slot(stage, v, r))
                    + ")"
                )
        out.append(f"{indent}cute.arch.cp_async_commit_group()")
        return out

    def pass_rows(p_off_expr: str, indent: str, prefix: str = "") -> list[str]:
        out = []
        for r in range(pass_r):
            out.append(f"{indent}{prefix}valid_{r} = ({p_off_expr} + {r}) < g_count")
            out.append(f"{indent}{prefix}g_col_{r} = g_start + {p_off_expr} + {r}")
            out.append(f"{indent}if {prefix}g_col_{r} >= {total_cols}:")
            out.append(f"{indent}    {prefix}g_col_{r} = cutlass.Int32({total_cols - 1})")
            out.append(
                f"{indent}{prefix}row_addr_{r} = w_addr_0 + cutlass.Int64({prefix}g_col_{r}) * {row_stride * 2}"
            )
            for s in range(1, num_sibs):
                out.append(f"{indent}if {prefix}g_col_{r} >= {prefixes[s]}:")
                out.append(
                    f"{indent}    {prefix}row_addr_{r} = w_addr_{s} + cutlass.Int64({prefix}g_col_{r} - {prefixes[s]}) * {row_stride * 2}"
                )
        return out

    continuous = steps >= stages and num_passes > 1
    preload_single = num_passes == 1
    cta_base = total_cols // workers
    cta_rem = total_cols % workers
    lines: list[str] = [
        f"    cta_n = cutlass.Int32({cta_base})",
        f"    cta_start = block * {cta_base} + cutlass.Int32({cta_rem})",
        f"    if block < {cta_rem}:",
        f"        cta_n = cutlass.Int32({cta_base + 1})",
        f"        cta_start = block * {cta_base + 1}",
        f"    w_base_r = cta_n // {warps}",
        f"    w_rem = cta_n - w_base_r * {warps}",
        "    g_count = w_base_r",
        "    g_start = cta_start + warp * w_base_r + w_rem",
        "    if warp < w_rem:",
        "        g_count = w_base_r + cutlass.Int32(1)",
        "        g_start = cta_start + warp * (w_base_r + cutlass.Int32(1))",
    ]
    direct_ldg = (
        os.environ.get("MEGABAKE_WARP_ROW_DIRECT_LDG", "1") == "1"
        and preload_single
        and steps <= 4
        and stages >= steps
        and pass_r <= 3
        and not k_tail
    )
    if direct_ldg:
        ring_elements = 0
    if continuous or preload_single:
        lines += pass_rows("cutlass.Int32(0)", "    ")
        if direct_ldg:
            for st in range(steps):
                for v in range(vectors):
                    column = f"{st * step_elements + v * 256} + lane * 8"
                    for r in range(pass_r):
                        lines.append(
                            f"    wreg_{st}_{v}_{r} = cute.make_tensor(cute.make_ptr({element}, "
                            f"row_addr_{r} + cutlass.Int64({column}) * 2, cute.AddressSpace.gmem, assumed_align=16), "
                            "cute.make_layout(8)).load()"
                        )
        else:
            for stage in range(stages):
                if stage < steps:
                    lines += issue(str(stage), str(stage), "    ")
                else:
                    lines.append("    cute.arch.cp_async_commit_group()")
            lines.append("    stage = cutlass.Int32(0)")
    if turnstile_wait:
        lines += _turnstile_wait_lines("    ")
    if norm is not None:
        lines += [
            s[8:]
            for s in _stage_normalized_activation(
                norm, norm_base, threads, ring_elements, "norm_partials", element
            )
        ]
    else:
        lines += [
            s[8:]
            for s in _stage_activation(
                0, reduction, threads, ring_elements, 0, reduction, gvec, svec
            )
        ]
    static_single = preload_single and steps == stages and steps <= 4
    if static_single:
        for r in range(pass_r):
            lines.append(f"    acc0_{r} = cutlass.Float32(0.0)")
        if direct_ldg:
            for st in range(steps):
                for v in range(vectors):
                    column = f"{st * step_elements + v * 256} + lane * 8"
                    lines.append(f"    x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
                    for r in range(pass_r):
                        lines.append(f"    if valid_{r}:")
                        lines.append(
                            f"        acc0_{r} = acc0_{r} + (x_{v} * wreg_{st}_{v}_{r}.to(cutlass.Float32)).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)"
                        )
        else:
            for st in range(steps):
                lines.append(f"    cute.arch.cp_async_wait_group({stages - 1 - st})")
                for v in range(vectors):
                    column = f"{st * step_elements + v * 256} + lane * 8"
                    indent = "    "
                    if k_tail:
                        lines.append(f"{indent}if {column} < {reduction}:")
                        indent += "    "
                    lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
                    for r in range(pass_r):
                        lines.append(f"{indent}if valid_{r}:")
                        lines += _fma_dot_lines(f"acc0_{r}", f"x_{v}", svec(slot(str(st), v, r)), indent + "    ")
        for r in range(pass_r):
            lines.append(f"    if valid_{r}:")
            lines.append(f"        acc0_{r} = cute.arch.warp_reduction_sum(acc0_{r})")
        lines.append("    if lane == 0:")
        post = _post_code(rep)
        for r in range(pass_r):
            lines.append(f"        if valid_{r}:")
            lines.append(f"            accumulator = acc0_{r}")
            lines.append("            o0 = cutlass.Int32(0)")
            lines.append(f"            o1 = g_col_{r}")
            lines.append(f"            stored = {post}")
            for s in range(num_sibs):
                kw = "if" if s == 0 else ("elif" if s + 1 < num_sibs else "else")
                cond = f" g_col_{r} < {prefixes[s + 1]}" if s + 1 < num_sibs else ""
                lines.append(f"            {kw}{cond}:")
                off = f"g_col_{r}" if s == 0 else f"(g_col_{r} - {prefixes[s]})"
                lines.append(
                    f"                cute.make_tensor(out_{s}.iterator + {off}, cute.make_layout(1))[0] = stored"
                )
    else:
        lines.append(f"    for p_idx in cutlass.range(0, {num_passes}, unroll=1):")
        lines.append(f"        p_off = p_idx * {pass_r}")
        if continuous:
            lines += pass_rows("p_off", "        ")
            lines += pass_rows(f"(p_idx + cutlass.Int32(1)) * {pass_r}", "        ", prefix="next_")
        elif not preload_single:
            lines += pass_rows("p_off", "        ")
            for stage in range(stages):
                if stage < steps:
                    lines += issue(str(stage), str(stage), "        ")
                else:
                    lines.append("        cute.arch.cp_async_commit_group()")
            lines.append("        stage = cutlass.Int32(0)")
        for r in range(pass_r):
            lines.append(f"        acc0_{r} = cutlass.Float32(0.0)")
        lines.append(f"        for step in cutlass.range(0, {steps}, unroll=1):")
        lines.append(f"            cute.arch.cp_async_wait_group({stages - 1})")
        for v in range(vectors):
            column = f"step * {step_elements} + {v * 256} + lane * 8"
            indent = "            "
            if k_tail:
                lines.append(f"{indent}if {column} < {reduction}:")
                indent += "    "
            lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
            for r in range(pass_r):
                lines.append(f"{indent}if valid_{r}:")
                lines += _fma_dot_lines(f"acc0_{r}", f"x_{v}", svec(slot("stage", v, r)), indent + "    ")
        lines.append(f"            if step + {stages} < {steps}:")
        lines += issue("stage", f"step + {stages}", "                ")
        if continuous:
            lines.append(f"            elif p_idx + cutlass.Int32(1) < {num_passes}:")
            lines += issue("stage", f"step + {stages - steps}", "                ", prefix="next_")
        lines.append("            else:")
        lines.append("                cute.arch.cp_async_commit_group()")
        lines.append("            stage = stage + cutlass.Int32(1)")
        lines.append(f"            if stage == cutlass.Int32({stages}):")
        lines.append("                stage = cutlass.Int32(0)")
        if not continuous:
            lines.append("        cute.arch.cp_async_wait_group(0)")
        for r in range(pass_r):
            lines.append(f"        if valid_{r}:")
            lines.append(f"            acc0_{r} = cute.arch.warp_reduction_sum(acc0_{r})")
        lines.append("        if lane == 0:")
        post = _post_code(rep)
        for r in range(pass_r):
            lines.append(f"            if valid_{r}:")
            lines.append(f"                accumulator = acc0_{r}")
            lines.append("                o0 = cutlass.Int32(0)")
            lines.append(f"                o1 = g_col_{r}")
            lines.append(f"                stored = {post}")
            for s in range(num_sibs):
                kw = "if" if s == 0 else ("elif" if s + 1 < num_sibs else "else")
                cond = f" g_col_{r} < {prefixes[s + 1]}" if s + 1 < num_sibs else ""
                lines.append(f"                {kw}{cond}:")
                off = f"g_col_{r}" if s == 0 else f"(g_col_{r} - {prefixes[s]})"
                lines.append(
                    f"                    cute.make_tensor(out_{s}.iterator + {off}, cute.make_layout(1))[0] = stored"
                )
        if continuous:
            lines.append("    cute.arch.cp_async_wait_group(0)")
    body = "\n".join(lines)
    norm_init = (
        f"    norm_partials = cute.make_tensor(scratch.iterator + {(ring_elements + x_elements) // 2}, "
        f"cute.make_layout({warps}))\n"
        if norm is not None
        else ""
    )
    sib_inits = "".join(
        f"    w_addr_{s} = tensor_bindings[{1 + 2 * s}].iterator.toint()\n"
        f"    out_{s} = tensor_bindings[{2 + 2 * s}]\n"
        for s in range(num_sibs)
    )
    ts_unpack = "    ts_counters, ts_slot, ts_wait_epoch = epilogue\n" if turnstile_wait else ""
    source = f'''import cutlass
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
    x_base = tensor_bindings[0].iterator
{sib_inits}{norm_init}{ts_unpack}    lane = thread % 32
    warp = thread // 32
    ring = cute.recast_ptr(scratch.iterator, dtype={element})
    copy_atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        {element},
        num_bits_per_copy=128,
    )
{body}
'''
    return GeneratedContractionBody(
        source=source,
        threads_per_cta=threads,
        tile_count=workers,
        scratch_elements=(ring_elements + x_elements) // 2 + (warps if norm is not None else 0),
    )


def _emit_balanced_paired_warp_row_body(
    program: TensorProgram,
    config: BodyConfig,
    workers: int,
    norm: TensorProgram | None = None,
    target: TargetFacts | None = None,
    turnstile_wait: bool = False,
    max_shared_bytes: int | None = None,
) -> GeneratedContractionBody:
    """CTA-contiguous balanced multi-pass paired (gate + up) warp-row body.
    Eliminates partial-wave tail CTAs (e.g. 512 tiles on 132 CTAs -> 16 idle
    CTAs on wave 4) by giving every CTA floor/ceil(N / workers) contiguous
    output columns and pipelining cp.async stages across all passes."""
    threads = config.participants.participating_threads
    warps = threads // 32
    columns = program.store.shape[1]
    reduction = _reduction_size(program)
    cta_base = columns // workers
    cta_rem = columns % workers
    max_cta_rows = cta_base + (1 if cta_rem else 0)
    max_warp_rows = -(-max_cta_rows // warps)
    pass_r = config.tiles.cta_shape[1] // warps
    num_passes = max(1, -(-max_warp_rows // pass_r))
    vectors = config_vectors(config)
    stages = config.pipeline.stage_count
    if max_shared_bytes is not None:
        stages = min(
            stages,
            warp_row_stages(
                reduction, pass_r, 2, threads, vectors, target=target, max_shared_bytes=max_shared_bytes
            ),
        )
    step_elements = 256 * vectors
    steps = -(-reduction // step_elements)
    k_tail = reduction % step_elements != 0
    element = _ELEMENT_TYPES[program.loads[0].dtype]
    indices = _binding_indices(program)
    left, right = program.loads[:2]
    x_index, w_index = indices[left.id], indices[right.id]
    w2_index = indices[program.loads[2].id]
    row_stride = dict(zip(right.axes, right.strides, strict=True))["o1"]
    output_index = len(set(indices.values()))
    norm_inputs = len(dict.fromkeys(load.value_id for load in norm.loads)) if norm is not None else 0
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1 + norm_inputs))
    slots = pass_r * 2 * vectors
    ring_elements = threads * stages * slots * 8
    x_elements = _x_elements(reduction, vectors)

    def gvec(base: str, offset: str) -> str:
        return (
            f"cute.make_tensor(cute.make_ptr({element}, ({base} + {offset}).toint(), "
            "cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8))"
        )

    def svec(offset: str) -> str:
        return (
            f"cute.make_tensor(cute.make_ptr({element}, (ring + {offset}).toint(), "
            "cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8))"
        )

    def slot(stage: str, v: int, r: int, way: int) -> str:
        index = (v * pass_r + r) * 2 + way
        return f"((({stage}) * {slots} + {index}) * {threads} + thread) * 8"

    def issue(stage: str, step: str, indent: str, prefix: str = "") -> list[str]:
        out = []
        for v in range(vectors):
            column = f"({step}) * {step_elements} + {v * 256} + lane * 8"
            guard = indent
            if k_tail:
                out.append(f"{indent}if {column} < {reduction}:")
                guard = indent + "    "
            for r in range(pass_r):
                out.append(f"{guard}if {prefix}valid_{r}:")
                for way, base in enumerate(("w_base", "w2_base")):
                    out.append(
                        f"{guard}    cute.copy(copy_atom, "
                        + gvec(base, f"{prefix}row_{r} * {row_stride} + cutlass.Int64({column})")
                        + ", "
                        + svec(slot(stage, v, r, way))
                        + ")"
                    )
        out.append(f"{indent}cute.arch.cp_async_commit_group()")
        return out

    def pass_rows(p_off_expr: str, indent: str, prefix: str = "") -> list[str]:
        out = []
        for r in range(pass_r):
            out.append(f"{indent}{prefix}valid_{r} = ({p_off_expr} + {r}) < g_count")
            out.append(f"{indent}{prefix}col_{r} = g_start + {p_off_expr} + {r}")
            out.append(f"{indent}{prefix}row_{r} = cutlass.Int64({prefix}col_{r})")
            out.append(f"{indent}if not {prefix}valid_{r}:")
            out.append(f"{indent}    {prefix}row_{r} = cutlass.Int64({columns - 1})")
        return out

    continuous = steps >= stages and num_passes > 1
    lines: list[str] = [
        f"    cta_n = cutlass.Int32({cta_base})",
        f"    cta_start = block * {cta_base} + cutlass.Int32({cta_rem})",
        f"    if block < {cta_rem}:",
        f"        cta_n = cutlass.Int32({cta_base + 1})",
        f"        cta_start = block * {cta_base + 1}",
        f"    w_base_r = cta_n // {warps}",
        f"    w_rem = cta_n - w_base_r * {warps}",
        "    g_count = w_base_r",
        "    g_start = cta_start + warp * w_base_r + w_rem",
        "    if warp < w_rem:",
        "        g_count = w_base_r + cutlass.Int32(1)",
        "        g_start = cta_start + warp * (w_base_r + cutlass.Int32(1))",
    ]
    if continuous or num_passes == 1:
        lines += pass_rows("cutlass.Int32(0)", "    ")
        for stage in range(stages):
            if stage < steps:
                lines += issue(str(stage), str(stage), "    ")
            else:
                lines.append("    cute.arch.cp_async_commit_group()")
        lines.append("    stage = cutlass.Int32(0)")
    if turnstile_wait:
        lines += _turnstile_wait_lines("    ")
    if norm is not None:
        lines += [
            s[8:]
            for s in _stage_normalized_activation(
                norm, output_index + 1, threads, ring_elements, "norm_partials", element
            )
        ]
    else:
        lines += [
            s[8:]
            for s in _stage_activation(
                0, reduction, threads, ring_elements, 0, reduction, gvec, svec
            )
        ]
    lines.append(f"    for p_idx in cutlass.range(0, {num_passes}, unroll=1):")
    lines.append(f"        p_off = p_idx * {pass_r}")
    if continuous:
        lines += pass_rows("p_off", "        ")
        lines += pass_rows(f"(p_idx + cutlass.Int32(1)) * {pass_r}", "        ", prefix="next_")
    elif num_passes > 1:
        lines += pass_rows("p_off", "        ")
        for stage in range(stages):
            if stage < steps:
                lines += issue(str(stage), str(stage), "        ")
            else:
                lines.append("        cute.arch.cp_async_commit_group()")
        lines.append("        stage = cutlass.Int32(0)")
    for r in range(pass_r):
        lines.append(f"        acc0_{r} = cutlass.Float32(0.0)")
        lines.append(f"        acc1_{r} = cutlass.Float32(0.0)")
    if continuous and steps == stages and steps <= 4:
        for st in range(steps):
            lines.append(f"        cute.arch.cp_async_wait_group({stages - 1})")
            for v in range(vectors):
                column = f"{st * step_elements + v * 256} + lane * 8"
                indent = "        "
                if k_tail:
                    lines.append(f"{indent}if {column} < {reduction}:")
                    indent += "    "
                lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
                for r in range(pass_r):
                    lines.append(f"{indent}if valid_{r}:")
                    for way in range(2):
                        lines += _fma_dot_lines(f"acc{way}_{r}", f"x_{v}", svec(slot(str(st), v, r, way)), indent + "    ")
            lines.append(f"        if p_idx + cutlass.Int32(1) < {num_passes}:")
            lines += issue(str(st), str(st), "            ", prefix="next_")
            lines.append("        else:")
            lines.append("            cute.arch.cp_async_commit_group()")
    else:
        lines.append(f"        for step in cutlass.range(0, {steps}, unroll=1):")
        lines.append(f"            cute.arch.cp_async_wait_group({stages - 1})")
        for v in range(vectors):
            column = f"step * {step_elements} + {v * 256} + lane * 8"
            indent = "            "
            if k_tail:
                lines.append(f"{indent}if {column} < {reduction}:")
                indent += "    "
            lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
            for r in range(pass_r):
                lines.append(f"{indent}if valid_{r}:")
                for way in range(2):
                    lines += _fma_dot_lines(f"acc{way}_{r}", f"x_{v}", svec(slot("stage", v, r, way)), indent + "    ")
        lines.append(f"            if step + {stages} < {steps}:")
        lines += issue("stage", f"step + {stages}", "                ")
        if continuous:
            lines.append(f"            elif p_idx + cutlass.Int32(1) < {num_passes}:")
            lines += issue("stage", f"step + {stages - steps}", "                ", prefix="next_")
        lines.append("            else:")
        lines.append("                cute.arch.cp_async_commit_group()")
        lines.append("            stage = stage + cutlass.Int32(1)")
        lines.append(f"            if stage == cutlass.Int32({stages}):")
        lines.append("                stage = cutlass.Int32(0)")
    if not continuous:
        lines.append("        cute.arch.cp_async_wait_group(0)")
    for r in range(pass_r):
        lines.append(f"        if valid_{r}:")
        lines.append(f"            acc0_{r} = cute.arch.warp_reduction_sum(acc0_{r})")
        lines.append(f"            acc1_{r} = cute.arch.warp_reduction_sum(acc1_{r})")
    lines.append("        if lane == 0:")
    post = _post_code(program)
    for r in range(pass_r):
        lines.append(f"            if valid_{r}:")
        lines.append(f"                o1 = col_{r}")
        lines.append(f"                accumulator = acc0_{r}")
        lines.append(f"                accumulator_1 = acc1_{r}")
        lines.append("                o0 = cutlass.Int32(0)")
        lines.append(f"                stored = {post}")
        lines.append("                cute.make_tensor(output.iterator + o1, cute.make_layout(1))[0] = stored")
    if continuous:
        lines.append("    cute.arch.cp_async_wait_group(0)")
    body = "\n".join(lines)
    norm_init = (
        f"    norm_partials = cute.make_tensor(scratch.iterator + {(ring_elements + x_elements) // 2}, "
        f"cute.make_layout({warps}))\n"
        if norm is not None
        else ""
    )
    ts_unpack = "    ts_counters, ts_slot, ts_wait_epoch = epilogue\n" if turnstile_wait else ""
    source = f'''import cutlass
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
    output = tensor_bindings[{output_index}]
    x_base = tensor_bindings[{x_index}].iterator
    w_base = tensor_bindings[{w_index}].iterator
    w2_base = tensor_bindings[{w2_index}].iterator
{norm_init}{ts_unpack}    lane = thread % 32
    warp = thread // 32
    ring = cute.recast_ptr(scratch.iterator, dtype={element})
    copy_atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        {element},
        num_bits_per_copy=128,
    )
{body}
'''
    return GeneratedContractionBody(
        source=source,
        threads_per_cta=threads,
        tile_count=workers,
        scratch_elements=(ring_elements + x_elements) // 2 + (warps if norm is not None else 0),
    )


def emit_warp_row_body(
    program: TensorProgram,
    config: BodyConfig,
    wait_block: int = 0,
    publish_tile: bool = False,
    norm: TensorProgram | None = None,
    workers: int | None = None,
    producer_light_ctas: int = 0,
    light_extra_rows: int = 0,
    target: TargetFacts | None = None,
    turnstile_wait: bool = False,
    max_shared_bytes: int | None = None,
) -> GeneratedContractionBody:
    """The regime-1 body. ``wait_block``: a counted consumer, whose
    activation comes in blocks of that many elements, each ready once its
    producer counter is nonzero; ``epilogue`` is then (counters, mode, base)
    and mode 2 waits. ``publish_tile``: mode 1 publishes one counter per tile.

    ``norm``: the activation is that row reduction's output (an RMSNorm the
    schedule recomputes in this interval), which the body computes itself
    while staging the activation (_stage_normalized_activation); its inputs
    are bound after the output."""
    is_paired = paired(program)
    ways = 2 if is_paired else 1
    threads = config.participants.participating_threads
    warps = threads // 32
    columns_per_tile = config.tiles.cta_shape[1]
    rows = columns_per_tile // warps
    stages = config.pipeline.stage_count
    vectors = config_vectors(config)
    columns = program.store.shape[1]
    reduction = _reduction_size(program)
    if max_shared_bytes is not None:
        stages = min(
            stages,
            warp_row_stages(
                reduction, rows, ways, threads, vectors, target=target, max_shared_bytes=max_shared_bytes
            ),
        )
    tiles = -(-columns // columns_per_tile)
    if (
        workers is not None
        and workers > 1
        and is_paired
        and not publish_tile
        and not wait_block
        and tiles > workers
        and tiles % workers != 0
        and reduction <= WARP_ROW_SINGLE_CHUNK_MAX
        and os.environ.get("MEGABAKE_BALANCED_PAIRED", "1") == "1"
    ):
        return _emit_balanced_paired_warp_row_body(
            program,
            config,
            workers,
            norm=norm,
            target=target,
            turnstile_wait=turnstile_wait,
            max_shared_bytes=max_shared_bytes,
        )
    if (
        workers is not None
        and workers > 1
        and not is_paired
        and not publish_tile
        and columns > columns_per_tile
        and (tiles != workers or columns % columns_per_tile != 0)
        and os.environ.get("MEGABAKE_BALANCED_WARP_ROW", "1") == "1"
    ):
        total_warps = workers * warps
        max_r = -(-columns // total_warps)
        if producer_light_ctas > 0 and light_extra_rows > 0:
            max_cta_rows = (columns - producer_light_ctas * light_extra_rows) // workers + light_extra_rows + 1
            max_r = max(max_r, -(-max_cta_rows // warps))
        row_cap = WARP_ROW_PARTITION_MAX_ROWS if wait_block else warp_row_max_rows(target)
        smem_limit = (
            min(max_shared_bytes, warp_row_counted_bytes(target) if wait_block else warp_row_max_shared_bytes(target))
            if max_shared_bytes is not None
            else (warp_row_counted_bytes(target) if wait_block else warp_row_max_shared_bytes(target))
        )
        if (
            1 <= max_r <= row_cap
            and _body_bytes(
                threads,
                WARP_ROW_MIN_STAGES,
                max_r,
                1,
                warp_row_vectors(max_r, 1, target=target),
                reduction,
            )
            <= smem_limit
        ):
            return _emit_balanced_1wave_warp_row_body(
                program,
                config,
                workers,
                wait_block=wait_block,
                norm=norm,
                producer_light_ctas=producer_light_ctas,
                light_extra_rows=light_extra_rows,
                target=target,
                turnstile_wait=turnstile_wait,
                max_shared_bytes=max_shared_bytes,
            )
    step_elements = 256 * vectors
    steps = -(-reduction // step_elements)
    k_tail = reduction % step_elements != 0
    element = _ELEMENT_TYPES[program.loads[0].dtype]
    indices = _binding_indices(program)
    left, right = program.loads[:2]
    x_index, w_index = indices[left.id], indices[right.id]
    w2_index = indices[program.loads[2].id] if is_paired else -1
    row_stride = dict(zip(right.axes, right.strides, strict=True))["o1"]
    output_index = len(set(indices.values()))
    norm_inputs = len(dict.fromkeys(load.value_id for load in norm.loads)) if norm is not None else 0
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1 + norm_inputs))
    slots = rows * ways * vectors  # 16-byte slots per lane and stage
    ring_elements = threads * stages * slots * 8
    chunk = _x_chunk(step_elements)
    if (
        wait_block
        and workers is not None
        and tiles <= workers
        and "MEGABAKE_WARP_ROW_X_CHUNK" not in os.environ
    ):
        # Partitioned 1-tile counted consumer: smaller activation chunks wake
        # the consumer after Wave 0 of the producer instead of stalling for 2048.
        chunk = max(step_elements, 512 // step_elements * step_elements)
    elif (
        not wait_block
        and norm is not None
        and reduction <= WARP_ROW_SINGLE_CHUNK_MAX
    ):
        chunk = -(-reduction // step_elements) * step_elements
    chunk_steps = chunk // step_elements
    chunks = -(-reduction // chunk)
    x_elements = max(_x_elements(reduction, vectors), -(-reduction // chunk) * chunk)

    def gvec(base: str, offset: str) -> str:
        """8 elements at global ``base + offset``, 16-byte aligned."""
        return (
            f"cute.make_tensor(cute.make_ptr({element}, ({base} + {offset}).toint(), "
            "cute.AddressSpace.gmem, assumed_align=16), cute.make_layout(8))"
        )

    def svec(offset: str) -> str:
        """8 elements at ``offset`` of this CTA's stage ring."""
        return (
            f"cute.make_tensor(cute.make_ptr({element}, (ring + {offset}).toint(), "
            "cute.AddressSpace.smem, assumed_align=16), cute.make_layout(8))"
        )

    def slot(stage: str, v: int, r: int, way: int) -> str:
        index = (v * rows + r) * ways + way
        return f"((({stage}) * {slots} + {index}) * {threads} + thread) * 8"

    inline_rows = rows > 8

    def issue(stage: str, step: str, indent: str, row: str = "row") -> list[str]:
        out = []
        for v in range(vectors):
            column = f"({step}) * {step_elements} + {v * 256} + lane * 8"
            guard = indent
            if k_tail:
                out.append(f"{indent}if {column} < {reduction}:")
                guard = indent + "    "
            for r in range(rows):
                if inline_rows:
                    row_idx = f"cutlass.Int64(cutlass.min({row}_n0 + cutlass.Int32({r}), cutlass.Int32({columns - 1})))"
                else:
                    row_idx = f"{row}_{r}"
                for way, base in enumerate(("w_base", "w2_base")[:ways]):
                    out.append(
                        f"{guard}cute.copy(copy_atom, "
                        + gvec(base, f"{row_idx} * {row_stride} + cutlass.Int64({column})")
                        + ", "
                        + svec(slot(stage, v, r, way))
                        + ")"
                    )
        out.append(f"{indent}cute.arch.cp_async_commit_group()")
        return out

    def tile_rows(name: str, tile: str, indent: str) -> list[str]:
        """``{name}_r``: this warp's weight rows of ``tile`` (clamped)."""
        out = [f"{indent}{name}_n0 = cutlass.Int32({tile}) * {columns_per_tile} + warp * {rows}"]
        if not inline_rows:
            for r in range(rows):
                out.append(f"{indent}{name}_{r} = cutlass.Int64({name}_n0 + {r})")
                out.append(f"{indent}if {name}_n0 + {r} >= {columns}:")
                out.append(f"{indent}    {name}_{r} = cutlass.Int64({columns - 1})")
        return out

    # Cross-tile pipelining: the ring runs on from one tile to the next. A
    # tile's last ``stages`` steps issue the next tile's first steps into the
    # stages they free, so a CTA with several tiles (paired gate.up: about
    # four) never drains the ring between them. The kernel prologue fills it
    # for the CTA's first tile; ``stage`` and the commit-group count carry
    # over, so ``wait_group(stages - 1)`` still means "the step being
    # consumed has landed". Without enough steps to fill the ring each tile
    # keeps its own prologue (empty groups past the last step), as it does
    # with MEGABAKE_WARP_ROW_CROSS_TILE=0.
    continuous = (
        steps >= stages
        and (workers is None or tiles > workers)
        and os.environ.get("MEGABAKE_WARP_ROW_CROSS_TILE", "1") == "1"
    )
    lines: list[str] = []
    if continuous:
        prologue = tile_rows("row", "block", "    ")
        prologue.append(f"    if block < {tiles}:")
        for stage in range(stages):
            prologue += issue(str(stage), str(stage), "        ")
        prologue.append("    stage = cutlass.Int32(0)")
    lines += tile_rows("row", "tile", "        ")
    lines.append("        n0 = row_n0")
    if continuous:
        lines += tile_rows("next_row", "tile + workers", "        ")
    else:
        # Prologue: S stages in flight (empty groups past the last step, so
        # the wait below always means "the step being consumed has landed").
        for stage in range(stages):
            if stage < steps:
                lines += issue(str(stage), str(stage), "        ")
            else:
                lines.append("        cute.arch.cp_async_commit_group()")
        lines.append("        stage = cutlass.Int32(0)")
    for r in range(rows):
        for way in range(ways):
            lines.append(f"        acc{way}_{r} = cutlass.Float32(0.0)")
    runtime_chunks = chunks > 1 and norm is None and reduction % chunk == 0
    if runtime_chunks:
        if turnstile_wait:
            lines.append("        if tile == block:")
            lines += _turnstile_wait_lines("            ")
        lines.append(f"        for c_idx in cutlass.range(0, {chunks}, unroll=1):")
        lines.append("            if tile == block:")
        lines += [
            "    " + s
            for s in _stage_activation(
                f"c_idx * {chunk}", chunk, threads, ring_elements, wait_block, reduction, gvec, svec
            )
        ]
        lines.append(f"            first_step = c_idx * {chunk_steps}")
        lines.append(f"            for step in cutlass.range(first_step, first_step + {chunk_steps}, unroll=1):")
        lines.append(f"                cute.arch.cp_async_wait_group({stages - 1})")
        for v in range(vectors):
            column = f"step * {step_elements} + {v * 256} + lane * 8"
            indent = "                "
            if k_tail:
                lines.append(f"{indent}if {column} < {reduction}:")
                indent += "    "
            lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
            for r in range(rows):
                for way in range(ways):
                    lines.append(
                        f"{indent}acc{way}_{r} = acc{way}_{r} + (x_{v} * "
                        + svec(slot("stage", v, r, way))
                        + ".load().to(cutlass.Float32)).reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)"
                    )
        lines.append(f"                if step + {stages} < {steps}:")
        lines += issue("stage", f"step + {stages}", "                    ")
        if continuous:
            lines.append(f"                elif tile + workers < {tiles}:")
            lines += issue("stage", f"step + {stages - steps}", "                    ", row="next_row")
        lines.append("                else:")
        lines.append("                    cute.arch.cp_async_commit_group()")
        lines.append("                stage = stage + cutlass.Int32(1)")
        lines.append(f"                if stage == cutlass.Int32({stages}):")
        lines.append("                    stage = cutlass.Int32(0)")
    else:
        for c in range(chunks):
            first_step, stop_step = c * chunk_steps, min((c + 1) * chunk_steps, steps)
            lines.append("        if tile == block:")
            if turnstile_wait and c == 0:
                lines += _turnstile_wait_lines("            ")
            if norm is not None:
                if chunks != 1 or wait_block:
                    raise ValueError("a folded norm needs a single-chunk, uncounted activation")
                lines += _stage_normalized_activation(
                    norm, output_index + 1, threads, ring_elements, "norm_partials", element
                )
            else:
                lines += _stage_activation(
                    c * chunk, min(chunk, reduction - c * chunk), threads, ring_elements, wait_block, reduction, gvec, svec
                )
            if chunks == 1 and continuous and steps == stages and steps <= 4 and workers is not None:
                for st in range(steps):
                    lines.append(f"        cute.arch.cp_async_wait_group({stages - 1})")
                    for v in range(vectors):
                        column = f"{st * step_elements + v * 256} + lane * 8"
                        indent = "        "
                        if k_tail:
                            lines.append(f"{indent}if {column} < {reduction}:")
                            indent += "    "
                        lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
                        for r in range(rows):
                            for way in range(ways):
                                lines += _fma_dot_lines(f"acc{way}_{r}", f"x_{v}", svec(slot(str(st), v, r, way)), indent)
                    lines.append(f"        if tile + workers < {tiles}:")
                    lines += issue(str(st), str(st), "            ", row="next_row")
                    lines.append("        else:")
                    lines.append("            cute.arch.cp_async_commit_group()")
            else:
                lines.append(f"        for step in cutlass.range({first_step}, {stop_step}, unroll=1):")
                lines.append(f"            cute.arch.cp_async_wait_group({stages - 1})")
                for v in range(vectors):
                    column = f"step * {step_elements} + {v * 256} + lane * 8"
                    indent = "            "
                    if k_tail:
                        lines.append(f"{indent}if {column} < {reduction}:")
                        indent += "    "
                    lines.append(f"{indent}x_{v} = " + svec(f"{ring_elements} + {column}") + ".load().to(cutlass.Float32)")
                    for r in range(rows):
                        for way in range(ways):
                            lines += _fma_dot_lines(f"acc{way}_{r}", f"x_{v}", svec(slot("stage", v, r, way)), indent)
                lines.append(f"            if step + {stages} < {steps}:")
                lines += issue("stage", f"step + {stages}", "                ")
                if continuous:
                    lines.append(f"            elif tile + workers < {tiles}:")
                    lines += issue("stage", f"step + {stages - steps}", "                ", row="next_row")
                lines.append("            else:")
                lines.append("                cute.arch.cp_async_commit_group()")
                lines.append("            stage = stage + cutlass.Int32(1)")
                lines.append(f"            if stage == cutlass.Int32({stages}):")
                lines.append("                stage = cutlass.Int32(0)")
    if not continuous:
        # The next tile's prologue rewrites this lane's slots: its own copies
        # must have landed (and been read, which they have) first.
        lines.append("        cute.arch.cp_async_wait_group(0)")
    for r in range(rows):
        for way in range(ways):
            lines.append(f"        acc{way}_{r} = cute.arch.warp_reduction_sum(acc{way}_{r})")
    lines.append("        if lane == 0:")
    post = _post_code(program)
    for r in range(rows):
        lines.append(f"            o1 = n0 + {r}")
        lines.append(f"            if o1 < {columns}:")
        lines.append(f"                accumulator = acc0_{r}")
        if is_paired:
            lines.append(f"                accumulator_1 = acc1_{r}")
        lines.append("                o0 = cutlass.Int32(0)")
        lines.append(f"                stored = {post}")
        lines.append("                cute.make_tensor(output.iterator + o1, cute.make_layout(1))[0] = stored")
    if publish_tile:
        # Every warp's stores precede the CTA barrier; thread 0's release
        # after it is cumulative over them.
        lines.append("        cute.arch.sync_threads()")
        lines.append("        if wait_mode == 1:")
        lines.append("            if thread == 0:")
        lines.append(
            "                cute.arch.red("
            "counters.iterator + wait_base + cutlass.Int32(tile), "
            "cutlass.Int32(1), op=\"add\", dtype=\"s32\", sem=\"release\", scope=\"gpu\")"
        )
    body = "\n".join(lines)
    # A folded norm's per-warp partial sums sit past the staged activation.
    norm_init = (
        f"    norm_partials = cute.make_tensor(scratch.iterator + {(ring_elements + x_elements) // 2}, "
        f"cute.make_layout({warps}))\n"
        if norm is not None
        else ""
    )
    prologue_source = "\n".join(prologue) + "\n" if continuous else ""
    # Every lane's copies land before the body returns (the next phase may
    # reuse the shared slice).
    drain = "    cute.arch.cp_async_wait_group(0)\n" if continuous else ""
    if (wait_block or publish_tile) and turnstile_wait:
        counted_unpack = "    counters, wait_mode, wait_base, ts_slot, ts_wait_epoch = epilogue\n    ts_counters = counters\n"
    elif wait_block or publish_tile:
        counted_unpack = "    counters, wait_mode, wait_base = epilogue\n"
    elif turnstile_wait:
        counted_unpack = "    ts_counters, ts_slot, ts_wait_epoch = epilogue\n"
    else:
        counted_unpack = ""
    w2_init = f"    w2_base = tensor_bindings[{w2_index}].iterator\n" if is_paired else ""
    source = f'''import cutlass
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
    output = tensor_bindings[{output_index}]
    x_base = tensor_bindings[{x_index}].iterator
    w_base = tensor_bindings[{w_index}].iterator
{w2_init}{norm_init}    lane = thread % 32
    warp = thread // 32
    # This CTA's stage ring ({ring_elements} 16-bit elements of the phase's
    # shared slice), then the staged activation ({x_elements}).
    ring = cute.recast_ptr(scratch.iterator, dtype={element})
    copy_atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        {element},
        num_bits_per_copy=128,
    )
{counted_unpack}{prologue_source}    for tile in cutlass.range(block, {tiles}, workers):
{body}
{drain}'''
    return GeneratedContractionBody(
        source=source,
        threads_per_cta=threads,
        tile_count=tiles,
        scratch_elements=(ring_elements + x_elements) // 2 + (warps if norm is not None else 0),
    )


def _stage_activation(
    first: int | str, count: int, threads: int, offset: int, block: int, reduction: int, gvec, svec
) -> list[str]:
    """Copy activation elements ``first .. first + count`` into the staged
    activation, then a CTA barrier. A counted consumer (``block``) first
    waits, lane by lane, on the counter of each vector's activation block
    (and of its last element's when a producer tile can split a vector);
    the loop and the waits are warp-uniform, so no spin sits behind a
    per-lane branch (C7519). The weight stages already in flight overlap the
    waits."""
    vectors = -(-count // 8)
    padded = -(-vectors // threads) * threads
    indent = "            "
    # When a single chunk covers <= 32 aligned producer blocks (e.g. o_proj
    # waiting on 32 attention head counters), have ONLY warp 0 poll the
    # counters (1 lane per block) and sync the CTA once, cutting GPU-scope
    # acquire L2 contention by 8x while preserving full PTX acquire->bar.sync
    # transitivity for all warps.
    warp0_poll = (
        block > 0
        and block % 8 == 0
        and isinstance(first, int)
        and first % block == 0
        and -(-min(count, reduction - first) // block) <= 32
    )
    lines: list[str] = []
    if warp0_poll:
        num_blks = -(-min(count, reduction - first) // block)
        blk_base = first // block
        lines.append(f"{indent}if wait_mode == 2:")
        lines.append(f"{indent}    if warp == 0:")
        lines.append(f"{indent}        _w0_b = lane")
        lines.append(f"{indent}        if _w0_b >= cutlass.Int32({num_blks}):")
        lines.append(f"{indent}            _w0_b = cutlass.Int32({num_blks - 1})")
        lines.append(
            f'{indent}        _w0_seen = cute.arch.load(counters.iterator + wait_base + {blk_base} + _w0_b, cutlass.Int32, sem="acquire", scope="gpu")'
        )
        lines.append(f"{indent}        while cute.arch.vote_any_sync(_w0_seen < cutlass.Int32(1)):")
        lines.append(
            f'{indent}            _w0_seen = cute.arch.load(counters.iterator + wait_base + {blk_base} + _w0_b, cutlass.Int32, sem="acquire", scope="gpu")'
        )
        lines.append(f"{indent}    cute.arch.sync_threads()")
    lines.append(f"{indent}for x_base_vector in cutlass.range(thread - lane, {padded}, {threads}):")
    body = indent + "    "
    lines.append(f"{body}x_vector = x_base_vector + lane")
    lines.append(f"{body}x_column = ({first}) + x_vector * 8")
    if block and not warp0_poll:
        if isinstance(first, int):
            chunk_last_expr = f"cutlass.Int32({min(first + count, reduction) - 1})"
        else:
            chunk_last_expr = f"cutlass.min(({first}) + cutlass.Int32({count - 1}), cutlass.Int32({reduction - 1}))"
        lines.append(f"{body}if wait_mode == 2:")
        ends = ("x_column", "x_column + 7") if block % 8 else ("x_column",)
        for e, end in enumerate(ends):
            lines.append(f"{body}    x_wait_{e} = {end}")
            lines.append(f"{body}    if x_wait_{e} > {chunk_last_expr}:")
            lines.append(f"{body}        x_wait_{e} = {chunk_last_expr}")
            counter = f"counters.iterator + wait_base + x_wait_{e} // {block}"
            lines.append(f'{body}    x_seen_{e} = cute.arch.load({counter}, cutlass.Int32, sem="acquire", scope="gpu")')
            lines.append(f"{body}    while cute.arch.vote_any_sync(x_seen_{e} < cutlass.Int32(1)):")
            lines.append(f'{body}        x_seen_{e} = cute.arch.load({counter}, cutlass.Int32, sem="acquire", scope="gpu")')
    lines.append(f"{body}if x_vector < {vectors}:")
    lines.append(
        f"{body}    " + svec(f"{offset} + x_column") + ".store(" + gvec("x_base", "cutlass.Int64(x_column)") + ".load())"
    )
    lines.append(f"{indent}cute.arch.sync_threads()")
    return lines


def warp_row_config(
    region: Region,
    program: TensorProgram,
    workers: int,
    threads: int = WARP_ROW_THREADS,
    target: TargetFacts | None = None,
) -> BodyConfig:
    from .generic import _layouts
    from .runtime_ops import counted_gemv_enabled

    can_wait = counted_gemv_enabled()

    is_paired = paired(program)
    ways = 2 if is_paired else 1
    columns_per_tile = warp_row_columns(program.store.shape[1], workers, is_paired, target=target)
    per_warp = columns_per_tile // (threads // 32)
    reduction = _reduction_size(program)
    vectors = warp_row_vectors(per_warp, ways, target=target)
    stages = warp_row_stages(reduction, per_warp, ways, threads, vectors, target=target)
    epilogue = len(program.loads) > (3 if is_paired else 2)
    scratch_bytes = _body_bytes(threads, stages, per_warp, ways, vectors, reduction)
    return BodyConfig(
        # Offered only for decode GEMMs whose 64-row tensor-core tiles leave
        # SMs idle, so it goes ahead of them (then the legacy GEMV).
        selection_preference=-2,
        provider=PROVIDER_NAME,
        name=_name(columns_per_tile, stages, is_paired, epilogue, vectors),
        semantic=SemanticContract(
            operation_family="contraction",
            source_op_ids=region.source_op_ids,
            numerical_policy="source_semantics",
            expression_hooks=(),
            access_effects=access_effects(program),
        ),
        layouts=_layouts(program, alignment_bytes=16),
        tiles=TileContract(
            cta_shape=(1, columns_per_tile),
            cluster_shape=(1, 1),
            work_partition=f"{columns_per_tile} output columns per CTA, {per_warp} per warp",
            mma_family=None,
            reduction_tile=(reduction,),
        ),
        participants=ParticipantContract(
            participating_threads=threads,
            waiting_threads=threads,
            warp_roles=("warp_row",) * (threads // 32),
            registers_per_thread=64,
        ),
        pipeline=PipelineContract(
            stage_count=stages,
            barriers=(),
            async_operations=("cp_async",),
            drain_rule="each lane waits for its own copies before the tile ends",
        ),
        scratch=ScratchContract(owner="cta", size_bytes=scratch_bytes, alignment_bytes=16),
        completion=CompletionContract(
            outputs_ready="assigned output columns are stored when run returns",
            scratch_reusable="every lane's copies have landed when run returns",
            register_fragments="none",
        ),
        evidence=ResourceEvidence(
            measured=False,
            source="warp-row cp.async contraction (bodies/cuda/contraction.py)",
            revision="2026-11-30",
            resources={"threads": threads, "shared_bytes": scratch_bytes},
            measurements={},
        ),
        sync=SyncContract(
            publish_block_elements=columns_per_tile,
            supports_counted_wait=can_wait,
            wait_mechanism="self" if can_wait else "none",
        ),
        # With MEGABAKE_ADD_RESIDUAL=1 a pure residual add shares the
        # residual's storage: each lane reads its output column's residual
        # before it stores the same element.
        memory=MemoryContract(
            inplace_output_accumulation=os.environ.get("MEGABAKE_ADD_RESIDUAL") == "1"
        ),
    )


class UniversalContractionProvider:
    """Pure CuTe-DSL contractions for every CUDA target (sm80-sm121)."""

    provider_name = PROVIDER_NAME

    def describe_work(self, program: TensorProgram, config: BodyConfig, ctx: Any) -> Any:
        from .costmodel import gemm_work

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
                return reject("warp-row contractions are off (MEGABAKE_CONTRACTION_GEMV=0)")
            reason = warp_row_rejection(program, target, policy)
            if reason is not None:
                return reject(reason)
            return CandidateSet(
                (warp_row_config(region, program, target.multiprocessor_count, target=target),), ()
            )
        return reject("provider supports single-row (M=1) 2-D contractions only")

    def emit(
        self,
        program: TensorProgram,
        config: BodyConfig,
        *,
        workers: int | None = None,
        wait_block: int = 0,
        publish_tile: bool = False,
        norm: TensorProgram | None = None,
        producer_light_ctas: int = 0,
        light_extra_rows: int = 0,
        target: TargetFacts | None = None,
        turnstile_wait: bool = False,
        max_shared_bytes: int | None = None,
    ) -> GeneratedContractionBody:
        return emit_warp_row_body(
            program,
            config,
            wait_block,
            publish_tile,
            norm,
            workers=workers,
            producer_light_ctas=producer_light_ctas,
            light_extra_rows=light_extra_rows,
            target=target,
            turnstile_wait=turnstile_wait,
            max_shared_bytes=max_shared_bytes,
        )

    def widen(self, program: TensorProgram, config: BodyConfig, threads: int) -> BodyConfig:
        # Every warp owns its columns, so a wider CTA keeps the columns per
        # warp and takes a proportionally wider tile (and ring).
        per_warp = config.tiles.cta_shape[1] // (config.participants.participating_threads // 32)
        widened = replace(config, participants=widened_participants(config, threads))
        return warp_row_with_columns(widened, per_warp * (threads // 32))
