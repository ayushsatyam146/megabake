"""Table-launch codegen helpers for the quack Hopper GEMM body (provider
``quack_sm90``; ``bodies.catalog.table_gemm``). The interface follows
``bodies/cuda/sm100/table.py``; the kernel class is ``quack_gemm.QuackGemmSm90``.

Every table GEMM of a launch with a ``quack_sm90`` phase goes through this
module, so it serves plain, bias, fused-epilogue and paired GEMMs. quack
variants are unsplit (``codegen_config`` returns one split), store D with TMA
through the phase's C descriptor, and share one shared-storage struct whose
capacity codegen sizes to the shared memory the other bodies leave
(``shared_capacity``). They do not use G0's producer ring; the producer
warpgroup stays in the CTA (384 threads, setmaxnreg 216/64) and idles unless
MEGABAKE_QUACK_PRODUCER=0 drops it.
"""

import inspect
import os
import re

from . import gemm

PROVIDER_NAME = "quack_sm90"

# Persistent weight ring (quack_gemm.QuackGemmSm90.produce_table + RingPipeline).
USES_PRODUCER_RING = True


def uses_producer_ring(token_rows: int | None = None) -> bool:
    """Run quack GEMMs on the persistent WeightRing for small token tiles (<= 16),
    unless explicitly overridden via MEGABAKE_QUACK_RING=0/1."""
    explicit = os.environ.get("MEGABAKE_QUACK_RING")
    if explicit is not None:
        return explicit == "1"
    return token_rows is not None and token_rows <= 16

# The shell uses otherwise idle body warps to prefetch the next table GEMM's
# weights into L2 while this phase runs (quack_gemm.run_table).
RUN_TABLE_PREFETCH = True
# The shell can store D through quack's TMA reduce-add atom instead of C.
RUN_TABLE_ADD = True
# The shell supports counted producer/consumer tile counters without a ring.
RUN_TABLE_COUNTED = True
# The shell can skip its trailing PHASE_BARRIER when the caller's phase loop
# immediately synchronizes the full CTA (no producer warpgroup split).
RUN_TABLE_CALLER_SYNCS = True


def prefetch_enabled() -> bool:
    """MEGABAKE_QUACK_PREFETCH=1 enables the cross-phase weight prefetch."""
    return os.environ.get("MEGABAKE_QUACK_PREFETCH", "0") == "1"

# Largest capacity worth lending: quack's stage heuristic saturates well
# below it for the decode tiles (64 or 128 weight rows x 64 K per stage).
MAX_CAPACITY = 200 * 1024


def keeps_producer_warpgroup() -> bool:
    """Whether the launch keeps MegaBake's 128-thread producer warpgroup (idle
    for quack GEMMs) and its 216/64 register split."""
    return os.environ.get("MEGABAKE_QUACK_PRODUCER", "0") == "1"


def validate_launch(event_schedule, table):
    if event_schedule is not None or not table:
        raise ValueError("quack GEMM bodies require a cooperative phase-table launch")


def widen_selection(selection, threads):
    return selection


def descriptor_splits(splits):
    return tuple(1 for _ in splits)


def arrange_operands(activation, weights, output):
    # swapAB: CUTLASS A is the weight, B the activation, D the output^T.
    return (*weights, activation, output.t())


def split_k(body) -> int:
    """K splits of a quack body name; paired GEMMs stay unsplit."""
    match = re.search(r"_k(\d+)(?=_|$)", body.name)
    return int(match.group(1)) if match else 1


def is_stream_k(body) -> bool:
    """Whether a quack body runs hybrid Data-Parallel + Stream-K."""
    return bool(re.search(r"_sk(?=_|$)", body.name))


def stream_k_scratch(
    output_tiles: int, tile_m: int, tile_n: int, paired: bool, workers: int
) -> tuple[int, int]:
    """FP32 workspace elements and Int32 semaphores for hybrid DP + Stream-K."""
    dp_tiles = 0
    if output_tiles > workers:
        full_waves = output_tiles // workers
        if full_waves > 1:
            dp_tiles = (full_waves - 1) * workers
    sk_tiles = output_tiles - dp_tiles
    tile_elems = (2 * tile_m if paired else tile_m) * tile_n
    return sk_tiles * tile_elems, sk_tiles


def codegen_config(body, program):
    """(tile, splits, bias, fused, paired, swap_ab) of a quack phase. The tile
    is quack's (M, N) = (64 weight rows, token tile); a paired GEMM's kernel
    tile stacks 64 rows of each weight (codegen doubles M)."""
    rows, columns = body.tiles.cta_shape[:2]
    if columns != 64 or rows not in (16, 32, 64):
        raise ValueError(f"quack GEMM tile {body.tiles.cta_shape} is not 64 features x 16/32/64 tokens")
    paired = gemm.paired_contraction(program)
    return (
        (columns, rows),
        1 if paired else split_k(body),
        gemm.has_bias(body),
        gemm.has_fused_epilogue(body),
        paired,
        True,
    )


def c_operand_index(fused_loads, fused_layouts, rows: int, columns: int, paired: bool):
    """Index of the fused-epilogue operand quack loads as its C operand, or
    None: the first BF16 operand read at the output coordinates ``[o0, o1]``
    of a dense (rows, columns) row-major tensor, i.e. laid out like the
    output (a residual). Its tile then comes in by TMA ahead of the
    epilogue instead of as per-element global loads."""
    if paired or len(fused_layouts) != len(fused_loads):
        return None
    for index, (load, layout) in enumerate(zip(fused_loads, fused_layouts, strict=True)):
        axes, shape, strides = tuple(load.axes), tuple(layout.shape), tuple(layout.strides)
        if len(shape) != len(axes) or not axes or axes[-1] != "o1":
            continue
        # Output features are the innermost axis; the token axis may sit before
        # it with singleton axes (a (tokens, 1, hidden) residual) or be absent
        # from a one-token GEMM. Every other axis must be a leading/indexed 0.
        if rows == 1 and "o0" not in axes:
            token_axis = len(axes) - 2
            if token_axis < 0 or axes[token_axis] != 0:
                continue
        elif "o0" in axes:
            token_axis = axes.index("o0")
        else:
            continue
        feature_axis = len(axes) - 1
        if (
            token_axis >= feature_axis
            or not all(axis == 0 for axis in axes[:token_axis])
            or not all(axis == 0 for axis in axes[token_axis + 1 : feature_axis])
            or any(True for _ in axes[feature_axis + 1 :])
            or any(extent != 1 for extent in (*shape[:token_axis], *shape[token_axis + 1 : feature_axis]))
            or str(layout.dtype) != "torch.bfloat16"
            or shape[token_axis] != rows
            or shape[feature_axis] != columns
            or strides[feature_axis] != 1
            or (strides[token_axis] != columns and rows != 1)
        ):
            continue
        return index
    return None


def shared_layout(max_shared_bytes: int, worker_scratch_bytes: int) -> tuple[int, int, int]:
    """Return ``(capacity, storage, offset)`` for a launch's quack storage
    and worker scratch tail."""
    max_storage = (max_shared_bytes - 3072) // 1024 * 1024
    capacity = min(MAX_CAPACITY, max_storage)
    need = max(0, worker_scratch_bytes)
    if capacity < 64 * 1024 or need > max_storage:
        raise ValueError(
            f"quack GEMM needs at least 64 KiB + {need} B scratch within {max_shared_bytes} B"
        )
    scratch_aligned = ((need + 1023) // 1024) * 1024
    storage = min(max_storage, max(capacity, capacity + scratch_aligned))
    offset = ((storage - need) // 1024) * 1024
    return capacity, storage, offset


def ring_shared_layout(
    worker_scratch_bytes: int,
    ring_pages: int,
    ring_rows: int,
    epi_reserved: int,
) -> tuple[int, int, int]:
    """Return ``(capacity, storage, offset)`` for ring-mode quack storage:
    ``[sA][sB][sD/sC][worker_scratch]``."""
    ring_bytes = ring_pages * (64 * 64 + ring_rows * 64) * 2
    capacity = ((ring_bytes + epi_reserved + 1023) // 1024) * 1024
    need = max(0, worker_scratch_bytes)
    scratch_aligned = ((need + 1023) // 1024) * 1024
    return capacity, capacity + scratch_aligned, capacity


def shared_capacity(free_bytes: int) -> int:
    """Bytes of stage memory the quack variants share, given the shared
    memory left after the generic bodies' scratch (the struct's mbarriers
    and alignment take 2 KiB of it)."""
    capacity = min(MAX_CAPACITY, free_bytes - 2048) // 1024 * 1024
    if capacity < 64 * 1024:
        raise ValueError(f"quack GEMM needs at least 64 KiB of shared memory, {free_bytes} left")
    return capacity


def shared_bytes(capacity: int) -> int:
    """Dynamic shared memory of ``quack_shared_storage(capacity)``, alignment included."""
    return 1024 + capacity + 1024


def staging_pointer() -> str:
    """Source for the lent stage memory decode attention borrows outside GEMM
    phases (every quack phase re-initialises its mbarriers and stages)."""
    return "_gemm_scratch.data.data_ptr()"


def table_import():
    return (
        "from megabake.bodies.cuda.sm90.quack_gemm import (\n"
        "    QuackGemmSm90,\n"
        "    build_quack_table_descriptors as build_table_descriptors,\n"
        "    quack_shared_storage,\n"
        ")\n"
        "from megabake.bodies.cuda.sm90.gemm import table_descriptors\n"
    )


def table_definition(spec, tile, epilogues):
    from .quack_gemm import QUACK_TABLE_SHARED_BYTES

    return (
        f"{spec['symbol']} = QuackGemmSm90(\n"
        f"    {tile[1]},\n"
        f"    paired={bool(spec['paired'])!r},\n"
        f"    bias_features={spec['bias_features']},\n"
        + (f"    epilogues=({epilogues}),\n" if epilogues else "")
        + (f"    c_operand={spec['c_operand']},\n" if spec.get("c_operand") is not None else "")
        + ("    add_to_output=True,\n" if spec.get("add_to_output") else "")
        + (
            f"    colvec_scale=True,\n    colvec_rank={spec['colvec_rank']},\n"
            if spec.get("colvec_scale")
            else ""
        )
        + f"    capacity={spec.get('capacity', QUACK_TABLE_SHARED_BYTES)},\n"
        + (f"    mnk={tuple(spec['mnk'])!r},\n" if spec.get("mnk") else "")
        + (f"    split_k={spec['splits']},\n" if spec.get("splits", 1) > 1 else "")
        + ("    stream_k=True,\n" if spec.get("stream_k") else "")
        + (
            f"    fold=True,\n    fold_width={spec['fold'][0]},\n"
            f"    fold_eps={spec['fold'][1]!r},\n    fold_slots={spec['fold'][2]},\n"
            f"    fold_role={spec['fold'][3]},\n"
            if spec.get("fold")
            else ""
        )
        + (
            f"    ring_pages={spec['ring_pages']},\n    ring_rows={spec['ring_rows']},\n"
            if spec.get("ring_pages")
            else ""
        )
        + ")"
    )


def source_object():
    from .quack_gemm import QuackGemmSm90

    return inspect.unwrap(QuackGemmSm90.run_table)
