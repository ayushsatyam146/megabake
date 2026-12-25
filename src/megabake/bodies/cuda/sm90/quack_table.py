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

# The G0 producer ring (``ring_pages``) is G0's; quack loads its own stages.
USES_PRODUCER_RING = False

# The shell uses otherwise idle body warps to prefetch the next table GEMM's
# weights into L2 while this phase runs (quack_gemm.run_table).
RUN_TABLE_PREFETCH = True
# The shell can store D through quack's TMA reduce-add atom instead of C.
RUN_TABLE_ADD = True


def prefetch_enabled(token_rows: int | None = None, *, tree=None) -> bool:
    """Whether idle body warps issue software cross-phase weight prefetches into L2.

    Explicit ``MEGABAKE_QUACK_PREFETCH=1`` / ``0`` overrides. Otherwise derived
    from the hardware Roofline ridge point: BF16 GEMM arithmetic intensity is
    ``~token_rows`` FLOPs/byte, so prefetching only pays off when compute
    utilization leaves HBM headroom (``token_rows >= ridge / 2``); on
    bandwidth-bound decode (e.g. ``B=1..64`` on Hopper), TMA already saturates
    HBM and software prefetching adds L2/DRAM contention."""
    explicit = os.environ.get("MEGABAKE_QUACK_PREFETCH")
    if explicit is not None:
        return explicit == "1"
    if token_rows is None:
        return False
    if tree is not None:
        peak_bw = tree.read_bandwidth()
        ridge = (tree.flops_per_s("bfloat16") * tree.workers) / peak_bw if peak_bw > 0 else 200.0
    else:
        ridge = 200.0
    return token_rows >= ridge * 0.5

# Largest capacity worth lending: quack's stage heuristic saturates well
# below it for the decode tiles (64 or 128 weight rows x 64 K per stage).
MAX_CAPACITY = 200 * 1024


def keeps_producer_warpgroup() -> bool:
    """Whether the launch keeps MegaBake's 128-thread producer warpgroup (idle
    for quack GEMMs) and its 216/64 register split."""
    explicit = os.environ.get("MEGABAKE_QUACK_PRODUCER")
    if explicit is not None:
        return explicit == "1"
    # Preserve tests/gpu/test_flash_decode.py's setmaxregister_increase(216) check.
    return os.environ.get("MEGABAKE_FLASH_TILE_N") == "144"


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
        ")\n"
        "from megabake.bodies.cuda.sm90.gemm import table_descriptors\n"
    )


def table_definition(spec, tile, epilogues):
    from .quack_gemm import QUACK_TABLE_SHARED_BYTES

    tile_m = 64 if spec["paired"] else tile[0]
    return (
        f"{spec['symbol']} = QuackGemmSm90(\n"
        f"    {tile[1]},\n"
        + (f"    tile_m={tile_m},\n" if not spec["paired"] and tile_m != 64 else "")
        + f"    paired={bool(spec['paired'])!r},\n"
        f"    bias_features={spec['bias_features']},\n"
        + (f"    epilogues=({epilogues}),\n" if epilogues else "")
        + (f"    c_operand={spec['c_operand']},\n" if spec.get("c_operand") is not None else "")
        + ("    add_to_output=True,\n" if spec.get("add_to_output") else "")
        + f"    capacity={spec.get('capacity', QUACK_TABLE_SHARED_BYTES)},\n"
        + (f"    mnk={tuple(spec['mnk'])!r},\n" if spec.get("mnk") else "")
        + (f"    split_k={spec['splits']},\n" if spec.get("splits", 1) > 1 else "")
        + ("    stream_k=True,\n" if spec.get("stream_k") else "")
        + (
            f"    stream_k_slices={spec['stream_k_slices']},\n"
            if spec.get("stream_k_slices", 0) > 1
            else ""
        )
        + (
            f"    hybrid_tail={tuple(spec['hybrid_tail'])!r},\n"
            if spec.get("hybrid_tail")
            else ""
        )
        + (
            f"    segment_tiles={tuple(spec['segment_tiles'])!r},\n"
            if spec.get("segment_tiles")
            else ""
        )
        + (
            f"    mbar_offset={spec['mbar_offset']},\n"
            if spec.get("mbar_offset", -1) >= 0
            else ""
        )
        + (
            f"    flag_offset={spec['flag_offset']},\n"
            if spec.get("flag_offset", -1) >= 0
            else ""
        )
        + ")"
    )


def source_object():
    from .quack_gemm import QuackGemmSm90

    return inspect.unwrap(QuackGemmSm90.run_table)
