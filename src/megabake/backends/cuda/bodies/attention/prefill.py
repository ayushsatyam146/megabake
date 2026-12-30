"""Prefill and generic row-wise CUDA attention planning and emission.

Contains both the tensor-core FlashAttention-2 prefill body (1-pass online
softmax double-buffered ``cp.async`` and 2-pass exact BF16-probability rounded)
and the general warp-per-row online attention body shared across sm80-sm121.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from typing import Any

from .....ops import Attention
from ....interface import BodyConfig
from ...config import prefill_mma_enabled
from ...runtime.primitives import format_jit_body
from ..expr_emit import HALF_DTYPES, cutlass_dtype, float32_literal
from ..vector_emit import emit_cp_async_16_copy, emit_warp_bfly_reduce
from .common import (
    GeneratedAttentionBody,
    UnsupportedAttentionBody,
    _attention_access,
    _mask_rounding,
    attention_bindings,
    decode_window,
    mod_statements,
    output_is_4d,
    row_scratch_bytes,
    row_tile,
)

# Tensor-core prefill attention: query rows per warp (one MMA M tile), keys per
# staged tile, and max compute warps per CTA tile.
PREFILL_MMA_ROWS = 16
PREFILL_MMA_KEYS = 64
PREFILL_MMA_MAX_WARPS = 8
PREFILL_MMA_MIN_WARPS = 4
PREFILL_MMA_MAX_HEAD_DIM = 256
# Past head_dim=128 (e.g. Gemma 256) the body takes narrower tiles and splits
# P @ V into 128-dim parts so per-thread accumulators stay at 64 FP32 regs.
PREFILL_MMA_WIDE_WARPS = 4
PREFILL_MMA_WIDE_MIN_WARPS = 2
PREFILL_MMA_WIDE_KEYS = 32
PREFILL_MMA_PART_DIM = 128
_LOG2E = 1.4426950408889634


@dataclass(frozen=True)
class PrefillMmaPlan:
    """Single source of truth for tensor-core prefill geometry and staging."""

    threads: int
    warps: int
    compute_warps: int
    key_tile: int
    parts: int
    row_chunks: int
    row_bytes: int
    block_rows: int
    row_blocks: int
    tile_count: int
    k_offset: int
    v_offset: int
    kv_stage_bytes: int
    double_buffer: bool
    one_pass: bool
    scratch_bytes: int


@dataclass(frozen=True)
class RowAttentionPlan:
    """Single source of truth for warp-per-row online attention geometry."""

    threads: int
    warps: int
    tile: int
    row_count: int
    tile_count: int
    scratch_bytes: int


def tensor_core_prefill_enabled() -> bool:
    """``MEGABAKE_PREFILL_MMA=0`` keeps prefill attention on the scalar row body."""
    return prefill_mma_enabled()


def _prefill_row_chunks(head_dim: int) -> int:
    """16-byte chunks per staged row: a power of two of at least 8, so the
    XOR swizzle of the low three chunk bits stays inside the row."""
    chunks = head_dim // 8
    padded = 8
    while padded < chunks:
        padded *= 2
    return padded


def _prefill_geometry(head_dim: int) -> tuple[int, int, int]:
    """``(max_compute_warps, key_tile, pv_parts)`` at ``head_dim``."""
    if head_dim <= PREFILL_MMA_PART_DIM:
        return PREFILL_MMA_MAX_WARPS, PREFILL_MMA_KEYS, 1
    return PREFILL_MMA_WIDE_WARPS, PREFILL_MMA_WIDE_KEYS, -(-head_dim // PREFILL_MMA_PART_DIM)


def prefill_mma_scratch_bytes(head_dim: int) -> int:
    """Minimum shared scratch required by the tensor-core prefill body."""
    row_bytes = _prefill_row_chunks(head_dim) * 16
    min_warps = (
        PREFILL_MMA_MIN_WARPS if head_dim <= PREFILL_MMA_PART_DIM else PREFILL_MMA_WIDE_MIN_WARPS
    )
    _, key_tile, _ = _prefill_geometry(head_dim)
    return (min_warps * PREFILL_MMA_ROWS + 2 * key_tile) * row_bytes


def prefill_mma_target_scratch_bytes(head_dim: int, leaf_capacity_bytes: int) -> int:
    """Preferred shared scratch (8 compute warps + double-buffered K/V when the
    target leaves headroom for table GEMMs, else single-stage)."""
    base = prefill_mma_scratch_bytes(head_dim)
    row_bytes = _prefill_row_chunks(head_dim) * 16
    max_warps, key_tile, _ = _prefill_geometry(head_dim)
    preferred = (max_warps * PREFILL_MMA_ROWS + 4 * key_tile) * row_bytes
    if leaf_capacity_bytes >= preferred + 100 * 1024:
        return preferred
    single_wide = (max_warps * PREFILL_MMA_ROWS + 2 * key_tile) * row_bytes
    if leaf_capacity_bytes >= single_wide + 100 * 1024:
        return single_wide
    return base


def _prefill_mma_rejection(program: Any, attention: Attention, query_length: int) -> str | None:
    """Why the tensor-core prefill body does not take ``program``, or None."""
    if not tensor_core_prefill_enabled():
        return "tensor-core prefill is off (MEGABAKE_PREFILL_MMA=0)"
    if query_length < 2:
        return "one query row is decode"
    head_dim = attention.grouping.head_dim
    if head_dim % 16 or head_dim > PREFILL_MMA_MAX_HEAD_DIM:
        return f"head_dim {head_dim} is not a multiple of 16 up to {PREFILL_MMA_MAX_HEAD_DIM}"
    if head_dim > PREFILL_MMA_PART_DIM and head_dim % PREFILL_MMA_PART_DIM:
        return (
            f"head_dim {head_dim} past {PREFILL_MMA_PART_DIM} must split into "
            f"{PREFILL_MMA_PART_DIM}-dim parts"
        )
    loads = {load.id: load for load in program.loads}
    dtypes = {loads[name].dtype for name in ("attention:q", "attention:k", "attention:v")}
    if len(dtypes) != 1 or next(iter(dtypes)) not in HALF_DTYPES:
        return "Q, K and V must share one 16-bit dtype"
    if program.store.dtype not in HALF_DTYPES:
        return "output must be 16-bit"
    for name in ("attention:q", "attention:k", "attention:v"):
        load = loads[name]
        if load.strides is None or len(load.axes) != len(load.strides):
            return f"{name} has no strides"
        strides = dict(zip([str(axis) for axis in load.axes], load.strides, strict=True))
        if strides.get("d") != 1:
            return f"{name} rows must be contiguous"
        if any(
            stride % 8
            for axis, stride in zip(load.axes, load.strides, strict=True)
            if axis != "d"
        ):
            return f"{name} rows must be 16-byte aligned"
    mask = attention.mask
    if mask.kind == "typed_where" and not isinstance(mask.causal_offset, int):
        if "attention:mask" not in loads:
            return "a boolean-tensor mask must be bound"
        if not isinstance(mask.false_value, (int, float)):
            return "attention mask lacks a fill value"
    if mask.kind not in {"none", "typed_where", "additive_tensor"}:
        return f"mask {mask.kind} stays on the row body"
    if mask.window_offsets is not None:
        return "windowed masks stay on the row body"
    return None


def plan_tensor_core_prefill(
    attention: Attention,
    config: BodyConfig,
    *,
    query_length: int,
    probability_round: str,
    workers: int | None,
) -> PrefillMmaPlan:
    """Compute canonical tensor-core prefill tiling and double-buffer plan."""
    grouping = attention.grouping
    batch, query_heads, head_dim = grouping.batch, grouping.query_heads, grouping.head_dim
    threads = config.participants.participating_threads
    warps = threads // 32
    heads_rows = batch * query_heads
    max_warps, key_tile, parts = _prefill_geometry(head_dim)
    compute_warps = min(max_warps, warps)
    available = workers or 132
    row_chunks = _prefill_row_chunks(head_dim)
    row_bytes = row_chunks * 16
    while (
        compute_warps > 1
        and (compute_warps * PREFILL_MMA_ROWS + 2 * key_tile) * row_bytes
        > config.scratch.size_bytes
    ):
        compute_warps //= 2
    while (
        compute_warps > 1
        and heads_rows * -(-query_length // (PREFILL_MMA_ROWS * compute_warps)) * 2 <= available
    ):
        compute_warps //= 2
    block_rows = PREFILL_MMA_ROWS * compute_warps
    row_blocks = -(-query_length // block_rows)
    tile_count = heads_rows * row_blocks
    k_offset = block_rows * row_bytes
    v_offset = k_offset + key_tile * row_bytes
    kv_stage_bytes = 2 * key_tile * row_bytes
    if k_offset + kv_stage_bytes > config.scratch.size_bytes:
        raise UnsupportedAttentionBody("phase scratch cannot hold the staged Q, K and V tiles")
    double_buffer = (k_offset + 2 * kv_stage_bytes) <= config.scratch.size_bytes
    used_scratch = k_offset + (2 if double_buffer else 1) * kv_stage_bytes
    return PrefillMmaPlan(
        threads=threads,
        warps=warps,
        compute_warps=compute_warps,
        key_tile=key_tile,
        parts=parts,
        row_chunks=row_chunks,
        row_bytes=row_bytes,
        block_rows=block_rows,
        row_blocks=row_blocks,
        tile_count=tile_count,
        k_offset=k_offset,
        v_offset=v_offset,
        kv_stage_bytes=kv_stage_bytes,
        double_buffer=double_buffer,
        one_pass=(probability_round == ""),
        scratch_bytes=used_scratch,
    )


def plan_row_attention(
    attention: Attention,
    config: BodyConfig,
    *,
    query_length: int,
    kv_length: int,
) -> RowAttentionPlan:
    """Compute canonical warp-per-row online attention geometry."""
    grouping = attention.grouping
    threads = config.participants.participating_threads
    warps = threads // 32
    tile = row_tile(kv_length)
    if config.scratch.size_bytes < row_scratch_bytes(grouping.head_dim, kv_length, warps):
        warps = config.scratch.size_bytes // ((tile + grouping.head_dim) * 4)
    if warps < 1:
        raise UnsupportedAttentionBody("attention scratch must hold one score tile per warp")
    row_count = grouping.batch * grouping.query_heads * query_length
    tile_count = (row_count + warps - 1) // warps
    return RowAttentionPlan(
        threads=threads,
        warps=warps,
        tile=tile,
        row_count=row_count,
        tile_count=tile_count,
        scratch_bytes=row_scratch_bytes(grouping.head_dim, kv_length, warps),
    )


def _tensor_core_prefill_body(
    program: Any,
    attention: Attention,
    config: BodyConfig,
    *,
    query_length: int,
    kv_length: int,
    score_round: str,
    probability_round: str,
    workers: int | None,
    plan: PrefillMmaPlan | None = None,
) -> GeneratedAttentionBody:
    """Prefill attention on tensor cores (1-pass online FlashAttention-2 or
    2-pass exact probability rounding, with double-buffered ``cp.async``)."""
    reason = _prefill_mma_rejection(program, attention, query_length)
    if reason is not None:
        raise UnsupportedAttentionBody(reason)
    if plan is None:
        plan = plan_tensor_core_prefill(
            attention,
            config,
            query_length=query_length,
            probability_round=probability_round,
            workers=workers,
        )
    grouping = attention.grouping
    _batch, query_heads, group_size, head_dim = (
        grouping.batch,
        grouping.query_heads,
        grouping.group_size,
        grouping.head_dim,
    )
    scale = attention.scale
    loads, output_index = attention_bindings(program)
    by_id = {load.id: load for load in program.loads}
    element = cutlass_dtype(by_id["attention:q"].dtype)
    mask = attention.mask
    mask_round = _mask_rounding(score_round)
    out_element = (
        cutlass_dtype(program.store.dtype)
        if program.store.dtype in HALF_DTYPES
        else "cutlass.BFloat16"
    )
    if mask.kind == "additive_tensor":
        if "attention:mask" not in loads:
            raise UnsupportedAttentionBody("additive mask is not bound")
        mask_load = by_id["attention:mask"]
        if mask_load.source_shape is None or len(mask_load.source_shape) != 4:
            raise UnsupportedAttentionBody("additive mask must be four-dimensional")
        head_index = "0" if mask_load.source_shape[1] == 1 else "h"
        mask_code = (
            f"score = (score.to(cutlass.Float32) + (tensor_bindings[{loads['attention:mask']}]"
            f"[b, {head_index}, mask_s, mask_key]).to(cutlass.Float32)){mask_round}"
        )
        causal_stop = ""
    elif mask.kind == "typed_where" and not isinstance(mask.causal_offset, int):
        mask_load = by_id["attention:mask"]
        mask_access = _attention_access(
            mask_load,
            "h",
            loads["attention:mask"],
            s_variable="mask_s",
            k_variable="mask_key",
        )
        if mask_load.dtype == "torch.bool":
            fill = float32_literal(mask.false_value)
            mask_code = (
                f"score = (score.to(cutlass.Float32) + {fill}){mask_round} "
                f"if not {mask_access} else score"
            )
        else:
            mask_code = (
                f"score = (score.to(cutlass.Float32) + ({mask_access}).to(cutlass.Float32))"
                f"{mask_round}"
            )
        causal_stop = ""
    elif mask.kind == "typed_where":
        fill = float32_literal(mask.false_value)
        mask_code = (
            f"score = (score.to(cutlass.Float32) + {fill}){mask_round} "
            f"if key > s + {mask.causal_offset} else score"
        )
        causal_stop = f"row0 + cutlass.Int32({mask.causal_offset}) + "
    else:
        mask_code = "pass"
        causal_stop = ""

    threads = plan.threads
    compute_warps = plan.compute_warps
    key_tile = plan.key_tile
    parts = plan.parts
    reload_query = parts > 1
    row_bytes = plan.row_bytes
    block_rows = plan.block_rows
    row_blocks = plan.row_blocks
    tile_count = plan.tile_count
    data_chunks = head_dim // 8
    k_offset = plan.k_offset
    v_offset = plan.v_offset
    kv_stage_bytes = plan.kv_stage_bytes
    double_buffer = plan.double_buffer
    one_pass = plan.one_pass
    ksteps = head_dim // 16
    d_tiles = head_dim // 8
    part_tiles = d_tiles // parts
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1))
    out_4d = output_is_4d(program, attention)

    def row_slice(name: str, head: str, position: str) -> str:
        load = by_id[name]
        indices = []
        for axis in load.axes:
            if isinstance(axis, str):
                indices.append({"k": position, "s": position, "d": "None"}.get(axis, axis))
            elif isinstance(axis, int):
                indices.append(str(axis))
            elif axis.terms[0].modulus == 0:
                indices.append("b")
            else:
                indices.append(head)
        return f"tensor_bindings[{loads[name]}][({', '.join(indices)})]"

    def swizzled(row: str, chunk: str) -> str:
        return f"(({row}) * {row_bytes} + ((({chunk}) ^ (({row}) & 7)) * 16))"

    def stage_rows(
        name: str, head: str, first: str, rows: int, offset_expr: str, limit: str, indent: str
    ) -> str:
        return (
            f"{indent}for copy in cutlass.range(thread, {rows * data_chunks}, {threads}):\n"
            f"{indent}    copy_row = copy // {data_chunks}\n"
            f"{indent}    copy_chunk = copy % {data_chunks}\n"
            f"{indent}    position = {first} + copy_row\n"
            f"{indent}    valid = position < {limit}\n"
            f"{indent}    if not valid:\n"
            f"{indent}        position = cutlass.Int32(0)\n"
            + emit_cp_async_16_copy(
                f"smem + {offset_expr} + {swizzled('copy_row', 'copy_chunk')}",
                f"({row_slice(name, head, 'position')}.iterator + copy_chunk * 8).toint()",
                "valid",
                element,
                indent=f"{indent}    ",
            )
            + "\n"
        )

    def stage(
        name: str, head: str, first: str, rows: int, offset_expr: str, limit: str, indent: str
    ) -> str:
        return (
            stage_rows(name, head, first, rows, offset_expr, limit, indent)
            + f"{indent}cute.arch.cp_async_commit_group()\n"
        )

    def stage_kv(first: str, buf_expr: str, indent: str) -> str:
        k_off = (
            f"({k_offset} + ({buf_expr}) * {kv_stage_bytes})" if buf_expr != "0" else str(k_offset)
        )
        v_off = (
            f"({v_offset} + ({buf_expr}) * {kv_stage_bytes})" if buf_expr != "0" else str(v_offset)
        )
        return (
            stage_rows(
                "attention:k", "kv_head", first, key_tile, k_off, f"cutlass.Int32({kv_length})", indent
            )
            + stage_rows(
                "attention:v", "kv_head", first, key_tile, v_off, f"cutlass.Int32({kv_length})", indent
            )
            + f"{indent}cute.arch.cp_async_commit_group()\n"
        )

    mods = mod_statements(
        attention, program, {"bh": "bh", "b": "b", "h": "h", "s": "s", "k": "key"}, ""
    )

    def query_row(ks: int) -> str:
        return swizzled(
            f"(warp % {compute_warps}) * {PREFILL_MMA_ROWS} + (mma_j % 2) * 8 + mma_r",
            f"{2 * ks} + mma_j // 2",
        )

    def scores(indent: str, buf_expr: str = "0") -> str:
        k_off = (
            f"({k_offset} + ({buf_expr}) * {kv_stage_bytes})" if buf_expr != "0" else str(k_offset)
        )
        out = "".join(f"{indent}score_{nt} = accumulator_fragment()\n" for nt in range(key_tile // 8))
        out += f"{indent}key_frag = a_fragment({element})\n"
        for pair, ks in (
            [(pair, ks) for ks in range(ksteps) for pair in range(key_tile // 16)]
            if reload_query
            else [(pair, ks) for pair in range(key_tile // 16) for ks in range(ksteps)]
        ):
            if reload_query and pair == 0:
                out += (
                    f"{indent}ldmatrix_x4(query_frag_0, smem + {query_row(ks)}, False, {element})\n"
                )
            out += (
                f"{indent}ldmatrix_x4(key_frag, smem + {k_off} + "
                f"{swizzled(f'{pair * 16} + (mma_j // 2) * 8 + mma_r', f'{2 * ks} + mma_j % 2')}, "
                f"False, {element})\n"
                f"{indent}mma_16816(score_{2 * pair}, query_frag_{ks if not reload_query else 0}, "
                f"cute.make_tensor(key_frag.iterator, cute.make_layout((4, 1, 1))), {element})\n"
                f"{indent}mma_16816(score_{2 * pair + 1}, query_frag_{ks if not reload_query else 0}, "
                f"cute.make_tensor(key_frag.iterator + 4, cute.make_layout((4, 1, 1))), {element})\n"
            )
        hooks = textwrap.indent(
            f"score = score{score_round}\n"
            f"score = (score * cutlass.Float32({scale!r})){mask_round}\n"
            f"{mask_code}\n"
            "score = score.to(cutlass.Float32)\n"
            + mods
            + f"if key >= cutlass.Int32({kv_length}):\n"
            "    score = cutlass.Float32(-1.0e30)\n",
            indent,
        )
        clamp = (
            f"{indent}mask_s = s\n"
            f"{indent}if mask_s > cutlass.Int32({query_length - 1}):\n"
            f"{indent}    mask_s = cutlass.Int32({query_length - 1})\n"
            f"{indent}mask_key = key\n"
            f"{indent}if mask_key > cutlass.Int32({kv_length - 1}):\n"
            f"{indent}    mask_key = cutlass.Int32({kv_length - 1})\n"
            if "mask_" in mask_code
            else ""
        )
        for nt in range(key_tile // 8):
            for e in range(4):
                out += (
                    f"{indent}s = row0 + warp * {PREFILL_MMA_ROWS} + mma_g + {8 * (e // 2)}\n"
                    f"{indent}key = key0 + {nt * 8 + (e % 2)} + mma_t * 2\n"
                    f"{indent}score = score_{nt}[{e}]\n"
                    + clamp
                    + hooks
                    + f"{indent}score_{nt}[{e}] = score\n"
                )
        return out

    def statistics(indent: str) -> str:
        out = ""
        for nt in range(key_tile // 8):
            for e in range(4):
                half = "hi" if e >= 2 else "lo"
                out += (
                    f"{indent}grown = cute.arch.fmax(maximum_{half}, score_{nt}[{e}], nan=True)\n"
                    f"{indent}total_{half} = total_{half} * cute.math.exp2((maximum_{half} - grown) * cutlass.Float32({_LOG2E!r}), fastmath=True) "
                    f"+ cute.math.exp2((score_{nt}[{e}] - grown) * cutlass.Float32({_LOG2E!r}), fastmath=True)\n"
                    f"{indent}maximum_{half} = grown\n"
                )
        return out

    def online_softmax_and_pv(indent: str, part: int = 0, buf_expr: str = "0") -> str:
        v_off = (
            f"({v_offset} + ({buf_expr}) * {kv_stage_bytes})" if buf_expr != "0" else str(v_offset)
        )
        out = (
            f"{indent}tile_max_lo = cutlass.Float32(-1.0e30)\n"
            f"{indent}tile_max_hi = cutlass.Float32(-1.0e30)\n"
        )
        for nt in range(key_tile // 8):
            out += (
                f"{indent}tile_max_lo = cute.arch.fmax(tile_max_lo, cute.arch.fmax(score_{nt}[0], score_{nt}[1], nan=True), nan=True)\n"
                f"{indent}tile_max_hi = cute.arch.fmax(tile_max_hi, cute.arch.fmax(score_{nt}[2], score_{nt}[3], nan=True), nan=True)\n"
            )
        out += "".join(
            f"{line}\n"
            for line in (
                *emit_warp_bfly_reduce("tile_max_lo", "maximum", (1, 2), indent=indent),
                *emit_warp_bfly_reduce("tile_max_hi", "maximum", (1, 2), indent=indent),
            )
        )
        out += (
            f"{indent}new_max_lo = cute.arch.fmax(maximum_lo, tile_max_lo, nan=True)\n"
            f"{indent}new_max_hi = cute.arch.fmax(maximum_hi, tile_max_hi, nan=True)\n"
            f"{indent}sc_lo = cute.math.exp2((maximum_lo - new_max_lo) * cutlass.Float32({_LOG2E!r}), fastmath=True) if new_max_lo > cutlass.Float32(-1.0e29) else cutlass.Float32(0.0)\n"
            f"{indent}sc_hi = cute.math.exp2((maximum_hi - new_max_hi) * cutlass.Float32({_LOG2E!r}), fastmath=True) if new_max_hi > cutlass.Float32(-1.0e29) else cutlass.Float32(0.0)\n"
            f"{indent}total_lo = total_lo * sc_lo\n"
            f"{indent}total_hi = total_hi * sc_hi\n"
        )
        for nt in range(part_tiles):
            out += (
                f"{indent}output_{nt}[0] = output_{nt}[0] * sc_lo\n"
                f"{indent}output_{nt}[1] = output_{nt}[1] * sc_lo\n"
                f"{indent}output_{nt}[2] = output_{nt}[2] * sc_hi\n"
                f"{indent}output_{nt}[3] = output_{nt}[3] * sc_hi\n"
            )
        out += (
            f"{indent}tile_sum_lo = cutlass.Float32(0.0)\n"
            f"{indent}tile_sum_hi = cutlass.Float32(0.0)\n"
            f"{indent}probability_frag = a_fragment({element})\n"
            f"{indent}value_frag = a_fragment({element})\n"
        )
        for kstep in range(key_tile // 16):
            for half_tile, nt in enumerate((2 * kstep, 2 * kstep + 1)):
                for e in range(4):
                    half = "hi" if e >= 2 else "lo"
                    out += (
                        f"{indent}prob_u = cute.math.exp2((score_{nt}[{e}] - new_max_{half}) * cutlass.Float32({_LOG2E!r}), fastmath=True) "
                        f"if new_max_{half} > cutlass.Float32(-1.0e29) else cutlass.Float32(0.0)\n"
                        f"{indent}tile_sum_{half} = tile_sum_{half} + prob_u\n"
                        f"{indent}probability_frag[{4 * half_tile + e}] = prob_u.to({element})\n"
                    )
            for local in range(part_tiles // 2):
                pair = part * (part_tiles // 2) + local
                out += (
                    f"{indent}ldmatrix_x4(value_frag, smem + {v_off} + "
                    f"{swizzled(f'{kstep * 16} + (mma_j % 2) * 8 + mma_r', f'{2 * pair} + mma_j // 2')}, True, {element})\n"
                    f"{indent}mma_16816(output_{2 * local}, probability_frag, "
                    f"cute.make_tensor(value_frag.iterator, cute.make_layout((4, 1, 1))), {element})\n"
                    f"{indent}mma_16816(output_{2 * local + 1}, probability_frag, "
                    f"cute.make_tensor(value_frag.iterator + 4, cute.make_layout((4, 1, 1))), {element})\n"
                )
        out += "".join(
            f"{line}\n"
            for line in (
                *emit_warp_bfly_reduce("tile_sum_lo", "add", (1, 2), indent=indent),
                *emit_warp_bfly_reduce("tile_sum_hi", "add", (1, 2), indent=indent),
            )
        )
        out += (
            f"{indent}total_lo = total_lo + tile_sum_lo\n"
            f"{indent}total_hi = total_hi + tile_sum_hi\n"
            f"{indent}maximum_lo = new_max_lo\n"
            f"{indent}maximum_hi = new_max_hi\n"
        )
        return out

    def value_sums(indent: str, part: int = 0, buf_expr: str = "0") -> str:
        v_off = (
            f"({v_offset} + ({buf_expr}) * {kv_stage_bytes})" if buf_expr != "0" else str(v_offset)
        )
        out = (
            f"{indent}probability_frag = a_fragment({element})\n"
            f"{indent}value_frag = a_fragment({element})\n"
        )
        for kstep in range(key_tile // 16):
            for half_tile, nt in enumerate((2 * kstep, 2 * kstep + 1)):
                for e in range(4):
                    half = "hi" if e >= 2 else "lo"
                    out += (
                        f"{indent}probability = (cute.math.exp2((score_{nt}[{e}] - maximum_{half}) * cutlass.Float32({_LOG2E!r}), fastmath=True) * inv_denom_{half}){probability_round}\n"
                        f"{indent}probability_frag[{4 * half_tile + e}] = probability.to({element})\n"
                    )
            for local in range(part_tiles // 2):
                pair = part * (part_tiles // 2) + local
                out += (
                    f"{indent}ldmatrix_x4(value_frag, smem + {v_off} + "
                    f"{swizzled(f'{kstep * 16} + (mma_j % 2) * 8 + mma_r', f'{2 * pair} + mma_j // 2')}, True, {element})\n"
                    f"{indent}mma_16816(output_{2 * local}, probability_frag, "
                    f"cute.make_tensor(value_frag.iterator, cute.make_layout((4, 1, 1))), {element})\n"
                    f"{indent}mma_16816(output_{2 * local + 1}, probability_frag, "
                    f"cute.make_tensor(value_frag.iterator + 4, cute.make_layout((4, 1, 1))), {element})\n"
                )
        return out

    def out_elem(dimension: str) -> str:
        coordinates = "b, h, s" if out_4d else "bh, s"
        return f"tensor_bindings[{output_index}][{coordinates}, {dimension}]"

    def stores(part: int, *, normalize: bool = False) -> str:
        prefix = ""
        if normalize:
            prefix = (
                "                inv_total_lo = cute.arch.rcp_approx(total_lo) if total_lo > cutlass.Float32(0.0) else cutlass.Float32(0.0)\n"
                "                inv_total_hi = cute.arch.rcp_approx(total_hi) if total_hi > cutlass.Float32(0.0) else cutlass.Float32(0.0)\n"
            )
        lines = prefix
        for nt in range(part_tiles):
            for e in range(4):
                scale_expr = f" * inv_total_{'hi' if e >= 2 else 'lo'}" if normalize else ""
                lines += (
                    f"                s = row0 + warp * {PREFILL_MMA_ROWS} + mma_g + {8 * (e // 2)}\n"
                    f"                if s < {query_length}:\n"
                    f"                    {out_elem(f'{(part * part_tiles + nt) * 8 + (e % 2)} + mma_t * 2')} = (output_{nt}[{e}]{scale_expr}).to({out_element})\n"
                )
        return lines

    key_stop = (
        f"            key_stop = {causal_stop}cutlass.Int32({block_rows})\n"
        f"            if key_stop > cutlass.Int32({kv_length}):\n"
        f"                key_stop = cutlass.Int32({kv_length})\n"
        if causal_stop
        else f"            key_stop = cutlass.Int32({kv_length})\n"
    )
    query_frags = (
        f"            query_frag_0 = a_fragment({element})\n"
        if reload_query
        else "".join(
            f"            query_frag_{ks} = a_fragment({element})\n"
            f"            ldmatrix_x4(query_frag_{ks}, smem + {query_row(ks)}, False, {element})\n"
            for ks in range(ksteps)
        )
    )
    quad_reduce = "".join(
        f"                other = cute.arch.shuffle_sync_bfly(maximum_{half}, offset={o})\n"
        f"                other_total = cute.arch.shuffle_sync_bfly(total_{half}, offset={o})\n"
        f"                grown = cute.arch.fmax(maximum_{half}, other, nan=True)\n"
        f"                total_{half} = total_{half} * cute.math.exp2((maximum_{half} - grown) * cutlass.Float32({_LOG2E!r}), fastmath=True) "
        f"+ other_total * cute.math.exp2((other - grown) * cutlass.Float32({_LOG2E!r}), fastmath=True)\n"
        f"                maximum_{half} = grown\n"
        for half in ("lo", "hi")
        for o in (1, 2)
    )

    def _kv_loop(body_fn: Any, buf_enabled: bool) -> str:
        if buf_enabled:
            return (
                "            if key_tiles > cutlass.Int32(0):\n"
                "                cute.arch.sync_threads()\n"
                + stage_kv("cutlass.Int32(0)", "0", "                ")
                + "            for key_tile_index in cutlass.range(key_tiles, unroll=1):\n"
                f"                key0 = key_tile_index * {key_tile}\n"
                "                cur_buf = key_tile_index & cutlass.Int32(1)\n"
                "                nxt_buf = cur_buf ^ cutlass.Int32(1)\n"
                "                if key_tile_index + cutlass.Int32(1) < key_tiles:\n"
                + stage_kv(
                    f"(key_tile_index + cutlass.Int32(1)) * {key_tile}",
                    "nxt_buf",
                    "                    ",
                )
                + "                    cute.arch.cp_async_wait_group(1)\n"
                "                else:\n"
                "                    cute.arch.cp_async_wait_group(0)\n"
                "                cute.arch.sync_threads()\n"
                f"                if warp < {compute_warps}:\n"
                + body_fn("cur_buf")
                + "                cute.arch.sync_threads()\n"
            )
        return (
            "            for key_tile_index in cutlass.range(key_tiles, unroll=1):\n"
            f"                key0 = key_tile_index * {key_tile}\n"
            "                cute.arch.sync_threads()\n"
            + stage_kv("key0", "0", "                ")
            + "                cute.arch.cp_async_wait_group(0)\n"
            "                cute.arch.sync_threads()\n"
            f"                if warp < {compute_warps}:\n"
            + body_fn("0")
        )

    if one_pass:
        compute_body = "".join(
            f"            # 1-pass FlashAttention-2, dims {part * part_tiles * 8} .. {(part + 1) * part_tiles * 8 - 1}.\n"
            "            maximum_lo = cutlass.Float32(-1.0e30)\n"
            "            maximum_hi = cutlass.Float32(-1.0e30)\n"
            "            total_lo = cutlass.Float32(0.0)\n"
            "            total_hi = cutlass.Float32(0.0)\n"
            + "".join(f"            output_{nt} = accumulator_fragment()\n" for nt in range(part_tiles))
            + _kv_loop(
                lambda b, p=part: scores("                    ", b)
                + online_softmax_and_pv("                    ", p, b),
                double_buffer,
            )
            + f"            if warp < {compute_warps}:\n"
            + stores(part, normalize=True)
            for part in range(parts)
        )
    else:
        pass_one = (
            "            maximum_lo = cutlass.Float32(-1.0e30)\n"
            "            maximum_hi = cutlass.Float32(-1.0e30)\n"
            "            total_lo = cutlass.Float32(0.0)\n"
            "            total_hi = cutlass.Float32(0.0)\n"
            "            for key_tile_index in cutlass.range(key_tiles, unroll=1):\n"
            f"                key0 = key_tile_index * {key_tile}\n"
            "                cute.arch.sync_threads()\n"
            + stage(
                "attention:k",
                "kv_head",
                "key0",
                key_tile,
                str(k_offset),
                f"cutlass.Int32({kv_length})",
                "                ",
            )
            + "                cute.arch.cp_async_wait_group(0)\n"
            "                cute.arch.sync_threads()\n"
            f"                if warp < {compute_warps}:\n"
            + scores("                    ")
            + statistics("                    ")
            + f"            if warp < {compute_warps}:\n"
            + quad_reduce
            + "            inv_denom_lo = cute.arch.rcp_approx(total_lo) if total_lo > cutlass.Float32(0.0) else cutlass.Float32(1.0)\n"
            "            inv_denom_hi = cute.arch.rcp_approx(total_hi) if total_hi > cutlass.Float32(0.0) else cutlass.Float32(1.0)\n"
        )
        pass_two = "".join(
            f"            # Pass 2, dims {part * part_tiles * 8} .. {(part + 1) * part_tiles * 8 - 1}.\n"
            + "".join(f"            output_{nt} = accumulator_fragment()\n" for nt in range(part_tiles))
            + _kv_loop(
                lambda b, p=part: scores("                    ", b)
                + value_sums("                    ", p, b),
                double_buffer,
            )
            + f"            if warp < {compute_warps}:\n"
            + stores(part, normalize=False)
            for part in range(parts)
        )
        compute_body = pass_one + pass_two

    source = format_jit_body(
        f"    # Tensor-core prefill ({'1-pass online FlashAttention-2' if one_pass else '2-pass rounded'}, "
        f"{'double-buffered' if double_buffer else 'single-buffered'}): "
        f"{block_rows} query rows per CTA tile, {compute_warps} warps, {key_tile}-key K/V tiles.\n"
        "    warp = thread // 32\n"
        "    lane = thread % 32\n"
        "    mma_g = lane // 4\n"
        "    mma_t = lane % 4\n"
        "    mma_j = lane // 8\n"
        "    mma_r = lane % 8\n"
        "    smem = scratch.iterator.toint()\n"
        f"    for tile in cutlass.range(block, {tile_count}, workers):\n"
        f"        bh = tile // {row_blocks}\n"
        f"        row0 = (tile % {row_blocks}) * {block_rows}\n"
        f"        b = bh // {query_heads}\n"
        f"        h = bh % {query_heads}\n"
        f"        kv_head = h // {group_size}\n"
        "        cute.arch.sync_threads()\n"
        f"{stage('attention:q', 'h', 'row0', block_rows, '0', f'cutlass.Int32({query_length})', '        ')}"
        "        cute.arch.cp_async_wait_group(0)\n"
        "        cute.arch.sync_threads()\n"
        "        if True:\n"
        f"{key_stop}"
        f"            key_tiles = (key_stop + cutlass.Int32({key_tile - 1})) // cutlass.Int32({key_tile})\n"
        f"{query_frags}"
        f"{compute_body}",
        binding_type=binding_type,
    )
    return GeneratedAttentionBody(
        source=source,
        threads_per_worker=threads,
        tile_count=tile_count,
    )


def _row_body(
    program: Any,
    attention: Attention,
    config: BodyConfig,
    *,
    query_length: int,
    kv_length: int,
    score_round: str,
    probability_round: str,
    plan: RowAttentionPlan | None = None,
) -> GeneratedAttentionBody:
    """Warp-per-row online attention body (1-pass for FP32 probabilities,
    2-pass for BF16-rounded probabilities)."""
    if plan is None:
        plan = plan_row_attention(
            attention, config, query_length=query_length, kv_length=kv_length
        )
    grouping = attention.grouping
    _batch, query_heads, group_size, head_dim = (
        grouping.batch,
        grouping.query_heads,
        grouping.group_size,
        grouping.head_dim,
    )
    scale = attention.scale
    loads, output_index = attention_bindings(program)
    mask = attention.mask
    mask_round = _mask_rounding(score_round)
    out_element = (
        cutlass_dtype(program.store.dtype)
        if program.store.dtype in HALF_DTYPES
        else "cutlass.BFloat16"
    )
    vlen_bound = "attention:valid_length" in loads and query_length == 1
    key_stop_clamp = ""
    if mask.kind == "additive_tensor":
        if "attention:mask" not in loads:
            raise UnsupportedAttentionBody("additive mask is not bound")
        mask_load = next(load for load in program.loads if load.id == "attention:mask")
        if mask_load.source_shape is None or len(mask_load.source_shape) != 4:
            raise UnsupportedAttentionBody("additive mask must be four-dimensional")
        mask_head_is_broadcast = mask_load.source_shape[1] == 1
        mask_access = (
            f"tensor_bindings[{loads['attention:mask']}][b, 0, s, key]"
            if mask_head_is_broadcast
            else f"tensor_bindings[{loads['attention:mask']}][b, h, s, key]"
        )
        mask_code = (
            f"score = (score.to(cutlass.Float32) + ({mask_access}).to(cutlass.Float32)){mask_round}"
        )
    elif mask.kind == "typed_where":
        causal_offset = mask.causal_offset
        masked_value = mask.false_value
        if not isinstance(masked_value, (int, float)):
            raise UnsupportedAttentionBody("attention mask lacks a fill value")
        fill = float32_literal(masked_value)
        if isinstance(causal_offset, int):
            mask_code = (
                f"score = (score.to(cutlass.Float32) + {fill}){mask_round} "
                f"if key > s + {causal_offset} else score"
            )
            if causal_offset >= 0:
                key_stop_clamp = (
                    f"                causal_stop = (s + {causal_offset + 1}).to(cutlass.Int32)\n"
                    "                if key_stop > causal_stop:\n"
                    "                    key_stop = causal_stop\n"
                )
        else:
            if "attention:mask" not in loads:
                raise UnsupportedAttentionBody("typed attention mask is not bound")
            mask_load = next(load for load in program.loads if load.id == "attention:mask")
            mask_access = _attention_access(mask_load, "h", loads["attention:mask"])
            if mask_load.dtype == "torch.bool":
                mask_code = (
                    f"score = (score.to(cutlass.Float32) + {fill}){mask_round} "
                    f"if not {mask_access} else score"
                )
            else:
                mask_code = (
                    f"score = (score.to(cutlass.Float32) + ({mask_access}).to(cutlass.Float32))"
                    f"{mask_round}"
                )
    elif mask.kind == "none" or (mask.kind == "stateful_causal" and vlen_bound):
        mask_code = "pass"
    else:
        raise UnsupportedAttentionBody("unsupported attention mask hook")

    threads = plan.threads
    warps = plan.warps
    tile = plan.tile
    row_count = plan.row_count
    tile_count = plan.tile_count
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1))
    q_access = _attention_access(attention.q, "h", loads["attention:q"])
    key_load = next(load for load in program.loads if load.id == "attention:k")
    k_access = _attention_access(key_load, "kv_head", loads["attention:k"])
    value_load = next(load for load in program.loads if load.id == "attention:v")
    out_store_4d = output_is_4d(program, attention)
    window = decode_window(attention) if mask.kind == "stateful_causal" else 0
    if vlen_bound:
        vlen_load = next(load for load in program.loads if load.id == "attention:valid_length")
        vlen_zeros = ", ".join("0" for _ in range(len(vlen_load.axes))) or "0"
        limit_lines = (
            f"    kv_limit = tensor_bindings[{loads['attention:valid_length']}][{vlen_zeros}].to(cutlass.Int32) "
            f"+ cutlass.Int32({mask.valid_length_offset})\n"
            "    if kv_limit < cutlass.Int32(0):\n"
            "        kv_limit = cutlass.Int32(0)\n"
            f"    if kv_limit > cutlass.Int32({kv_length}):\n"
            f"        kv_limit = cutlass.Int32({kv_length})\n"
        )
    else:
        limit_lines = f"    kv_limit = cutlass.Int32({kv_length})\n"
    window_lines = (
        f"                if key_stop > cutlass.Int32({window}):\n"
        f"                    key_start = key_stop - cutlass.Int32({window})\n"
        if window
        else ""
    )
    mods = mod_statements(
        attention, program, {"bh": "bh", "b": "b", "h": "h", "s": "s", "k": "key"}, ""
    )
    dims_per_lane = -(-head_dim // 32)
    dim_tail = head_dim % 32

    def dim(j: int, *, store: bool = False) -> str:
        if dim_tail and j == dims_per_lane - 1 and not store:
            return f"(lane + {32 * j}) % {head_dim}"
        return f"lane + {32 * j}"

    def v_elem(j: int) -> str:
        return _attention_access(value_load, "kv_head", loads["attention:v"], dim(j))

    def out_elem(j: int) -> str:
        coordinates = "b, h, s" if out_store_4d else "bh, s"
        return f"tensor_bindings[{output_index}][{coordinates}, {dim(j, store=True)}]"

    def guarded_store(j: int, value: str, indent: str) -> str:
        if dim_tail and j == dims_per_lane - 1:
            return f"{indent}if lane + {32 * j} < {head_dim}:\n{indent}    {out_elem(j)} = {value}\n"
        return f"{indent}{out_elem(j)} = {value}\n"

    score_lines = textwrap.indent(
        "score = cutlass.Float32(0.0)\n"
        f"for d in cutlass.range_constexpr({head_dim}):\n"
        f"    score = score + scratch[query_base + d] * {k_access}.to(cutlass.Float32)\n"
        f"score = score{score_round}\n"
        f"score = (score * cutlass.Float32({scale!r})){mask_round}\n"
        f"{mask_code}\n"
        "score = score.to(cutlass.Float32)\n"
        + mods,
        "                    ",
    )
    accumulate = "".join(
        f"                        value_{j} = value_{j} + probability * {v_elem(j)}.to(cutlass.Float32)\n"
        for j in range(dims_per_lane)
    )
    zero_values = "".join(
        f"                value_{j} = cutlass.Float32(0.0)\n" for j in range(dims_per_lane)
    )
    if probability_round:
        statistics = (
            "                lane_maximum = cutlass.Float32(-1.0e30)\n"
            "                lane_total = cutlass.Float32(0.0)\n"
            "                for key in cutlass.range(key_start + lane, key_stop, 32):\n"
            f"{score_lines}"
            "                    grown = cute.arch.fmax(lane_maximum, score, nan=True)\n"
            "                    lane_total = lane_total * cute.exp(lane_maximum - grown) + cute.exp(score - grown)\n"
            "                    lane_maximum = grown\n"
            "                maximum = cute.arch.warp_reduction_max(lane_maximum)\n"
            "                total = cute.arch.warp_reduction_sum(lane_total * cute.exp(lane_maximum - maximum))\n"
            "                denominator = total\n"
            "                if total <= cutlass.Float32(0.0):\n"
            "                    denominator = cutlass.Float32(1.0)\n"
        )
        tiles = (
            f"{zero_values}"
            f"                for tile_start in cutlass.range(key_start, key_stop, {tile}):\n"
            f"                    tile_stop = tile_start + {tile}\n"
            "                    if tile_stop > key_stop:\n"
            "                        tile_stop = key_stop\n"
            "                    for key in cutlass.range(tile_start + lane, tile_stop, 32):\n"
            + textwrap.indent(score_lines, "    ")
            + f"                        scratch[score_base + key - tile_start] = (cute.exp(score - maximum) / denominator){probability_round}\n"
            "                    cute.arch.sync_warp()\n"
            "                    for key in cutlass.range(tile_start, tile_stop):\n"
            "                        probability = scratch[score_base + key - tile_start]\n"
            f"{accumulate}"
            "                    cute.arch.sync_warp()\n"
            + "".join(
                guarded_store(j, f"value_{j}.to({out_element})", "                ")
                for j in range(dims_per_lane)
            )
        )
        passes = statistics + tiles
    else:
        rescale = "".join(
            f"                    value_{j} = value_{j} * correction\n"
            for j in range(dims_per_lane)
        )
        passes = (
            f"{zero_values}"
            "                maximum = cutlass.Float32(-1.0e30)\n"
            "                total = cutlass.Float32(0.0)\n"
            f"                for tile_start in cutlass.range(key_start, key_stop, {tile}):\n"
            f"                    tile_stop = tile_start + {tile}\n"
            "                    if tile_stop > key_stop:\n"
            "                        tile_stop = key_stop\n"
            "                    tile_maximum = cutlass.Float32(-1.0e30)\n"
            "                    for key in cutlass.range(tile_start + lane, tile_stop, 32):\n"
            + textwrap.indent(score_lines, "    ")
            + "                        scratch[score_base + key - tile_start] = score\n"
            "                        tile_maximum = cute.arch.fmax(tile_maximum, score, nan=True)\n"
            "                    grown = cute.arch.fmax(maximum, cute.arch.warp_reduction_max(tile_maximum), nan=True)\n"
            "                    correction = cute.exp(maximum - grown)\n"
            "                    maximum = grown\n"
            "                    cute.arch.sync_warp()\n"
            "                    tile_total = cutlass.Float32(0.0)\n"
            "                    for key in cutlass.range(tile_start + lane, tile_stop, 32):\n"
            "                        probability = cute.exp(scratch[score_base + key - tile_start] - maximum)\n"
            "                        scratch[score_base + key - tile_start] = probability\n"
            "                        tile_total = tile_total + probability\n"
            "                    total = total * correction + cute.arch.warp_reduction_sum(tile_total)\n"
            f"{rescale}"
            "                    cute.arch.sync_warp()\n"
            "                    for key in cutlass.range(tile_start, tile_stop):\n"
            "                        probability = scratch[score_base + key - tile_start]\n"
            f"{accumulate}"
            "                    cute.arch.sync_warp()\n"
            "                denominator = total\n"
            "                if total <= cutlass.Float32(0.0):\n"
            "                    denominator = cutlass.Float32(1.0)\n"
            + "".join(
                guarded_store(j, f"(value_{j} / denominator).to({out_element})", "                ")
                for j in range(dims_per_lane)
            )
        )
    source = format_jit_body(
        f"    # Warp-per-row online attention: {warps} query rows per CTA tile, {tile}-key tiles.\n"
        "    warp = thread // 32\n"
        "    lane = thread % 32\n"
        f"    row_count = {row_count}\n"
        f"{limit_lines}    for tile in cutlass.range(block, {tile_count}, workers):\n"
        f"        row = (cutlass.Int64(tile) * 1) * {warps} + warp\n"
        f"        if warp < {warps}:\n"
        "            if row < row_count:\n"
        f"                bh = row // {query_length}\n"
        f"                s = row % {query_length}\n"
        f"                b = bh // {query_heads}\n"
        f"                h = bh % {query_heads}\n"
        f"                kv_head = h // {group_size}\n"
        f"                score_base = warp * {tile}\n"
        f"                query_base = {warps * tile} + warp * {head_dim}\n"
        f"                for d in cutlass.range(lane, {head_dim}, 32):\n"
        f"                    scratch[query_base + d] = {q_access}.to(cutlass.Float32)\n"
        "                cute.arch.sync_warp()\n"
        "                key_start = cutlass.Int32(0)\n"
        "                key_stop = kv_limit\n"
        f"{key_stop_clamp}{window_lines}{passes}                cute.arch.sync_warp()\n",
        binding_type=binding_type,
    )
    return GeneratedAttentionBody(
        source=source,
        threads_per_worker=threads,
        tile_count=tile_count,
    )


__all__ = [
    "PREFILL_MMA_KEYS",
    "PREFILL_MMA_MAX_HEAD_DIM",
    "PREFILL_MMA_MAX_WARPS",
    "PREFILL_MMA_MIN_WARPS",
    "PREFILL_MMA_PART_DIM",
    "PREFILL_MMA_ROWS",
    "PREFILL_MMA_WIDE_KEYS",
    "PREFILL_MMA_WIDE_MIN_WARPS",
    "PREFILL_MMA_WIDE_WARPS",
    "PrefillMmaPlan",
    "RowAttentionPlan",
    "_prefill_geometry",
    "_prefill_mma_rejection",
    "_prefill_row_chunks",
    "_row_body",
    "_tensor_core_prefill_body",
    "plan_row_attention",
    "plan_tensor_core_prefill",
    "prefill_mma_scratch_bytes",
    "prefill_mma_target_scratch_bytes",
    "tensor_core_prefill_enabled",
]
