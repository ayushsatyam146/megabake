"""Pure-Python SM90 FlashDecode choice, Split-KV planner, and SMEM offset layout.

Zero ``flash_attn`` / ``cutlass`` imports so CPU planning, autotuning, and
device-side ``FlashDecodeSm90`` share one exact, drift-free source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...config import flash_tile_n_override
from ..attention.common import DECODE_STAGED_MIN_KEYS


@dataclass(frozen=True)
class FlashDecodeChoice:
    """Declarative realization of a Hopper decode-attention shape class.

    Keyed by ``(batch, query_heads, kv_heads, head_dim, capacity)``.
    ``use_flash=False`` yields to ``attention_stateful_decode_rows``.
    """

    use_flash: bool = True
    tile_n: int = 0
    num_stages: int = 2
    split_mode: int = 0
    q_lo: int = 1
    q_hi: int = 1
    c_lo: int = 0
    c_hi: int = 0
    swap_qk: bool = False


def split_decode_plan(
    batch: int,
    kv_heads: int,
    capacity: int,
    workers: int,
    *,
    publish_heads: bool = False,
    flash_choice: Any = None,
) -> dict[str, int]:
    """Resolve Split-KV / Hybrid DP+Tail-Split-KV geometry.

    Explicit ``MEGABAKE_FLASH_TILE_N`` override takes precedence, then a
    declarative ``FlashDecodeChoice`` from the planner/autotuner, then the
    capacity-derived default.
    """
    items = batch * kv_heads
    unsplit = {
        "mode": 0,
        "items": items,
        "num_tasks": items,
        "dp_items": items,
        "num_merges": 0,
        "partial_slots": 0,
        "q_lo": 1,
        "q_hi": 1,
        "c_lo": 0,
        "c_hi": 0,
    }
    if flash_tile_n_override():
        return unsplit
    if flash_choice is not None:
        mode = int(flash_choice.split_mode)
        if mode == 0:
            return unsplit
        if mode == 1:
            s_u = max(2, int(flash_choice.q_lo))
            if items * s_u <= workers:
                return {
                    "mode": 1,
                    "items": items,
                    "num_tasks": items * s_u,
                    "dp_items": 0,
                    "num_merges": items,
                    "partial_slots": items * s_u,
                    "q_lo": s_u,
                    "q_hi": s_u,
                    "c_lo": items,
                    "c_hi": 0,
                }
            return unsplit
        if mode == 2 and items > workers and items % workers != 0:
            dp_items = (items // workers) * workers
            tail_items = items - dp_items
            q_lo = int(flash_choice.q_lo)
            q_hi = int(flash_choice.q_hi)
            c_lo = int(flash_choice.c_lo)
            c_hi = int(flash_choice.c_hi)
            tail_tasks = c_lo * q_lo + c_hi * q_hi
            if (
                c_lo >= 0
                and c_hi >= 0
                and c_lo + c_hi == tail_items
                and q_lo >= 2
                and q_hi >= q_lo
                and tail_tasks <= workers
            ):
                return {
                    "mode": 2,
                    "items": items,
                    "num_tasks": dp_items + tail_tasks,
                    "dp_items": dp_items,
                    "num_merges": tail_items,
                    "partial_slots": tail_tasks,
                    "q_lo": q_lo,
                    "q_hi": q_hi,
                    "c_lo": c_lo,
                    "c_hi": c_hi,
                }
            return unsplit
    if items < 1 or workers < 2:
        return unsplit
    if items < workers and capacity >= DECODE_STAGED_MIN_KEYS:
        min_blocks_per_split = 3 if publish_heads else 2
        max_by_keys = max(1, capacity // (64 * min_blocks_per_split))
        s_uniform = min(workers // items, max_by_keys)
        if s_uniform > 1:
            return {
                "mode": 1,
                "items": items,
                "num_tasks": items * s_uniform,
                "dp_items": 0,
                "num_merges": items,
                "partial_slots": items * s_uniform,
                "q_lo": s_uniform,
                "q_hi": s_uniform,
                "c_lo": items,
                "c_hi": 0,
            }
    if items > workers and items % workers != 0 and capacity >= 2 * DECODE_STAGED_MIN_KEYS:
        dp_items = (items // workers) * workers
        tail_items = items - dp_items
        if tail_items * 4 < workers:
            max_by_keys = max(1, capacity // (64 * 2))
            q_lo = min(max_by_keys, max(2, workers // tail_items))
            q_hi = min(max_by_keys, max(q_lo, min(6, q_lo * 2)))
            c_hi = (
                min(tail_items, (workers - tail_items * q_lo) // (q_hi - q_lo))
                if q_hi > q_lo
                else 0
            )
            c_lo = tail_items - c_hi
            tail_tasks = c_lo * q_lo + c_hi * q_hi
            if tail_tasks <= workers and q_lo >= 2:
                return {
                    "mode": 2,
                    "items": items,
                    "num_tasks": dp_items + tail_tasks,
                    "dp_items": dp_items,
                    "num_merges": tail_items,
                    "partial_slots": tail_tasks,
                    "q_lo": q_lo,
                    "q_hi": q_hi,
                    "c_lo": c_lo,
                    "c_hi": c_hi,
                }
    return unsplit


def swap_qk_smem_layout(
    head_dim: int, group_size: int, *, n_cw: int | None = None
) -> dict[str, int]:
    """128B-aligned SMEM byte offsets inside ``shared`` for unified
    ``swap_qk`` (zero ``sP`` SMEM — probabilities pack in registers)."""
    eff_ncw = (4 if head_dim >= 256 else 8) if n_cw is None else n_cw
    q_bytes = 8 * head_dim * 2
    m_off = q_bytes
    l_off = m_off + 256  # (8, 8) Float32
    tk_off = l_off + 256
    tv_off = tk_off + head_dim * 2
    ts_off = tv_off + head_dim * 2
    flag_off = ts_off + 32
    o_off = (flag_off + 16 + 127) // 128 * 128
    o_bytes = eff_ncw * group_size * head_dim * 4
    mbar_off = o_off + o_bytes
    return {
        "m_off": m_off,
        "l_off": l_off,
        "tk_off": tk_off,
        "tv_off": tv_off,
        "ts_off": ts_off,
        "flag_off": flag_off,
        "o_off": o_off,
        "mbar_off": mbar_off,
        "total_bytes": mbar_off + 8 * 8,
    }


__all__ = ["FlashDecodeChoice", "split_decode_plan", "swap_qk_smem_layout"]
