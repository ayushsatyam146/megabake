"""Upstream ``flash-attn-4`` microkernel plugin adapter for MegaBake v2 (TD-VM).

Zero forked FlashAttention code: declares the tile-plugin contract for upstream
``flash_attn.cute.flash_fwd_sm90.FlashAttentionForwardSm90`` (Stream-KV decode
and causal/window prefill).
"""

from __future__ import annotations

from typing import Any

from ...packet_graph import EpilogueFlags, PacketKind
from .quack_adapter import MicrokernelPluginSpec

FA4_SM90_PLUGIN = MicrokernelPluginSpec(
    name="fa4_sm90_attention",
    upstream_package="flash_attn.cute.flash_fwd_sm90.FlashAttentionForwardSm90",
    supported_kinds=frozenset({PacketKind.ATTENTION_DECODE, PacketKind.ATTENTION_PREFILL}),
    supported_flags=EpilogueFlags.CAUSAL_MASK | EpilogueFlags.ROPE_KV_SCATTER,
    max_registers=216,
    min_psvm_pages=6,
    noinline_firewall=True,
)


def fa4_available() -> bool:
    try:
        import flash_attn.cute.flash_fwd_sm90  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def upstream_flash_attn(q: Any, k: Any, v: Any, *, causal: bool = True) -> Any:
    """Invoke upstream ``flash_attn.cute.interface.flash_attn_func`` directly."""
    from flash_attn.cute.interface import flash_attn_func

    return flash_attn_func(q, k, v, causal=causal)
