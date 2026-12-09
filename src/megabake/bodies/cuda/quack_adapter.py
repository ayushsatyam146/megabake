"""Upstream ``quack`` microkernel plugin adapter for MegaBake v2 (TD-VM).

Zero forked CUTLASS code: declares the tile-plugin contract for upstream
``quack.gemm_sm90.GemmSm90`` (both ``swapAB`` decode and non-``swapAB`` prefill
with Stream-K) and provides direct upstream invocation for standalone checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...packet_graph import EpilogueFlags, PacketKind


@dataclass(frozen=True)
class MicrokernelPluginSpec:
    name: str
    upstream_package: str
    supported_kinds: frozenset[PacketKind]
    supported_flags: EpilogueFlags
    max_registers: int
    min_psvm_pages: int
    noinline_firewall: bool = True


QUACK_SM90_PLUGIN = MicrokernelPluginSpec(
    name="quack_sm90_gemm",
    upstream_package="quack.gemm_sm90.GemmSm90",
    supported_kinds=frozenset({PacketKind.GEMM, PacketKind.GEMM_PAIRED}),
    supported_flags=(
        EpilogueFlags.BIAS
        | EpilogueFlags.RESIDUAL_ADD
        | EpilogueFlags.PAIRED_SILU
        | EpilogueFlags.STREAM_K_REDUCE
        | EpilogueFlags.SWAP_AB
    ),
    max_registers=215,
    min_psvm_pages=4,
    noinline_firewall=True,
)


def quack_available() -> bool:
    try:
        import quack.gemm_sm90  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def upstream_gemm(a: Any, b: Any, out: Any | None = None) -> Any:
    """Invoke upstream ``quack.gemm_interface.gemm`` directly (for verification)."""
    from quack import gemm_interface

    return gemm_interface.gemm(a, b, out=out)
