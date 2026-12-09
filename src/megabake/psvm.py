"""Paged Scratchpad Virtual Memory (PSVM) planner for MegaBake v2 (TD-VM).

Unifies on-chip software-managed memory across all target families:
- NVIDIA Hopper / Blackwell: ``16 KiB`` SMEM pages (`13-15` pages/SM) with cross-op weight prefetch.
- AMD CDNA3 / CDNA4: ``16 KiB`` LDS pages (`4` pages/CU).
- Google TPU v5e / v6e / v7: ``256 KiB`` VMEM pages (`64-256` pages/TensorCore), automatically
  retaining intermediate activations resident in VMEM across layers while streaming weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

from .device import DeviceTree
from .packet_graph import PacketKind, TilePacketGraph


@dataclass(frozen=True)
class PageOp:
    """Page acquire / release / cross-op prefetch schedule for one packet."""

    packet_id: int
    acquire_pages: tuple[int, ...]
    release_pages: tuple[int, ...]
    prefetch_next_packet_id: int | None = None
    prefetch_pages: tuple[int, ...] = ()


@dataclass(frozen=True)
class PSVMPlan:
    """Per-leaf paged scratchpad allocation plan derived purely from ``DeviceTree``."""

    leaf_capacity_bytes: int
    page_bytes: int
    total_pages: int
    metadata_bytes: int
    resident_values: frozenset[str] = frozenset()
    page_ops: dict[int, PageOp] = field(default_factory=dict)

    @property
    def activations_stay_on_chip(self) -> bool:
        return bool(self.resident_values)


def _select_page_geometry(tree: DeviceTree) -> tuple[int, int, int]:
    """Return ``(page_bytes, total_pages, metadata_bytes)`` from ``DeviceTree.leaf``."""
    cap = max(16 * 1024, int(tree.leaf.capacity_bytes))
    if cap >= 8 * 1024 * 1024:
        # Large software-managed SRAM (e.g. TPU 16-64 MiB VMEM).
        page_bytes = 256 * 1024
        metadata_bytes = 256 * 1024
    else:
        # GPU SMEM / LDS (64-256 KiB).
        page_bytes = 16 * 1024
        metadata_bytes = 16 * 1024 if cap >= 128 * 1024 else 4 * 1024
    usable = max(page_bytes, cap - metadata_bytes)
    total_pages = max(1, usable // page_bytes)
    return page_bytes, total_pages, metadata_bytes


def _pages_for_packet(kind: PacketKind, total_pages: int) -> int:
    """Pages a packet needs for its active double/multi-buffered pipeline."""
    if kind in (PacketKind.GEMM, PacketKind.GEMM_PAIRED):
        return min(total_pages, max(2, min(6, total_pages // 2)))
    if kind in (PacketKind.ATTENTION_DECODE, PacketKind.ATTENTION_PREFILL):
        return min(total_pages, max(2, min(8, (total_pages * 2) // 3)))
    return min(total_pages, 1)


def plan_psvm(tpdg: TilePacketGraph, tree: DeviceTree) -> PSVMPlan:
    """Assign PSVM page lifetimes, activation residency, and cross-op weight prefetches."""
    page_bytes, total_pages, metadata_bytes = _select_page_geometry(tree)
    cap = int(tree.leaf.capacity_bytes)

    # Check if intermediate activations fit persistently in leaf SRAM (e.g. TPU VMEM).
    # Keep at least half of leaf SRAM free for double-buffered weight DMA streaming.
    resident_values: set[str] = set()
    reserved_act_pages = 0
    if cap >= 8 * 1024 * 1024:
        max_act_pages = total_pages // 2
        seen_out: set[str] = set()
        for reg in tpdg.regions:
            for out_val in reg.outputs:
                if out_val in seen_out or out_val in tpdg.graph.outputs:
                    continue
                val = tpdg.graph.values.get(out_val)
                if val is None or not val.shape:
                    continue
                size_bytes = 2
                for dim in val.shape:
                    size_bytes *= max(1, int(dim))
                needed = max(1, ceil(size_bytes / page_bytes))
                if reserved_act_pages + needed <= max_act_pages:
                    resident_values.add(out_val)
                    seen_out.add(out_val)
                    reserved_act_pages += needed

    stream_pages = max(1, total_pages - reserved_act_pages)
    page_ops: dict[int, PageOp] = {}

    for leaf_id in range(max(1, tree.workers)):
        leaf_pkts = tpdg.packets_for_leaf(leaf_id)
        cursor = reserved_act_pages
        for idx, pkt in enumerate(leaf_pkts):
            need = _pages_for_packet(pkt.kind, stream_pages)
            acq = tuple(
                reserved_act_pages + ((cursor - reserved_act_pages + i) % stream_pages)
                for i in range(need)
            )
            cursor = reserved_act_pages + ((cursor - reserved_act_pages + need) % stream_pages)

            # Look ahead to next weight-heavy packet on this leaf for cross-op DMA prefetch.
            prefetch_id: int | None = None
            prefetch_pgs: tuple[int, ...] = ()
            if idx + 1 < len(leaf_pkts):
                nxt = leaf_pkts[idx + 1]
                free_count = stream_pages - need
                if (
                    free_count >= 2
                    and nxt.kind in (PacketKind.GEMM, PacketKind.GEMM_PAIRED)
                    and nxt.weight_bytes > 0
                ):
                    pf_count = min(free_count, _pages_for_packet(nxt.kind, stream_pages))
                    prefetch_id = nxt.packet_id
                    prefetch_pgs = tuple(
                        reserved_act_pages + ((cursor - reserved_act_pages + i) % stream_pages)
                        for i in range(pf_count)
                    )

            page_ops[pkt.packet_id] = PageOp(
                packet_id=pkt.packet_id,
                acquire_pages=acq,
                release_pages=acq,
                prefetch_next_packet_id=prefetch_id,
                prefetch_pages=prefetch_pgs,
            )

    return PSVMPlan(
        leaf_capacity_bytes=cap,
        page_bytes=page_bytes,
        total_pages=total_pages,
        metadata_bytes=metadata_bytes,
        resident_values=frozenset(resident_values),
        page_ops=page_ops,
    )
