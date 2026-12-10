"""Target-neutral Virtual Machine Program (``VMProgram``) for MegaBake v2 (TD-VM).

Combines ``TilePacketGraph`` (TPDG) and ``PSVMPlan`` into:
- One AOT static ``StaticTape`` per hardware leaf worker,
- Lifetime-reused ``WorkspacePlan`` (plus isolated non-reused layout for verification),
- ``RoleSpec`` derived from ``DeviceTree``,
- Analytical ``B0..B3`` SOL estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any

from .device import DeviceTree
from .packet_graph import EpilogueFlags, Packet, PacketKind, TilePacketGraph
from .psvm import PSVMPlan, PageOp


@dataclass(frozen=True)
class Instruction:
    """Compact target-neutral instruction in a leaf's static tape."""

    pc: int
    packet_id: int
    region_id: str
    kind: PacketKind
    spatial_start: int
    spatial_end: int
    reduction_start: int
    reduction_end: int
    reduction_total: int
    tile_m: int
    tile_n: int
    tile_k: int
    epilogue_flags: EpilogueFlags
    runtime_scale_kv: bool
    wait_epochs: tuple[tuple[int, int], ...]
    signal_epochs: tuple[tuple[int, int], ...]
    acquire_pages: tuple[int, ...]
    release_pages: tuple[int, ...]
    prefetch_next_packet_id: int | None
    prefetch_pages: tuple[int, ...]


@dataclass(frozen=True)
class StaticTape:
    """Static pre-scheduled instruction sequence for one hardware leaf."""

    leaf_id: int
    leaf_group: int
    instructions: tuple[Instruction, ...]


@dataclass(frozen=True)
class WorkspaceSlice:
    value_id: str
    offset_bytes: int
    size_bytes: int
    dtype: str
    shape: tuple[int, ...]
    resident_on_chip: bool = False


@dataclass(frozen=True)
class WorkspacePlan:
    total_bytes: int
    isolated_bytes: int
    scratch_float_elements: int
    num_counters: int
    slices: dict[str, WorkspaceSlice]


@dataclass(frozen=True)
class RoleSpec:
    """Target-neutral per-leaf execution role geometry."""

    has_async_dma_role: bool
    dma_threads: int
    compute_threads: int
    max_regs_dma: int
    max_regs_compute: int


@dataclass(frozen=True)
class VMProgram:
    """Complete hardware-agnostic TD-VM program ready for any backend emitter."""

    tpdg: TilePacketGraph
    psvm: PSVMPlan
    tree: DeviceTree
    tapes: tuple[StaticTape, ...]
    workspace: WorkspacePlan
    roles: RoleSpec
    sol_floor_s: float
    total_weight_bytes: int
    total_act_bytes: int

    @property
    def num_leaves(self) -> int:
        return len(self.tapes)

    @property
    def total_instructions(self) -> int:
        return sum(len(t.instructions) for t in self.tapes)


def _dtype_bytes(dtype: str) -> int:
    name = dtype.lower().removeprefix("torch.")
    if name in ("float64", "int64", "complex64"):
        return 8
    if name in ("float32", "int32"):
        return 4
    if name in ("bfloat16", "float16", "int16"):
        return 2
    return 1


def _plan_roles(tree: DeviceTree) -> RoleSpec:
    mech = tree.mechanism()
    has_async_dma = not mech.occupies_compute
    if tree.family == "tpu":
        return RoleSpec(
            has_async_dma_role=True,
            dma_threads=0,
            compute_threads=1,
            max_regs_dma=0,
            max_regs_compute=0,
        )
    if has_async_dma:
        # NVIDIA Hopper/Blackwell: 128-thread DMA warpgroup (40 regs) + 256-thread Compute (232 regs).
        return RoleSpec(
            has_async_dma_role=True,
            dma_threads=128,
            compute_threads=256,
            max_regs_dma=40,
            max_regs_compute=232,
        )
    # Thread-issued loads (AMD CDNA / Ampere): 256 compute threads.
    return RoleSpec(
        has_async_dma_role=False,
        dma_threads=0,
        compute_threads=256,
        max_regs_dma=0,
        max_regs_compute=255,
    )


def _plan_workspace(tpdg: TilePacketGraph, psvm: PSVMPlan) -> WorkspacePlan:
    """Lifetime-based buffer allocator for intermediate activations and Stream-K scratch."""
    graph = tpdg.graph
    external = set(graph.inputs) | set(graph.outputs)

    # Last region index that reads each value (propagated backwards through view aliases).
    last_use: dict[str, int] = {}
    for idx, reg in enumerate(tpdg.regions):
        for val_id in reg.inputs:
            last_use[val_id] = idx
    for idx in range(len(tpdg.regions) - 1, -1, -1):
        reg = tpdg.regions[idx]
        if reg.program.family == "view" and reg.outputs and reg.inputs:
            out_end = max((last_use.get(o, idx) for o in reg.outputs), default=idx)
            for inp in reg.inputs:
                last_use[inp] = max(last_use.get(inp, idx), out_end)

    slices: dict[str, WorkspaceSlice] = {}
    free_blocks: list[tuple[int, int]] = []  # (offset, size)
    active_by_end: dict[int, list[tuple[int, int]]] = {}
    peak_bytes = 0
    isolated_bytes = 0
    align = 256

    for idx, reg in enumerate(tpdg.regions):
        for val_id in reg.outputs:
            if val_id in external or val_id in slices:
                continue
            val = graph.values.get(val_id)
            if val is None:
                continue
            raw_size = prod(max(1, int(d)) for d in val.shape) * _dtype_bytes(val.dtype)
            aligned = ((raw_size + align - 1) // align) * align
            resident = val_id in psvm.resident_values

            isolated_bytes += aligned
            if resident:
                slices[val_id] = WorkspaceSlice(
                    value_id=val_id,
                    offset_bytes=0,
                    size_bytes=aligned,
                    dtype=val.dtype,
                    shape=tuple(int(d) for d in val.shape),
                    resident_on_chip=True,
                )
                continue

            # Best-fit reuse from freed blocks.
            chosen_idx = None
            for fi, (off, sz) in enumerate(free_blocks):
                if sz >= aligned and (chosen_idx is None or sz < free_blocks[chosen_idx][1]):
                    chosen_idx = fi
            if chosen_idx is not None:
                off, sz = free_blocks.pop(chosen_idx)
                if sz > aligned:
                    free_blocks.append((off + aligned, sz - aligned))
            else:
                off = peak_bytes
                peak_bytes += aligned

            slices[val_id] = WorkspaceSlice(
                value_id=val_id,
                offset_bytes=off,
                size_bytes=aligned,
                dtype=val.dtype,
                shape=tuple(int(d) for d in val.shape),
                resident_on_chip=False,
            )
            end_idx = last_use.get(val_id, idx)
            active_by_end.setdefault(end_idx, []).append((off, aligned))

        for freed in active_by_end.pop(idx, ()):
            free_blocks.append(freed)

    # FP32 scratch for Stream-K and Stream-KV partial reductions (sized to largest split region).
    scratch_floats = 0
    for reg in tpdg.regions:
        if reg.region_id in tpdg.stream_k_regions or reg.region_id in tpdg.stream_kv_regions:
            shape = tuple(reg.program.store.shape) if reg.program.store is not None else ()
            if shape:
                scratch_floats = max(scratch_floats, prod(int(d) for d in shape))

    return WorkspacePlan(
        total_bytes=peak_bytes,
        isolated_bytes=isolated_bytes,
        scratch_float_elements=scratch_floats,
        num_counters=tpdg.num_counters,
        slices=slices,
    )


def build_vm_program(tpdg: TilePacketGraph, psvm: PSVMPlan, tree: DeviceTree) -> VMProgram:
    """Assemble the complete static ``VMProgram`` across all hardware leaves."""
    workers = max(1, tree.workers)
    tapes: list[StaticTape] = []

    for leaf_id in range(workers):
        leaf_pkts = tpdg.packets_for_leaf(leaf_id)
        leaf_group = leaf_pkts[0].leaf_group if leaf_pkts else 0
        insts: list[Instruction] = []
        for pc, pkt in enumerate(leaf_pkts):
            pop: PageOp | None = psvm.page_ops.get(pkt.packet_id)
            insts.append(
                Instruction(
                    pc=pc,
                    packet_id=pkt.packet_id,
                    region_id=pkt.region_id,
                    kind=pkt.kind,
                    spatial_start=pkt.spatial_start,
                    spatial_end=pkt.spatial_end,
                    reduction_start=pkt.reduction_start,
                    reduction_end=pkt.reduction_end,
                    reduction_total=pkt.reduction_total,
                    tile_m=pkt.tile_m,
                    tile_n=pkt.tile_n,
                    tile_k=pkt.tile_k,
                    epilogue_flags=pkt.epilogue_flags,
                    runtime_scale_kv=pkt.runtime_scale_kv,
                    wait_epochs=pkt.wait_epochs,
                    signal_epochs=pkt.signal_epochs,
                    acquire_pages=pop.acquire_pages if pop is not None else (),
                    release_pages=pop.release_pages if pop is not None else (),
                    prefetch_next_packet_id=pop.prefetch_next_packet_id if pop is not None else None,
                    prefetch_pages=pop.prefetch_pages if pop is not None else (),
                )
            )
        tapes.append(StaticTape(leaf_id=leaf_id, leaf_group=leaf_group, instructions=tuple(insts)))

    workspace = _plan_workspace(tpdg, psvm)
    roles = _plan_roles(tree)
    total_w = sum(p.weight_bytes for p in tpdg.packets)
    total_a = sum(p.act_bytes for p in tpdg.packets)
    peak_bw = max(1.0, tree.read_bandwidth(workers))
    sol_floor_s = (total_w + total_a) / peak_bw

    return VMProgram(
        tpdg=tpdg,
        psvm=psvm,
        tree=tree,
        tapes=tuple(tapes),
        workspace=workspace,
        roles=roles,
        sol_floor_s=sol_floor_s,
        total_weight_bytes=total_w,
        total_act_bytes=total_a,
    )
