"""Hierarchical Tile-Packet Dataflow Graph (TPDG) for MegaBake v2 (TD-VM).

Replaces bulk-synchronous output-tile phases with fractional, cost-equalized
tile packets (Universal Stream-K for contractions, Stream-KV for attention)
scheduled top-down along ``DeviceTree`` and synchronized exclusively via
monotonic atomic epoch counters.

Hardware- and model-agnostic: reads only ``ComputeGraph``, ``TensorProgram``,
``DeviceTree``, and ``costmodel``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntFlag
from math import ceil, prod
from typing import Any

from .costmodel import Interval, gemm_work, interval_time, stream_k_work
from .device import DeviceTree
from .graph import ComputeGraph, Region, RegionCandidate
from .ir import Accumulator, Binary, Cast, Load, TensorProgram


class PacketKind(str, Enum):
    GEMM = "gemm"
    GEMM_PAIRED = "gemm_paired"
    ATTENTION_DECODE = "attention_decode"
    ATTENTION_PREFILL = "attention_prefill"
    REDUCTION = "reduction"
    ELEMENTWISE = "elementwise"
    GATHER = "gather"
    SCATTER = "scatter"
    COPY = "copy"


class EpilogueFlags(IntFlag):
    NONE = 0
    BIAS = 1 << 0
    RESIDUAL_ADD = 1 << 1
    PAIRED_SILU = 1 << 2
    STREAM_K_REDUCE = 1 << 3
    ROPE_KV_SCATTER = 1 << 4
    RMSNORM_SUMSQ = 1 << 5
    CAUSAL_MASK = 1 << 6
    SWAP_AB = 1 << 7


@dataclass(frozen=True)
class Packet:
    """One equal-cost atomic work packet assigned to a single hardware leaf."""

    packet_id: int
    region_id: str
    kind: PacketKind
    leaf_id: int
    leaf_group: int
    spatial_start: int
    spatial_end: int
    reduction_start: int
    reduction_end: int
    reduction_total: int
    tile_m: int
    tile_n: int
    tile_k: int
    epilogue_flags: EpilogueFlags = EpilogueFlags.NONE
    runtime_scale_kv: bool = False
    wait_epochs: tuple[tuple[int, int], ...] = ()
    signal_epochs: tuple[tuple[int, int], ...] = ()
    input_values: tuple[str, ...] = ()
    output_values: tuple[str, ...] = ()
    weight_bytes: int = 0
    act_bytes: int = 0
    estimated_s: float = 0.0
    program: TensorProgram | None = None
    semantics: Any = None


@dataclass(frozen=True)
class SelectedRegion:
    """Resolved executable region from ``ComputeGraph`` (after fusion candidate selection)."""

    region_id: str
    source_op_ids: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    program: TensorProgram
    semantics: Any = None


@dataclass(frozen=True)
class TilePacketGraph:
    """Fractional tile-packet DAG over a ``ComputeGraph`` mapped to a ``DeviceTree``."""

    graph: ComputeGraph
    tree: DeviceTree
    regions: tuple[SelectedRegion, ...]
    packets: tuple[Packet, ...]
    num_counters: int
    counter_regions: dict[int, str] = field(default_factory=dict)
    absorbed_regions: frozenset[str] = frozenset()
    stream_k_regions: frozenset[str] = frozenset()
    stream_kv_regions: frozenset[str] = frozenset()

    def packets_for_leaf(self, leaf_id: int) -> tuple[Packet, ...]:
        return tuple(p for p in self.packets if p.leaf_id == leaf_id)


def _dtype_bytes(dtype: str) -> int:
    name = dtype.lower().removeprefix("torch.")
    if name in ("float64", "int64", "complex64"):
        return 8
    if name in ("float32", "int32"):
        return 4
    if name in ("bfloat16", "float16", "int16"):
        return 2
    return 1


def _has_paired_accumulator(expr: Any) -> bool:
    if expr is None:
        return False
    if isinstance(expr, Accumulator):
        return expr.index == 1
    for attr in ("operand", "lhs", "rhs", "condition", "true_value", "false_value"):
        child = getattr(expr, attr, None)
        if child is not None and _has_paired_accumulator(child):
            return True
    return False


def _has_residual_add(program: TensorProgram) -> bool:
    post = program.post
    if post is None:
        return False
    while isinstance(post, Cast):
        post = post.operand
    if not isinstance(post, Binary) or post.operator != "add":
        return False
    lhs, rhs = post.lhs, post.rhs
    while isinstance(lhs, Cast):
        lhs = lhs.operand
    while isinstance(rhs, Cast):
        rhs = rhs.operand
    return (isinstance(lhs, Accumulator) and isinstance(rhs, Load)) or (
        isinstance(rhs, Accumulator) and isinstance(lhs, Load)
    )


def _select_executable_regions(graph: ComputeGraph) -> tuple[SelectedRegion, ...]:
    """Select the highest-coverage non-overlapping fusion candidates across ``graph``."""
    consumed_ops: set[str] = set()
    chosen: list[SelectedRegion] = []

    # Prefer executable fusion candidates with larger op coverage (reverse topological sweep).
    candidates_by_end: dict[str, list[RegionCandidate]] = {}
    for region in graph.regions:
        ex_cands = [
            cand
            for cand in region.fusion_candidates
            if getattr(cand, "executable", False) and cand.tensor_program is not None
        ]
        if ex_cands:
            ex_cands.sort(key=lambda c: len(c.source_op_ids), reverse=True)
            candidates_by_end[region.id] = ex_cands

    for region in reversed(graph.regions):
        if any(op_id in consumed_ops for op_id in region.source_op_ids):
            continue
        picked_cand = None
        for cand in candidates_by_end.get(region.id, ()):
            if not any(op_id in consumed_ops for op_id in cand.source_op_ids):
                picked_cand = cand
                break
        if picked_cand is not None:
            consumed_ops.update(picked_cand.source_op_ids)
            chosen.append(
                SelectedRegion(
                    region_id=picked_cand.id,
                    source_op_ids=tuple(picked_cand.source_op_ids),
                    inputs=tuple(picked_cand.external_inputs),
                    outputs=tuple(picked_cand.live_outputs),
                    program=picked_cand.tensor_program,
                    semantics=picked_cand.semantics,
                )
            )
            continue
        if region.tensor_programs:
            consumed_ops.update(region.source_op_ids)
            chosen.append(
                SelectedRegion(
                    region_id=region.id,
                    source_op_ids=tuple(region.source_op_ids),
                    inputs=tuple(region.external_inputs),
                    outputs=tuple(region.live_outputs),
                    program=region.tensor_programs[0],
                    semantics=region.semantics,
                )
            )
    chosen.reverse()
    return tuple(chosen)


def _leaf_groups(tree: DeviceTree) -> tuple[int, int]:
    """Return ``(num_groups, leaves_per_group)`` from ``DeviceTree`` hierarchy.

    Examples:
    - MI300X (`8 XCDs x 38 CUs`): `(8, 38)`
    - TPU v7 (`2 TensorCores`): `(2, 1)`
    - H100/H200 (`132/60 SMs`): `(1, workers)`
    - B200 (`148 SMs`, 2-SM clusters): `(74, 2)` when fanout is even & > 140
    """
    workers = max(1, tree.workers)
    if len(tree.levels) >= 3:
        parent = tree.levels[-2]
        leaf = tree.levels[-1]
        if parent.fanout > 1 and parent.fanout * leaf.fanout == workers:
            return parent.fanout, leaf.fanout
    if tree.family == "tpu":
        return workers, 1
    if tree.family == "blackwell" and workers % 2 == 0:
        return workers // 2, 2
    return 1, workers


def _assign_leaf(index: int, total: int, tree: DeviceTree, preferred_group: int | None = None) -> tuple[int, int]:
    """Map packet index to ``(leaf_id, leaf_group)`` respecting tree locality."""
    workers = max(1, tree.workers)
    num_groups, per_group = _leaf_groups(tree)
    if preferred_group is not None and num_groups > 1:
        group = preferred_group % num_groups
        local = index % per_group
        return group * per_group + local, group
    leaf_id = index % workers
    group = leaf_id // max(1, per_group)
    return leaf_id, min(group, num_groups - 1)


def _choose_gemm_tile(rows: int, cols: int, tree: DeviceTree) -> tuple[int, int, int, bool]:
    """Choose ``(tile_m, tile_n, tile_k, swap_ab)`` from shapes and ``DeviceTree``."""
    if rows <= 64 and tree.family != "tpu":
        tile_n = 16 if rows <= 16 else (32 if rows <= 32 else 64)
        return 64, tile_n, 64, True
    if tree.family == "tpu":
        return 128, 128, 128, False
    tile_m = 64 if rows <= 64 else 128
    tile_n = 64 if cols < 2048 else 128
    return tile_m, tile_n, 64, False


def _should_stream_k(
    output_tiles: int,
    k_tiles: int,
    tile_bytes: float,
    tile_flops: float,
    tree: DeviceTree,
) -> bool:
    """Decide DP vs Universal Stream-K purely from ``DeviceTree`` and ``costmodel``."""
    workers = max(1, tree.workers)
    if workers <= 1 or k_tiles < 4 or output_tiles <= 0:
        return False
    if output_tiles % workers == 0:
        return False
    # If tiles are well below SM count or leave a significant wave tail (>10%), price Stream-K.
    if output_tiles < workers or (output_tiles % workers) < int(0.85 * workers):
        dp_s = interval_time(
            Interval(
                (gemm_work("dp", tree, tiles=output_tiles, tile_bytes=tile_bytes, tile_flops=tile_flops),),
                workers,
                "none",
            ),
            tree,
        ).critical_s
        sk_s = interval_time(
            Interval(
                (stream_k_work("sk", tree, tiles=output_tiles, tile_bytes=tile_bytes, tile_flops=tile_flops),),
                workers,
                "none",
            ),
            tree,
        ).critical_s
        return sk_s < dp_s
    return False


def build_packet_graph(graph: ComputeGraph, tree: DeviceTree) -> TilePacketGraph:
    """Lower a ``ComputeGraph`` into a ``TilePacketGraph`` (TPDG) for ``tree``."""
    regions = _select_executable_regions(graph)
    workers = max(1, tree.workers)
    packets: list[Packet] = []
    next_packet_id = 0
    next_counter_id = 0
    counter_regions: dict[int, str] = {}
    value_producer_counter: dict[str, tuple[int, int]] = {}  # value_id -> (counter_id, total_signals)
    value_producer_group: dict[str, int] = {}
    stream_k_regions: set[str] = set()
    stream_kv_regions: set[str] = set()

    for reg in regions:
        prog = reg.program
        shape = tuple(prog.store.shape) if prog.store is not None else ()
        out_elems = prod(shape) if shape else 1
        elem_bytes = _dtype_bytes(prog.store.dtype) if prog.store is not None else 2

        # Collect input epoch waits from upstream producers.
        wait_map: dict[int, int] = {}
        preferred_group: int | None = None
        for val_id in reg.inputs:
            if val_id in value_producer_counter:
                cid, target = value_producer_counter[val_id]
                wait_map[cid] = max(wait_map.get(cid, 0), target)
            if preferred_group is None and val_id in value_producer_group:
                preferred_group = value_producer_group[val_id]
        wait_epochs = tuple(sorted(wait_map.items()))

        out_counter = next_counter_id
        next_counter_id += 1
        counter_regions[out_counter] = reg.region_id

        reg_packets: list[Packet] = []

        if prog.family == "contraction" and len(shape) >= 2:
            rows = prod(shape[:-1])
            cols = shape[-1]
            red_sizes = [
                d.size for d in prog.iteration_domains if d.axis in prog.reduction_axes
            ]
            k_dim = prod(red_sizes) if red_sizes else 64
            paired = _has_paired_accumulator(prog.post)
            flags = EpilogueFlags.NONE
            if paired:
                flags |= EpilogueFlags.PAIRED_SILU
            if _has_residual_add(prog):
                flags |= EpilogueFlags.RESIDUAL_ADD
            if len(prog.loads) >= (4 if paired else 3):
                flags |= EpilogueFlags.BIAS

            tile_m, tile_n, tile_k, swap_ab = _choose_gemm_tile(rows, cols, tree)
            if swap_ab:
                flags |= EpilogueFlags.SWAP_AB
                n_tiles = max(1, ceil(cols / tile_m))
                m_tiles = max(1, ceil(rows / tile_n))
            else:
                m_tiles = max(1, ceil(rows / tile_m))
                n_tiles = max(1, ceil(cols / tile_n))
            output_tiles = m_tiles * n_tiles
            k_tiles = max(1, ceil(k_dim / tile_k))
            weight_mult = 2 if paired else 1
            total_w_bytes = weight_mult * cols * k_dim * elem_bytes
            total_act_bytes = (rows * k_dim + rows * cols) * elem_bytes
            tile_bytes = (total_w_bytes + total_act_bytes) / max(1, output_tiles)
            tile_flops = (2.0 * weight_mult * rows * cols * k_dim) / max(1, output_tiles)

            use_sk = _should_stream_k(output_tiles, k_tiles, tile_bytes, tile_flops, tree)
            kind = PacketKind.GEMM_PAIRED if paired else PacketKind.GEMM

            if use_sk:
                stream_k_regions.add(reg.region_id)
                flags |= EpilogueFlags.STREAM_K_REDUCE
                total_units = output_tiles * k_tiles
                active = min(workers, total_units)
                for w in range(active):
                    u_start = (w * total_units) // active
                    u_end = ((w + 1) * total_units) // active
                    leaf_id, leaf_group = _assign_leaf(w, active, tree, preferred_group)
                    reg_packets.append(
                        Packet(
                            packet_id=next_packet_id,
                            region_id=reg.region_id,
                            kind=kind,
                            leaf_id=leaf_id,
                            leaf_group=leaf_group,
                            spatial_start=u_start // k_tiles,
                            spatial_end=ceil(u_end / k_tiles),
                            reduction_start=u_start,
                            reduction_end=u_end,
                            reduction_total=total_units,
                            tile_m=tile_m,
                            tile_n=tile_n,
                            tile_k=tile_k,
                            epilogue_flags=flags,
                            wait_epochs=wait_epochs,
                            signal_epochs=((out_counter, 1),),
                            input_values=reg.inputs,
                            output_values=reg.outputs,
                            weight_bytes=int(total_w_bytes / active),
                            act_bytes=int(total_act_bytes / active),
                            program=prog,
                            semantics=reg.semantics,
                        )
                    )
                    next_packet_id += 1
            else:
                active = min(workers, output_tiles)
                for w in range(active):
                    t_start = (w * output_tiles) // active
                    t_end = ((w + 1) * output_tiles) // active
                    leaf_id, leaf_group = _assign_leaf(w, active, tree, preferred_group)
                    reg_packets.append(
                        Packet(
                            packet_id=next_packet_id,
                            region_id=reg.region_id,
                            kind=kind,
                            leaf_id=leaf_id,
                            leaf_group=leaf_group,
                            spatial_start=t_start,
                            spatial_end=t_end,
                            reduction_start=0,
                            reduction_end=k_tiles,
                            reduction_total=k_tiles,
                            tile_m=tile_m,
                            tile_n=tile_n,
                            tile_k=tile_k,
                            epilogue_flags=flags,
                            wait_epochs=wait_epochs,
                            signal_epochs=((out_counter, 1),),
                            input_values=reg.inputs,
                            output_values=reg.outputs,
                            weight_bytes=int(total_w_bytes * (t_end - t_start) / max(1, output_tiles)),
                            act_bytes=int(total_act_bytes / active),
                            program=prog,
                            semantics=reg.semantics,
                        )
                    )
                    next_packet_id += 1

        elif prog.family == "attention":
            is_decode = bool(getattr(prog, "absorbed_scatters", ())) or (
                len(shape) >= 3 and shape[-2] == 1
            )
            kind = PacketKind.ATTENTION_DECODE if is_decode else PacketKind.ATTENTION_PREFILL
            head_dim = shape[-1] if shape else 64
            q_len = shape[-2] if len(shape) >= 2 else 1
            batch_heads = max(1, out_elems // max(1, q_len * head_dim))
            kv_blocks = 16  # Scaled proportionally at runtime from kv_valid_length
            flags = EpilogueFlags.CAUSAL_MASK

            if is_decode:
                stream_kv_regions.add(reg.region_id)
                total_units = batch_heads * kv_blocks
                active = min(workers, total_units)
                for w in range(active):
                    u_start = (w * total_units) // active
                    u_end = ((w + 1) * total_units) // active
                    leaf_id, leaf_group = _assign_leaf(w, active, tree, preferred_group)
                    reg_packets.append(
                        Packet(
                            packet_id=next_packet_id,
                            region_id=reg.region_id,
                            kind=kind,
                            leaf_id=leaf_id,
                            leaf_group=leaf_group,
                            spatial_start=u_start // kv_blocks,
                            spatial_end=ceil(u_end / kv_blocks),
                            reduction_start=u_start,
                            reduction_end=u_end,
                            reduction_total=total_units,
                            tile_m=64,
                            tile_n=64,
                            tile_k=head_dim,
                            epilogue_flags=flags,
                            runtime_scale_kv=True,
                            wait_epochs=wait_epochs,
                            signal_epochs=((out_counter, 1),),
                            input_values=reg.inputs,
                            output_values=reg.outputs,
                            act_bytes=int(out_elems * elem_bytes / active),
                            program=prog,
                            semantics=reg.semantics,
                        )
                    )
                    next_packet_id += 1
            else:
                q_tiles = max(1, ceil(q_len / 64))
                total_tiles = batch_heads * q_tiles
                active = min(workers, total_tiles)
                for w in range(active):
                    t_start = (w * total_tiles) // active
                    t_end = ((w + 1) * total_tiles) // active
                    leaf_id, leaf_group = _assign_leaf(w, active, tree, preferred_group)
                    reg_packets.append(
                        Packet(
                            packet_id=next_packet_id,
                            region_id=reg.region_id,
                            kind=kind,
                            leaf_id=leaf_id,
                            leaf_group=leaf_group,
                            spatial_start=t_start,
                            spatial_end=t_end,
                            reduction_start=0,
                            reduction_end=1,
                            reduction_total=1,
                            tile_m=64,
                            tile_n=64,
                            tile_k=head_dim,
                            epilogue_flags=flags,
                            wait_epochs=wait_epochs,
                            signal_epochs=((out_counter, 1),),
                            input_values=reg.inputs,
                            output_values=reg.outputs,
                            act_bytes=int(out_elems * elem_bytes / active),
                            program=prog,
                            semantics=reg.semantics,
                        )
                    )
                    next_packet_id += 1

        else:
            family_map = {
                "reduction": PacketKind.REDUCTION,
                "elementwise": PacketKind.ELEMENTWISE,
                "gather": PacketKind.GATHER,
                "scatter": PacketKind.SCATTER,
                "copy": PacketKind.COPY,
                "view": PacketKind.COPY,
                "pad": PacketKind.ELEMENTWISE,
            }
            kind = family_map.get(prog.family, PacketKind.ELEMENTWISE)
            rows = prod(shape[:-1]) if len(shape) >= 2 else max(1, out_elems)
            active = min(workers, max(1, rows))
            for w in range(active):
                r_start = (w * rows) // active
                r_end = ((w + 1) * rows) // active
                leaf_id, leaf_group = _assign_leaf(w, active, tree, preferred_group)
                reg_packets.append(
                    Packet(
                        packet_id=next_packet_id,
                        region_id=reg.region_id,
                        kind=kind,
                        leaf_id=leaf_id,
                        leaf_group=leaf_group,
                        spatial_start=r_start,
                        spatial_end=r_end,
                        reduction_start=0,
                        reduction_end=1,
                        reduction_total=1,
                        tile_m=1,
                        tile_n=shape[-1] if shape else 1,
                        tile_k=1,
                        wait_epochs=wait_epochs,
                        signal_epochs=((out_counter, 1),),
                        input_values=reg.inputs,
                        output_values=reg.outputs,
                        act_bytes=int(out_elems * elem_bytes / active),
                        program=prog,
                        semantics=reg.semantics,
                    )
                )
                next_packet_id += 1

        packets.extend(reg_packets)
        for out_val in reg.outputs:
            value_producer_counter[out_val] = (out_counter, len(reg_packets))
            if reg_packets:
                value_producer_group[out_val] = reg_packets[0].leaf_group

    return TilePacketGraph(
        graph=graph,
        tree=tree,
        regions=regions,
        packets=tuple(packets),
        num_counters=next_counter_id,
        counter_regions=counter_regions,
        stream_k_regions=frozenset(stream_k_regions),
        stream_kv_regions=frozenset(stream_kv_regions),
    )
