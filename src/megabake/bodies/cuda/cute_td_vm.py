"""CuTe-DSL TD-VM single-persistent-kernel emitter & runtime for Hopper (sm_90a).

Drives upstream ``quack`` (``QuackGemmSm90`` TMA + WGMMA + Stream-K + fused
RMSNorm fold + per-tile producer-consumer counters + bias/residual/SiLU
epilogues), upstream ``flash-attn-4`` (``FlashDecodeSm90`` with pre-built K/V
TMA descriptors + group_pad + tail-split Stream-KV + per-head publish), and
Algebraic-IR-compiled vectorized CuTe-DSL map/reduction microkernels directly
from MegaBake v2's hardware-agnostic ``VMProgram`` inside a single
``@cute.kernel`` (``kernels_per_call = 1.0``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import tempfile
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

from ...costmodel import (
    GemmShape,
    gemm_dp_vs_stream_k,
    plan_flash_decode,
    plan_gemm_pair,
    should_fold_rmsnorm,
    should_overlap_qkv_flash,
)
from ...ir import AxisAffine
from ...packet_graph import EpilogueFlags, PacketKind
from ...vm_program import VMProgram
from .fa4_kernel import FlashDecodeSm90
from .cute_ir import (
    elem_bytes,
    emit_flash_decode_fn,
    emit_map_fn,
    emit_reduction_fn,
    match_rmsnorm,
    ordered_program_inputs,
    program_structural_key,
)
from .cute_ops import TABLE_DESCRIPTORS_PER_GEMM

OP_GEMM = 1
OP_FLASH = 2
OP_MAP = 3
OP_REDUCTION = 4


@dataclass(frozen=True)
class EmittedCuteVM:
    source: str
    source_path: Path
    num_leaves: int
    threads_per_block: int
    shared_bytes: int
    gemm_variant_count: int
    gemm_count: int
    flash_count: int
    map_count: int
    reduction_count: int
    local_bytes: int
    tensor_order: tuple[str, ...]
    gemm_rows: tuple[tuple[int, ...], ...]
    flash_rows: tuple[tuple[int, ...], ...]
    op_rows: tuple[tuple[int, ...], ...]
    op_table_width: int
    tape_offsets: list[int]
    tape_data: list[int]
    wait_data: list[int]
    signal_data: list[int]
    alias_groups: tuple[tuple[str, ...], ...]
    alias_byte_offsets: dict[str, int]
    flash_q_bytes: int
    flash_desc_bytes: int
    fold_float_count: int
    pub_counter_count: int


def _view_elem_offset(reg: Any, graph: Any) -> int:
    """Element offset of a view region's output relative to its input buffer."""
    load = reg.program.loads[0]
    off = 0
    for ax, st in zip(load.axes, load.strides):
        if isinstance(ax, AxisAffine) and ax.offset != 0:
            off += int(ax.offset) * int(st)
    if off == 0 and reg.program.store is not None:
        out_id = reg.outputs[0] if reg.outputs else reg.program.store.value_id
        ov = graph.values.get(out_id)
        iv = graph.values.get(load.value_id)
        if ov is not None and iv is not None:
            off = int(ov.storage_offset) - int(iv.storage_offset)
    return off


def _extract_all_ops(
    vm: VMProgram,
    tensor_index: dict[str, int],
    shared_capacity: int,
) -> dict[str, Any]:
    """Classify, fuse (RMSNorm-into-GEMM + per-tile overlap), and deduplicate all regions."""
    pkt_by_region: dict[str, Any] = {}
    for p in vm.tpdg.packets:
        if p.region_id not in pkt_by_region:
            pkt_by_region[p.region_id] = p

    # Union-find for zero-copy view aliases (with per-value byte offset relative to root).
    parent: dict[str, str] = {}
    delta_bytes: dict[str, int] = {}

    def find(x: str) -> str:
        path: list[str] = []
        while parent.get(x, x) != x:
            path.append(x)
            x = parent[x]
        root = x
        acc = 0
        for node in reversed(path):
            acc += delta_bytes.get(node, 0)
            parent[node] = root
            delta_bytes[node] = acc
        return root

    def offset_of(x: str) -> int:
        find(x)
        return delta_bytes.get(x, 0)

    def union(child: str, src: str, byte_off: int = 0) -> None:
        rc = find(child)
        rs = find(src)
        if rc != rs:
            parent[rc] = rs
            delta_bytes[rc] = offset_of(src) + byte_off - offset_of(child)

    # First pass: resolve all zero-copy views & in-place mutations so alias classes are complete!
    storage_to_input: dict[str, str] = {}
    for inp_id in vm.tpdg.graph.inputs:
        iv = vm.tpdg.graph.values.get(inp_id)
        if iv is not None and iv.storage_relation.storage_id is not None:
            storage_to_input[iv.storage_relation.storage_id] = inp_id
    for reg in vm.tpdg.regions:
        st = reg.program.store
        if reg.program.family != "view" and st is not None and not st.owns_storage:
            sv = vm.tpdg.graph.values.get(st.value_id)
            if sv is not None:
                eb = elem_bytes(st.dtype)
                for alias_id in sv.storage_relation.aliases:
                    if alias_id in tensor_index:
                        av = vm.tpdg.graph.values.get(alias_id)
                        boff = (int(sv.storage_offset) - int(av.storage_offset)) * eb if av is not None else 0
                        union(st.value_id, alias_id, boff)
                sid = sv.storage_relation.storage_id
                if sid is not None and sid in storage_to_input:
                    inp_id = storage_to_input[sid]
                    av = vm.tpdg.graph.values.get(inp_id)
                    boff = (int(sv.storage_offset) - int(av.storage_offset)) * eb if av is not None else 0
                    union(st.value_id, inp_id, boff)
    for reg in vm.tpdg.regions:
        prog = reg.program
        if prog.family == "view" and prog.store is not None and len(prog.loads) == 1:
            out_id = reg.outputs[0] if reg.outputs else prog.store.value_id
            elem_off = _view_elem_offset(reg, vm.tpdg.graph)
            byte_off = elem_off * elem_bytes(prog.store.dtype)
            union(out_id, prog.loads[0].value_id, byte_off)

    # Identify candidate GEMM / Attention / RMSNorm regions and producer-consumer map.
    gemm_info: dict[str, dict[str, Any]] = {}
    attn_info: dict[str, dict[str, Any]] = {}
    rms_info: dict[str, dict[str, Any]] = {}
    # root value_id -> producer region_id
    root_producer: dict[str, str] = {}
    # root value_id -> list of non-view consumer region_ids
    root_consumers: dict[str, list[str]] = {}

    for reg in vm.tpdg.regions:
        prog = reg.program
        if prog.family == "view" and prog.store is not None and len(prog.loads) == 1:
            continue
        for inp in reg.inputs:
            root_consumers.setdefault(find(inp), []).append(reg.region_id)
        for out in reg.outputs:
            root_producer[find(out)] = reg.region_id
        if prog.store is not None:
            root_producer[find(prog.store.value_id)] = reg.region_id

        if prog.family == "contraction" and prog.store is not None and len(prog.store.shape) >= 2:
            rows = prod(int(d) for d in prog.store.shape[:-1])
            cols = int(prog.store.shape[-1])
            red = [int(d.size) for d in prog.iteration_domains if d.axis in prog.reduction_axes]
            k_dim = prod(red) if red else 64
            pkt = pkt_by_region.get(reg.region_id)
            if pkt is not None and rows <= 64 and cols % 64 == 0 and k_dim % 64 == 0:
                paired = pkt.kind == PacketKind.GEMM_PAIRED
                gemm_info[reg.region_id] = {
                    "reg": reg,
                    "pkt": pkt,
                    "rows": rows,
                    "cols": cols,
                    "k_dim": k_dim,
                    "paired": paired,
                    "act_root": find(prog.loads[0].value_id) if prog.loads else "",
                    "out_root": find(reg.outputs[0]) if reg.outputs else find(prog.store.value_id),
                }
        elif prog.family == "attention" and reg.semantics is not None and prog.store is not None:
            g = reg.semantics.grouping
            attn_info[reg.region_id] = {
                "reg": reg,
                "batch": g.batch,
                "q_heads": g.query_heads,
                "kv_heads": g.kv_heads,
                "head_dim": g.head_dim,
                "group": g.group_size,
                "out_root": find(prog.store.value_id),
            }
        elif prog.family == "reduction" and prog.store is not None and prog.reduction_axes:
            out_doms = [(d.axis, int(d.size)) for d in prog.iteration_domains if d.axis not in prog.reduction_axes]
            red_dom = next(d for d in prog.iteration_domains if d.axis in prog.reduction_axes)
            red_size = int(red_dom.size)
            load_map = {ld.id: ld for ld in prog.loads}
            from .cute_ir import _referenced_axes
            red_ref = _referenced_axes(prog.combine, load_map) | _referenced_axes(prog.init, load_map)
            post_doms = [(ax, sz) for ax, sz in out_doms if ax not in red_ref]
            post_count = prod(sz for _, sz in post_doms) if post_doms else 1
            m = match_rmsnorm(prog, red_size, post_count)
            if m is not None and red_size % 64 == 0:
                x_vid, w_vid, eps = m
                rms_info[reg.region_id] = {
                    "reg": reg,
                    "x_root": find(x_vid),
                    "w_vid": w_vid,
                    "out_vid": prog.store.value_id,
                    "out_root": find(prog.store.value_id),
                    "width": red_size,
                    "eps": eps,
                }

    # Persistent 3-warpgroup TMA weight ring (opt-in via MEGABAKE_RING_PAGES=8;
    # default 0 keeps block=256 and 255 regs/thread for zero register spills).
    token_tiles = {
        (ginfo["pkt"].tile_n if ginfo["pkt"].tile_n in (16, 32, 64) else 32)
        for ginfo in gemm_info.values()
    }
    ring_pages_env = int(os.environ.get("MEGABAKE_RING_PAGES", "0"))
    ring_pages = ring_pages_env if (ring_pages_env > 0 and gemm_info and len(token_tiles) == 1 and shared_capacity >= 160 * 1024) else 0
    ring_rows = next(iter(token_tiles)) if ring_pages > 0 else 32
    ring_a_bytes = ring_pages * 64 * 64 * 2

    def _gemm_shape(ginfo: dict[str, Any]) -> GemmShape:
        tt = ginfo["pkt"].tile_n if ginfo["pkt"].tile_n in (16, 32, 64) else 32
        return GemmShape(
            rows=ginfo["rows"],
            cols=ginfo["cols"],
            k_dim=ginfo["k_dim"],
            tile_m=64,
            token_tile=tt,
            tile_k=64,
            paired=ginfo["paired"],
            elem_bytes=2,
        )

    # --- Optimization A: Fused RMSNorm-into-GEMM (fold_produces -> fold_consumes) ---
    folded_rms_regions: set[str] = set()
    # region_id -> dict(role=1|2, base, width, eps, w_slot, out_slot)
    gemm_fold: dict[str, dict[str, Any]] = {}
    fold_float_cursor = 0
    for rms_rid, rinfo in rms_info.items():
        prod_rid = root_producer.get(rinfo["x_root"])
        if prod_rid not in gemm_info:
            continue
        pinfo = gemm_info[prod_rid]
        if pinfo["paired"] or pinfo["cols"] != rinfo["width"]:
            continue
        cons_rids = root_consumers.get(rinfo["out_root"], [])
        if not cons_rids:
            continue
        # Every consumer of the RMSNorm output must be a QuackGemmSm90 GEMM
        # reading it as activation, and folding must beat standalone RMSNorm on vm.tree.
        if not all(
            c in gemm_info
            and gemm_info[c]["act_root"] == rinfo["out_root"]
            and gemm_info[c]["k_dim"] == rinfo["width"]
            for c in cons_rids
        ):
            continue
        if not should_fold_rmsnorm(
            vm.tree,
            rows=pinfo["rows"],
            width=rinfo["width"],
            cons_cols=tuple(gemm_info[c]["cols"] for c in cons_rids),
        ):
            continue
        # Ensure producer isn't already folding another RMSNorm and consumers aren't already consuming one
        if prod_rid in gemm_fold or any(c in gemm_fold for c in cons_rids):
            continue
        slots = rinfo["width"] // 64
        fold_base = fold_float_cursor
        fold_float_cursor += pinfo["rows"] * slots
        folded_rms_regions.add(rms_rid)
        gemm_fold[prod_rid] = {
            "role": 1,
            "base": fold_base,
            "width": rinfo["width"],
            "eps": rinfo["eps"],
            "w_slot": tensor_index.get(rinfo["w_vid"], 0),
            "out_slot": tensor_index.get(rinfo["out_vid"], 0),
            "out_root": rinfo["out_root"],
        }
        for c in cons_rids:
            gemm_fold[c] = {
                "role": 2,
                "base": fold_base,
                "width": rinfo["width"],
                "eps": rinfo["eps"],
                "w_slot": 0,
                "out_slot": 0,
                "out_root": "",
            }

    # --- Optimization B: Cost-modeled Producer-Consumer Overlap & Stream-K/Stream-KV ---
    # Jointly prices DP vs Stream-K and tail overlap purely from vm.tree (no magic SM/shape cutoffs).
    skip_global_wait_edges: set[tuple[str, str]] = set()
    gemm_pub: dict[str, tuple[int, int]] = {}   # rid -> (pub_flag=1, pub_base_rel)
    gemm_wait: dict[str, tuple[int, int]] = {}  # rid -> (wait_flag=target+1, wait_base_rel)
    flash_pub: dict[str, int] = {}              # rid -> pub_base_rel
    gemm_rot: dict[str, int] = {}               # rid -> rot_add for producer-tail overlap
    planned_gemm_sk: dict[str, tuple[bool, int]] = {}  # rid -> (use_sk, sk_workers)
    flash_plans: dict[str, Any] = {}            # aid -> FlashDecodePlan
    pub_counter_cursor = 0

    for gid, ginfo in gemm_info.items():
        if not ginfo["paired"]:
            continue
        cons = root_consumers.get(ginfo["out_root"], [])
        if len(cons) != 1 or cons[0] not in gemm_info:
            continue
        cid = cons[0]
        cinfo = gemm_info[cid]
        if cinfo["paired"] or cinfo["act_root"] != ginfo["out_root"] or cinfo["k_dim"] != ginfo["cols"]:
            continue
        pair_plan = plan_gemm_pair(vm.tree, _gemm_shape(ginfo), _gemm_shape(cinfo), can_overlap=True)
        planned_gemm_sk[gid] = (pair_plan.prod_sk, 0)
        planned_gemm_sk[cid] = (pair_plan.cons_sk, pair_plan.cons_sk_workers)
        if pair_plan.overlap:
            tiles_m = ginfo["cols"] // 64
            pub_base_rel = pub_counter_cursor
            pub_counter_cursor += tiles_m
            gemm_pub[gid] = (1, pub_base_rel)
            gemm_wait[cid] = (2, pub_base_rel)  # target = 1 -> wait_flag = 2
            gemm_rot[cid] = pair_plan.rot_add
            skip_global_wait_edges.add((gid, cid))

    avail_flash_smem = shared_capacity - ring_a_bytes
    for aid, ainfo in attn_info.items():
        prog_a = ainfo["reg"].program
        load_map_a = {ld.id: ld for ld in prog_a.loads}
        k_ld_a = load_map_a.get("attention:k")
        cap_a = int(k_ld_a.source_shape[2]) if (k_ld_a is not None and k_ld_a.source_shape and len(k_ld_a.source_shape) >= 3) else 1024

        cons = root_consumers.get(ainfo["out_root"], [])
        cid = cons[0] if (len(cons) == 1 and cons[0] in gemm_info) else None
        cons_shape = None
        can_ov_cons = False
        if cid is not None and cid not in gemm_wait:
            cinfo = gemm_info[cid]
            if (
                not cinfo["paired"]
                and cinfo["act_root"] == ainfo["out_root"]
                and cinfo["k_dim"] == ainfo["q_heads"] * ainfo["head_dim"]
            ):
                cons_shape = _gemm_shape(cinfo)
                can_ov_cons = (
                    ainfo["head_dim"] == 64
                    and ainfo["batch"] > 1
                    and (64 % ainfo["group"] == 0)
                )

        fplan = plan_flash_decode(
            vm.tree,
            batch=ainfo["batch"],
            q_heads=ainfo["q_heads"],
            kv_heads=ainfo["kv_heads"],
            head_dim=ainfo["head_dim"],
            capacity=cap_a,
            avail_smem=avail_flash_smem,
            shared_bytes_fn=FlashDecodeSm90.shared_bytes_for,
            cons_gemm=cons_shape,
            can_overlap_consumer=can_ov_cons,
        )
        flash_plans[aid] = fplan
        if cid is not None and cons_shape is not None:
            planned_gemm_sk[cid] = (fplan.cons_sk, fplan.cons_sk_workers)
            if fplan.overlap_consumer:
                pub_base_rel = pub_counter_cursor
                pub_counter_cursor += ainfo["q_heads"]
                flash_pub[aid] = pub_base_rel
                gemm_wait[cid] = (ainfo["batch"] + 1, pub_base_rel)  # target = batch -> wait_flag = batch + 1
                gemm_rot[cid] = fplan.rot_add
                skip_global_wait_edges.add((aid, cid))

    # Optimization C: Per-tile QKV -> FlashDecode overlap (cost-modeled via vm.tree;
    # override with MEGABAKE_FLASH_QKV_COUNTED=0/1 for ablation).
    flash_qkv_wait: dict[str, tuple[int, tuple[int, int, int]]] = {}
    qkv_ov_env = os.environ.get("MEGABAKE_FLASH_QKV_COUNTED")
    if qkv_ov_env != "0":
     for aid, ainfo in attn_info.items():
        if ainfo["head_dim"] % 64 != 0:
            continue
        reg = ainfo["reg"]
        prog = reg.program
        attn = reg.semantics
        load_map = {ld.id: ld for ld in prog.loads}

        def _src_vid(key: str) -> str | None:
            if key in attn.prologues:
                for st in attn.prologues[key].stages:
                    for ld in st.program.loads:
                        if ld.id not in st.inputs and root_producer.get(find(ld.value_id)) in gemm_info:
                            return ld.value_id
            ld = load_map.get(key)
            return ld.value_id if ld is not None else None

        q_vid = _src_vid("attention:q")
        k_vid = _src_vid("attention:new_k")
        v_vid = _src_vid("attention:new_v")
        if not (q_vid and k_vid and v_vid):
            continue
        q_root, k_root, v_root = find(q_vid), find(k_vid), find(v_vid)
        if not (q_root == k_root == v_root):
            continue
        qkv_gid = root_producer.get(q_root)
        if qkv_gid not in gemm_info or qkv_gid in gemm_pub:
            continue
        qkv_info = gemm_info[qkv_gid]
        if qkv_info["paired"] or qkv_info["rows"] > 64:
            continue
        if qkv_ov_env != "1" and not should_overlap_qkv_flash(
            vm.tree, _gemm_shape(qkv_info), ainfo["batch"] * ainfo["kv_heads"]
        ):
            continue
        q_off = offset_of(q_vid) - offset_of(q_root)
        k_off = offset_of(k_vid) - offset_of(k_root)
        v_off = offset_of(v_vid) - offset_of(v_root)
        if q_off < 0 or k_off < 0 or v_off < 0 or (q_off % 128) != 0 or (k_off % 128) != 0 or (v_off % 128) != 0:
            continue
        q_t0, k_t0, v_t0 = q_off // 128, k_off // 128, v_off // 128
        hd_t = ainfo["head_dim"] // 64
        if ainfo["group"] * hd_t + 2 * hd_t > 32:
            continue
        tiles_m = qkv_info["cols"] // 64
        if max(q_t0 + ainfo["q_heads"] * hd_t, k_t0 + ainfo["kv_heads"] * hd_t, v_t0 + ainfo["kv_heads"] * hd_t) > tiles_m:
            continue
        pub_base_rel = pub_counter_cursor
        pub_counter_cursor += tiles_m
        gemm_pub[qkv_gid] = (1, pub_base_rel)
        flash_qkv_wait[aid] = (pub_base_rel, (q_t0, k_t0, v_t0))
        skip_global_wait_edges.add((qkv_gid, aid))

    # Check which GEMM variant keys need fold_role > 0 across all instances of that shape
    # (so layer 0 QKV with fold_mode=0 and layers 1..15 QKV with fold_mode=2 share ONE variant!)
    shape_fold_role: dict[tuple[Any, ...], tuple[int, int, float]] = {}
    for gid, ginfo in gemm_info.items():
        if gid not in gemm_fold:
            continue
        f = gemm_fold[gid]
        skey = (ginfo["cols"], ginfo["rows"], ginfo["k_dim"], ginfo["paired"])
        prev = shape_fold_role.get(skey)
        if prev is None:
            shape_fold_role[skey] = (f["role"], f["width"], f["eps"])
        else:
            shape_fold_role[skey] = (prev[0] | f["role"], f["width"], f["eps"])

    gemm_variants: list[dict[str, Any]] = []
    gemm_key_to_vid: dict[tuple[Any, ...], int] = {}
    gemm_rows_raw: list[list[int]] = []

    flash_variants: list[dict[str, Any]] = []
    flash_key_to_vid: dict[tuple[Any, ...], int] = {}
    flash_rows: list[tuple[int, int, int, int, int, int]] = []  # (vid, op_idx, k_slot, v_slot, pub_base_rel, qkv_wait_base_rel)

    map_variants: list[dict[str, Any]] = []
    map_key_to_vid: dict[str, int] = {}

    red_variants: list[dict[str, Any]] = []
    red_key_to_vid: dict[str, int] = {}

    op_rows_raw: list[list[int]] = []
    # region_id -> (opcode, table_idx, aux_idx)
    region_dispatch: dict[str, tuple[int, int, int]] = {}
    # Extra outputs produced by folded producer GEMMs (so _pack_cute_tapes links producer -> consumer!)
    extra_region_outputs: dict[str, tuple[str, ...]] = {}
    flash_q_bytes = 0
    flash_desc_bytes_per_layer = 256
    cta_rot = 0

    for reg in vm.tpdg.regions:
        prog = reg.program
        if prog.family == "view" and prog.store is not None and len(prog.loads) == 1:
            continue
        if reg.region_id in folded_rms_regions:
            continue

        # 1. Contraction -> QuackGemmSm90
        if reg.region_id in gemm_info:
            ginfo = gemm_info[reg.region_id]
            rows, cols, k_dim = ginfo["rows"], ginfo["cols"], ginfo["k_dim"]
            pkt = ginfo["pkt"]
            paired = ginfo["paired"]

            bias_slot = 0
            bias_features = 0
            if not paired and len(prog.loads) >= 3:
                b_ld = prog.loads[2]
                bv = vm.tpdg.graph.values.get(b_ld.value_id)
                if bv is not None and bv.shape is not None and prod(int(d) for d in bv.shape) == cols and rows > 1:
                    bias_slot = tensor_index.get(b_ld.value_id, 0)
                    bias_features = cols
            has_res = bool(pkt.epilogue_flags & EpilogueFlags.RESIDUAL_ADD) and not paired and bias_features == 0

            # Hardware-adaptive Hybrid DP + Stream-K decision from coupled/standalone
            # DeviceTree cost model (zero hardcoded SM, K, or tail-hiding cutoffs).
            rot_add = gemm_rot.get(reg.region_id, 0)
            if reg.region_id in planned_gemm_sk:
                use_sk, sk_workers = planned_gemm_sk[reg.region_id]
            else:
                use_sk, _, _ = gemm_dp_vs_stream_k(vm.tree, _gemm_shape(ginfo))
                sk_workers = 0
            token_tile = pkt.tile_n if pkt.tile_n in (16, 32, 64) else 32

            act_slot = tensor_index.get(prog.loads[0].value_id, 0) if len(prog.loads) >= 1 else 0
            w0_slot = tensor_index.get(prog.loads[1].value_id, 0) if len(prog.loads) >= 2 else 0
            w1_slot = tensor_index.get(prog.loads[2].value_id, 0) if (paired and len(prog.loads) >= 3) else 0
            res_slot = tensor_index.get(prog.loads[2].value_id, 0) if (has_res and not paired and len(prog.loads) >= 3) else bias_slot
            out_slot = tensor_index.get(reg.outputs[0], 0) if reg.outputs else 0

            skey = (cols, rows, k_dim, paired)
            v_fold_role, v_fold_width, v_fold_eps = shape_fold_role.get(skey, (0, 0, 1e-5))
            f_inst = gemm_fold.get(reg.region_id)
            f_mode = f_inst["role"] if f_inst is not None else 0
            f_base = f_inst["base"] if f_inst is not None else 0
            f_count = (f_inst["width"] // 64) if f_inst is not None else 0
            f_w_slot = f_inst["w_slot"] if f_inst is not None else 0
            f_out_slot = f_inst["out_slot"] if f_inst is not None else 0
            if f_inst is not None and f_inst["role"] == 1:
                extra_region_outputs[reg.region_id] = (f_inst["out_root"],)

            pub_flag, pub_base = gemm_pub.get(reg.region_id, (0, 0))
            wait_flag, wait_base = gemm_wait.get(reg.region_id, (0, 0))
            has_pub = pub_flag > 0
            has_wait = wait_flag > 0

            key = (token_tile, cols, rows, k_dim, paired, has_res, bias_features, use_sk, sk_workers, v_fold_role, v_fold_width, v_fold_eps, has_pub, has_wait)
            if key not in gemm_key_to_vid:
                vid = len(gemm_variants)
                gemm_key_to_vid[key] = vid
                gemm_variants.append(
                    {
                        "id": vid,
                        "symbol": f"_quack_v{vid}",
                        "token_tile": token_tile,
                        "mnk": (cols, rows, k_dim),
                        "paired": paired,
                        "has_res": has_res,
                        "bias_features": bias_features,
                        "stream_k": use_sk,
                        "sk_workers": sk_workers,
                        "fold_role": v_fold_role,
                        "fold_width": v_fold_width,
                        "fold_eps": v_fold_eps,
                        "has_pub": has_pub,
                        "has_wait": has_wait,
                    }
                )
            vid = gemm_key_to_vid[key]
            g_idx = len(gemm_rows_raw)
            # 16 columns:
            # 0:vid, 1:w0, 2:act, 3:out, 4:w1, 5:res/bias,
            # 6:f_mode, 7:f_base, 8:f_count, 9:f_w_slot, 10:f_out_slot,
            # 11:pub_flag, 12:pub_base, 13:wait_flag, 14:wait_base, 15:rot_add
            gemm_rows_raw.append([
                vid, w0_slot, act_slot, out_slot, w1_slot, res_slot,
                f_mode, f_base, f_count, f_w_slot, f_out_slot,
                pub_flag, pub_base, wait_flag, wait_base, rot_add,
            ])
            region_dispatch[reg.region_id] = (OP_GEMM, g_idx, 0)
            continue

        # 2. Attention decode -> FlashDecodeSm90
        if reg.region_id in attn_info:
            pub_heads = reg.region_id in flash_pub
            qkv_w = flash_qkv_wait.get(reg.region_id)
            qkv_wait_tiles = qkv_w[1] if qkv_w is not None else None
            qkv_wait_base_rel = qkv_w[0] if qkv_w is not None else 0
            fplan = flash_plans[reg.region_id]
            attn_key = (
                program_structural_key(prog, "flash_decode"),
                pub_heads,
                qkv_wait_tiles,
                fplan.tile_n,
                fplan.num_stages,
                fplan.max_splits,
                fplan.full_rows,
            )
            if attn_key not in flash_key_to_vid:
                vid = len(flash_variants)
                flash_key_to_vid[attn_key] = vid
                fn_name = f"_flash_fn_v{vid}"
                flash_sym = f"_flash_v{vid}"
                fn_src, meta = emit_flash_decode_fn(
                    fn_name,
                    flash_sym,
                    reg,
                    vm.num_leaves,
                    shared_capacity,
                    publish_heads=pub_heads,
                    qkv_wait_tiles=qkv_wait_tiles,
                    ring_a_bytes=ring_a_bytes,
                    flash_plan=fplan,
                    tree=vm.tree,
                )
                flash_variants.append(
                    {
                        "id": vid,
                        "fn_name": fn_name,
                        "symbol": flash_sym,
                        "source": fn_src,
                        **meta,
                    }
                )
                flash_q_bytes = max(flash_q_bytes, meta["q_buf_bytes"])
                flash_desc_bytes_per_layer = max(flash_desc_bytes_per_layer, meta["desc_bytes"])
            vid = flash_key_to_vid[attn_key]
            inputs = ordered_program_inputs(prog)
            out_slot = tensor_index.get(prog.store.value_id, 0)
            row = [vid, out_slot] + [tensor_index.get(v, 0) for v in inputs]
            op_idx = len(op_rows_raw)
            op_rows_raw.append(row)
            fv = flash_variants[vid]
            k_slot = row[fv["k_slot_col"]]
            v_slot = row[fv["v_slot_col"]]
            pub_base_rel = flash_pub.get(reg.region_id, 0)
            f_layer_idx = len(flash_rows)
            flash_rows.append((vid, op_idx, k_slot, v_slot, pub_base_rel, qkv_wait_base_rel))
            region_dispatch[reg.region_id] = (OP_FLASH, op_idx, f_layer_idx)
            continue

        # 3. Reduction -> vectorized BF16x8 RMSNorm or warp+SMEM CuTe-DSL reduction
        if prog.family == "reduction" and prog.store is not None and prog.reduction_axes:
            r_key = program_structural_key(prog, "reduction")
            if r_key not in red_key_to_vid:
                vid = len(red_variants)
                red_key_to_vid[r_key] = vid
                fn_name = f"_red_fn_v{vid}"
                fn_src, n_in = emit_reduction_fn(fn_name, prog, threads=256, ring_a_bytes=ring_a_bytes)
                red_variants.append({"id": vid, "fn_name": fn_name, "source": fn_src, "num_inputs": n_in})
            vid = red_key_to_vid[r_key]
            inputs = ordered_program_inputs(prog)
            out_slot = tensor_index.get(prog.store.value_id, 0)
            row = [vid, out_slot] + [tensor_index.get(v, 0) for v in inputs]
            op_idx = len(op_rows_raw)
            op_rows_raw.append(row)
            region_dispatch[reg.region_id] = (OP_REDUCTION, op_idx, 0)
            continue

        # 4. Generic Map / Gather / Copy
        if prog.store is not None:
            m_key = program_structural_key(prog, "map")
            if m_key not in map_key_to_vid:
                vid = len(map_variants)
                map_key_to_vid[m_key] = vid
                fn_name = f"_map_fn_v{vid}"
                fn_src, n_in = emit_map_fn(fn_name, prog, threads=256)
                map_variants.append({"id": vid, "fn_name": fn_name, "source": fn_src, "num_inputs": n_in})
            vid = map_key_to_vid[m_key]
            inputs = ordered_program_inputs(prog)
            out_slot = tensor_index.get(prog.store.value_id, 0)
            row = [vid, out_slot] + [tensor_index.get(v, 0) for v in inputs]
            op_idx = len(op_rows_raw)
            op_rows_raw.append(row)
            region_dispatch[reg.region_id] = (OP_MAP, op_idx, 0)

    gemm_rows = tuple(tuple(r) for r in gemm_rows_raw)
    op_width = max((len(r) for r in op_rows_raw), default=2)
    op_rows = tuple(tuple(r + [0] * (op_width - len(r))) for r in op_rows_raw)

    groups_map: dict[str, list[str]] = {}
    alias_byte_offsets: dict[str, int] = {}
    for v in tensor_index:
        root = find(v)
        groups_map.setdefault(root, []).append(v)
        off_b = offset_of(v)
        if off_b != 0:
            alias_byte_offsets[v] = off_b
    alias_groups = tuple(tuple(g) for g in groups_map.values() if len(g) > 1)

    return {
        "gemm_variants": gemm_variants,
        "gemm_rows": gemm_rows,
        "flash_variants": flash_variants,
        "flash_rows": tuple(flash_rows),
        "map_variants": map_variants,
        "red_variants": red_variants,
        "op_rows": op_rows,
        "op_width": op_width,
        "region_dispatch": region_dispatch,
        "extra_region_outputs": extra_region_outputs,
        "skip_global_wait_edges": skip_global_wait_edges,
        "alias_groups": alias_groups,
        "alias_byte_offsets": alias_byte_offsets,
        "alias_find": find,
        "flash_q_bytes": flash_q_bytes,
        "flash_desc_bytes": 128 + max(1, len(flash_rows)) * flash_desc_bytes_per_layer,
        "fold_float_count": max(1, fold_float_cursor),
        "pub_counter_count": max(1, pub_counter_cursor),
        "ring_pages": ring_pages,
        "ring_rows": ring_rows,
    }


def _pack_cute_tapes(
    vm: VMProgram,
    region_dispatch: dict[str, tuple[int, int, int]],
    alias_find: Any,
    extra_region_outputs: dict[str, tuple[str, ...]],
    skip_global_wait_edges: set[tuple[str, str]],
) -> tuple[list[int], list[list[int]], list[list[int]], list[list[int]]]:
    """Pack per-SM ``StaticTape`` into compact 7-column Int32 table for CuTe TD-VM.

    Counter IDs are shifted by +2 (counter 0 = TMA desc ready, counter 1 = exit reset).
    Skips global waits on edges handled by per-tile/per-head counters, and skips
    ``signal_epoch`` on ops that have zero global waiters.
    """
    workers = vm.num_leaves
    emitted_regions = [r for r in vm.tpdg.regions if r.region_id in region_dispatch]
    emitted_cids = {reg.region_id: idx + 2 for idx, reg in enumerate(emitted_regions)}

    val_to_prod: dict[str, tuple[str, int]] = {}
    reg_waits: dict[str, list[tuple[int, int]]] = {}
    waited_cids: set[int] = set()
    for reg in emitted_regions:
        waits: list[tuple[int, int]] = []
        seen_c: set[int] = set()
        for inp in reg.inputs:
            prod = val_to_prod.get(alias_find(inp))
            if prod is not None:
                prod_rid, cid = prod
                if (prod_rid, reg.region_id) in skip_global_wait_edges:
                    continue
                if cid not in seen_c:
                    seen_c.add(cid)
                    waits.append((cid, workers))
                    waited_cids.add(cid)
        my_cid = emitted_cids[reg.region_id]
        for out in reg.outputs:
            prev = val_to_prod.get(alias_find(out))
            if prev is not None and prev[1] != my_cid and prev[1] not in seen_c:
                seen_c.add(prev[1])
                waits.append((prev[1], workers))
                waited_cids.add(prev[1])
            val_to_prod[alias_find(out)] = (reg.region_id, my_cid)
        if reg.program.store is not None:
            st_root = alias_find(reg.program.store.value_id)
            prev = val_to_prod.get(st_root)
            if prev is not None and prev[1] != my_cid and prev[1] not in seen_c:
                seen_c.add(prev[1])
                waits.append((prev[1], workers))
                waited_cids.add(prev[1])
            val_to_prod[st_root] = (reg.region_id, my_cid)
        for extra_root in extra_region_outputs.get(reg.region_id, ()):
            val_to_prod[extra_root] = (reg.region_id, my_cid)
        reg_waits[reg.region_id] = waits

    # Defer dead-end side-effecting map ops (like StaticCache cumulative_length += 1)
    # to the end of the tape so they NEVER sit between FlashDecode -> O-proj and
    # force a global 60-SM barrier that blocks per-head producer-consumer overlap!
    main_regions = []
    deferred_regions = []
    for reg in emitted_regions:
        opcode, _, _ = region_dispatch[reg.region_id]
        my_cid = emitted_cids[reg.region_id]
        if opcode == OP_MAP and my_cid not in waited_cids:
            deferred_regions.append(reg)
        else:
            main_regions.append(reg)

    # Recompute waited_cids for main_regions only: deferred ops run at the very end
    # after the final layer (so their producers are already globally finished!).
    active_waited_cids: set[int] = set()
    for reg in main_regions:
        for cid, _ in reg_waits[reg.region_id]:
            active_waited_cids.add(cid)
    # Put a single barrier on the last main op before deferred_regions so all main
    # ops are guaranteed complete before deferred side-effecting ops write!
    last_main_cid = emitted_cids[main_regions[-1].region_id] if (main_regions and deferred_regions) else None
    if last_main_cid is not None:
        active_waited_cids.add(last_main_cid)

    # Precompute element counts for deferred maps so tiny <=256-elem scalar ops
    # (e.g. StaticCache counter updates) shard across SMs in 1 parallel wave!
    def _map_total_elems(reg: Any) -> int:
        n = 1
        for d in reg.program.iteration_domains:
            if d.axis not in reg.program.reduction_axes:
                n *= int(d.size)
        return n

    deferred_small = [(_map_total_elems(r) <= 256) for r in deferred_regions]

    tape_offsets: list[int] = []
    tape_data: list[list[int]] = []
    wait_data: list[list[int]] = []
    signal_data: list[list[int]] = []

    for leaf in range(workers):
        tape_offsets.append(len(tape_data))
        for reg in main_regions:
            opcode, tbl_idx, aux_idx = region_dispatch[reg.region_id]
            w_off = len(wait_data)
            waits = reg_waits[reg.region_id]
            for cid, thr in waits:
                wait_data.append([cid, thr])
            my_cid = emitted_cids[reg.region_id]
            s_off = len(signal_data)
            s_cnt = 1 if my_cid in active_waited_cids else 0
            if s_cnt:
                signal_data.append([my_cid, 1])
            tape_data.append([opcode, w_off, len(waits), s_off, s_cnt, tbl_idx, aux_idx])
        waited_main = False
        small_idx = 0
        for d_i, reg in enumerate(deferred_regions):
            opcode, tbl_idx, _ = region_dispatch[reg.region_id]
            if deferred_small[d_i]:
                owner = small_idx % workers
                small_idx += 1
                if leaf != owner:
                    continue
                aux_idx = 2  # single-CTA sharded deferred map (no body_sync)
            else:
                aux_idx = 1  # multi-CTA deferred map (no body_sync)
            w_off = len(wait_data)
            waits = [(last_main_cid, workers)] if (not waited_main and last_main_cid is not None) else []
            waited_main = True
            for cid, thr in waits:
                wait_data.append([cid, thr])
            tape_data.append([opcode, w_off, len(waits), 0, 0, tbl_idx, aux_idx])
    tape_offsets.append(len(tape_data))

    if not tape_data:
        tape_data.append([0, 0, 0, 0, 0, 0, 0])
    if not wait_data:
        wait_data.append([0, 0])
    if not signal_data:
        signal_data.append([0, 0])
    return tape_offsets, tape_data, wait_data, signal_data


def _emit_cute_td_vm_source(
    vm: VMProgram,
    ops: dict[str, Any],
    capacity: int,
) -> str:
    """Generate the single persistent CuTe-DSL TD-VM megakernel Python module."""
    workers = vm.num_leaves
    gemm_variants = ops["gemm_variants"]
    flash_variants = ops["flash_variants"]
    map_variants = ops["map_variants"]
    red_variants = ops["red_variants"]
    ring_pages = ops["ring_pages"]
    ring_rows = ops["ring_rows"]
    threads_per_block = 384 if ring_pages > 0 else 256
    sk_sem_stride = max(256, 2 * workers)
    flash_scratch_floats = (((ops["flash_q_bytes"] + 256) // 4 + 255) // 256) * 256
    sk_slot_floats = max(128 * 128 * 64, 2 * workers * 128 * 64)

    var_defs: list[str] = []
    prep_lines: list[str] = []
    desc_cases: list[str] = []
    flash_desc_cases: list[str] = []
    gemm_dispatch: list[str] = []
    ring_produce_dispatch: list[str] = []
    flash_dispatch: list[str] = []
    map_dispatch: list[str] = []
    red_dispatch: list[str] = []
    helper_fns: list[str] = []
    prep_syms: list[str] = []

    for v in gemm_variants:
        vid = v["id"]
        sym = v["symbol"]
        m, n, k = v["mnk"]
        epi_arg = ""
        c_op_arg = "None"
        bias_arg = f"    bias_features={v['bias_features']},\n" if v["bias_features"] > 0 else ""
        if v["paired"]:
            epi_arg = "    epilogues=(_silu_mul_epilogue,),\n"
        elif v["has_res"]:
            epi_arg = "    epilogues=(_residual_add_epilogue,),\n"
            c_op_arg = "0"
        fold_args = ""
        if v["fold_role"] > 0:
            fold_args = (
                f"    fold=True,\n"
                f"    fold_role={v['fold_role']},\n"
                f"    fold_width={v['fold_width']},\n"
                f"    fold_eps={v['fold_eps']!r},\n"
                f"    fold_slots={v['fold_width'] // 64},\n"
            )
        ring_args = (
            f"    ring_pages={ring_pages},\n    ring_rows={ring_rows},\n"
            if ring_pages > 0
            else ""
        )
        var_defs.append(
            f"{sym} = QuackGemmSm90(\n"
            f"    {v['token_tile']},\n"
            f"    paired={v['paired']!r},\n"
            f"{bias_arg}"
            f"{epi_arg}"
            f"    c_operand={c_op_arg},\n"
            f"    capacity={capacity},\n"
            f"    mnk={(m, n, k)!r},\n"
            f"    stream_k={v['stream_k']!r},\n"
            f"    sk_workers={v['sk_workers']},\n"
            f"{ring_args}"
            f"{fold_args}"
            f")"
        )
        prep_syms.append(f"_prep_g{vid}")
        prep_lines.append(f"    _prep_g{vid} = {sym}.prepare(a_dummy, b_dummy, c_dummy, max_active_clusters)")
        kw_extra = ""
        if v["paired"]:
            kw_extra = ", a2_address=addrs[gemm_table[g, 4]]"
        elif v["has_res"]:
            kw_extra = ", epilogue_c_address=addrs[gemm_table[g, 5]]"
        prefix = "if" if vid == 0 else "elif"
        desc_cases.append(
            f"            {prefix} vid == Int32({vid}):\n"
            f"                build_quack_table_descriptors(\n"
            f"                    _prep_g{vid}, descriptors, g,\n"
            f"                    addrs[gemm_table[g, 1]], addrs[gemm_table[g, 2]], addrs[gemm_table[g, 3]],\n"
            f"                    {(m, n, k)!r}{kw_extra},\n"
            f"                )"
        )
        run_extra = ""
        if v["paired"]:
            run_extra += ", epilogue_state=_paired_epi_state"
        elif v["has_res"]:
            run_extra += ", c_address=addrs[gemm_table[g, 5]], epilogue_state=_res_epi_state"
        elif v["bias_features"] > 0:
            run_extra += ", bias_address=addrs[gemm_table[g, 5]]"
        if v["stream_k"]:
            run_extra += (
                f", split_state=(scratch_f32, counters, "
                f"Int32({flash_scratch_floats}) + (g & Int32(1)) * Int32({sk_slot_floats}), "
                f"Int32(sk_sem_base) + g * Int32({sk_sem_stride}))"
            )
        if v["has_pub"]:
            run_extra += ", publish=(counters, gemm_table[g, 11], pub_sem_base + gemm_table[g, 12])"
        if v["has_wait"]:
            run_extra += ", wait=(counters, gemm_table[g, 13], pub_sem_base + gemm_table[g, 14])"
        if v["fold_role"] > 0:
            run_extra += (
                ", fold_state=lambda: ("
                "gemm_table[g, 6], fold_f32, gemm_table[g, 7], gemm_table[g, 8], "
                "addrs[gemm_table[g, 9]], addrs[gemm_table[g, 10]]"
                ")"
            )
        gemm_dispatch.append(
            f"            {prefix} vid == Int32({vid}):\n"
            f"                {sym}.run_table(_prep_g{vid}, storage, table_descriptors(descriptors, g), (block + gemm_table[g, 15]) % workers{run_extra}, caller_syncs=True)"
        )
        ring_produce_dispatch.append(
            f"                    {prefix} pvid == Int32({vid}):\n"
            f"                        page, lap = {sym}.produce_table(_prep_g{vid}, storage, table_descriptors(descriptors, pg), (block + gemm_table[pg, 15]) % workers, page, lap)"
        )

    for v in flash_variants:
        vid = v["id"]
        sym = v["symbol"]
        var_defs.append(
            f"{sym} = FlashDecodeSm90(\n"
            f"    batch={v['batch']},\n"
            f"    query_heads={v['query_heads']},\n"
            f"    kv_heads={v['kv_heads']},\n"
            f"    capacity={v['capacity']},\n"
            f"    head_dim={v['head_dim']},\n"
            f"    tile_n={v['tile_n']},\n"
            f"    num_stages={v['num_stages']},\n"
            f"    softmax_scale={v['softmax_scale']!r},\n"
            f"    max_splits={v['max_splits']},\n"
            f"    full_rows={v['full_rows']},\n"
            f"    head_major={v['head_major']!r},\n"
            f")"
        )
        prep_syms.append(f"_prep_f{vid}")
        prep_lines.append(f"    _prep_f{vid} = {sym}.prepare(a_dummy.iterator.toint())")
        helper_fns.append(v["source"])
        prefix = "if" if vid == 0 else "elif"
        flash_desc_cases.append(
            f"            {prefix} fvid == Int32({vid}):\n"
            f"                {sym}.phase_descriptors(_prep_f{vid}, addrs[flash_table[f, 2]], addrs[flash_table[f, 3]], flash_descs.iterator.toint(), f)"
        )
        flash_dispatch.append(
            f"            {prefix} vid == Int32({vid}):\n"
            f"                {v['fn_name']}(addrs, op_table, g, storage, scratch_f32, flash_descs, aux, counters, flash_sem_base + aux * Int32(64), pub_sem_base + flash_table[aux, 4], pub_sem_base + flash_table[aux, 5], _prep_f{vid}, block, thread, workers)"
        )

    for v in map_variants:
        vid = v["id"]
        helper_fns.append(v["source"])
        prefix = "if" if vid == 0 else "elif"
        map_dispatch.append(
            f"            {prefix} vid == Int32({vid}):\n"
            f"                if aux == Int32(2):\n"
            f"                    {v['fn_name']}(addrs, op_table, g, Int32(0), thread, Int32(1))\n"
            f"                else:\n"
            f"                    {v['fn_name']}(addrs, op_table, g, block, thread, workers)"
        )

    for v in red_variants:
        vid = v["id"]
        helper_fns.append(v["source"])
        prefix = "if" if vid == 0 else "elif"
        red_dispatch.append(
            f"            {prefix} vid == Int32({vid}):\n"
            f"                {v['fn_name']}(addrs, op_table, g, storage, block, thread, workers)"
        )

    var_defs_src = "\n".join(var_defs) if var_defs else "# no variants"
    helpers_src = "\n\n".join(helper_fns) if helper_fns else "# no generic helper fns"
    prep_src = "\n".join(prep_lines) if prep_lines else "    pass"
    desc_src = "\n".join("    " + ln for ln in "\n".join(desc_cases).splitlines()) if desc_cases else "                pass"
    flash_desc_src = "\n".join("    " + ln for ln in "\n".join(flash_desc_cases).splitlines()) if flash_desc_cases else "                pass"
    gemm_disp_src = "\n".join(gemm_dispatch) if gemm_dispatch else "            pass"
    ring_prod_src = "\n".join(ring_produce_dispatch) if ring_produce_dispatch else "                pass"
    flash_disp_src = "\n".join(flash_dispatch) if flash_dispatch else "            pass"
    map_disp_src = "\n".join(map_dispatch) if map_dispatch else "            pass"
    red_disp_src = "\n".join(red_dispatch) if red_dispatch else "            pass"
    prep_args = (", " + ", ".join(prep_syms)) if prep_syms else ""

    fa4_import = (
        "from megabake.bodies.cuda.fa4_kernel import FlashDecodeSm90\n"
        if flash_variants
        else ""
    )
    ring_import = ", quack_ring_init" if ring_pages > 0 else ""

    return f'''"""Generated MegaBake v2 (TD-VM) single persistent CuTe-DSL megakernel."""
from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Float32, Float16, BFloat16, Boolean, Uint8
from cutlass.cute.nvgpu import cpasync

from megabake.bodies.cuda.cute_ops import (
    body_sync,
    globaltimer_ns,
    nanosleep,
    signal_epoch,
    table_descriptors,
    wait_epoch,
)
from megabake.bodies.cuda.quack_kernel import (
    QuackGemmSm90,
    build_quack_table_descriptors,
    quack_shared_storage{ring_import},
)
{fa4_import}

@cute.jit
def _residual_add_epilogue(acc0, acc1, token, feature, tensors):
    return acc0 + tensors[0][token, feature].to(Float32)


@cute.jit
def _silu_mul_epilogue(acc0, acc1, token, feature, tensors):
    return (acc0 / (Float32(1.0) + cute.math.exp(-acc0, fastmath=True))) * acc1


def _res_epi_state():
    return (Int32(1), ((Int32(0),),))


def _paired_epi_state():
    return (Int32(1), ((),))


QuackSharedStorage = quack_shared_storage({capacity}, {ring_pages})
{var_defs_src}


{helpers_src}


@cute.kernel
def megabake_cute_td_vm_kernel(
    tape_offsets: cute.Tensor,
    tape_data: cute.Tensor,
    wait_data: cute.Tensor,
    signal_data: cute.Tensor,
    gemm_table: cute.Tensor,
    flash_table: cute.Tensor,
    op_table: cute.Tensor,
    addrs: cute.Tensor,
    descriptors: cute.Tensor,
    flash_descs: cute.Tensor,
    scratch_f32: cute.Tensor,
    fold_f32: cute.Tensor,
    counters: cute.Tensor,
    prof_ns: cute.Tensor,
    num_gemms: Int32,
    num_flashes: Int32,
    num_counters: Int32,
    sk_sem_base: Int32,
    flash_sem_base: Int32,
    pub_sem_base: Int32,
    tma_dirty: Int32{prep_args},
):
    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(QuackSharedStorage)
    _, _, block = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    warp = cute.arch.make_warp_uniform(thread // Int32(32))
    workers = Int32({workers})

    # Persistent 3-warpgroup TMA weight ring: warpgroup 2 (warp 8) streams all GEMM weights
    # continuously across phases while warpgroups 0-1 (threads 0..255) run the StaticTape!
    if cutlass.const_expr({1 if ring_pages > 0 else 0}):
        if warp >= Int32(8):
            cute.arch.setmaxregister_decrease(64)
            if warp == Int32(8):
                cute.arch.barrier(barrier_id=9, number_of_threads=288)
                page = Int32(0)
                lap = Int32(0)
                pg = Int32(0)
                while pg < num_gemms:
                    pvid = gemm_table[pg, 0]
{ring_prod_src}
                    pg = pg + Int32(1)
        else:
            cute.arch.setmaxregister_increase(216)
            _run_body(
                storage, block, thread, warp, workers,
                tape_offsets, tape_data, wait_data, signal_data,
                gemm_table, flash_table, op_table, addrs,
                descriptors, flash_descs, scratch_f32, fold_f32,
                counters, prof_ns, num_gemms, num_flashes, num_counters,
                sk_sem_base, flash_sem_base, pub_sem_base, tma_dirty{prep_args},
            )
    else:
        _run_body(
            storage, block, thread, warp, workers,
            tape_offsets, tape_data, wait_data, signal_data,
            gemm_table, flash_table, op_table, addrs,
            descriptors, flash_descs, scratch_f32, fold_f32,
            counters, prof_ns, num_gemms, num_flashes, num_counters,
            sk_sem_base, flash_sem_base, pub_sem_base, tma_dirty{prep_args},
        )


@cute.jit
def _run_body(
    storage,
    block: Int32,
    thread: Int32,
    warp: Int32,
    workers: Int32,
    tape_offsets: cute.Tensor,
    tape_data: cute.Tensor,
    wait_data: cute.Tensor,
    signal_data: cute.Tensor,
    gemm_table: cute.Tensor,
    flash_table: cute.Tensor,
    op_table: cute.Tensor,
    addrs: cute.Tensor,
    descriptors: cute.Tensor,
    flash_descs: cute.Tensor,
    scratch_f32: cute.Tensor,
    fold_f32: cute.Tensor,
    counters: cute.Tensor,
    prof_ns: cute.Tensor,
    num_gemms: Int32,
    num_flashes: Int32,
    num_counters: Int32,
    sk_sem_base: Int32,
    flash_sem_base: Int32,
    pub_sem_base: Int32,
    tma_dirty: Int32{prep_args},
):
    # 1. Build ALL GEMM + FlashDecode TMA descriptors only when pointers changed (tma_dirty != 0).
    if cutlass.const_expr({1 if ring_pages > 0 else 0}):
        if thread == Int32(0):
            quack_ring_init(storage, {ring_pages})
    if tma_dirty != Int32(0):
        if warp == Int32(0):
            g = block
            while g < num_gemms:
                vid = gemm_table[g, 0]
{desc_src}
                g = g + workers
            f = block
            while f < num_flashes:
                fvid = flash_table[f, 0]
{flash_desc_src}
                f = f + workers
            cpasync.fence_tma_desc_release()
        body_sync()
        signal_epoch(counters, Int32(0), Int32(1), thread)
        wait_epoch(counters, Int32(0), workers, thread)
    else:
        if cutlass.const_expr({1 if ring_pages > 0 else 0}):
            body_sync()

    if cutlass.const_expr({1 if ring_pages > 0 else 0}):
        cute.arch.barrier_arrive(barrier_id=9, number_of_threads=288)

    # 2. Execute this SM's static instruction tape (StaticTape[block]).
    pc = tape_offsets[block]
    pc_end = tape_offsets[block + Int32(1)]
    while pc < pc_end:
        op = tape_data[pc, 0]
        w_off = tape_data[pc, 1]
        w_cnt = tape_data[pc, 2]
        s_off = tape_data[pc, 3]
        s_cnt = tape_data[pc, 4]
        g = tape_data[pc, 5]
        aux = tape_data[pc, 6]
        if cutlass.const_expr({1 if os.environ.get("MEGABAKE_PHASE_PROFILE") == "1" else 0}):
            if block == Int32(0) and thread == Int32(0):
                prof_ns[pc * Int32(3)] = globaltimer_ns()

        wi = Int32(0)
        while wi < w_cnt:
            wait_epoch(counters, wait_data[w_off + wi, 0], wait_data[w_off + wi, 1], thread)
            wi = wi + Int32(1)
        if cutlass.const_expr({1 if os.environ.get("MEGABAKE_PHASE_PROFILE") == "1" else 0}):
            if block == Int32(0) and thread == Int32(0):
                prof_ns[pc * Int32(3) + Int32(1)] = globaltimer_ns()

        if op == Int32(1):
            vid = gemm_table[g, 0]
{gemm_disp_src}
            if s_cnt == Int32(0):
                body_sync()
        elif op == Int32(2):
            vid = op_table[g, 0]
{flash_disp_src}
        elif op == Int32(3):
            vid = op_table[g, 0]
{map_disp_src}
            if s_cnt == Int32(0) and aux == Int32(0):
                body_sync()
        elif op == Int32(4):
            vid = op_table[g, 0]
{red_disp_src}

        si = Int32(0)
        while si < s_cnt:
            signal_epoch(counters, signal_data[s_off + si, 0], signal_data[s_off + si, 1], thread)
            si = si + Int32(1)
        if cutlass.const_expr({1 if os.environ.get("MEGABAKE_PHASE_PROFILE") == "1" else 0}):
            if block == Int32(0) and thread == Int32(0):
                prof_ns[pc * Int32(3) + Int32(2)] = globaltimer_ns()
        pc = pc + Int32(1)

    # 3. In-kernel counter reset so kernels_per_call == 1.0
    signal_epoch(counters, Int32(1), Int32(1), thread)
    wait_epoch(counters, Int32(1), workers, thread)
    if block == Int32(0):
        ci = thread
        while ci < num_counters:
            counters[ci] = Int32(0)
            ci = ci + Int32(256)


@cute.jit
def launch(
    tape_offsets: cute.Tensor,
    tape_data: cute.Tensor,
    wait_data: cute.Tensor,
    signal_data: cute.Tensor,
    gemm_table: cute.Tensor,
    flash_table: cute.Tensor,
    op_table: cute.Tensor,
    addrs: cute.Tensor,
    descriptors: cute.Tensor,
    flash_descs: cute.Tensor,
    scratch_f32: cute.Tensor,
    fold_f32: cute.Tensor,
    counters: cute.Tensor,
    prof_ns: cute.Tensor,
    a_dummy: cute.Tensor,
    b_dummy: cute.Tensor,
    c_dummy: cute.Tensor,
    num_gemms: Int32,
    num_flashes: Int32,
    num_counters: Int32,
    sk_sem_base: Int32,
    flash_sem_base: Int32,
    pub_sem_base: Int32,
    tma_dirty: Int32,
    max_active_clusters: cutlass.Constexpr,
    stream: cuda_drv.CUstream,
):
{prep_src}
    megabake_cute_td_vm_kernel(
        tape_offsets,
        tape_data,
        wait_data,
        signal_data,
        gemm_table,
        flash_table,
        op_table,
        addrs,
        descriptors,
        flash_descs,
        scratch_f32,
        fold_f32,
        counters,
        prof_ns,
        num_gemms,
        num_flashes,
        num_counters,
        sk_sem_base,
        flash_sem_base,
        pub_sem_base,
        tma_dirty{prep_args},
    ).launch(
        grid=(1, 1, {workers}),
        block=({threads_per_block}, 1, 1),
        cluster=(1, 1, 1),
        smem=QuackSharedStorage.size_in_bytes(),
        stream=stream,
    )
'''


def compile_cute_td_vm(
    vm: VMProgram,
    device: torch.device,
    *,
    output_dir: Path | None = None,
) -> tuple[EmittedCuteVM, "CuteVMSession"]:
    """Emit, import, and CuTe-DSL JIT-compile a ``VMProgram`` into a single Hopper megakernel."""
    tensor_order = tuple(vm.tpdg.graph.values.keys())
    tensor_index = {name: i for i, name in enumerate(tensor_order)}
    # Derive SMEM budget directly from DeviceTree leaf capacity (leaving 16 KiB headroom
    # for mbarriers/headers/runtime reserve, rounded to 1 KiB, without 16 KiB page truncation).
    leaf_usable = ((max(64 * 1024, int(vm.tree.leaf.capacity_bytes) - 16 * 1024)) // 1024) * 1024
    capacity = min(216 * 1024, leaf_usable)

    ops = _extract_all_ops(vm, tensor_index, capacity)
    tape_offsets, tape_data, wait_data, signal_data = _pack_cute_tapes(
        vm,
        ops["region_dispatch"],
        ops["alias_find"],
        ops["extra_region_outputs"],
        ops["skip_global_wait_edges"],
    )
    source = _emit_cute_td_vm_source(vm, ops, capacity)

    out_dir = output_dir or (Path(tempfile.gettempdir()) / "megabake_cute_td_vm")
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    src_path = out_dir / f"cute_td_vm_{digest}.py"
    src_path.write_text(source)

    mod_name = f"_megabake_cute_td_vm_{digest}"
    spec = importlib.util.spec_from_file_location(mod_name, src_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)

    emitted = EmittedCuteVM(
        source=source,
        source_path=src_path,
        num_leaves=vm.num_leaves,
        threads_per_block=256,
        shared_bytes=mod.QuackSharedStorage.size_in_bytes(),
        gemm_variant_count=len(ops["gemm_variants"]),
        gemm_count=len(ops["gemm_rows"]),
        flash_count=len(ops["flash_rows"]),
        map_count=sum(1 for op, _, _ in ops["region_dispatch"].values() if op == OP_MAP),
        reduction_count=sum(1 for op, _, _ in ops["region_dispatch"].values() if op == OP_REDUCTION),
        local_bytes=0,
        tensor_order=tensor_order,
        gemm_rows=ops["gemm_rows"],
        flash_rows=ops["flash_rows"],
        op_rows=ops["op_rows"],
        op_table_width=ops["op_width"],
        tape_offsets=tape_offsets,
        tape_data=tape_data,
        wait_data=wait_data,
        signal_data=signal_data,
        alias_groups=ops["alias_groups"],
        alias_byte_offsets=ops["alias_byte_offsets"],
        flash_q_bytes=ops["flash_q_bytes"],
        flash_desc_bytes=ops["flash_desc_bytes"],
        fold_float_count=ops["fold_float_count"],
        pub_counter_count=ops["pub_counter_count"],
    )
    session = CuteVMSession(vm, emitted, mod, device)
    return emitted, session


class CuteVMSession:
    """Single-launch CuTe-DSL Hopper TD-VM session (``kernels_per_call == 1.0``)."""

    def __init__(self, vm: VMProgram, emitted: EmittedCuteVM, mod: Any, device: torch.device):
        self.vm = vm
        self.emitted = emitted
        self.device = device
        self._group_of: dict[str, tuple[str, ...]] = {}
        for grp in emitted.alias_groups:
            for member in grp:
                self._group_of[member] = grp

        self.tape_offsets = torch.tensor(emitted.tape_offsets, dtype=torch.int32, device=device)
        self.tape_data = torch.tensor(emitted.tape_data, dtype=torch.int32, device=device)
        self.wait_data = torch.tensor(emitted.wait_data, dtype=torch.int32, device=device)
        self.signal_data = torch.tensor(emitted.signal_data, dtype=torch.int32, device=device)
        self.gemm_table = torch.tensor(
            emitted.gemm_rows if emitted.gemm_rows else (tuple([0] * 16),),
            dtype=torch.int32,
            device=device,
        )
        self.flash_table = torch.tensor(
            emitted.flash_rows if emitted.flash_rows else ((0, 0, 0, 0, 0, 0),),
            dtype=torch.int32,
            device=device,
        )
        self.op_table = torch.tensor(
            emitted.op_rows if emitted.op_rows else (tuple([0] * emitted.op_table_width),),
            dtype=torch.int32,
            device=device,
        )
        num_slots = max(1, len(emitted.tensor_order))
        self.addrs = torch.zeros(num_slots, dtype=torch.int64, device=device)
        self._pinned_addrs = torch.zeros(num_slots, dtype=torch.int64, pin_memory=True)
        self._addrs_initialized = False

        num_gemms = max(1, emitted.gemm_count)
        num_flashes = max(1, emitted.flash_count)
        self.descriptors = torch.zeros(
            num_gemms * TABLE_DESCRIPTORS_PER_GEMM * 16, dtype=torch.int64, device=device
        )
        self.flash_descs = torch.zeros(
            max(16, (emitted.flash_desc_bytes + 7) // 8), dtype=torch.int64, device=device
        )
        self.workspace = torch.empty(max(256, vm.workspace.total_bytes), dtype=torch.uint8, device=device)
        flash_scratch_floats = (((emitted.flash_q_bytes + 256) // 4 + 255) // 256) * 256
        sk_slot_floats = max(128 * 128 * 64, 2 * vm.num_leaves * 128 * 64)
        scratch_floats = max(
            1,
            vm.workspace.scratch_float_elements,
            flash_scratch_floats + 2 * sk_slot_floats,
        )
        self.scratch_f32 = torch.zeros(scratch_floats, dtype=torch.float32, device=device)
        self.fold_f32 = torch.zeros(max(1, emitted.fold_float_count), dtype=torch.float32, device=device)
        sk_sem_stride = max(256, 2 * vm.num_leaves)
        sk_sem_base = len(emitted.tape_data) + 4
        flash_sem_base = sk_sem_base + num_gemms * sk_sem_stride
        pub_sem_base = flash_sem_base + num_flashes * 64
        total_counters = pub_sem_base + max(1, emitted.pub_counter_count)
        self.counters = torch.zeros(total_counters, dtype=torch.int32, device=device)
        self.prof_ns = torch.zeros(
            max(3, (emitted.tape_offsets[1] if len(emitted.tape_offsets) > 1 else 1) * 3),
            dtype=torch.int64,
            device=device,
        )

        self._ext_input_ids = tuple(vm.tpdg.graph.inputs)
        self._ext_output_ids = tuple(vm.tpdg.graph.outputs)
        self._last_in_ptrs: list[int] = [0] * len(self._ext_input_ids)
        self._last_out_ptrs: list[int] = [0] * len(self._ext_output_ids)

        in_set = set(self._ext_input_ids)
        out_set = set(self._ext_output_ids)
        self._input_slot_map: list[list[tuple[int, int]]] = [[] for _ in self._ext_input_ids]
        self._output_slot_map: list[list[tuple[int, int]]] = [[] for _ in self._ext_output_ids]
        in_pos = {vid: i for i, vid in enumerate(self._ext_input_ids)}
        out_pos = {vid: i for i, vid in enumerate(self._ext_output_ids)}
        ws_base = int(self.workspace.data_ptr())
        for slot_idx, name in enumerate(emitted.tensor_order):
            grp = self._group_of.get(name, (name,))
            my_off = emitted.alias_byte_offsets.get(name, 0)
            matched = False
            for m in grp:
                if m in in_set:
                    m_off = emitted.alias_byte_offsets.get(m, 0)
                    self._input_slot_map[in_pos[m]].append((slot_idx, my_off - m_off))
                    matched = True
                    break
            if matched:
                continue
            for m in grp:
                if m in out_set:
                    m_off = emitted.alias_byte_offsets.get(m, 0)
                    self._output_slot_map[out_pos[m]].append((slot_idx, my_off - m_off))
                    matched = True
                    break
            if matched:
                continue
            for m in grp:
                if m in vm.workspace.slices:
                    m_off = emitted.alias_byte_offsets.get(m, 0)
                    self._pinned_addrs[slot_idx] = ws_base + vm.workspace.slices[m].offset_bytes + (my_off - m_off)
                    break

        self._used_slots: set[int] = set()
        tma_slots: set[int] = set()
        for row in emitted.gemm_rows:
            for col in row[1:4]:
                self._used_slots.add(col)
                tma_slots.add(col)
            if row[4] > 0:
                tma_slots.add(row[4])
            if row[5] > 0:
                tma_slots.add(row[5])
            if row[6] == 1:
                self._used_slots.add(row[9])
                self._used_slots.add(row[10])
        for row in emitted.flash_rows:
            tma_slots.add(row[2])
            tma_slots.add(row[3])
        for row in emitted.op_rows:
            for col in row[1:]:
                if col > 0:
                    self._used_slots.add(col)
        self._in_touches_tma = [
            any(slot in tma_slots for slot, _ in slots) for slots in self._input_slot_map
        ]
        self._desc_cache: dict[int, tuple[torch.Tensor, torch.Tensor, tuple[Any, ...]]] = {}

        self._a_dummy = torch.zeros((64, 64, 1), dtype=torch.bfloat16, device=device)
        self._b_dummy = torch.zeros((64, 64, 1), dtype=torch.bfloat16, device=device)
        self._c_dummy = torch.zeros((64, 64, 1), dtype=torch.bfloat16, device=device)

        import cuda.bindings.driver as cuda_drv

        self._cuda_drv = cuda_drv
        self._dl_args = (
            from_dlpack(self.tape_offsets),
            from_dlpack(self.tape_data),
            from_dlpack(self.wait_data),
            from_dlpack(self.signal_data),
            from_dlpack(self.gemm_table),
            from_dlpack(self.flash_table),
            from_dlpack(self.op_table),
            from_dlpack(self.addrs),
            from_dlpack(self.descriptors),
            from_dlpack(self.flash_descs),
            from_dlpack(self.scratch_f32),
            from_dlpack(self.fold_f32),
            from_dlpack(self.counters),
            from_dlpack(self.prof_ns),
            from_dlpack(self._a_dummy),
            from_dlpack(self._b_dummy),
            from_dlpack(self._c_dummy),
            cutlass.Int32(emitted.gemm_count),
            cutlass.Int32(emitted.flash_count),
            cutlass.Int32(total_counters),
            cutlass.Int32(sk_sem_base),
            cutlass.Int32(flash_sem_base),
            cutlass.Int32(pub_sem_base),
            cutlass.Int32(1),
        )
        stream = cuda_drv.CUstream(torch.cuda.current_stream(device).cuda_stream)
        self._compiled = cute.compile(
            mod.launch,
            *self._dl_args,
            vm.num_leaves,
            stream,
        )
        self._i32_0 = cutlass.Int32(0)
        self._i32_1 = cutlass.Int32(1)
        CuteVMSession._last_session = self

    def run_fast(self, args: tuple[Any, ...], outputs: tuple[torch.Tensor, ...]) -> None:
        """Zero-allocation steady-state launch path with cached per-output TMA descriptors."""
        dirty = not self._addrs_initialized
        tma_in_changed = not self._addrs_initialized
        pinned = self._pinned_addrs
        last_in = self._last_in_ptrs
        in_map = self._input_slot_map
        in_tma = self._in_touches_tma
        for i, arg in enumerate(args):
            if i >= len(last_in):
                break
            if isinstance(arg, torch.Tensor):
                ptr = arg.data_ptr()
                if ptr != last_in[i]:
                    last_in[i] = ptr
                    for slot, delta in in_map[i]:
                        pinned[slot] = ptr + delta
                    dirty = True
                    if in_tma[i]:
                        tma_in_changed = True
        last_out = self._last_out_ptrs
        out_map = self._output_slot_map
        for i, out in enumerate(outputs):
            ptr = out.data_ptr()
            if ptr != last_out[i]:
                last_out[i] = ptr
                for slot, delta in out_map[i]:
                    pinned[slot] = ptr + delta
                dirty = True
        if dirty:
            if not self._addrs_initialized:
                for slot in self._used_slots:
                    if int(pinned[slot]) == 0:
                        raise RuntimeError(
                            f"CuteVMSession: unresolved NULL pointer for slot {slot} "
                            f"({self.emitted.tensor_order[slot]!r})"
                        )
                self._addrs_initialized = True
            self.addrs.copy_(pinned, non_blocking=True)

        if tma_in_changed:
            self._desc_cache.clear()
        out_key = outputs[0].data_ptr() if len(outputs) == 1 else hash(tuple(o.data_ptr() for o in outputs))
        cached_desc = self._desc_cache.get(out_key)
        stream = self._cuda_drv.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        if cached_desc is not None:
            self._compiled(*cached_desc[2], stream)
            return

        if len(self._desc_cache) == 0:
            d_buf, f_buf = self.descriptors, self.flash_descs
            dl_d, dl_f = self._dl_args[8], self._dl_args[9]
        elif len(self._desc_cache) < 4:
            d_buf = torch.zeros_like(self.descriptors)
            f_buf = torch.zeros_like(self.flash_descs)
            dl_d, dl_f = from_dlpack(d_buf), from_dlpack(f_buf)
        else:
            d_buf, f_buf = self.descriptors, self.flash_descs
            dl_d, dl_f = self._dl_args[8], self._dl_args[9]
        dl_args_1 = self._dl_args[:8] + (dl_d, dl_f) + self._dl_args[10:-1] + (self._i32_1,)
        if len(self._desc_cache) < 4:
            dl_args_0 = self._dl_args[:8] + (dl_d, dl_f) + self._dl_args[10:-1] + (self._i32_0,)
            self._desc_cache[out_key] = (d_buf, f_buf, dl_args_0)
        self._compiled(*dl_args_1, stream)

    def run(self, input_tensors: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]) -> None:
        args = tuple(input_tensors.get(vid) for vid in self._ext_input_ids)
        outs = tuple(outputs[vid] for vid in self._ext_output_ids)
        self.run_fast(args, outs)
