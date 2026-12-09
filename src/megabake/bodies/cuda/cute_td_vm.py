"""CuTe-DSL TD-VM single-persistent-kernel emitter & runtime for Hopper (sm_90a).

Drives upstream ``quack`` (``QuackGemmSm90`` TMA + WGMMA + Stream-K), upstream
``flash-attn-4`` (``FlashDecodeSm90``), and Algebraic-IR-compiled CuTe-DSL
map/gather/reduction microkernels directly from MegaBake v2's hardware-agnostic
``VMProgram`` inside a single ``@cute.kernel`` (``kernels_per_call = 1.0``).
"""

from __future__ import annotations

import hashlib
import importlib.util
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

from ...ir import AxisAffine
from ...packet_graph import EpilogueFlags, PacketKind
from ...vm_program import VMProgram
from .cute_ir import (
    elem_bytes,
    emit_flash_decode_fn,
    emit_map_fn,
    emit_reduction_fn,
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
    """Classify and deduplicate every non-zero-copy region in ``vm.tpdg.regions``."""
    # First pass: collect values used as GEMM weights so 2D weight transposes stay zero-copy.
    gemm_weight_values: set[str] = set()
    pkt_by_region: dict[str, Any] = {}
    for p in vm.tpdg.packets:
        if p.region_id not in pkt_by_region:
            pkt_by_region[p.region_id] = p

    for reg in vm.tpdg.regions:
        prog = reg.program
        if prog.family != "contraction" or prog.store is None or len(prog.store.shape) < 2:
            continue
        rows = prod(int(d) for d in prog.store.shape[:-1])
        cols = int(prog.store.shape[-1])
        red = [int(d.size) for d in prog.iteration_domains if d.axis in prog.reduction_axes]
        k_dim = prod(red) if red else 64
        if rows <= 64 and cols % 64 == 0 and k_dim % 64 == 0:
            pkt = pkt_by_region.get(reg.region_id)
            paired = pkt is not None and pkt.kind == PacketKind.GEMM_PAIRED
            if len(prog.loads) >= 2:
                gemm_weight_values.add(prog.loads[1].value_id)
            if paired and len(prog.loads) >= 3:
                gemm_weight_values.add(prog.loads[2].value_id)

    # Union-find for zero-copy view aliases (with per-value byte offset relative to root).
    parent: dict[str, str] = {}
    # delta_bytes[x] = byte offset of x relative to parent[x]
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
            # child_ptr = src_ptr + byte_off => rc_ptr + offset_of(child) = rs_ptr + offset_of(src) + byte_off
            parent[rc] = rs
            delta_bytes[rc] = offset_of(src) + byte_off - offset_of(child)

    # Map storage_id -> input value_id so in-place mutations (copy_, scatter) resolve
    # directly to the mutated input buffer's pointer.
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

    gemm_variants: list[dict[str, Any]] = []
    gemm_key_to_vid: dict[tuple[Any, ...], int] = {}
    gemm_rows: list[tuple[int, ...]] = []

    flash_variants: list[dict[str, Any]] = []
    flash_key_to_vid: dict[str, int] = {}

    map_variants: list[dict[str, Any]] = []
    map_key_to_vid: dict[str, int] = {}

    red_variants: list[dict[str, Any]] = []
    red_key_to_vid: dict[str, int] = {}

    op_rows_raw: list[list[int]] = []
    # region_id -> (opcode, table_idx)
    region_dispatch: dict[str, tuple[int, int]] = {}
    flash_q_bytes = 0
    flash_desc_bytes = 0

    for reg in vm.tpdg.regions:
        prog = reg.program
        if prog.family == "view" and prog.store is not None and len(prog.loads) == 1:
            out_id = reg.outputs[0] if reg.outputs else prog.store.value_id
            elem_off = _view_elem_offset(reg, vm.tpdg.graph)
            byte_off = elem_off * elem_bytes(prog.store.dtype)
            union(out_id, prog.loads[0].value_id, byte_off)
            continue

        # 1. Contraction -> QuackGemmSm90
        if prog.family == "contraction" and prog.store is not None and len(prog.store.shape) >= 2:
            rows = prod(int(d) for d in prog.store.shape[:-1])
            cols = int(prog.store.shape[-1])
            red = [int(d.size) for d in prog.iteration_domains if d.axis in prog.reduction_axes]
            k_dim = prod(red) if red else 64
            pkt = pkt_by_region.get(reg.region_id)
            if pkt is not None and rows <= 64 and cols % 64 == 0 and k_dim % 64 == 0:
                paired = pkt.kind == PacketKind.GEMM_PAIRED
                has_res = bool(pkt.epilogue_flags & EpilogueFlags.RESIDUAL_ADD)
                use_sk = (
                    bool(pkt.epilogue_flags & EpilogueFlags.STREAM_K_REDUCE)
                    and not paired
                    and k_dim >= 4096
                    and (cols // 64) < vm.num_leaves
                )
                token_tile = pkt.tile_n if pkt.tile_n in (16, 32, 64) else 32

                act_slot = tensor_index.get(prog.loads[0].value_id, 0) if len(prog.loads) >= 1 else 0
                w0_slot = tensor_index.get(prog.loads[1].value_id, 0) if len(prog.loads) >= 2 else 0
                w1_slot = tensor_index.get(prog.loads[2].value_id, 0) if (paired and len(prog.loads) >= 3) else 0
                res_slot = tensor_index.get(prog.loads[2].value_id, 0) if (has_res and not paired and len(prog.loads) >= 3) else 0
                out_slot = tensor_index.get(reg.outputs[0], 0) if reg.outputs else 0

                key = (token_tile, cols, rows, k_dim, paired, has_res, use_sk)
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
                            "stream_k": use_sk,
                        }
                    )
                vid = gemm_key_to_vid[key]
                g_idx = len(gemm_rows)
                gemm_rows.append((vid, w0_slot, act_slot, out_slot, w1_slot, res_slot))
                region_dispatch[reg.region_id] = (OP_GEMM, g_idx)
                continue

        # 2. Attention decode -> FlashDecodeSm90
        if prog.family == "attention" and reg.semantics is not None and prog.store is not None:
            attn_key = program_structural_key(prog, "flash_decode")
            if attn_key not in flash_key_to_vid:
                vid = len(flash_variants)
                flash_key_to_vid[attn_key] = vid
                fn_name = f"_flash_fn_v{vid}"
                flash_sym = f"_flash_v{vid}"
                fn_src, meta = emit_flash_decode_fn(fn_name, flash_sym, reg, vm.num_leaves, shared_capacity)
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
                flash_desc_bytes = max(flash_desc_bytes, meta["desc_bytes"])
            vid = flash_key_to_vid[attn_key]
            inputs = ordered_program_inputs(prog)
            out_slot = tensor_index.get(prog.store.value_id, 0)
            row = [vid, out_slot] + [tensor_index.get(v, 0) for v in inputs]
            op_idx = len(op_rows_raw)
            op_rows_raw.append(row)
            region_dispatch[reg.region_id] = (OP_FLASH, op_idx)
            continue

        # 3. Reduction -> warp+SMEM CuTe-DSL reduction (RMSNorm, LayerNorm, etc.)
        if prog.family == "reduction" and prog.store is not None and prog.reduction_axes:
            r_key = program_structural_key(prog, "reduction")
            if r_key not in red_key_to_vid:
                vid = len(red_variants)
                red_key_to_vid[r_key] = vid
                fn_name = f"_red_fn_v{vid}"
                fn_src, n_in = emit_reduction_fn(fn_name, prog, threads=256)
                red_variants.append({"id": vid, "fn_name": fn_name, "source": fn_src, "num_inputs": n_in})
            vid = red_key_to_vid[r_key]
            inputs = ordered_program_inputs(prog)
            out_slot = tensor_index.get(prog.store.value_id, 0)
            row = [vid, out_slot] + [tensor_index.get(v, 0) for v in inputs]
            op_idx = len(op_rows_raw)
            op_rows_raw.append(row)
            region_dispatch[reg.region_id] = (OP_REDUCTION, op_idx)
            continue

        # 4. Generic Map / Gather / Copy / Non-contiguous View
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
            region_dispatch[reg.region_id] = (OP_MAP, op_idx)

    # Pad op_rows to uniform width
    op_width = max((len(r) for r in op_rows_raw), default=2)
    op_rows = tuple(tuple(r + [0] * (op_width - len(r))) for r in op_rows_raw)

    # Collect alias equivalence classes and per-value byte offsets relative to class root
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
        "gemm_rows": tuple(gemm_rows),
        "flash_variants": flash_variants,
        "map_variants": map_variants,
        "red_variants": red_variants,
        "op_rows": op_rows,
        "op_width": op_width,
        "region_dispatch": region_dispatch,
        "alias_groups": alias_groups,
        "alias_byte_offsets": alias_byte_offsets,
        "alias_find": find,
        "flash_q_bytes": flash_q_bytes,
        "flash_desc_bytes": flash_desc_bytes,
    }


def _pack_cute_tapes(
    vm: VMProgram,
    region_dispatch: dict[str, tuple[int, int]],
    alias_find: Any,
) -> tuple[list[int], list[list[int]], list[list[int]], list[list[int]]]:
    """Pack per-SM ``StaticTape`` into compact 6-column Int32 table for CuTe TD-VM.

    Counter IDs are shifted by +2 (counter 0 = TMA desc ready, counter 1 = exit reset).
    Every emitted op executes in topological order with exact cross-op epoch waits/signals.
    """
    workers = vm.num_leaves
    emitted_regions = [r for r in vm.tpdg.regions if r.region_id in region_dispatch]
    emitted_cids = {reg.region_id: idx + 2 for idx, reg in enumerate(emitted_regions)}

    # Track producer counter per equivalence class (alias-aware) so views preserve dependencies.
    val_to_cid: dict[str, int] = {}
    reg_waits: dict[str, list[tuple[int, int]]] = {}
    for reg in emitted_regions:
        waits: list[tuple[int, int]] = []
        seen_c: set[int] = set()
        for inp in reg.inputs:
            cid = val_to_cid.get(alias_find(inp))
            if cid is not None and cid not in seen_c:
                seen_c.add(cid)
                waits.append((cid, workers))
        # Also depend on prior op that mutated the same output buffer (e.g. StaticCache scatter -> increment)
        my_cid = emitted_cids[reg.region_id]
        for out in reg.outputs:
            prev_cid = val_to_cid.get(alias_find(out))
            if prev_cid is not None and prev_cid != my_cid and prev_cid not in seen_c:
                seen_c.add(prev_cid)
                waits.append((prev_cid, workers))
            val_to_cid[alias_find(out)] = my_cid
        if reg.program.store is not None:
            st_root = alias_find(reg.program.store.value_id)
            prev_cid = val_to_cid.get(st_root)
            if prev_cid is not None and prev_cid != my_cid and prev_cid not in seen_c:
                seen_c.add(prev_cid)
                waits.append((prev_cid, workers))
            val_to_cid[st_root] = my_cid
        reg_waits[reg.region_id] = waits

    tape_offsets: list[int] = []
    tape_data: list[list[int]] = []
    wait_data: list[list[int]] = []
    signal_data: list[list[int]] = []

    for leaf in range(workers):
        tape_offsets.append(len(tape_data))
        for reg in emitted_regions:
            opcode, tbl_idx = region_dispatch[reg.region_id]
            w_off = len(wait_data)
            waits = reg_waits[reg.region_id]
            for cid, thr in waits:
                wait_data.append([cid, thr])
            s_off = len(signal_data)
            signal_data.append([emitted_cids[reg.region_id], 1])
            tape_data.append([opcode, w_off, len(waits), s_off, 1, tbl_idx])
    tape_offsets.append(len(tape_data))

    if not tape_data:
        tape_data.append([0, 0, 0, 0, 0, 0])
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

    var_defs: list[str] = []
    prep_lines: list[str] = []
    desc_cases: list[str] = []
    gemm_dispatch: list[str] = []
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
        if v["paired"]:
            epi_arg = "    epilogues=(_silu_mul_epilogue,),\n"
        elif v["has_res"]:
            epi_arg = "    epilogues=(_residual_add_epilogue,),\n"
            c_op_arg = "0"
        var_defs.append(
            f"{sym} = QuackGemmSm90(\n"
            f"    {v['token_tile']},\n"
            f"    paired={v['paired']!r},\n"
            f"{epi_arg}"
            f"    c_operand={c_op_arg},\n"
            f"    capacity={capacity},\n"
            f"    mnk={(m, n, k)!r},\n"
            f"    stream_k={v['stream_k']!r},\n"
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
        if v["stream_k"]:
            run_extra += ", split_state=(scratch_f32, counters, Int32(0), Int32(sk_sem_base + g * 256))"
        gemm_dispatch.append(
            f"            {prefix} vid == Int32({vid}):\n"
            f"                {sym}.run_table(_prep_g{vid}, storage, table_descriptors(descriptors, g), block{run_extra}, caller_syncs=True)"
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
            f")"
        )
        prep_syms.append(f"_prep_f{vid}")
        prep_lines.append(f"    _prep_f{vid} = {sym}.prepare(a_dummy.iterator.toint())")
        helper_fns.append(v["source"])
        prefix = "if" if vid == 0 else "elif"
        flash_dispatch.append(
            f"            {prefix} vid == Int32({vid}):\n"
            f"                {v['fn_name']}(addrs, op_table, g, storage, scratch_f32, flash_descs, _prep_f{vid}, block, thread, workers)"
        )

    for v in map_variants:
        vid = v["id"]
        helper_fns.append(v["source"])
        prefix = "if" if vid == 0 else "elif"
        map_dispatch.append(
            f"            {prefix} vid == Int32({vid}):\n"
            f"                {v['fn_name']}(addrs, op_table, g, block, thread, workers)"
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
    desc_src = "\n".join(desc_cases) if desc_cases else "            pass"
    gemm_disp_src = "\n".join(gemm_dispatch) if gemm_dispatch else "            pass"
    flash_disp_src = "\n".join(flash_dispatch) if flash_dispatch else "            pass"
    map_disp_src = "\n".join(map_dispatch) if map_dispatch else "            pass"
    red_disp_src = "\n".join(red_dispatch) if red_dispatch else "            pass"
    prep_args = (", " + ", ".join(prep_syms)) if prep_syms else ""

    fa4_import = (
        "from megabake.bodies.cuda.fa4_kernel import FlashDecodeSm90\n"
        if flash_variants
        else ""
    )

    return f'''"""Generated MegaBake v2 (TD-VM) single persistent CuTe-DSL megakernel."""
from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Float32, Float16, BFloat16, Boolean, Uint8
from cutlass.cute.nvgpu import cpasync

from megabake.bodies.cuda.cute_ops import (
    nanosleep,
    signal_epoch,
    table_descriptors,
    wait_epoch,
)
from megabake.bodies.cuda.quack_kernel import (
    QuackGemmSm90,
    build_quack_table_descriptors,
    quack_shared_storage,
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


QuackSharedStorage = quack_shared_storage({capacity})
{var_defs_src}


{helpers_src}


@cute.kernel
def megabake_cute_td_vm_kernel(
    tape_offsets: cute.Tensor,
    tape_data: cute.Tensor,
    wait_data: cute.Tensor,
    signal_data: cute.Tensor,
    gemm_table: cute.Tensor,
    op_table: cute.Tensor,
    addrs: cute.Tensor,
    descriptors: cute.Tensor,
    flash_descs: cute.Tensor,
    scratch_f32: cute.Tensor,
    counters: cute.Tensor,
    num_gemms: Int32,
    num_counters: Int32,
    sk_sem_base: Int32{prep_args},
):
    smem = cutlass.utils.SmemAllocator()
    storage = smem.allocate(QuackSharedStorage)
    _, _, block = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    warp = thread // Int32(32)
    workers = Int32({workers})

    # 1. Build all GEMM TMA descriptors in parallel across CTAs (one warp per GEMM).
    if warp == Int32(0):
        g = block
        while g < num_gemms:
            vid = gemm_table[g, 0]
{desc_src}
            g = g + workers
        cpasync.fence_tma_desc_release()
    cute.arch.sync_threads()

    # Global descriptor-ready epoch on counter 0
    signal_epoch(counters, Int32(0), Int32(1), thread)
    wait_epoch(counters, Int32(0), workers, thread)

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

        wi = Int32(0)
        while wi < w_cnt:
            wait_epoch(counters, wait_data[w_off + wi, 0], wait_data[w_off + wi, 1], thread)
            wi = wi + Int32(1)

        if op == Int32(1):
            vid = gemm_table[g, 0]
{gemm_disp_src}
            cute.arch.sync_threads()
        elif op == Int32(2):
            vid = op_table[g, 0]
{flash_disp_src}
        elif op == Int32(3):
            vid = op_table[g, 0]
{map_disp_src}
            cute.arch.sync_threads()
        elif op == Int32(4):
            vid = op_table[g, 0]
{red_disp_src}

        si = Int32(0)
        while si < s_cnt:
            signal_epoch(counters, signal_data[s_off + si, 0], signal_data[s_off + si, 1], thread)
            si = si + Int32(1)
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
    op_table: cute.Tensor,
    addrs: cute.Tensor,
    descriptors: cute.Tensor,
    flash_descs: cute.Tensor,
    scratch_f32: cute.Tensor,
    counters: cute.Tensor,
    a_dummy: cute.Tensor,
    b_dummy: cute.Tensor,
    c_dummy: cute.Tensor,
    num_gemms: Int32,
    num_counters: Int32,
    sk_sem_base: Int32,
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
        op_table,
        addrs,
        descriptors,
        flash_descs,
        scratch_f32,
        counters,
        num_gemms,
        num_counters,
        sk_sem_base{prep_args},
    ).launch(
        grid=(1, 1, {workers}),
        block=(256, 1, 1),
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
    capacity = min(160 * 1024, max(64 * 1024, vm.psvm.page_bytes * vm.psvm.total_pages))

    ops = _extract_all_ops(vm, tensor_index, capacity)
    tape_offsets, tape_data, wait_data, signal_data = _pack_cute_tapes(
        vm, ops["region_dispatch"], ops["alias_find"]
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
        flash_count=sum(1 for op, _ in ops["region_dispatch"].values() if op == OP_FLASH),
        map_count=sum(1 for op, _ in ops["region_dispatch"].values() if op == OP_MAP),
        reduction_count=sum(1 for op, _ in ops["region_dispatch"].values() if op == OP_REDUCTION),
        local_bytes=0,
        tensor_order=tensor_order,
        gemm_rows=ops["gemm_rows"],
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
    )
    session = CuteVMSession(vm, emitted, mod, device)
    return emitted, session


class CuteVMSession:
    """Single-launch CuTe-DSL Hopper TD-VM session (``kernels_per_call == 1.0``)."""

    def __init__(self, vm: VMProgram, emitted: EmittedCuteVM, mod: Any, device: torch.device):
        self.vm = vm
        self.emitted = emitted
        self.device = device
        self._slot_of = {name: i for i, name in enumerate(emitted.tensor_order)}
        # Build union-find group lookup for alias resolution
        self._group_of: dict[str, tuple[str, ...]] = {}
        for grp in emitted.alias_groups:
            for member in grp:
                self._group_of[member] = grp

        self.tape_offsets = torch.tensor(emitted.tape_offsets, dtype=torch.int32, device=device)
        self.tape_data = torch.tensor(emitted.tape_data, dtype=torch.int32, device=device)
        self.wait_data = torch.tensor(emitted.wait_data, dtype=torch.int32, device=device)
        self.signal_data = torch.tensor(emitted.signal_data, dtype=torch.int32, device=device)
        self.gemm_table = torch.tensor(
            emitted.gemm_rows if emitted.gemm_rows else ((0, 0, 0, 0, 0, 0),),
            dtype=torch.int32,
            device=device,
        )
        self.op_table = torch.tensor(
            emitted.op_rows if emitted.op_rows else (tuple([0] * emitted.op_table_width),),
            dtype=torch.int32,
            device=device,
        )
        self.addrs = torch.zeros(max(1, len(emitted.tensor_order)), dtype=torch.int64, device=device)
        self._last_host_addrs: list[int] | None = None

        num_gemms = max(1, emitted.gemm_count)
        self.descriptors = torch.zeros(
            num_gemms * TABLE_DESCRIPTORS_PER_GEMM * 16, dtype=torch.int64, device=device
        )
        self.flash_descs = torch.zeros(
            max(16, (emitted.flash_desc_bytes + 7) // 8), dtype=torch.int64, device=device
        )
        self.workspace = torch.empty(max(256, vm.workspace.total_bytes), dtype=torch.uint8, device=device)
        scratch_floats = max(
            1,
            vm.workspace.scratch_float_elements,
            vm.num_leaves * 64 * 64,
            (emitted.flash_q_bytes + 256) // 4,
        )
        self.scratch_f32 = torch.zeros(scratch_floats, dtype=torch.float32, device=device)
        sk_sem_base = len(emitted.tape_data) + 4
        total_counters = sk_sem_base + num_gemms * 256
        self.counters = torch.zeros(total_counters, dtype=torch.int32, device=device)
        self._last_ext_key: tuple[int, ...] | None = None
        self._ext_input_ids = tuple(vm.tpdg.graph.inputs)
        self._ext_output_ids = tuple(vm.tpdg.graph.outputs)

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
            from_dlpack(self.op_table),
            from_dlpack(self.addrs),
            from_dlpack(self.descriptors),
            from_dlpack(self.flash_descs),
            from_dlpack(self.scratch_f32),
            from_dlpack(self.counters),
            from_dlpack(self._a_dummy),
            from_dlpack(self._b_dummy),
            from_dlpack(self._c_dummy),
            cutlass.Int32(emitted.gemm_count),
            cutlass.Int32(total_counters),
            cutlass.Int32(sk_sem_base),
        )
        stream = cuda_drv.CUstream(torch.cuda.current_stream(device).cuda_stream)
        self._compiled = cute.compile(
            mod.launch,
            *self._dl_args,
            vm.num_leaves,
            stream,
        )
        self._total_counters = total_counters
        self._sk_sem_base = sk_sem_base

        self._used_slots: set[int] = set()
        for row in emitted.gemm_rows:
            for col in row[1:4]:
                self._used_slots.add(col)
        for row in emitted.op_rows:
            for col in row[1:]:
                if col > 0:
                    self._used_slots.add(col)

    def _resolve_ptr(
        self,
        name: str,
        input_tensors: dict[str, torch.Tensor],
        outputs: dict[str, torch.Tensor],
        ws_base: int,
    ) -> int:
        grp = self._group_of.get(name, (name,))
        my_off = self.emitted.alias_byte_offsets.get(name, 0)
        for m in grp:
            if m in input_tensors:
                m_off = self.emitted.alias_byte_offsets.get(m, 0)
                return int(input_tensors[m].data_ptr()) + (my_off - m_off)
        for m in grp:
            if m in outputs:
                m_off = self.emitted.alias_byte_offsets.get(m, 0)
                return int(outputs[m].data_ptr()) + (my_off - m_off)
        for m in grp:
            if m in self.vm.workspace.slices:
                m_off = self.emitted.alias_byte_offsets.get(m, 0)
                return ws_base + self.vm.workspace.slices[m].offset_bytes + (my_off - m_off)
        return 0

    def run(self, input_tensors: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]) -> None:
        ext_key = tuple(
            int(input_tensors[k].data_ptr()) if k in input_tensors else 0 for k in self._ext_input_ids
        ) + tuple(
            int(outputs[k].data_ptr()) if k in outputs else 0 for k in self._ext_output_ids
        )
        if ext_key != self._last_ext_key:
            ws_base = int(self.workspace.data_ptr())
            host_addrs = [
                self._resolve_ptr(name, input_tensors, outputs, ws_base)
                for name in self.emitted.tensor_order
            ]
            for slot in self._used_slots:
                if host_addrs[slot] == 0:
                    raise RuntimeError(
                        f"CuteVMSession: unresolved NULL pointer for slot {slot} "
                        f"({self.emitted.tensor_order[slot]!r})"
                    )
            self.addrs.copy_(torch.tensor(host_addrs, dtype=torch.int64), non_blocking=False)
            self._last_ext_key = ext_key

        stream = self._cuda_drv.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        self._compiled(*self._dl_args, stream)
