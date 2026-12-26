from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import re
import tempfile
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..catalog import is_table_gemm, provider, table_gemm
from .attention_common import attention_input_value_ids
from .contraction import (
    WARP_ROW_SINGLE_CHUNK_MAX,
    WARP_ROW_VECTORS,
    _post_code,
    _reduction_size,
    _x_chunk,
    _x_elements,
    emit_grouped_warp_row_body,
    interval_warp_row_columns,
    is_warp_row_body,
    paired as contraction_paired,
    warp_row_counted_stages,
    warp_row_free_cta_max_rows,
    warp_row_with_columns,
)
from .sm90.attention import ATTENTION_STAGING_SYMBOL
from .sm90.gemm import (
    TABLE_DESCRIPTORS_PER_GEMM,
    HopperWgmmaGemmPersistentKernel,
    epilogue_loads,
    epilogue_source,
    has_bias,
    has_fused_epilogue,
    is_paired,
    is_swap_ab,
    kernel_tile,
    legal_quack_choices,
    quack_interval_seconds,
    split_k,
    table_gemm_shared_bytes,
)
from .sm90.quack_gemm import quack_gemm_enabled
from ..interface import (
    BodyConfig,
)
from ...graph import DTYPE_BYTES
from ...memory import _round_up, verify_plan
from ...plan import KernelPlan, SelectedBody, TensorBufferLayout
from .runtime import (
    CTA_TIMER,
    CTA_TIMER_PHASES,
    CTA_TIMER_STRIDE,
    CTA_TIMER_WORKERS,
    DYNAMIC_ADDRESS_RING,
    GRID_TIMER_SLOTS,
    PHASE_TIMER_SLOTS,
    STALL_COUNTER_SLOTS,
    call_counter_offset,
    stall_inject_phase,
    stall_timeout_ns,
)
from .runtime_ops import (
    PRODUCER_START_BARRIER,
    producer_ring_pages,
    producer_warp_enabled,
    ring_pages_forced,
    ring_split_enabled,
    ring_token_rows,
    split_spread_enabled,
)
from ...schedule import (
    ScheduledPhase,
    counted_attention_producer,
    counter_block,
)
from ...codegen import (
    GeneratedCuTeModule,
    LaunchMetadata,
    PhaseEmission,
    SourceMapEntry,
    TensorArgument,
    UnsupportedCodegen,
)


_CUTLASS_TYPES = {
    "torch.bool": "cutlass.Boolean",
    "torch.uint8": "cutlass.UInt8",
    "torch.int8": "cutlass.Int8",
    "torch.int16": "cutlass.Int16",
    "torch.int32": "cutlass.Int32",
    "torch.int64": "cutlass.Int64",
    "torch.float16": "cutlass.Float16",
    "torch.bfloat16": "cutlass.BFloat16",
    "torch.float32": "cutlass.Float32",
    "torch.float64": "cutlass.Float64",
}


# Target architectures codegen emits megakernels for (compiler.SUPPORTED_ARCHITECTURES).
CODEGEN_ARCHITECTURES = frozenset(
    {"sm80", "sm86", "sm89", "sm90a", "sm100", "sm103", "sm120", "sm121"}
)

def emit_cute(
    plan: KernelPlan,
    output_dir: Path | str | None = None,
    *,
    table: bool = True,
) -> GeneratedCuTeModule:
    """Emit one table-driven CuTe module for ``plan``."""
    verify_plan(plan)
    if plan.launch.architecture not in CODEGEN_ARCHITECTURES:
        raise UnsupportedCodegen(
            "codegen supports Ampere SM80/86, Ada SM89, Hopper SM90 and Blackwell plans only"
        )
    if not table:
        raise UnsupportedCodegen("only table launches are supported")

    source, launch, source_map = _emit_table_module(plan)

    module_name = f"megabake_{hashlib.sha256((source + repr(launch)).encode()).hexdigest()[:16]}"
    base_dir = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / "megabake_generated"
    source_path = base_dir / module_name / "module.py"
    source_map_path = source_path.with_name("source_map.json")
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source, encoding="utf-8")
    source_map_path.write_text(
        json.dumps(
            {
                "module_name": module_name,
                "source_file": source_path.name,
                "launch": launch,
                "entries": source_map,
            },
            indent=2,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    return GeneratedCuTeModule(
        source=source,
        module_name=module_name,
        source_path=source_path,
        source_map_path=source_map_path,
        source_map=source_map,
        launch=launch,
    )


_DYNAMIC_BINDING_KINDS = frozenset({"input", "state", "output", "alias"})


def _emit_table_module(
    plan: KernelPlan,
) -> tuple[str, LaunchMetadata, tuple[SourceMapEntry, ...]]:
    """Emit one body per variant and drive phases from a device-side table.

    Every tensor becomes an address-table slot rebuilt in the kernel from its
    static layout, so kernel parameters and generated code stay bounded by the
    number of distinct bodies rather than by the number of layers.
    """
    target = plan.selection.target
    target_options = getattr(plan.selection, "target_options", None)
    device_tree = plan.mapping.tree if plan.mapping is not None else None
    if device_tree is None and target is not None:
        from .device import tree_for_target

        try:
            device_tree = tree_for_target(target)
        except Exception:  # noqa: BLE001 - synthetic test targets without a spec file
            device_tree = None
    has_gemm = any(phase.body.provider == "g0_range" for phase in plan.phases)
    gemm_impl = next(
        (impl for phase in plan.phases if (impl := table_gemm(phase.body.provider)) is not None),
        None,
    )
    has_gemm = has_gemm or gemm_impl is not None
    selected = {
        selection.region_id: (
            # Every body runs with the launch's CTA: a 256-thread warp-row
            # contraction and a 128-thread attention share one launch even
            # without a table GEMM (whose bodies used to force the widening).
            _widened_selection(selection, plan.launch.threads_per_block)
        )
        for selection in plan.selection.selections
    }
    # Independent warp-row projections sharing a barrier interval (q, k and v)
    # get one row count sized for the whole interval, so each CTA runs one of them.
    if True:
        start = 0
        for index, phase in enumerate(plan.phases):
            if phase.barrier is None and index + 1 < len(plan.phases):
                continue
            members = [
                item for item in plan.phases[start : index + 1]
                if is_warp_row_body(item.body) and not item.recompute and not item.counted
            ]
            start = index + 1
            if len(members) < 2 or len({item.body.provider for item in members}) != 1:
                continue
            sib_choice = None
            if target_options is not None and hasattr(target_options, "warp_row_choice_for"):
                tot_cols = sum(selected[item.region_id].program.store.shape[1] for item in members)
                k_val = _reduction_size(selected[members[0].region_id].program)
                sib_choice = target_options.warp_row_choice_for(("sibling_group", tot_cols, k_val))
            if sib_choice is not None and sib_choice.rows_per_warp > 0:
                warps = members[0].body.participants.participating_threads // 32
                rows = sib_choice.rows_per_warp * warps
            else:
                rows = _interval_row_columns(
                    [selected[item.region_id] for item in members],
                    plan.launch.grid_size,
                    target=target,
                )
            if rows is None:
                continue
            for item in members:
                current = selected[item.region_id]
                if rows != current.body.tiles.cta_shape[1] and (
                    sib_choice is not None or rows > current.body.tiles.cta_shape[1]
                ):
                    selected[item.region_id] = replace(
                        current, body=_with_row_columns(current.body, rows, target=target)
                    )
    # Apply explicit per-pair / single warp-row rows_per_warp choices from target_options.
    if target_options is not None and getattr(target_options, "warp_row_choices", ()):
        _wr_consumers = {
            p.counted[0]: p for p in plan.phases if p.counted and len(p.counted) == 1
        }
        for p in plan.phases:
            if not is_warp_row_body(p.body) or p.body.provider != "contraction" or p.recompute:
                continue
            sel = selected[p.region_id]
            prog = sel.program
            warps = sel.body.participants.participating_threads // 32
            red = _reduction_size(prog)
            cols = prog.store.shape[1]
            wr_choice = None
            want_r = 0
            if p.counted and len(p.counted) == 1:
                prod_sel = selected[p.counted[0]]
                if prod_sel.program.family == "contraction":
                    p_red = _reduction_size(prod_sel.program)
                    wr_choice = target_options.warp_row_choice_for(
                        ("counted_pair", prod_sel.program.store.shape[1], p_red, cols, red)
                    )
                    if wr_choice is not None and wr_choice.counted_mode != "partition":
                        want_r = wr_choice.consumer_rows_per_warp
                elif prod_sel.program.family == "attention":
                    g = getattr(getattr(prod_sel.body.semantic, "semantics", None), "grouping", None)
                    if g is not None:
                        wr_choice = target_options.warp_row_choice_for(
                            ("attn_consumer", g.batch * g.kv_heads, cols, red)
                        )
                        if wr_choice is not None and wr_choice.counted_mode != "free_cta":
                            want_r = wr_choice.consumer_rows_per_warp
            elif p.region_id in _wr_consumers:
                cons_sel = selected[_wr_consumers[p.region_id].region_id]
                c_red = _reduction_size(cons_sel.program)
                wr_choice = target_options.warp_row_choice_for(
                    ("counted_pair", cols, red, cons_sel.program.store.shape[1], c_red)
                )
                if wr_choice is not None:
                    want_r = wr_choice.rows_per_warp
            else:
                wr_choice = target_options.warp_row_choice_for(
                    ("single", cols, red, contraction_paired(prog))
                )
                if wr_choice is not None:
                    want_r = wr_choice.rows_per_warp
            if want_r > 0 and want_r * warps != sel.body.tiles.cta_shape[1]:
                selected[p.region_id] = replace(
                    sel, body=_with_row_columns(sel.body, want_r * warps, max_rows=want_r, target=target)
                )
    # A multi-round warp-row producer and the warp-row consumer that counts on
    # it share their interval's CTAs (_partition_counted_intervals).
    partitions = _partition_counted_intervals(plan, selected, target_options=target_options)
    tensor_arguments = tuple(
        TensorArgument(
            f"tensor_{index}",
            binding.value_id,
            binding.storage_id,
            binding.kind,
            binding.layout or _value_layout(plan, binding.value_id),
            binding.binding_name,
            binding.region_ids,
        )
        for index, binding in enumerate(plan.storage.bindings)
    )
    gemm_variants: dict[tuple[Any, ...], int] = {}
    grouped_template_variant: dict[int, int] = {}
    grouped_sibling_alias: dict[int, int] = {}
    gemm_row_mnk: list[tuple[int, int, int, bool]] = []
    epilogue_definitions: list[str] = []
    gemm_definitions: list[str] = []
    # Variants that are paired GEMMs, and each GEMM row's trailing columns:
    # its second A slot + 1 (0 when unpaired), then its epilogue tensor slots.
    paired_variants: set[int] = set()
    gemm_extra_columns: list[tuple[int, ...]] = []
    gemm_kernel_tiles: dict[int, tuple[int, int]] = {}
    # Each GEMM variant's fused epilogues as (source, slot layouts); a phase
    # picks epilogue kind index + 1 at run time (0: plain store), so phases of
    # one shape share one kernel body whatever they fuse.
    variant_epilogues: dict[int, list[tuple[str, tuple[Any, ...]]]] = {}
    # Per variant: what its definition and runner need once all phases are seen.
    gemm_variant_specs: dict[int, dict[str, Any]] = {}
    # The most work units (tiles x splits) any phase of a GEMM variant runs.
    gemm_variant_units: dict[int, int] = {}
    gemm_shapes: list[tuple[int, int, int, bool]] = []
    gemm_template_phases: list[int] = []
    gemm_rows: list[tuple[int, ...]] = []
    # GEMM phase -> its GEMM row.
    gemm_of_phase: dict[int, int] = {}
    gemm_splits: list[int] = []
    # Phase index -> (FP32 elements, Int32 counters) of phase scratch.
    phase_scratch: dict[int, tuple[int, int]] = {}
    gemm_scratch_bytes: set[int] = set()
    variants: dict[tuple[Any, ...], tuple[str, int, Any]] = {}
    body_definitions: list[str] = []
    # Host-prepared CuTe objects (currently FlashAttention decode) keyed by
    # their module symbol; every phase with the same spec shares one.
    flash_specs: dict[str, dict[str, Any]] = {}
    flash_indices: dict[str, int] = {}
    flash_index_of_phase: dict[int, int] = {}
    # Prologue-hoisted flash decode descriptor metadata:
    # (phase_index, flash_symbol, flash_idx, k_col, v_col)
    hoisted_flash: list[tuple[int, str, int, int, int]] = []
    flash_desc_slots: dict[int, int] = {}
    runner_variants: dict[tuple[Any, ...], tuple[int, int, list[str]]] = {}
    phase_records: list[PhaseEmission] = []
    phase_rows: list[tuple[int, ...]] = []
    # Work tiles per phase, for spreading concurrent phases across CTAs.
    phase_tiles: list[int] = []
    # Work units each phase's body iterates, from its rotated CTA index in
    # steps of the grid size; a CTA whose rotated index reaches this count
    # has nothing to do in the phase and skips its body.
    phase_units: dict[int, int] = {}
    # Tensor columns of each non-GEMM phase's row, which get resolved addresses.
    resolved_columns: dict[int, int] = {}
    # GEMM phases: n slot columns from GEMM_PHASE_SLOT_COLUMN resolve
    # (columns 0 and 1 are the GEMM row index and the epilogue kind).
    gemm_resolved_columns: dict[int, int] = {}
    representative_phases: list[Any] = []
    scratch_elements: dict[int, int] = {}
    # Widening to the launch's CTA grows some bodies' scratch (see the ring).
    widened_scratch: dict[int, int] = {}

    def body_variant(
        generated: Any, key: tuple[Any, ...], step: int, symbol: str | None = None
    ) -> tuple[str, int]:
        if key not in variants:
            symbol = symbol or f"_body_{len(variants)}"
            variants[key] = (symbol, len(variants), generated)
            body_definitions.append(
                _affine_work_iterator(
                    _nested_body_source(generated.source, symbol),
                    step,
                    generated.tile_count,
                )
            )
        symbol, variant_id, _ = variants[key]
        return symbol, variant_id

    # Counted GEMMs (schedule._count_gemm_inputs): a dedicated counter per
    # output tile of each producer GEMM, right after the stall slots, which
    # the kernel prologue zeroes every call. Producer phase -> the base it
    # publishes to; consumer phase -> the base its B loader waits on (its K
    # tile k is the producer's output tile k).
    # Counted GEMVs wait the same way in their own K loop, a counter covering
    # wait_blocks[phase] of their K elements. A GEMM producer publishes per
    # output tile (publish_bases, phase table columns 4 and 5); a decode
    # attention producer per query head (head_publish_bases, the phase table's
    # last column, since its columns 4 and 5 locate its phase scratch).
    publish_bases: dict[int, int] = {}
    # The widest head of a decode attention body that stages K/V rows.
    staged_head_dim = 0
    head_publish_bases: dict[int, int] = {}
    free_attn_rotations: dict[int, int] = {}
    internal_ts_runners: set[int] = set()
    batchable_u1_runners: set[int] = set()
    wr_turnstile_eligible = bool(
        not has_gemm
        and os.environ.get("MEGABAKE_WR_TURNSTILE", "1") == "1"
        and not CTA_TIMER
        and stall_inject_phase() is None
    )
    wr_turnstile_mlp_pairs: dict[int, int] = {}
    gemm_wait_bases: dict[int, int] = {}
    gemv_wait_bases: dict[int, int] = {}
    wait_blocks: dict[int, int] = {}
    wait_counters = 0
    phase_of_region = {phase.region_id: phase for phase in plan.phases}
    for phase in plan.phases:
        if not phase.counted:
            continue
        sync = phase.body.sync
        if not sync.supports_counted_wait or len(phase.counted) != 1:
            raise UnsupportedCodegen(f"phase {phase.index} cannot count on its producers")
        producer = selected[phase.counted[0]]
        producer_index = phase_of_region[phase.counted[0]].index
        offset = STALL_COUNTER_SLOTS + wait_counters
        block = counter_block(producer)
        column_tiles = producer.program.family == "contraction" and block > 0
        if (
            column_tiles
            and sync.wait_mechanism == "self"
            and wr_turnstile_eligible
            and producer.body.provider == "contraction"
            and phase.body.provider == "contraction"
            and producer_index not in partitions
            and phase.index not in partitions
            and os.environ.get("MEGABAKE_WR_TURNSTILE_MLP", "1") == "1"
        ):
            # Replace per-tile contraction->contraction counting (e.g.
            # gate+up -> down_proj) with a lightweight warp-row turnstile so
            # the producer runs balanced CTA-contiguous passes and the consumer
            # runs uniform R=2 single-chunk staging with deep cp.async preload.
            wr_turnstile_mlp_pairs[producer_index] = phase.index
            continue
        if column_tiles:
            publish_bases[producer_index] = offset
        elif counted_attention_producer(producer):
            head_publish_bases[producer_index] = offset
        else:
            raise UnsupportedCodegen(f"phase {phase.index} counts on an unsupported producer")
        if sync.wait_mechanism == "ring":
            if sync.required_wait_block and block != sync.required_wait_block:
                raise UnsupportedCodegen(
                    f"GEMM phase {phase.index} waits on {sync.required_wait_block}-column tiles only"
                )
            gemm_wait_bases[phase.index] = offset
        else:
            gemv_wait_bases[phase.index] = offset
            wait_blocks[phase.index] = block
        # A GEMM producer counts per output column tile (its token tile holds
        # every row, schedule._counted_source); attention per row and head.
        wait_counters += (
            -(-producer.program.store.shape[-1] // block)
            if column_tiles
            else -(-math.prod(producer.program.store.shape) // block)
        )

    # Recomputed norms that their warp-row readers compute while staging
    # their activation (_warp_row_norm_folds): no phase of their own.
    norm_folds, folded_norm_phases = _warp_row_norm_folds(plan, selected, target_options=target_options)
    # Horizontal sibling grouping for B=1 warp-row contractions (e.g. [Q, K, V])
    # sharing one activation (and optional folded RMSNorm) within one barrier interval.
    grouped_contraction_leaders: dict[int, list[ScheduledPhase]] = {}
    grouped_contraction_followers: dict[int, int] = {}
    grouped_leader_emissions: dict[int, tuple[str, int, str]] = {}
    if os.environ.get("MEGABAKE_GROUP_WARP_ROW", "1") == "1" and plan.launch.grid_size > 1:
        iv_start = 0
        for iv_pos, iv_phase in enumerate(plan.phases):
            if iv_phase.barrier is None and iv_pos + 1 < len(plan.phases):
                continue
            by_key: dict[tuple[Any, ...], list[ScheduledPhase]] = {}
            for cand in plan.phases[iv_start : iv_pos + 1]:
                if (
                    cand.body.provider != "contraction"
                    or not is_warp_row_body(cand.body)
                    or cand.recompute
                    or cand.counted
                    or cand.index in partitions
                    or cand.index in wait_blocks
                    or cand.index in publish_bases
                ):
                    continue
                prog = selected[cand.region_id].program
                if contraction_paired(prog) or len(prog.loads) != 2:
                    continue
                red = _reduction_size(prog)
                if red > WARP_ROW_SINGLE_CHUNK_MAX or red % 8:
                    continue
                x_slot = _tensor_argument_index(
                    tensor_arguments,
                    _tensor_name(tensor_arguments, prog.loads[0].value_id, cand.region_id, "input"),
                )
                w_stride = dict(zip(prog.loads[1].axes, prog.loads[1].strides, strict=True))["o1"]
                g_key = (
                    x_slot,
                    red,
                    prog.loads[0].dtype,
                    prog.store.dtype,
                    w_stride,
                    norm_folds.get(cand.index),
                    _post_code(prog),
                )
                by_key.setdefault(g_key, []).append(cand)
            for grp in by_key.values():
                if len(grp) >= 2:
                    if (
                        "MEGABAKE_GROUP_WARP_ROW" not in os.environ
                        and target_options is not None
                        and hasattr(target_options, "warp_row_choice_for")
                    ):
                        tot_cols = sum(selected[gp.region_id].program.store.shape[1] for gp in grp)
                        k_val = _reduction_size(selected[grp[0].region_id].program)
                        sib_choice = target_options.warp_row_choice_for(("sibling_group", tot_cols, k_val))
                        if sib_choice is not None and not sib_choice.group_siblings:
                            continue
                    leader = grp[0]
                    grouped_contraction_leaders[leader.index] = grp
                    for flw in grp[1:]:
                        grouped_contraction_followers[flw.index] = leader.index
            iv_start = iv_pos + 1
    for phase in plan.phases:
        selection = selected[phase.region_id]
        if is_table_gemm(phase.body.provider):
            program = selection.program
            rows, columns = program.store.shape
            reduction = next(
                domain.size
                for domain in program.iteration_domains
                if domain.axis in program.reduction_axes
            )
            tile = kernel_tile(phase.body)
            splits = split_k(phase.body)
            bias = has_bias(phase.body)
            fused = has_fused_epilogue(phase.body)
            paired = is_paired(phase.body)
            swap_ab = is_swap_ab(phase.body)
            if gemm_impl is not None:
                try:
                    tile, splits, bias, fused, paired, swap_ab = gemm_impl.codegen_config(
                        phase.body, program
                    )
                except ValueError as error:
                    raise UnsupportedCodegen(str(error)) from error
            fused_loads = epilogue_loads(program) if fused else ()
            fused_layouts = tuple(
                tensor_arguments[
                    _tensor_argument_index(
                        tensor_arguments,
                        _tensor_name(tensor_arguments, load.value_id, phase.region_id, "input"),
                    )
                ].layout
                for load in fused_loads
            )
            gemm_scratch_bytes.add(phase.body.scratch.size_bytes)
            # quack loads an output-indexed epilogue operand (a residual) as
            # its C operand: variants differ by which operand that is.
            c_operand = (
                gemm_impl.c_operand_index(fused_loads, fused_layouts, rows, columns, paired)
                if fused and hasattr(gemm_impl, "c_operand_index")
                else None
            )
            add_to_output = False
            if (
                c_operand is not None
                and getattr(gemm_impl, "RUN_TABLE_ADD", False)
                and os.environ.get(
                    "MEGABAKE_ADD_RESIDUAL",
                    "1" if quack_gemm_enabled("decode") else "0",
                )
                == "1"
            ):
                residual = fused_loads[c_operand].value_id
                residual_slot = _tensor_argument_index(
                    tensor_arguments,
                    _tensor_name(tensor_arguments, residual, phase.region_id, "input"),
                )
                output_slot = _tensor_argument_index(
                    tensor_arguments,
                    _tensor_name(tensor_arguments, selection.outputs[0], phase.region_id, "output"),
                )
                if tensor_arguments[residual_slot].storage_id == tensor_arguments[output_slot].storage_id:
                    # Storage alias (memory.py): D is the residual's bytes, so
                    # the TMA reduce-add epilogue needs no C load and no copy.
                    add_to_output = True
                    fused = False
                    c_operand = None
                    fused_loads = ()
                    fused_layouts = ()
            base_out_tiles = -(-columns // tile[0]) * -(-rows // tile[1]) if swap_ab else -(-rows // tile[0]) * -(-columns // tile[1])
            out_tiles = base_out_tiles
            k_tiles = reduction // 64
            tiles_n = -(-rows // tile[1]) if swap_ab else -(-columns // tile[1])
            q_choice = (
                target_options.quack_choice_for(base_out_tiles, k_tiles, paired, add_to_output, False)
                if phase.body.provider == "quack_sm90"
                and target_options is not None
                and hasattr(target_options, "quack_choice_for")
                else None
            )
            if (
                q_choice is not None
                and phase.body.provider == "quack_sm90"
                and swap_ab
            ):
                new_tm = (
                    int(q_choice.tile_m)
                    if (
                        not paired
                        and q_choice.tile_m in (64, 128)
                        and columns % q_choice.tile_m == 0
                    )
                    else tile[0]
                )
                new_tn = (
                    int(q_choice.tile_n)
                    if (q_choice.tile_n in (16, 32, 64) and q_choice.tile_n <= tile[1])
                    else tile[1]
                )
                if (new_tm, new_tn) != tile:
                    tile = (new_tm, new_tn)
                    out_tiles = -(-columns // tile[0]) * -(-rows // tile[1])
                    tiles_n = -(-rows // tile[1])
            token_rows_tile = tile[1] if swap_ab else tile[0]
            stream_k_env = os.environ.get("MEGABAKE_QUACK_STREAM_K")
            stream_k_legal_k = k_tiles >= 2
            fb_stream_k_slices = 0
            if stream_k_env is not None:
                want_stream_k = stream_k_env == "1"
            elif q_choice is not None and not paired and add_to_output:
                want_stream_k = q_choice.mode == "stream_k"
            elif (
                device_tree is not None
                and device_tree.measured
                and add_to_output
                and not paired
                and 0 < out_tiles < plan.launch.grid_size
            ):
                fb_choice = min(
                    legal_quack_choices(
                        out_tiles,
                        k_tiles,
                        plan.launch.grid_size,
                        paired=False,
                        residual_add=True,
                    ),
                    key=lambda c: quack_interval_seconds(
                        c,
                        out_tiles,
                        k_tiles,
                        token_rows_tile,
                        device_tree,
                        paired=False,
                        residual_add=True,
                    ),
                )
                want_stream_k = fb_choice.mode == "stream_k"
                fb_stream_k_slices = fb_choice.splits if want_stream_k else 0
            else:
                want_stream_k = False
            stream_k = bool(
                phase.body.provider == "quack_sm90"
                and add_to_output
                and splits == 1
                and not paired
                and want_stream_k
                and (0 < out_tiles < plan.launch.grid_size)
                and stream_k_legal_k
                and (-(-(out_tiles * k_tiles) // plan.launch.grid_size) < k_tiles)
            )
            stream_k_slices = (
                (
                    q_choice.splits
                    if (
                        q_choice is not None
                        and q_choice.mode == "stream_k"
                        and q_choice.splits > 1
                        and stream_k_env is None
                    )
                    else (
                        fb_stream_k_slices
                        if (fb_stream_k_slices > 1 and stream_k_env is None)
                        else -(-plan.launch.grid_size // out_tiles) + 1
                    )
                )
                if stream_k
                else 0
            )
            hybrid_tail = None
            ht_env = os.environ.get("MEGABAKE_QUACK_HYBRID_PAIRED")
            if (
                phase.body.provider == "quack_sm90"
                and paired
                and splits == 1
                and c_operand is None
                and not bias
                and swap_ab
                and ht_env != "0"
            ):
                tail_rem = out_tiles % plan.launch.grid_size
                if ht_env is None and q_choice is not None and q_choice.mode == "unsplit":
                    hybrid_tail = None
                elif ht_env is None and q_choice is not None and q_choice.mode == "hybrid_tail":
                    t_splits = int(q_choice.splits)
                    if (
                        tiles_n == 1
                        and out_tiles > plan.launch.grid_size
                        and tail_rem > 0
                        and 2 <= t_splits <= min(k_tiles, plan.launch.grid_size // tail_rem)
                    ):
                        hybrid_tail = (
                            out_tiles // plan.launch.grid_size,
                            plan.launch.grid_size,
                            tail_rem,
                            t_splits,
                        )
                elif (
                    ht_env is None
                    and device_tree is not None
                    and device_tree.measured
                    and tiles_n == 1
                    and out_tiles > plan.launch.grid_size
                    and tail_rem > 0
                ):
                    ht_fb = min(
                        legal_quack_choices(
                            out_tiles,
                            k_tiles,
                            plan.launch.grid_size,
                            paired=True,
                            residual_add=False,
                            tiles_n=tiles_n,
                        ),
                        key=lambda c: quack_interval_seconds(
                            c,
                            out_tiles,
                            k_tiles,
                            token_rows_tile,
                            device_tree,
                            paired=True,
                            residual_add=False,
                        ),
                    )
                    if (
                        ht_fb.mode == "hybrid_tail"
                        and 2 <= ht_fb.splits <= min(k_tiles, plan.launch.grid_size // tail_rem)
                    ):
                        hybrid_tail = (
                            out_tiles // plan.launch.grid_size,
                            plan.launch.grid_size,
                            tail_rem,
                            int(ht_fb.splits),
                        )
                elif ht_env == "1" and tiles_n == 1 and out_tiles > plan.launch.grid_size and tail_rem > 0:
                    t_splits = min(k_tiles // 2, plan.launch.grid_size // tail_rem)
                    if t_splits >= 2:
                        hybrid_tail = (
                            out_tiles // plan.launch.grid_size,
                            plan.launch.grid_size,
                            tail_rem,
                            t_splits,
                        )
            row_shape = (
                (columns, rows, reduction, True)
                if swap_ab
                else (rows, columns, reduction, False)
            )
            gemm_key = (
                tile,
                phase.body.scratch.size_bytes,
                rows,
                columns,
                reduction,
                splits,
                bias,
                paired,
                c_operand,
                add_to_output,
                stream_k,
                stream_k_slices,
                hybrid_tail,
            )
            if gemm_key not in gemm_variants:
                gemm_variant = len(gemm_variants)
                gemm_variants[gemm_key] = gemm_variant
                # A paired tile stacks 64 rows of each A on CUTLASS M.
                gemm_kernel_tiles[gemm_variant] = (2 * tile[0], tile[1]) if paired else tile
                if paired:
                    paired_variants.add(gemm_variant)
                # CUTLASS problem shape; swapAB computes the transposed product.
                gemm_shapes.append(row_shape)
                gemm_splits.append(splits)
                gemm_template_phases.append(phase.index)
                symbol = f"_gemm_{gemm_variant}"
                variants[("g0_range", gemm_key)] = (symbol, len(variants), None)
                gemm_variant_specs[gemm_variant] = {
                    "symbol": symbol,
                    "scratch": phase.body.scratch.size_bytes,
                    "splits": splits,
                    "bias_features": columns if bias else 0,
                    "swap_ab": swap_ab,
                    "bias": bias,
                    "paired": paired,
                    "c_operand": c_operand,
                    "add_to_output": add_to_output,
                    "mnk": row_shape[:3],
                    "stream_k": stream_k,
                    "stream_k_slices": stream_k_slices,
                    "hybrid_tail": hybrid_tail,
                    "base_out_tiles": base_out_tiles,
                }
            gemm_variant = gemm_variants[gemm_key]
            epilogue_kind = 0
            if fused:
                entry = (
                    epilogue_source(program, "_epilogue"),
                    tuple(_layout_key(layout) for layout in fused_layouts),
                )
                kinds = variant_epilogues.setdefault(gemm_variant, [])
                known = [
                    (source, tuple(_layout_key(layout) for layout in layouts))
                    for source, layouts in kinds
                ]
                if entry not in known:
                    kinds.append((entry[0], fused_layouts))
                    epilogue_definitions.append(
                        epilogue_source(program, f"_epilogue_{gemm_variant}_{len(kinds)}")
                    )
                    known.append(entry)
                epilogue_kind = known.index(entry) + 1
            body_symbol, body_variant_id, _ = variants[("g0_range", gemm_key)]
            gemm_slots = [
                _tensor_argument_index(
                    tensor_arguments,
                    _tensor_name(tensor_arguments, load.value_id, phase.region_id, "input"),
                )
                for load in program.loads
            ]
            fused_slots = gemm_slots[len(program.loads) - len(fused_loads) :]
            del gemm_slots[len(program.loads) - len(fused_loads) :]
            second_a_slot = gemm_slots.pop() + 1 if paired else 0
            # Row: variant, A, B, C, then the bias slot + 1 (0 without bias).
            bias_slot = gemm_slots.pop() + 1 if bias else 0
            if swap_ab:
                # CUTLASS A is the weight and B the activation.
                gemm_slots = [gemm_slots[1], gemm_slots[0], *gemm_slots[2:]]
            gemm_slots.append(
                _tensor_argument_index(
                    tensor_arguments,
                    _tensor_name(tensor_arguments, selection.outputs[0], phase.region_id, "output"),
                )
            )
            gemm_index = len(gemm_rows)
            gemm_of_phase[phase.index] = gemm_index
            gemm_rows.append((gemm_variant, *gemm_slots, bias_slot))
            gemm_row_mnk.append(row_shape)
            gemm_extra_columns.append((second_a_slot, epilogue_kind, *fused_slots))
            if stream_k:
                # Non-Final-First, Final-In-Register-Second Stream-K keeps
                # at most (stream_k_slices - 1) prior f32 partial stripes per
                # output tile and one self-cleaning Int32 arrival counter per tile.
                phase_scratch[phase.index] = (
                    out_tiles * max(1, stream_k_slices - 1) * tile[0] * tile[1],
                    out_tiles,
                )
            elif hybrid_tail is not None:
                # In-register final Hybrid DP + Tail-Split-K paired GEMM keeps
                # (t_splits - 1) prior f32 partials for the tail tiles only.
                phase_scratch[phase.index] = (
                    hybrid_tail[2] * max(1, hybrid_tail[3] - 1) * 2 * tile[0] * tile[1],
                    hybrid_tail[2],
                )
            elif splits > 1:
                output_tiles = -(-gemm_shapes[gemm_variant][0] // tile[0]) * -(
                    -gemm_shapes[gemm_variant][1] // tile[1]
                )
                if phase.body.provider == "quack_sm90":
                    # quack's serial split-K keeps one f32 partial region per
                    # output tile plus that tile's completion flag.
                    phase_scratch[phase.index] = (
                        output_tiles * tile[0] * tile[1],
                        output_tiles,
                    )
                else:
                    # FP32 partials of every split of every tile, one counter per tile.
                    # A paired tile holds both products' accumulators.
                    phase_scratch[phase.index] = (
                        output_tiles * splits * tile[0] * tile[1] * (2 if paired else 1),
                        output_tiles,
                    )
            runner_key = ("g0_range", gemm_variant)
            if runner_key not in runner_variants:
                representative_phases.append(phase)
                # Lines are written once every phase's epilogue kind is known.
                runner_variants[runner_key] = (len(runner_variants), 0, [])
            runner_id = runner_variants[runner_key][0]
            # After the GEMM row index: the epilogue kind, then the slots of
            # C, the bias and the epilogue tensors (GEMM_PHASE_SLOT_COLUMN on).
            # The slots resolve like other phases' slots, so the phase loop's
            # L1 prefetch covers all of them: no dependent gemm_table load
            # between the barrier and the GEMM body or before its epilogue.
            gemm_resolved = (
                gemm_slots[-1],
                *((bias_slot - 1,) if bias_slot else ()),
                *fused_slots,
            )
            gemm_resolved_columns[phase.index] = len(gemm_resolved)
            phase_rows.append(
                (
                    runner_id, int(phase.barrier is not None), 0, 0, 0, 0,
                    gemm_index, epilogue_kind, *gemm_resolved,
                )
            )
            gemm_shape = row_shape
            units_this = (
                plan.launch.grid_size
                if (stream_k or hybrid_tail is not None)
                else -(-gemm_shape[0] // tile[0]) * -(-gemm_shape[1] // tile[1]) * splits
            )
            phase_tiles.append(units_this)
            phase_units[phase.index] = units_this
            gemm_variant_units[gemm_variant] = max(
                gemm_variant_units.get(gemm_variant, 0), phase_units[phase.index]
            )
            phase_records.append(
                PhaseEmission(
                    phase.index,
                    phase.region_id,
                    f"{body_symbol}.run_table",
                    body_variant_id,
                    phase.body.provider,
                    phase.body.name,
                    phase.work_item_count,
                    phase.work_item_count,
                    (),
                    phase.barrier.id if phase.barrier else None,
                )
            )
            continue
        if phase.index in grouped_contraction_followers:
            leader_idx = grouped_contraction_followers[phase.index]
            l_sym, l_var_id, l_name = grouped_leader_emissions[leader_idx]
            resolved_columns[phase.index] = 0
            phase_rows.append((0, int(phase.barrier is not None), 0, 0, 0, 0))
            phase_tiles.append(0)
            phase_units[phase.index] = 0
            phase_records.append(
                PhaseEmission(
                    phase.index,
                    phase.region_id,
                    l_sym,
                    l_var_id,
                    phase.body.provider,
                    l_name,
                    phase.work_item_count,
                    0,
                    (),
                    phase.barrier.id if phase.barrier else None,
                )
            )
            continue
        if phase.index in grouped_contraction_leaders:
            grp_phases = grouped_contraction_leaders[phase.index]
            grp_progs = [selected[gp.region_id].program for gp in grp_phases]
            norm_prog = selected[norm_folds[phase.index]].program if phase.index in norm_folds else None
            generated = emit_grouped_warp_row_body(
                grp_progs,
                selection.body,
                plan.launch.grid_size,
                norm=norm_prog,
                turnstile_wait=wr_turnstile_eligible,
            )
            scratch_elements[phase.index] = generated.scratch_elements
            step = generated.work_step
            body_symbol, body_variant_id = body_variant(
                generated,
                ("contraction_grouped", tuple(gp.body.name for gp in grp_phases), generated.source),
                step,
            )
            grouped_leader_emissions[phase.index] = (body_symbol, body_variant_id, selection.body.name)
            slots = [
                _tensor_argument_index(
                    tensor_arguments,
                    _tensor_name(
                        tensor_arguments, grp_progs[0].loads[0].value_id, phase.region_id, "input"
                    ),
                )
            ]
            for gp, gprog in zip(grp_phases, grp_progs, strict=True):
                slots.append(
                    _tensor_argument_index(
                        tensor_arguments,
                        _tensor_name(tensor_arguments, gprog.loads[1].value_id, gp.region_id, "input"),
                    )
                )
                slots.append(
                    _tensor_argument_index(
                        tensor_arguments,
                        _tensor_name(
                            tensor_arguments, selected[gp.region_id].outputs[0], gp.region_id, "output"
                        ),
                    )
                )
            if phase.index in norm_folds:
                norm_region = norm_folds[phase.index]
                slots.extend(
                    _tensor_argument_index(
                        tensor_arguments, _tensor_name(tensor_arguments, value_id, norm_region, "input")
                    )
                    for value_id in dict.fromkeys(
                        load.value_id for load in selected[norm_region].program.loads
                    )
                )
            calls = [(body_symbol, tuple(slots), generated, step)]
            runner_key = (
                (
                    (
                        body_symbol,
                        tuple(_layout_key(tensor_arguments[slot].layout) for slot in slots),
                        step,
                    ),
                ),
                phase.body.scratch.size_bytes,
                scratch_elements.get(phase.index),
                None,
            )
            if runner_key not in runner_variants:
                runner_id = len(runner_variants)
                representative_phases.append(phase)
                scratch_name = f"_scratch_{phase.index}" if phase.body.scratch.size_bytes else "None"
                tensors = ", ".join(
                    _slot_tensor_code(offset, tensor_arguments[slot].layout)
                    for offset, slot in enumerate(slots)
                )
                runner_variants[runner_key] = (
                    runner_id,
                    len(slots),
                    [
                        f"            {body_symbol}(",
                        "                _rotated,",
                        "                _thread,",
                        "                _workers,",
                        f"                ({tensors},),",
                        f"                {scratch_name},",
                        (
                            f"                (phase_counters, {_WR_TS_EPOCH_SLOT}, {_WR_TS_WAIT_EPOCH}),"
                            if wr_turnstile_eligible
                            else "                None,"
                        ),
                        "            )",
                    ],
                )
            runner_id, _, _ = runner_variants[runner_key]
            resolved_columns[phase.index] = len(slots)
            phase_rows.append((runner_id, int(phase.barrier is not None), 0, 0, 0, 0, *slots))
            phase_tiles.append(generated.tile_count)
            phase_units[phase.index] = generated.tile_count
            phase_records.append(
                PhaseEmission(
                    phase.index,
                    phase.region_id,
                    body_symbol,
                    body_variant_id,
                    phase.body.provider,
                    selection.body.name,
                    phase.work_item_count,
                    generated.tile_count,
                    (),
                    phase.barrier.id if phase.barrier else None,
                )
            )
            continue
        # A GEMV counting on decode attention in its interval: size its tiles
        # to fit on the CTAs the attention leaves free, so no CTA runs both
        # and its weight loads overlap the attention.
        free_attention_workers: int | None = None
        if (
            is_warp_row_body(phase.body)
            and phase.counted
            and selected[phase.counted[0]].program.family == "attention"
        ):
            attn_sel = selected[phase.counted[0]]
            producer_tiles = phase_tiles[phase_of_region[phase.counted[0]].index]
            free = plan.launch.grid_size - producer_tiles
            g = getattr(getattr(attn_sel.body.semantic, "semantics", None), "grouping", None)
            short_attn_ctas = (
                g.batch * g.query_heads
                if (
                    g is not None
                    and attn_sel.body.provider == "attention"
                    and os.environ.get("MEGABAKE_ATTN_FREE_O_PROJ", "1") == "1"
                )
                else producer_tiles
            )
            eff_producer_tiles = min(producer_tiles, short_attn_ctas)
            free_eff = plan.launch.grid_size - eff_producer_tiles
            ac_choice = None
            if target_options is not None and hasattr(target_options, "warp_row_choice_for"):
                if g is not None:
                    ac_choice = target_options.warp_row_choice_for(
                        ("attn_consumer", g.batch * g.kv_heads, selection.program.store.shape[1], _reduction_size(selection.program))
                    )
            want_free = (
                ac_choice.counted_mode == "free_cta"
                if ac_choice is not None
                else (free_eff * 2 >= plan.launch.grid_size)
            )
            if want_free and free_eff > 0:
                max_rows = warp_row_free_cta_max_rows(target)
                rows = _interval_row_columns(
                    [selection], free_eff, max_rows=max_rows, target=target
                )
                if rows is not None:
                    free_attention_workers = free_eff
                    if eff_producer_tiles < producer_tiles:
                        free_attn_rotations[phase.index] = eff_producer_tiles
                    if rows > selection.body.tiles.cta_shape[1]:
                        selection = replace(
                            selection,
                            body=_with_row_columns(
                                selection.body, rows, max_rows=max_rows, target=target
                            ),
                        )
                        selected[phase.region_id] = selection
        if phase.index in wait_blocks and is_warp_row_body(phase.body) and phase.body.provider == "contraction":
            # A counted warp-row consumer streams a deeper ring while its
            # producer runs (contraction.WARP_ROW_COUNTED_BYTES).
            deeper = warp_row_counted_stages(selection.body, target=target)
            if deeper is not selection.body:
                selection = replace(selection, body=deeper)
                selected[phase.region_id] = selection
        counting: dict[str, Any] = {}
        if phase.index in wait_blocks:
            counting["wait_block"] = wait_blocks[phase.index]
            if (
                phase.counted
                and phase.index not in partitions
                and is_warp_row_body(selection.body)
                and selection.body.provider == "contraction"
            ):
                prod_phase = phase_of_region[phase.counted[0]]
                prod_sel = selected[prod_phase.region_id]
                if is_warp_row_body(prod_sel.body) and prod_sel.program.family == "contraction":
                    p_tiles = phase_tiles[prod_phase.index]
                    grid_w = plan.launch.grid_size
                    heavy = p_tiles % grid_w
                    if p_tiles > grid_w and 0 < heavy < grid_w:
                        p_ways = 2 if "_paired" in prod_sel.body.name else 1
                        p_tile_cols = prod_sel.body.tiles.cta_shape[1]
                        p_red = prod_sel.body.tiles.reduction_tile[0]
                        c_red = selection.body.tiles.reduction_tile[0]
                        extra_b = p_ways * p_tile_cols * p_red * 2
                        row_b = c_red * 2
                        # Heavy CTAs contend with all grid_w CTAs during the
                        # producer's final partial wave, stretching their tail
                        # by grid_w / heavy relative to isolated streaming.
                        extra_r = max(1, round((grid_w / heavy) * extra_b / row_b))
                        counting["producer_light_ctas"] = grid_w - heavy
                        counting["light_extra_rows"] = extra_r
        if phase.index in publish_bases and _self_publishing(phase.body):
            counting["publish_tile"] = True
        if phase.index in head_publish_bases:
            counting["publish_heads"] = True
        if phase.index in norm_folds:
            counting["norm"] = selected[norm_folds[phase.index]].program
        if selection.body.provider == "contraction":
            counting["target"] = target
            if wr_turnstile_eligible:
                counting["turnstile_wait"] = True
        if selection.body.provider == "attention" and wr_turnstile_eligible:
            counting["turnstile_wait"] = True
        if selection.body.provider == "flash_decode":
            counting["hoist_descriptors"] = True
            if target_options is not None and hasattr(target_options, "flash_choice_for"):
                att = selection.body.semantic.semantics
                g = att.grouping
                k_len = next(
                    (
                        ld.source_shape[2]
                        for ld in selection.program.loads
                        if ld.id == "attention:k" and ld.source_shape and len(ld.source_shape) >= 3
                    ),
                    None,
                )
                if k_len is not None:
                    f_choice = target_options.flash_choice_for(
                        g.batch, g.query_heads, g.kv_heads, g.head_dim, k_len
                    )
                    if f_choice is not None:
                        counting["flash_choice"] = f_choice
        generated = _generate_device_body(
            selection,
            workers=(
                partitions[phase.index][0]
                if phase.index in partitions
                else (free_attention_workers if free_attention_workers is not None else plan.launch.grid_size)
            ),
            **counting,
        )
        flash = getattr(generated, "flash", None)
        flash_kv_cols = getattr(generated, "flash_kv_columns", None)
        if flash is not None:
            flash_symbol, flash_spec = flash
            if flash_symbol not in flash_indices:
                flash_indices[flash_symbol] = len(flash_specs)
                flash_specs[flash_symbol] = flash_spec
            flash_index_of_phase[phase.index] = flash_indices[flash_symbol]
            if flash_kv_cols is not None:
                flash_desc_slots[phase.index] = len(hoisted_flash)
                hoisted_flash.append(
                    (
                        phase.index,
                        flash_symbol,
                        flash_indices[flash_symbol],
                        flash_kv_cols[0],
                        flash_kv_cols[1],
                    )
                )
        if getattr(generated, "staging", False):
            staged_head_dim = max(staged_head_dim, selection.program.store.shape[-1])
        scratch_floats = getattr(generated, "phase_floats", 0)
        scratch_counters = getattr(generated, "phase_counters", 0)
        if scratch_floats or scratch_counters:
            phase_scratch[phase.index] = (scratch_floats, scratch_counters)
        if generated.__dataclass_fields__.get("scratch_elements") is not None:
            scratch_elements[phase.index] = generated.scratch_elements
        elif selection.body.scratch.size_bytes > phase.body.scratch.size_bytes:
            widened_scratch[phase.index] = -(
                -selection.body.scratch.size_bytes // DTYPE_BYTES[selection.program.accumulator_dtype]
            )
        step = generated.work_step
        body_symbol, body_variant_id = body_variant(
            generated, (phase.body.provider, phase.body.name, generated.source), step
        )
        program_input_ids = (
            attention_input_value_ids(selection.program)
            if selection.program.family == "attention"
            else tuple(dict.fromkeys(load.value_id for load in selection.program.loads))
        )
        slots = [
            _tensor_argument_index(
                tensor_arguments,
                _tensor_name(
                    tensor_arguments,
                    value_id,
                    phase.region_id,
                    "input",
                ),
            )
            for value_id in program_input_ids
        ]
        slots.append(
            _tensor_argument_index(
                tensor_arguments,
                _tensor_name(tensor_arguments, selection.outputs[0], phase.region_id, "output"),
            )
        )
        if phase.index in norm_folds:
            # The folded norm's inputs, bound after the output.
            norm_region = norm_folds[phase.index]
            slots.extend(
                _tensor_argument_index(
                    tensor_arguments, _tensor_name(tensor_arguments, value_id, norm_region, "input")
                )
                for value_id in dict.fromkeys(load.value_id for load in selected[norm_region].program.loads)
            )
        calls: list[tuple[str, tuple[int, ...], Any, int]] = [
            (body_symbol, tuple(slots), generated, step)
        ]

        # Phases share a runner when their bodies, slot layouts, and scratch
        # agree; only the slot numbers in the phase table differ.
        flash_index = flash_index_of_phase.get(phase.index)
        runner_key = (
            tuple(
                (
                    symbol,
                    tuple(_layout_key(tensor_arguments[slot].layout) for slot in call_slots),
                    step,
                )
                for symbol, call_slots, _, step in calls
            ),
            phase.body.scratch.size_bytes,
            scratch_elements.get(phase.index),
            flash_index,
        )
        if runner_key not in runner_variants:
            runner_id = len(runner_variants)
            representative_phases.append(phase)
            scratch_name = f"_scratch_{phase.index}" if phase.body.scratch.size_bytes else "None"
            lines: list[str] = []
            column = 0
            for call_index, (symbol, call_slots, call_generated, step) in enumerate(calls):
                tensors = ", ".join(
                    _slot_tensor_code(column + offset, tensor_arguments[slot].layout)
                    for offset, slot in enumerate(call_slots)
                )
                column += len(call_slots)
                lines.extend(
                    (
                        f"            {symbol}(",
                        "                _rotated,",
                        "                _thread,",
                        "                _workers,",
                        f"                ({tensors},),",
                        f"                {scratch_name if call_index == 0 else 'None'},",
                        (
                            (
                                f"                (phase_counters, phase_table[phase, 4], phase_table[phase, 5], {_WR_TS_EPOCH_SLOT}, {_WR_TS_WAIT_EPOCH}),"
                                if (wr_turnstile_eligible and phase.body.provider == "contraction")
                                else "                (phase_counters, phase_table[phase, 4], phase_table[phase, 5]),"
                            )
                            if call_index == 0
                            and (
                                phase.index in wait_blocks
                                or (phase.index in publish_bases and _self_publishing(phase.body))
                            )
                            else f"                (phase_counters, {_WR_TS_EPOCH_SLOT}, {_WR_TS_WAIT_EPOCH}),"
                            if call_index == 0
                            and wr_turnstile_eligible
                            and phase.body.provider == "contraction"
                            else "                (phase_floats, phase_counters, "
                            "phase_table[phase, 4], phase_table[phase, 5]"
                            + (
                                ", phase_table[phase, " + _HEAD_PUBLISH_COLUMN + "]"
                                if call_index == 0 and phase.index in head_publish_bases
                                else ""
                            )
                            + (
                                ", _attention_staging"
                                if getattr(call_generated, "staging", False)
                                else ""
                            )
                            + (
                                f", flash_values[{flash_index}]"
                                if call_index == 0 and flash_index is not None
                                else ""
                            )
                            + (
                                ", (tma_descriptors.iterator + phase_table[phase, "
                                + _FLASH_DESC_COLUMN
                                + "]).toint()"
                                if call_index == 0
                                and flash_index is not None
                                and phase.index in flash_desc_slots
                                else ""
                            )
                            + (
                                ", " + _FLASH_MBAR_STORAGE
                                if call_index == 0 and flash_index is not None
                                else ""
                            )
                            + (
                                f", {_WR_TS_EPOCH_SLOT}, {_WR_TS_WAIT_EPOCH}"
                                if call_index == 0 and getattr(call_generated, "internal_turnstile", False)
                                else ""
                            )
                            + "),"
                            if getattr(call_generated, "phase_floats", 0)
                            or getattr(call_generated, "phase_counters", 0)
                            else "                None,"
                        ),
                        "            )",
                    )
                )
            runner_variants[runner_key] = (runner_id, column, lines)
        runner_id, _, _ = runner_variants[runner_key]
        if getattr(generated, "internal_turnstile", False):
            internal_ts_runners.add(runner_id)
        if (
            phase.body.provider == "generic"
            and len(calls) == 1
            and not phase.recompute
            and not phase.counted
            and scratch_name == "None"
            and not getattr(generated, "phase_floats", 0)
            and not getattr(generated, "phase_counters", 0)
            and generated.tile_count == 1
        ):
            batchable_u1_runners.add(runner_id)
        resolved_columns[phase.index] = sum(len(call_slots) for _, call_slots, _, _ in calls)
        phase_rows.append(
            (
                runner_id,
                int(phase.barrier is not None),
                0,
                0,
                0,
                0,
                *(slot for _, call_slots, _, _ in calls for slot in call_slots),
            )
        )
        phase_tiles.append(max(call[2].tile_count for call in calls))
        phase_units[phase.index] = phase_tiles[-1]
        if phase.index in folded_norm_phases:
            # Its readers compute it themselves.
            phase_tiles[-1] = 0
            phase_units[phase.index] = 0
        phase_records.append(
            PhaseEmission(
                phase.index,
                phase.region_id,
                body_symbol,
                body_variant_id,
                phase.body.provider,
                selection.body.name,
                phase.work_item_count,
                generated.tile_count,
                (),
                phase.barrier.id if phase.barrier else None,
            )
        )

    # Phases of one barrier interval run concurrently, so each takes its own
    # phase-scratch region; later intervals reuse the regions.
    # Counter slots 0 and 1 hold the stall region's address (X0.3).
    float_elements = 0
    counter_count = STALL_COUNTER_SLOTS + wait_counters
    float_offset, counter_offset = 0, STALL_COUNTER_SLOTS + wait_counters
    for index, phase in enumerate(plan.phases):
        floats, counters = phase_scratch.get(phase.index, (0, 0))
        if floats or counters:
            if floats:
                # Split-K workspaces vector-copy f32 (16-byte alignment).
                float_offset = _round_up(float_offset, 4)
            row = phase_rows[index]
            phase_rows[index] = (*row[:4], float_offset, counter_offset, *row[6:])
            float_offset += floats
            counter_offset += counters
            float_elements = max(float_elements, float_offset)
            counter_count = max(counter_count, counter_offset)
        if phase.barrier is not None:
            float_offset, counter_offset = 0, STALL_COUNTER_SLOTS + wait_counters
    def _spread_split(spec, gemm_variant) -> bool:
        """Whether the variant takes the spread split-K fixup."""
        return bool(
            split_spread_enabled()
            and spec["splits"] > 1
            and spec["swap_ab"]
            and not spec["paired"]
            # Every split waits on its tile's others: one wave of items.
            and gemm_variant_units.get(gemm_variant, 0) <= plan.launch.grid_size
        )

    # Counted GEMM rows: column 4 is the mode (1 publishes per output tile,
    # 2 waits per K tile), column 5 the counter base. Unsplit GEMM rows use
    # neither column otherwise. A split-K consumer's columns 4 and 5 locate
    # its partials, so its mode and base go in two trailing columns
    # (_SPLIT_WAIT_COLUMN).
    split_waits = {
        phase.index: gemm_wait_bases[phase.index]
        for phase in plan.phases
        if phase.index in gemm_wait_bases and split_k(phase.body) > 1
    }
    split_wait_variants = {
        gemm_rows[gemm_of_phase[index]][0] for index in split_waits
    }
    for index, phase in enumerate(plan.phases):
        if phase.index in publish_bases and (
            phase.index in gemm_wait_bases or phase.index in gemv_wait_bases
        ):
            raise UnsupportedCodegen(f"phase {phase.index} would both publish and wait")
        if phase.index in publish_bases:
            row = phase_rows[index]
            phase_rows[index] = (*row[:4], 1, publish_bases[phase.index], *row[6:])
        if phase.index in gemm_wait_bases and phase.index not in split_waits:
            row = phase_rows[index]
            phase_rows[index] = (*row[:4], 2, gemm_wait_bases[phase.index], *row[6:])
        if phase.index in gemv_wait_bases:
            # A GEMV has no phase scratch, so its columns 4 and 5 are free.
            row = phase_rows[index]
            if row[4] or row[5]:
                raise UnsupportedCodegen(f"counted GEMV phase {phase.index} has phase scratch")
            phase_rows[index] = (*row[:4], 2, gemv_wait_bases[phase.index], *row[6:])

    # Zero-copy horizontal sibling grouping (Q, K, V) on quack_sm90: merge
    # consecutive plain unsplit phases in one barrier interval sharing the same
    # activation slot B, token rows N, reduction K, and tile_n into one
    # run_grouped_table call. gemm_rows stays untouched so gemm_prologue still
    # builds each sibling's exact (A, B, D) TMA descriptors.
    if (
        os.environ.get("MEGABAKE_QUACK_GROUP_SIBLINGS", "1") == "1"
        and gemm_impl is not None
        and gemm_impl.PROVIDER_NAME == "quack_sm90"
    ):
        def _sibling_info(pos: int):
            p = plan.phases[pos]
            if (
                p.index not in gemm_of_phase
                or p.recompute
                or p.counted
                or p.index in partitions
                or p.index in publish_bases
                or p.index in gemm_wait_bases
                or phase_units.get(p.index, 0) <= 0
            ):
                return None
            g_idx = gemm_of_phase[p.index]
            row = gemm_rows[g_idx]
            variant = row[0]
            spec = gemm_variant_specs[variant]
            epilogue_kind = phase_rows[pos][6 + GEMM_PHASE_KIND_COLUMN]
            if (
                spec["splits"] != 1
                or spec["paired"]
                or spec["add_to_output"]
                or spec["c_operand"] is not None
                or spec["bias"]
                or not spec["swap_ab"]
                or spec.get("stream_k")
                or epilogue_kind != 0
            ):
                return None
            m_val, n_val, k_val, _ = gemm_row_mnk[g_idx]
            tile_m, tile_n = gemm_kernel_tiles[variant]
            if m_val % tile_m != 0:
                return None
            b_slot = row[2]
            return (g_idx, variant, spec["scratch"], b_slot, m_val, n_val, k_val, tile_m, tile_n)

        interval_start = 0
        for pos, phase in enumerate(plan.phases):
            if phase.barrier is None and pos + 1 < len(plan.phases):
                continue
            run: list[tuple[int, tuple[Any, ...]]] = []

            def _flush_run(group: list[tuple[int, tuple[Any, ...]]]) -> None:
                if len(group) < 2:
                    return
                first_pos, first_info = group[0]
                _, _, scratch_b, _, _, n_val, k_val, tile_m, tile_n = first_info
                seg_tiles = tuple(info[4] // tile_m for _, info in group)
                max_m = max(info[4] for _, info in group)
                grouped_key = (
                    "grouped",
                    (tile_m, tile_n),
                    scratch_b,
                    n_val,
                    max_m,
                    k_val,
                    seg_tiles,
                )
                if grouped_key not in gemm_variants:
                    grouped_variant = len(gemm_variants)
                    gemm_variants[grouped_key] = grouped_variant
                    gemm_kernel_tiles[grouped_variant] = (tile_m, tile_n)
                    gemm_shapes.append((max_m, n_val, k_val, True))
                    grouped_template_variant[grouped_variant] = next(
                        info[1] for _, info in group if info[4] == max_m
                    )
                    symbol = f"_gemm_{grouped_variant}"
                    variants[("g0_range", grouped_key)] = (symbol, len(variants), None)
                    gemm_variant_specs[grouped_variant] = {
                        "symbol": symbol,
                        "scratch": scratch_b,
                        "splits": 1,
                        "bias_features": 0,
                        "swap_ab": True,
                        "bias": False,
                        "paired": False,
                        "c_operand": None,
                        "add_to_output": False,
                        "mnk": (max_m, n_val, k_val),
                        "stream_k": False,
                        "segment_tiles": seg_tiles,
                    }
                    runner_variants[("g0_range", grouped_variant)] = (len(runner_variants), 0, [])
                grouped_variant = gemm_variants[grouped_key]
                for _, info in group:
                    grouped_sibling_alias.setdefault(info[1], grouped_variant)
                grouped_runner_id = runner_variants[("g0_range", grouped_variant)][0]
                old_row = phase_rows[first_pos]
                phase_rows[first_pos] = (grouped_runner_id, *old_row[1:])
                total_units = sum(seg_tiles) * -(-n_val // tile_n)
                phase_units[plan.phases[first_pos].index] = total_units
                phase_tiles[first_pos] = total_units
                for abs_pos, _ in group[1:]:
                    phase_units[plan.phases[abs_pos].index] = 0
                    phase_tiles[abs_pos] = 0

            for cur in range(interval_start, pos + 1):
                info = _sibling_info(cur)
                if info is None:
                    p_cur = plan.phases[cur]
                    if (
                        p_cur.body.provider == "generic"
                        and not p_cur.recompute
                        and phase_units.get(p_cur.index, 0) <= 1
                    ):
                        continue
                    _flush_run(run)
                    run = []
                    continue
                if run:
                    prev = run[-1][1]
                    if (
                        info[0] == prev[0] + 1
                        and info[2] == prev[2]
                        and info[3] == prev[3]
                        and info[5] == prev[5]
                        and info[6] == prev[6]
                        and info[7] == prev[7]
                        and info[8] == prev[8]
                    ):
                        run.append((cur, info))
                        continue
                    _flush_run(run)
                run = [(cur, info)]
            _flush_run(run)
            interval_start = pos + 1

    # Phases in one barrier interval run concurrently, so each starts where the
    # previous phase's tiles ended. Recompute phases run every tile on every
    # CTA; rotation -1 marks them.
    tma_providers = {"quack_sm90", "g0_range"}
    recompute_tma_indices: set[int] = set()
    iv_start = 0
    for pos, p_iv in enumerate(plan.phases):
        if p_iv.barrier is None and pos + 1 < len(plan.phases):
            continue
        iv_slice = plan.phases[iv_start : pos + 1]
        if any(p.body.provider in tma_providers for p in iv_slice):
            for p in iv_slice:
                if p.recompute:
                    recompute_tma_indices.add(p.index)
        iv_start = pos + 1
    offset = 0
    for index, phase in enumerate(plan.phases):
        if index == 0 or plan.phases[index - 1].barrier is not None:
            offset = 0
        row = phase_rows[index]
        if phase.recompute:
            rot_mark = -2 if phase.index in recompute_tma_indices else -1
            phase_rows[index] = (*row[:2], rot_mark, *row[3:])
            continue
        if phase.index in partitions:
            # Partitioned phases start at their share's first CTA.
            cap, first = partitions[phase.index]
            phase_rows[index] = (*row[:2], (offset + first) % plan.launch.grid_size, *row[3:])
            continue
        if phase.index in free_attn_rotations:
            phase_rows[index] = (*row[:2], free_attn_rotations[phase.index] % plan.launch.grid_size, *row[3:])
            offset += phase_tiles[index]
            continue
        phase_rows[index] = (*row[:2], offset % plan.launch.grid_size, *row[3:])
        offset += phase_tiles[index]
    def _has_physical_war_hazard(
        cur_end_index: int,
        non_waiting_phase_indices: set[int],
    ) -> bool:
        """True if any non-waiting phase after ``cur_end_index`` writes to
        physical workspace bytes reused from an allocation released at
        ``cur_end_index + 1`` (prevents WAR races when deleting a grid barrier)."""
        if not non_waiting_phase_indices:
            return False
        released = [
            (a.offset_bytes, a.offset_bytes + a.size_bytes)
            for a in plan.storage.workspace
            if a.lifetime.end_phase == cur_end_index + 1
        ]
        if not released:
            return False
        written = [
            (a.offset_bytes, a.offset_bytes + a.size_bytes)
            for a in plan.storage.workspace
            if a.lifetime.start_phase in non_waiting_phase_indices
        ]
        for r_start, r_end in released:
            for w_start, w_end in written:
                if r_start < w_end and w_start < r_end:
                    return True
        return False

    # Producer-only RMSNorm -> QuackGemmSm90 turnstile: drop the grid barrier
    # between a lone multi-row reduction (rows <= workers) and a following
    # interval whose active phases are all quack_sm90 GEMMs reading its output
    # as B. Disabled under CTA_TIMER so per-interval barrier stamps stay clean.
    turnstile_signals: dict[int, int] = {}
    turnstile_waits: dict[int, int] = {}
    turnstile_cleared_barriers: set[int] = set()
    pre_body_turnstile_runners: set[int] = set()
    num_turnstiles = 0
    ts_arrived_slot = 0
    ts_epoch_slot = 0
    _turnstile_env = os.environ.get("MEGABAKE_NORM_TURNSTILE")
    _turnstile_on = (
        (_turnstile_env == "1")
        if _turnstile_env is not None
        else (getattr(target_options, "norm_turnstile", True) if target_options is not None else True)
    )
    if (
        _turnstile_on
        and gemm_impl is not None
        and gemm_impl.PROVIDER_NAME == "quack_sm90"
        and not CTA_TIMER
        and stall_inject_phase() is None
    ):
        _graph_vals = plan.graph.values if plan.graph is not None else {}

        def _root_storage(arg: TensorArgument) -> str:
            val = _graph_vals.get(arg.value_id)
            if val is not None and val.storage_relation.storage_id:
                return val.storage_relation.storage_id
            return arg.storage_id

        for i, phase_i in enumerate(plan.phases):
            if i + 1 >= len(plan.phases):
                continue
            is_sole = (i == 0 or plan.phases[i - 1].barrier is not None) and (
                phase_i.barrier is not None
            )
            if not is_sole:
                continue
            units_i = phase_units.get(phase_i.index, 0)
            if (
                phase_i.recompute
                or phase_i.counted
                or phase_i.body.provider != "generic"
                or selected[phase_i.region_id].program.family != "reduction"
                or not (0 < units_i <= plan.launch.grid_size)
                or phase_i.index in partitions
            ):
                continue
            norm_out_slot = phase_rows[i][6 + resolved_columns[phase_i.index] - 1]
            norm_arg = tensor_arguments[norm_out_slot]
            norm_storage = _root_storage(norm_arg)
            norm_elems = math.prod(norm_arg.layout.shape) if norm_arg.layout is not None else -1
            # Find the next barrier interval (i + 1 .. j).
            j = i + 1
            while j < len(plan.phases) and plan.phases[j].barrier is None:
                j += 1
            active_next = [
                p
                for p in plan.phases[i + 1 : j + 1]
                if phase_units.get(p.index, 0) > 0
            ]
            if not active_next:
                continue
            gemm_readers = []
            non_readers = []
            for p in active_next:
                if (
                    p.index in gemm_of_phase
                    and not p.recompute
                    and p.index not in partitions
                    and _root_storage(tensor_arguments[gemm_rows[gemm_of_phase[p.index]][2]]) == norm_storage
                    and getattr(tensor_arguments[gemm_rows[gemm_of_phase[p.index]][2]].layout, "offset_elements", 0)
                    == getattr(norm_arg.layout, "offset_elements", 0)
                    and math.prod(tensor_arguments[gemm_rows[gemm_of_phase[p.index]][2]].layout.shape) == norm_elems
                    and _root_storage(tensor_arguments[gemm_rows[gemm_of_phase[p.index]][1]]) != norm_storage
                    and _root_storage(tensor_arguments[gemm_rows[gemm_of_phase[p.index]][3]]) != norm_storage
                ):
                    gemm_readers.append(p)
                else:
                    non_readers.append(p)
            if not gemm_readers:
                continue
            # Non-GEMM phases sharing the interval (e.g. trailing scalar
            # counter increments alongside lm_head) are safe iff none of their
            # slots reference the norm output storage.
            independent_ok = True
            for p in non_readers:
                if p.index in gemm_of_phase:
                    g_r = gemm_rows[gemm_of_phase[p.index]]
                    g_slots = [g_r[1], g_r[2], g_r[3]]
                    if any(_root_storage(tensor_arguments[s]) == norm_storage for s in g_slots):
                        independent_ok = False
                        break
                else:
                    n_cols = resolved_columns.get(p.index, 0)
                    p_slots = phase_rows[p.index][6 : 6 + n_cols]
                    if any(_root_storage(tensor_arguments[s]) == norm_storage for s in p_slots):
                        independent_ok = False
                        break
            if not independent_ok or _has_physical_war_hazard(
                i, {p.index for p in non_readers}
            ):
                continue
            num_turnstiles += 1
            turnstile_signals[i] = num_turnstiles
            for p in gemm_readers:
                turnstile_waits[p.index] = num_turnstiles
            # Disjoint-CTA RMSNorm placement: move RMSNorm onto idle CTAs so
            # the following GEMM's CTAs start weight preloading right away
            # instead of serializing behind the norm phase. Allows multi-row
            # disjoint execution (e.g. 4 free CTAs x 8 rows on Gate+Up) when
            # the per-CTA row count fits the A-preload window.
            workers_g = plan.launch.grid_size
            gemm_units_sum = sum(phase_units.get(p.index, 0) for p in gemm_readers)
            free_ctas = workers_g - gemm_units_sum
            max_rows_per_cta = int(os.environ.get("MEGABAKE_DISJOINT_NORM_MAX_ROWS", "1"))
            if (
                os.environ.get("MEGABAKE_DISJOINT_NORM_TURNSTILE", "1") == "1"
                and not non_readers
                and 0 < gemm_units_sum
                and free_ctas > 0
                and -(-units_i // min(units_i, free_ctas)) <= max_rows_per_cta
            ):
                cap_ctas = min(units_i, free_ctas)
                partitions[phase_i.index] = (cap_ctas, gemm_units_sum)
                row_i = phase_rows[i]
                phase_rows[i] = (*row_i[:2], gemm_units_sum % workers_g, *row_i[3:])
            elif (
                len(gemm_readers) == 1
                and gemm_units_sum > workers_g
                and (gemm_units_sum % workers_g) > 0
                and units_i <= workers_g - (gemm_units_sum % workers_g)
            ):
                # Rotate RMSNorm onto the tail CTAs that execute one fewer wave
                # of the following wide GEMM (e.g. LM_head) so norm latency is
                # hidden behind the final partial wave.
                tail_start = gemm_units_sum % workers_g
                row_i = phase_rows[i]
                phase_rows[i] = (*row_i[:2], tail_start, *row_i[3:])
        if num_turnstiles > 0:
            # Separate ts_arrived_slot and ts_epoch_slot by 32 Int32s (128 B =
            # 1 cache line) so RMSNorm's atomic_add on ts_arrived_slot never
            # false-shares with waiting GEMM CTAs polling ts_epoch_slot.
            ts_arrived_slot = counter_count
            ts_epoch_slot = counter_count + max(32, num_turnstiles)
            counter_count = ts_epoch_slot + 1
            for sig_pos in turnstile_signals:
                turnstile_cleared_barriers.add(sig_pos)
                row = phase_rows[sig_pos]
                phase_rows[sig_pos] = (row[0], 0, *row[2:])
                phase_records[sig_pos] = replace(phase_records[sig_pos], barrier=None)
    elif wr_turnstile_eligible:
        # Warp-row cross-barrier weight-prefetch turnstile: drop the global
        # grid barrier after a warp-row producer interval (QKV, o_proj,
        # down_proj) so the next interval's CTAs issue cp.async weight loads
        # immediately and only wait on the producer's turnstile counter right
        # before reading the producer's output activation.
        _graph_vals = plan.graph.values if plan.graph is not None else {}

        def _wr_root_storage(arg: TensorArgument) -> str:
            val = _graph_vals.get(arg.value_id)
            if val is not None and val.storage_relation.storage_id:
                return val.storage_relation.storage_id
            return arg.storage_id

        def _phase_storages(p_pos: int, p_obj: Any) -> set[str]:
            n_cols = resolved_columns.get(p_obj.index, 0)
            p_slots = phase_rows[p_pos][6 : 6 + n_cols]
            return {_wr_root_storage(tensor_arguments[s]) for s in p_slots}

        def _phase_output_storages(p_obj: Any) -> set[str]:
            outs: set[str] = set()
            grp = grouped_contraction_leaders.get(p_obj.index)
            targets = grp if grp is not None else (p_obj,)
            for t in targets:
                sel_t = selected[t.region_id]
                for vid in sel_t.outputs:
                    val = _graph_vals.get(vid)
                    if val is not None and val.storage_relation.storage_id:
                        outs.add(val.storage_relation.storage_id)
                    else:
                        outs.add(vid)
            return outs

        # Split plan.phases into barrier intervals (start..end inclusive).
        iv_bounds: list[tuple[int, int]] = []
        iv_start = 0
        for pos_idx, ph in enumerate(plan.phases):
            if ph.barrier is not None or pos_idx + 1 == len(plan.phases):
                iv_bounds.append((iv_start, pos_idx))
                iv_start = pos_idx + 1

        workers_g = plan.launch.grid_size
        pos_of_phase_idx = {ph.index: pos_i for pos_i, ph in enumerate(plan.phases)}
        for b_idx in range(len(iv_bounds)):
            cur_s, cur_e = iv_bounds[b_idx]
            active_cur = [
                (pos_k, plan.phases[pos_k])
                for pos_k in range(cur_s, cur_e + 1)
                if phase_units.get(plan.phases[pos_k].index, 0) > 0
            ]
            # First emit any intra-interval contraction->contraction turnstiles
            # (e.g. gate+up -> down_proj) in strict phase order so turnstile
            # epochs remain strictly monotonic.
            for pos_k, ph_k in active_cur:
                cons_idx = wr_turnstile_mlp_pairs.get(ph_k.index)
                if cons_idx is not None and phase_units.get(cons_idx, 0) > 0:
                    num_turnstiles += 1
                    turnstile_signals[pos_k] = num_turnstiles
                    turnstile_waits[cons_idx] = num_turnstiles
            if b_idx + 1 >= len(iv_bounds):
                continue
            nxt_s, nxt_e = iv_bounds[b_idx + 1]
            if plan.phases[cur_e].barrier is None:
                continue
            active_nxt = [
                (pos_k, plan.phases[pos_k])
                for pos_k in range(nxt_s, nxt_e + 1)
                if phase_units.get(plan.phases[pos_k].index, 0) > 0
            ]
            if not active_cur or not active_nxt:
                continue
            sig_pos, p_sig = active_cur[-1]
            sig_units = phase_units.get(p_sig.index, 0)
            if (
                p_sig.recompute
                or not is_warp_row_body(p_sig.body)
                or p_sig.body.provider != "contraction"
                or p_sig.index in partitions
                or sig_units <= 0
            ):
                continue
            # Every earlier non-recomputed active phase in the producer interval
            # must be counted on by p_sig so p_sig's completion implies the whole
            # interval has published its outputs; recomputed phases execute on
            # every CTA before p_sig, so when all CTAs are covered by p_sig
            # (or its free-CTA paired counted producer) they are complete too.
            has_recompute_prev = any(p_prev.recompute for _, p_prev in active_cur[:-1])
            recompute_covered = (
                sig_units >= workers_g
                or (
                    p_sig.index in free_attn_rotations
                    and sig_units + free_attn_rotations[p_sig.index] >= workers_g
                )
            )
            if (has_recompute_prev and not recompute_covered) or any(
                (not p_prev.recompute) and p_prev.region_id not in p_sig.counted
                for _, p_prev in active_cur[:-1]
            ):
                continue
            if any(p.index in partitions for _, p in active_nxt):
                continue
            prod_outs = _phase_output_storages(p_sig)
            first_pos, p_first = active_nxt[0]
            rest_nxt = active_nxt[1:]

            if (
                not p_first.recompute
                and not p_first.counted
                and is_warp_row_body(p_first.body)
                and p_first.body.provider == "contraction"
            ):
                # Contraction consumer (QKV, gate+up, lm_head): preloads
                # cp.async weight stages before waiting on ts_epoch_slot.
                # Any trailing counted consumer (e.g. down_proj) is safe when
                # every CTA runs p_first; any uncounted trailing phase (e.g.
                # pos+1) is safe iff it does not touch prod_outs.
                ok = True
                for r_pos, p_other in rest_nxt:
                    if p_first.region_id in p_other.counted:
                        if phase_units.get(p_first.index, 0) < workers_g:
                            ok = False
                            break
                    elif _phase_storages(r_pos, p_other) & prod_outs:
                        ok = False
                        break
                if ok and not _has_physical_war_hazard(
                    cur_e,
                    {
                        p_other.index
                        for _, p_other in rest_nxt
                        if p_first.region_id not in p_other.counted
                    },
                ):
                    num_turnstiles += 1
                    turnstile_signals[sig_pos] = num_turnstiles
                    turnstile_waits[p_first.index] = num_turnstiles
                    turnstile_cleared_barriers.add(cur_e)
            elif (
                not p_first.recompute
                and p_first.body.provider in {"flash_decode", "attention"}
            ):
                # Attention consumer (QKV -> Attention + free_cta o_proj):
                # Attention waits on QKV's turnstile before reading Q/K/V,
                # while free_cta o_proj immediately preloads W_o weights.
                ok = True
                for r_pos, p_other in rest_nxt:
                    if p_first.region_id not in p_other.counted:
                        ok = False
                        break
                    if _phase_storages(r_pos, p_other) & prod_outs:
                        ok = False
                        break
                if ok and not _has_physical_war_hazard(
                    cur_e, {p_other.index for _, p_other in rest_nxt}
                ):
                    num_turnstiles += 1
                    turnstile_signals[sig_pos] = num_turnstiles
                    turnstile_waits[p_first.index] = num_turnstiles
                    turnstile_cleared_barriers.add(cur_e)
                    if phase_rows[first_pos][0] not in internal_ts_runners:
                        pre_body_turnstile_runners.add(phase_rows[first_pos][0])
        if num_turnstiles > 0:
            ts_arrived_slot = counter_count
            ts_epoch_slot = counter_count + max(32, num_turnstiles)
            counter_count = ts_epoch_slot + 1
            for clr_pos in turnstile_cleared_barriers:
                row = phase_rows[clr_pos]
                phase_rows[clr_pos] = (row[0], 0, *row[2:])
                phase_records[clr_pos] = replace(phase_records[clr_pos], barrier=None)

    # X1.1/X1.2: a producer warp loads every GEMM's weights into one
    # persistent page ring (HopperWgmmaGemmPersistentKernel.ring_pages). It
    # needs swapAB decode GEMMs whose stages are 64-row weight pages and
    # activation slots of one token tile (ring_token_rows), split-K or not.
    # The producer is a whole warpgroup: ptxas budgets registers per
    # warpgroup, so one extra warp would cap every thread at 168 registers;
    # setmaxnreg moves them to the body warpgroups instead (_split_roles).
    token_rows = {tile[1] for tile in gemm_kernel_tiles.values()}
    producer = (
        has_gemm
        # quack GEMMs (bodies/cuda/sm90/quack_table.py) do not use the ring.
        and (gemm_impl is None or getattr(gemm_impl, "USES_PRODUCER_RING", True))
        and producer_warp_enabled()
        and plan.launch.threads_per_block % 128 == 0
        and plan.launch.threads_per_block <= 256
        and len(token_rows) == 1
        and next(iter(token_rows)) in ring_token_rows()
        and all(
            (spec["splits"] == 1 or ring_split_enabled())
            and spec["swap_ab"]
            and gemm_kernel_tiles[variant][0] == (128 if spec["paired"] else 64)
            for variant, spec in gemm_variant_specs.items()
        )
    )
    ring_rows = next(iter(token_rows), 16)
    # A page: 64 weight rows and a B slot of the token rows; the epilogue's
    # four 64 x min(32, rows) BF16 stages (_sm90_compute_tile_shape_or_override).
    ring_page_bytes = (64 * 64 + ring_rows * 64) * 2
    ring_epilogue_bytes = 4 * 64 * min(32, ring_rows) * 2
    ring_pages = 0
    if producer:
        # The ring keeps GEMM state in shared memory across phases, so every
        # body gets the scratch its widened config uses: widening to the
        # launch's CTA adds a statistic and a head-dim row per warp to decode
        # attention, and sized by the plan body its chunk scores overran into
        # the ring's mbarriers (Llama-3.2-1B decode, batch 32 and 64, 2,048
        # cached tokens: illegal instruction).
        # shortcut: kernels without the ring keep the plan body's size; the
        # overrun lands in phase-local GEMM storage. Size them too once such
        # a kernel keeps GEMM state across phases (weight streaming's tag).
        ring_scratch = {**scratch_elements, **widened_scratch}
        # As many pages as shared memory holds next to the generic bodies'
        # scratch, up to MEGABAKE_RING_PAGES (X1.0: the gain saturates at
        # 20-24 pages of 8 KiB); below 8 pages the producer cannot run ahead.
        target = plan.selection.target
        budget = target.max_shared_memory_per_cta if target is not None else 227 * 1024
        free = budget - _generic_scratch_bytes(
            _representative_scratch_plan(plan, representative_phases), ring_scratch
        ) - 1024 - 1024 - ring_epilogue_bytes
        # The staging planner sizes the ring from the plan and the device
        # tree (plan.mapping). Without a mapping, on a tree that was not
        # measured, or with MEGABAKE_RING_PAGES set, the fixed count applies.
        staging = (
            plan.mapping.staging
            if plan.mapping is not None and plan.mapping.tree.measured
            else None
        )
        wanted = (
            staging.ring_pages
            if staging is not None and not ring_pages_forced()
            else producer_ring_pages()
        )
        ring_pages = min(wanted, free // ring_page_bytes) // 2 * 2
        if ring_pages < 8 or (staging is not None and not staging.producer):
            producer, ring_pages = False, 0
        else:
            scratch_elements = ring_scratch
    if gemm_wait_bases and not ring_pages:
        raise UnsupportedCodegen(
            "counted GEMMs wait in the ring-mode B loader; set MEGABAKE_COUNTED_GEMM=0"
        )
    # quack GEMMs share one stage buffer sized to the shared memory the other
    # bodies leave (quack_table.shared_capacity); decode attention borrows it
    # outside GEMM phases. The producer warpgroup stays in the CTA, idle, so
    # the role split's register budget (216/64) holds as with G0's ring.
    quack_capacity = None
    shared_union = False
    if gemm_impl is not None and hasattr(gemm_impl, "shared_capacity"):
        target = plan.selection.target
        budget = target.max_shared_memory_per_cta if target is not None else 227 * 1024
        scratch_plan_check = _representative_scratch_plan(plan, representative_phases)
        generic_bytes = _generic_scratch_bytes(scratch_plan_check, scratch_elements)
        # Union _gemm_scratch with _WorkerScratch when generic bodies (e.g.
        # B=1 warp-row contractions at 116-144 KiB) never share a barrier
        # interval with a table GEMM and carry no persistent mbarriers/descs.
        can_union = (
            not producer
            and generic_bytes > 40 * 1024
            and all(
                not p.body.pipeline.descriptors
                for p in scratch_plan_check.phases
                if not is_table_gemm(p.body.provider)
            )
        )
        if can_union:
            interval_has_gemm = False
            interval_has_generic_scratch = False
            for p in plan.phases:
                if is_table_gemm(p.body.provider):
                    interval_has_gemm = True
                elif not p.recompute and (
                    _phase_has_scratch_fields(p) or p.index in scratch_elements
                ):
                    interval_has_generic_scratch = True
                if interval_has_gemm and interval_has_generic_scratch:
                    can_union = False
                    break
                if p.barrier is not None:
                    interval_has_gemm = False
                    interval_has_generic_scratch = False
        try:
            if can_union:
                quack_capacity = gemm_impl.shared_capacity(budget - 1024)
                shared_union = True
            else:
                quack_capacity = gemm_impl.shared_capacity(budget - generic_bytes - 1024)
        except ValueError as error:
            raise UnsupportedCodegen(str(error)) from error
        for spec in gemm_variant_specs.values():
            spec["capacity"] = quack_capacity
    role_split = producer or (
        quack_capacity is not None
        and gemm_impl.keeps_producer_warpgroup()
        and producer_warp_enabled()
        and plan.launch.threads_per_block % 128 == 0
        and plan.launch.threads_per_block <= 256
    )
    launch_threads = plan.launch.threads_per_block + (128 if role_split else 0)
    has_tma_descriptors = bool(has_gemm or hoisted_flash)
    cache_tma_desc = bool(
        has_tma_descriptors
        and not ring_pages
        and os.environ.get("MEGABAKE_CACHE_TMA_DESC", "1") == "1"
    )
    is_quack_impl = gemm_impl is not None and getattr(gemm_impl, "PROVIDER_NAME", "") == "quack_sm90"
    persistent_mbar = False
    persistent_pool_reps: dict[tuple[tuple[int, int], bool], int] = {}
    next_mbar = 0
    next_flag = 0
    if (
        has_gemm
        and quack_capacity is not None
        and not shared_union
        and is_quack_impl
        and not any(spec.get("c_operand") is not None for spec in gemm_variant_specs.values())
        and os.environ.get("MEGABAKE_PERSISTENT_MBAR", "1") == "1"
    ):
        from .sm90.quack_gemm import MAX_FLAGS, MAX_MBARRIERS

        # Pack one persistent mbarrier pool per distinct (tile, paired)
        # signature so mixed tile_m/tile_n variants share QuackSharedStorage
        # without colliding on stage count or TMA tx_count.
        pool_offsets: dict[tuple[tuple[int, int], bool], tuple[int, int]] = {}
        fits_all = True
        for v, spec in gemm_variant_specs.items():
            sig = (gemm_kernel_tiles[v], bool(spec.get("paired")))
            if sig not in pool_offsets:
                tm_k, tn_k = sig[0]
                stage_bytes = (tm_k * 64 + tn_k * 64) * 2
                # Conservative upper bound on quack's ab_stage within quack_capacity.
                max_ab_stage = min(24, max(1, (quack_capacity + 1024) // max(1, stage_bytes)))
                need_mbars = 2 * max_ab_stage
                if next_mbar + need_mbars > MAX_MBARRIERS or next_flag + 4 > MAX_FLAGS:
                    fits_all = False
                    break
                pool_offsets[sig] = (next_mbar, next_flag)
                persistent_pool_reps[sig] = v
                next_mbar += need_mbars
                next_flag += 4
        if fits_all and pool_offsets:
            persistent_mbar = True
            for v, spec in gemm_variant_specs.items():
                sig = (gemm_kernel_tiles[v], bool(spec.get("paired")))
                m_off, f_off = pool_offsets[sig]
                spec["mbar_offset"] = m_off
                spec["flag_offset"] = f_off
    for gemm_variant, spec in gemm_variant_specs.items():
        kinds = variant_epilogues.get(gemm_variant, [])
        epilogues = "".join(
            f"_epilogue_{gemm_variant}_{kind}, " for kind in range(1, len(kinds) + 1)
        )
        gemm_definitions.append(
            f"{spec['symbol']} = HopperWgmmaGemmPersistentKernel(\n"
            "    cutlass.Float32,\n"
            f"    {gemm_kernel_tiles[gemm_variant]!r},\n"
            "    (1, 1),\n"
            "    1,\n"
            "    True,\n"
            f"    smem_capacity={spec['scratch']},\n"
            "    reallocate_registers=False,\n"
            f"    splits={spec['splits']},\n"
            f"    bias_features={spec['bias_features']},\n"
            f"    bias_along_m={spec['swap_ab']!r},\n"
            f"    direct_store={spec['swap_ab']!r},\n"
            + (f"    epilogues=({epilogues}),\n" if kinds else "")
            + ("    paired=True,\n" if spec["paired"] else "")
            + (f"    ring_pages={ring_pages},\n" if ring_pages else "")
            + ("    split_spread=True,\n" if _spread_split(spec, gemm_variant) else "")
            + ")"
        )
        if gemm_impl is not None:
            gemm_definitions[-1] = gemm_impl.table_definition(
                spec, gemm_kernel_tiles[gemm_variant], epilogues
            )
        split_state = (
            [
                "                (",
                "                    phase_floats,",
                "                    phase_counters,",
                "                    phase_table[phase, 4],",
                "                    phase_table[phase, 5],",
                "                ),",
            ]
            if spec["splits"] > 1
            else []
        )
        bias_state = (
            [
                "                None," if spec["splits"] == 1 else "",
                f"                _slot_address(addresses, phase, {GEMM_PHASE_SLOT_COLUMN + 1}),",
            ]
            if spec["bias"]
            else []
        )
        # One tuple of tensors per epilogue kind, all read from the row's
        # epilogue slot columns; only the phase's own kind dereferences them.
        epilogue_state = (
            [
                # A closure: the GEMM reads the kind and builds the tensors
                # after its mainloop, so they hold no registers across it.
                "                epilogue_state=lambda: (",
                f"                    phase_table[phase, {6 + GEMM_PHASE_KIND_COLUMN}],",
                "                    (",
                *(
                    "                        ("
                    + "".join(
                        _slot_tensor_code(
                            GEMM_PHASE_SLOT_COLUMN + (2 if spec["bias"] else 1) + position, layout
                        )
                        + ", "
                        for position, layout in enumerate(layouts)
                    )
                    + "),"
                    for _, layouts in kinds
                ),
                "                    ),",
                "                ),",
            ]
            if kinds
            else []
        )
        runner_id = runner_variants[("g0_range", gemm_variant)][0]
        norm_wait_arg = (
            [
                f"                norm_wait=(phase_counters, cutlass.Int32({ts_epoch_slot}), _norm_wait_epoch),"
            ]
            if num_turnstiles > 0
            else []
        )
        if spec.get("segment_tiles"):
            runner_variants[("g0_range", gemm_variant)] = (
                runner_id,
                0,
                [
                    f"            {spec['symbol']}.run_grouped_table(",
                    f"                gemm_values[{gemm_variant}],",
                    "                _gemm_scratch,",
                    "                tma_descriptors,",
                    "                phase_table[phase, 6],",
                    "                _rotated,",
                    *norm_wait_arg,
                    *(["                persistent_mbar=True,"] if persistent_mbar else []),
                    *(
                        ["                tma_rebuilt=_need_tma,"]
                        if cache_tma_desc and is_quack_impl
                        else []
                    ),
                    "            )",
                ],
            )
            continue
        runner_variants[("g0_range", gemm_variant)] = (
            runner_id,
            0,
            [
                f"            {spec['symbol']}.run_table(",
                f"                gemm_values[{gemm_variant}],",
                "                _gemm_scratch,",
                "                table_descriptors(tma_descriptors, phase_table[phase, 6]),",
                "                _rotated,",
                *split_state,
                *(line for line in bias_state if line),
                *(
                    [
                        f"                c_address=_slot_address(addresses, phase, {GEMM_PHASE_SLOT_COLUMN}),"
                    ]
                    if spec["swap_ab"]
                    else []
                ),
                *epilogue_state,
                *(
                    [
                        "                prefetch=(",
                        "                    addresses[phase_table[phase, __QUACK_PREFETCH_COLUMN__]],",
                        "                    phase_table[phase, __QUACK_PREFETCH_COLUMN__ + 1],",
                        "                    phase_table[phase, __QUACK_PREFETCH_COLUMN__ + 2],",
                        "                    phase_table[phase, __QUACK_PREFETCH_COLUMN__ + 3],",
                        "                ),",
                    ]
                    if gemm_impl is not None
                    and getattr(gemm_impl, "RUN_TABLE_PREFETCH", False)
                    and gemm_impl.prefetch_enabled(
                        spec["mnk"][1] if spec["swap_ab"] else spec["mnk"][0],
                        tree=device_tree,
                    )
                    else []
                ),
                *(
                    [
                        "                stream_k_sem=(phase_floats, phase_counters, phase_table[phase, 4], phase_table[phase, 5]),"
                    ]
                    if (spec.get("stream_k") or spec.get("hybrid_tail"))
                    else []
                ),
                *norm_wait_arg,
                *(["                persistent_mbar=True,"] if persistent_mbar else []),
                *(
                    ["                tma_rebuilt=_need_tma,"]
                    if cache_tma_desc and is_quack_impl
                    else []
                ),
                *(
                    ["                publish=(phase_counters, phase_table[phase, 4], phase_table[phase, 5]),"]
                    if publish_bases and spec["splits"] == 1
                    else [
                        "                publish=(phase_counters, phase_table[phase, "
                        + _SPLIT_WAIT_COLUMN
                        + "], phase_table[phase, "
                        + _SPLIT_WAIT_COLUMN
                        + " + 1]),"
                    ]
                    if gemm_variant in split_wait_variants
                    else []
                ),
                "            )",
            ],
        )

    # Cross-phase weight prefetch for table GEMMs (quack): one trailing
    # phase-table tuple per phase with the next table GEMM's A address slot,
    # M, row stride in bytes, and row bytes to prefetch (0 when none).
    gemm_prefetch = _next_table_gemm_prefetch(
        plan,
        gemm_of_phase,
        gemm_rows,
        gemm_row_mnk,
        row_bytes=int(os.environ.get("MEGABAKE_QUACK_PREFETCH_ROW_BYTES", "512")),
    )
    width = max(len(row) for row in phase_rows)
    # Cache static TMA descriptors across steady-state launches (e.g. CUDA
    # graph replays) instead of rebuilding every GEMM + Flash descriptor and
    # paying a second prologue grid barrier on every call.
    tma_valid_slot = tma_rebuild_slot = tma_bar_slot = tma_epoch_slot = 0
    if cache_tma_desc:
        tma_valid_slot = counter_count
        tma_rebuild_slot = counter_count + 1
        tma_bar_slot = counter_count + 2
        tma_epoch_slot = counter_count + 3
        counter_count += 4
    # Barriers of one call get dense ordinals: the address barrier, the GEMM
    # descriptor barrier (when not cached), then each phase barrier in order.
    # Column 1 of a phase row holds its barrier's ordinal (0: no barrier).
    phase_epoch_offset = 1 if (not has_tma_descriptors or cache_tma_desc) else 2
    ordinal = phase_epoch_offset
    for index, phase in enumerate(plan.phases):
        if phase.barrier is not None and index not in turnstile_cleared_barriers:
            row = phase_rows[index]
            phase_rows[index] = (row[0], ordinal, *row[2:])
            ordinal += 1
    barrier_epochs = ordinal
    stride_columns: dict[int, int] = {}
    _stride_env = os.environ.get("MEGABAKE_STRIDED_PHASES")
    _is_quack = gemm_impl is not None and getattr(gemm_impl, "PROVIDER_NAME", "") == "quack_sm90"
    _stride_default = (
        (_stride_env == "1")
        if _stride_env is not None
        else (_is_quack and quack_gemm_enabled("decode"))
    )
    if _stride_default or (target_options is not None and getattr(target_options, "quack_choices", ())):
        workers = plan.launch.grid_size
        group: list[tuple[int, Any]] = []

        def _want_stride_for(phase: Any) -> bool:
            want_stride = _stride_default
            if _stride_env is None and target_options is not None and hasattr(target_options, "quack_choice_for"):
                g_row = gemm_rows[gemm_of_phase[phase.index]]
                g_spec = gemm_variant_specs[g_row[0]]
                if not g_spec.get("segment_tiles"):
                    m_v, n_v, k_v, _ = gemm_row_mnk[gemm_of_phase[phase.index]]
                    t_m, t_n = gemm_kernel_tiles[g_row[0]]
                    out_t = g_spec.get("base_out_tiles", -(-m_v // t_m) * -(-n_v // t_n))
                    k_t = k_v // 64
                    qc = target_options.quack_choice_for(
                        out_t, k_t, bool(g_spec["paired"]), bool(g_spec["add_to_output"]), False
                    )
                    if qc is not None:
                        want_stride = bool(qc.strided_ctas)
            return want_stride

        def _close_stride(group: list[tuple[int, Any]]) -> None:
            active = [(pos, p) for pos, p in group if phase_units[p.index] > 0]
            if len(active) == 1:
                pos, phase = active[0]
                units = phase_units[phase.index]
                if (
                    phase.index in gemm_of_phase
                    and not phase.recompute
                    and phase.index not in partitions
                    and phase.index not in turnstile_waits
                    and units > 0
                    and units * 2 <= workers
                    and _want_stride_for(phase)
                ):
                    stride_columns[phase.index] = workers // units
                    row_g = phase_rows[pos]
                    phase_rows[pos] = (*row_g[:2], 0, *row_g[3:])
            elif len(active) == 2:
                # Disjoint RMSNorm + strided Quack GEMM (e.g. norm + grouped QKV):
                # place GEMM on even-strided CTAs (rotation=0) and RMSNorm on
                # interleaved odd-strided CTAs (rotation=1), keeping both 100%
                # disjoint and spread across GPCs.
                (pos_n, p_norm), (pos_g, p_gemm) = active
                ts_sig = turnstile_signals.get(pos_n, 0)
                if (
                    ts_sig > 0
                    and turnstile_waits.get(p_gemm.index, 0) == ts_sig
                    and p_gemm.index in gemm_of_phase
                    and not p_gemm.recompute
                    and p_gemm.index not in partitions
                    and p_norm.index in partitions
                    and _want_stride_for(p_gemm)
                ):
                    units_g = phase_units[p_gemm.index]
                    units_n = phase_units[p_norm.index]
                    if units_g > 0 and units_g * 2 <= workers:
                        s = workers // units_g
                        if s >= 2 and 1 + (units_n - 1) * s < workers:
                            partitions.pop(p_norm.index, None)
                            stride_columns[p_gemm.index] = s
                            stride_columns[p_norm.index] = s
                            row_g = phase_rows[pos_g]
                            phase_rows[pos_g] = (*row_g[:2], 0, *row_g[3:])
                            row_n = phase_rows[pos_n]
                            phase_rows[pos_n] = (*row_n[:2], 1, *row_n[3:])

        for pos, phase in enumerate(plan.phases):
            group.append((pos, phase))
            if phase.barrier is not None and pos not in turnstile_signals:
                _close_stride(group)
                group = []
        _close_stride(group)
    # Trailing columns: the phase's work units, then an attention phase's
    # head counter base (0: none). Computed after stride_columns finalizes
    # ``partitions`` so column offsets stay exact.
    head_publish_column = width + 1
    # With split-K consumers that count: their wait mode (2) and base.
    split_wait_column = head_publish_column + 1
    # With partitioned intervals, each phase's worker cap (0: all).
    cap_column = split_wait_column + (2 if split_waits else 0)
    # Trailing quack cross-phase prefetch columns (see _next_table_gemm_prefetch).
    gemm_prefetch_column = (
        width
        + 1
        + 1
        + (2 if split_waits else 0)
        + (1 if partitions else 0)
    )
    # Opt-in strided CTA mapping for a lone table GEMM in its interval whose
    # units are less than half the grid. Active CTAs are item*stride instead
    # of 0..units-1, spreading them over GPCs/L2 partitions.
    stride_column = gemm_prefetch_column + 4
    flash_desc_column = stride_column + 1
    ts_signal_column = flash_desc_column + 1
    ts_wait_column = ts_signal_column + 1
    phase_table = tuple(
        row
        + (0,) * (width - len(row))
        + (
            min(phase_units[plan.phases[index].index], partitions[plan.phases[index].index][0])
            if plan.phases[index].index in partitions
            else phase_units[plan.phases[index].index],
        )
        + (head_publish_bases.get(plan.phases[index].index, 0),)
        + (
            (
                (2, split_waits[plan.phases[index].index])
                if plan.phases[index].index in split_waits
                else (0, 0)
            )
            if split_waits
            else ()
        )
        + ((partitions.get(plan.phases[index].index, (0, 0))[0],) if partitions else ())
        + gemm_prefetch[plan.phases[index].index]
        + (stride_columns.get(plan.phases[index].index, 0),)
        + (
            (len(gemm_rows) * TABLE_DESCRIPTORS_PER_GEMM + flash_desc_slots[plan.phases[index].index] * 2) * 16
            if plan.phases[index].index in flash_desc_slots
            else 0,
        )
        + (turnstile_signals.get(index, 0),)
        + (turnstile_waits.get(plan.phases[index].index, 0),)
        for index, row in enumerate(phase_rows)
    )
    # Prune dead zero-unit no-barrier phases (folded RMSNorms and grouped
    # sibling projections) from phase_table so the persistent dispatch loop
    # skips them completely. Disabled under timer/stall instrumentation so
    # phase indices remain 1-to-1 with plan.phases.
    live_phase_indices = list(range(len(phase_table)))
    if (
        os.environ.get("MEGABAKE_PRUNE_DEAD_PHASES", "1") == "1"
        and not CTA_TIMER
        and not PHASE_TIMER_SLOTS
        and stall_inject_phase() is None
    ):
        live_phase_indices = [
            idx
            for idx, pt_row in enumerate(phase_table)
            if not (
                pt_row[width] == 0
                and pt_row[1] == 0
                and pt_row[2] != -2
                and pt_row[ts_signal_column] == 0
                and pt_row[ts_wait_column] == 0
            )
        ]
        if not live_phase_indices:
            live_phase_indices = [0]
    if len(live_phase_indices) != len(phase_table):
        old_to_new_phase = {old_i: new_i for new_i, old_i in enumerate(live_phase_indices)}
        phase_table = tuple(phase_table[i] for i in live_phase_indices)
        hoisted_flash = [
            (old_to_new_phase[p_idx], sym, fi, kc, vc)
            for p_idx, sym, fi, kc, vc in hoisted_flash
            if p_idx in old_to_new_phase
        ]
    # Batch consecutive identical single-CTA (u=1) no-barrier generic phases
    # (e.g. 16 trailing StaticCache cumulative_length += 1 increments) into one
    # parallel phase: CTAs 0..K-1 each execute one increment in a single loop
    # iteration, storing each phase's resolved-slot row index in col 3.
    has_batched_u1 = False
    if (
        os.environ.get("MEGABAKE_BATCH_U1_PHASES", "1") == "1"
        and not CTA_TIMER
        and not PHASE_TIMER_SLOTS
        and stall_inject_phase() is None
        and batchable_u1_runners
        and not has_gemm
    ):
        batched_rows: list[tuple[int, ...]] = []
        i_b = 0
        n_pt = len(phase_table)
        workers_b = plan.launch.grid_size
        while i_b < n_pt:
            r_b = phase_table[i_b]
            can_b = (
                r_b[0] in batchable_u1_runners
                and r_b[width] == 1
                and r_b[1] == 0
                and r_b[2] >= 0
                and r_b[4] == 0
                and r_b[5] == 0
                and r_b[ts_signal_column] == 0
                and r_b[ts_wait_column] == 0
                and r_b[stride_column] == 0
            )
            if can_b:
                j_b = i_b + 1
                while (
                    j_b < n_pt
                    and j_b - i_b < workers_b
                    and phase_table[j_b][0] == r_b[0]
                    and phase_table[j_b][width] == 1
                    and phase_table[j_b][1] == 0
                    and phase_table[j_b][2] >= 0
                    and phase_table[j_b][4] == 0
                    and phase_table[j_b][5] == 0
                    and phase_table[j_b][ts_signal_column] == 0
                    and phase_table[j_b][ts_wait_column] == 0
                    and phase_table[j_b][stride_column] == 0
                ):
                    j_b += 1
                run_len = j_b - i_b
                if run_len >= 2:
                    has_batched_u1 = True
                    new_row = list(r_b)
                    new_row[2] = 0          # rot = 0 -> CTAs 0..run_len-1
                    new_row[3] = i_b        # base resolved-slot row index
                    new_row[4] = 1          # batched u=1 flag
                    new_row[width] = run_len
                    batched_rows.append(tuple(new_row))
                    i_b = j_b
                    continue
            new_row = list(r_b)
            new_row[3] = i_b
            batched_rows.append(tuple(new_row))
            i_b += 1
        if has_batched_u1:
            phase_table = tuple(batched_rows)
    num_table_phases = len(phase_table)
    # Resolved slot addresses: the slot behind each phase's tensor column
    # (GEMM rows hold their GEMM row there instead and resolve nothing).
    slot_width = max(width - 6, 1)
    def resolves(index: int, column: int) -> bool:
        if index in gemm_resolved_columns:
            first = GEMM_PHASE_SLOT_COLUMN
            return first <= column < first + gemm_resolved_columns[index]
        return column < resolved_columns.get(index, 0)

    resolved = [
        phase_rows[index][6 + column] if resolves(index, column) else None
        for index in live_phase_indices
        for column in range(slot_width)
    ]
    resolved_slots = tuple(0 if slot is None else slot for slot in resolved)
    gemm_rows = [(*row, *extra) for row, extra in zip(gemm_rows, gemm_extra_columns, strict=True)]
    gemm_row_width = max((len(row) for row in gemm_rows), default=0)
    gemm_rows = [row + (0,) * (gemm_row_width - len(row)) for row in gemm_rows]
    graph_for_slots = plan.graph
    binding_kinds_by_val: dict[str, set[str]] = {}
    for _b in plan.storage.bindings:
        binding_kinds_by_val.setdefault(_b.value_id, set()).add(_b.kind)

    def _is_dynamic_argument(argument: TensorArgument) -> bool:
        if argument.layout is None:
            return False
        if argument.kind in {"input", "state", "output"}:
            return True
        if argument.kind != "alias":
            return False
        if graph_for_slots is None:
            return True
        seen: set[str] = set()
        root_id = argument.value_id
        while root_id not in seen:
            seen.add(root_id)
            val = graph_for_slots.values.get(root_id)
            if val is None or not val.storage_relation.aliases:
                break
            root_id = val.storage_relation.aliases[0]
        root_kinds = binding_kinds_by_val.get(root_id)
        if not root_kinds:
            return True
        return bool(root_kinds & {"input", "state", "output"})

    boundary_slots = tuple(
        index
        for index, argument in enumerate(tensor_arguments)
        if _is_dynamic_argument(argument)
    )
    # Resolved entries of per-call slots change with them, so the kernel
    # prologue writes them from the dynamic-address ring too.
    boundary = set(boundary_slots)
    raw_dynamic_slots = boundary_slots + tuple(
        len(tensor_arguments) + position
        for position, slot in enumerate(resolved)
        if slot is not None and slot in boundary
    )
    tma_dynamic_count = 0
    if cache_tma_desc:
        tma_used_slots: set[int] = set()
        for g_row in gemm_rows:
            g_var = g_row[0]
            tma_used_slots.update((g_row[1], g_row[2], g_row[3]))
            if g_var in paired_variants and len(g_row) > GEMM_SECOND_A_COLUMN and g_row[GEMM_SECOND_A_COLUMN] > 0:
                tma_used_slots.add(g_row[GEMM_SECOND_A_COLUMN] - 1)
            c_op = gemm_variant_specs[g_var].get("c_operand")
            if c_op is not None and len(g_row) > GEMM_SECOND_A_COLUMN + 2 + c_op:
                tma_used_slots.add(g_row[GEMM_SECOND_A_COLUMN + 2 + c_op])
        for p_idx, _, _, k_col, v_col in hoisted_flash:
            tma_used_slots.add(len(tensor_arguments) + p_idx * slot_width + k_col)
            tma_used_slots.add(len(tensor_arguments) + p_idx * slot_width + v_col)
        tma_dyn = tuple(s for s in raw_dynamic_slots if s in tma_used_slots)
        other_dyn = tuple(s for s in raw_dynamic_slots if s not in tma_used_slots)
        dynamic_slots = tma_dyn + other_dyn
        tma_dynamic_count = len(tma_dyn)
    else:
        dynamic_slots = raw_dynamic_slots

    scratch_plan = _representative_scratch_plan(plan, representative_phases)
    shared_source = _shared_scratch_source(scratch_plan, scratch_elements)
    scratch_prelude = _scratch_prelude(scratch_plan, scratch_elements, shared_union=shared_union)
    # Codegen may widen a body's scratch past the plan's (interval-wide or
    # partitioned warp-row tiles take larger stage rings).
    generic_scratch_total = _generic_scratch_bytes(scratch_plan, scratch_elements) + 1024
    shared_memory_bytes = max(plan.launch.dynamic_shared_memory_bytes, generic_scratch_total)
    if has_gemm:
        if len(gemm_scratch_bytes) != 1 or (
            gemm_impl is None and len({key[0] for key in gemm_variants}) != 1
        ):
            raise UnsupportedCodegen(
                "table-launched GEMMs must share one tile and shared-memory layout"
            )
        # The allocator sizes dynamic shared memory from the GEMM stages and
        # the generic union; the 1 KiB covers the GEMM buffers' alignment.
        # Paired variants stage larger A tiles, so the GEMM storage is the
        # union of every variant's buffers.
        shared_memory_bytes = (
            (
                max(gemm_impl.shared_bytes(quack_capacity), _generic_scratch_bytes(scratch_plan, scratch_elements)) + 1024
                if shared_union
                else gemm_impl.shared_bytes(quack_capacity) + _generic_scratch_bytes(scratch_plan, scratch_elements) + 1024
                if quack_capacity is not None
                # Ring: mbarriers in the first KiB, then the A pages, B slots
                # and the epilogue stages.
                else (
                    1024 + ring_pages * ring_page_bytes + ring_epilogue_bytes
                    if ring_pages
                    else table_gemm_shared_bytes(
                        tuple(gemm_kernel_tiles.values()), next(iter(gemm_scratch_bytes))
                    )
                    if paired_variants
                    else next(iter(gemm_scratch_bytes))
                )
                + _generic_scratch_bytes(scratch_plan, scratch_elements)
                + 1024
            )
        )
    target = plan.selection.target
    if target is not None and shared_memory_bytes > target.max_shared_memory_per_cta:
        raise UnsupportedCodegen(
            f"generated kernel requires {shared_memory_bytes} shared-memory bytes"
        )

    if CTA_TIMER and (
        len(plan.phases) > CTA_TIMER_PHASES or plan.launch.grid_size > CTA_TIMER_WORKERS
    ):
        raise UnsupportedCodegen(
            f"CTA timer holds {CTA_TIMER_PHASES} phases of {CTA_TIMER_WORKERS} CTAs"
        )
    used_runner_ids = {
        phase_table[index][0]
        for index in range(num_table_phases)
        if phase_table[index][width] > 0
    }
    for runner_id, _, lines in runner_variants.values():
        if has_batched_u1:
            for li, ln in enumerate(lines):
                ln_p = ln.replace("_slot(addresses, phase_table, phase,", "_slot(addresses, phase_table, _slot_phase,")
                if runner_id in batchable_u1_runners:
                    if ln_p == "                _rotated,":
                        ln_p = "                _call_rot,"
                    elif ln_p == "                _workers,":
                        ln_p = "                _call_workers,"
                lines[li] = ln_p
        if runner_id in pre_body_turnstile_runners and num_turnstiles > 0:
            lines.insert(0, "                cute.arch.sync_threads()")
            lines.insert(0, "                        pass")
            lines.insert(
                0,
                f'                    while cute.arch.load(phase_counters.iterator + cutlass.Int32({ts_epoch_slot}), cutlass.Int32, sem="acquire", scope="gpu") < _norm_wait_epoch:',
            )
            lines.insert(0, "                if _thread == 0:")
            lines.insert(0, "            if _norm_wait_epoch != cutlass.Int32(0):")
    dispatch = "\n".join(
        f"            if variant == {runner_id}:\n" + "\n".join("    " + line for line in lines)
        for runner_id, _, lines in runner_variants.values()
        if runner_id in used_runner_ids
    ).replace(_HEAD_PUBLISH_COLUMN, str(head_publish_column)).replace(
        _SPLIT_WAIT_COLUMN, str(split_wait_column)
    ).replace(
        _QUACK_PREFETCH_COLUMN, str(gemm_prefetch_column)
    ).replace(_FLASH_DESC_COLUMN, str(flash_desc_column))
    dispatch = dispatch.replace(
        _WR_TS_EPOCH_SLOT,
        f"cutlass.Int32({ts_epoch_slot})" if num_turnstiles > 0 else "cutlass.Int32(0)",
    ).replace(
        _WR_TS_WAIT_EPOCH,
        "_norm_wait_epoch" if num_turnstiles > 0 else "cutlass.Int32(0)",
    )
    norm_wait_setup = (
        f"            _norm_wait_ord = cute.arch.make_warp_uniform(phase_table[phase, {ts_wait_column}])\n"
        "            _norm_wait_epoch = cutlass.Int32(0)\n"
        "            if _norm_wait_ord != 0:\n"
        f"                _norm_wait_epoch = _call * cutlass.Int32({num_turnstiles}) + _norm_wait_ord\n"
        if num_turnstiles > 0
        else ""
    )
    if has_batched_u1:
        _b_cond = " or ".join(f"variant == {r}" for r in sorted(batchable_u1_runners))
        norm_wait_setup = (
            "            _slot_phase = cute.arch.make_warp_uniform(phase_table[phase, 3])\n"
            "            _call_rot = _rotated\n"
            "            _call_workers = _workers\n"
            "            if cute.arch.make_warp_uniform(phase_table[phase, 4]) == cutlass.Int32(1):\n"
            f"                if {_b_cond}:\n"
            "                    _slot_phase = _slot_phase + _rotated\n"
            "                    _call_rot = cutlass.Int32(0)\n"
            "                    _call_workers = cutlass.Int32(1)\n"
        ) + norm_wait_setup
    norm_signal_code = (
        "            if _ts_sig != 0:\n"
        "                cute.arch.sync_threads()\n"
        "                if _thread == 0:\n"
        "                    _my_rows = (_units - _rotated + _workers - cutlass.Int32(1)) // _workers\n"
        f"                    _ts_slot = cutlass.Int32({ts_arrived_slot}) + _ts_sig - cutlass.Int32(1)\n"
        '                    _arr = cute.arch.atomic_add(phase_counters.iterator + _ts_slot, _my_rows, sem="acq_rel", scope="gpu")\n'
        "                    if _arr + _my_rows == _units:\n"
        '                        cute.arch.atomic_exch(phase_counters.iterator + _ts_slot, cutlass.Int32(0), sem="relaxed", scope="gpu")\n'
        f'                        cute.arch.atomic_exch(phase_counters.iterator + {ts_epoch_slot}, _call * cutlass.Int32({num_turnstiles}) + _ts_sig, sem="release", scope="gpu")\n'
        if num_turnstiles > 0
        else ""
    )
    ts_sig_setup = (
        f"        _ts_sig = cute.arch.make_warp_uniform(phase_table[phase, {ts_signal_column}])\n"
        if num_turnstiles > 0
        else ""
    )
    # Per-call boundary addresses arrive through a host-mapped ring of
    # buffers whose base never changes; the call counter selects this call's
    # entry, whose first word repeats the counter. The first CTA checks it and
    # copies the addresses into the device table before the first barrier.
    # A stamp of -1 marks a CUDA graph's ring, whose addresses fit every call.
    ring_words = len(dynamic_slots) + 1
    stall_timeout = stall_timeout_ns()
    stall_inject = stall_inject_phase()
    if stall_inject is not None:
        # The k-th phase barrier -> the phase that closes with it.
        stall_inject = [phase.index for phase in plan.phases if phase.barrier is not None][stall_inject]
    stall_publish = (
        "    if _block == 0:\n"
        "        if _thread == 0:\n"
        "            publish_stall_base(phase_counters, _stall_base)\n"
        if stall_timeout > 0
        else ""
    ) + (
        # Counted-GEMM counters start every call at zero; stripe across all CTAs
        # so 131 SMs do not idle while block 0 loops over thousands of counters.
        f"    for _wait in cutlass.range(_block * {plan.launch.threads_per_block} + _thread, {wait_counters}, workers * {plan.launch.threads_per_block}, unroll=1):\n"
        f"        phase_counters[{STALL_COUNTER_SLOTS} + _wait] = cutlass.Int32(0)\n"
        if wait_counters
        else ""
    ) + (
        "    if _block == 0:\n"
        "        if _thread == 0:\n"
        f"            phase_counters[{ts_epoch_slot}] = _call * cutlass.Int32({num_turnstiles})\n"
        if num_turnstiles > 0
        else ""
    )
    dynamic_ctas = max(1, -(-len(dynamic_slots) // plan.launch.threads_per_block))
    dynamic_writes = (
        f"    if _block < {dynamic_ctas}:\n"
        "        _dynamic = cute.make_tensor(\n"
        "            cute.make_ptr(\n"
        "                cutlass.Int64,\n"
        f"                dynamic_addresses + cutlass.Int64(_call % {DYNAMIC_ADDRESS_RING}) * {ring_words * 8},\n"
        "                cute.AddressSpace.gmem,\n"
        "                assumed_align=8,\n"
        "            ),\n"
        f"            cute.make_layout({ring_words}),\n"
        "        )\n"
        "        if _block == 0:\n"
        "            trap_if((_dynamic[0] != cutlass.Int64(_call)) & (_dynamic[0] != cutlass.Int64(-1)))\n"
        + (
            "            if _thread == 0:\n"
            f"                if phase_counters[{tma_valid_slot}] == cutlass.Int32(0):\n"
            f"                    phase_counters[{tma_rebuild_slot}] = cutlass.Int32(1)\n"
            if cache_tma_desc
            else ""
        )
        + (
            (
                "        _tma_changed = cutlass.Int32(0)\n"
                f"        for _position in cutlass.range(_block * {plan.launch.threads_per_block} + _thread, {len(dynamic_slots)}, workers * {plan.launch.threads_per_block}, unroll=1):\n"
                "            _dyn_slot = dynamic_slot_table[_position]\n"
                "            _dyn_addr = _dynamic[_position + 1]\n"
                + (
                    f"            if _position < {tma_dynamic_count}:\n"
                    "                if addresses[_dyn_slot] != _dyn_addr:\n"
                    "                    _tma_changed = cutlass.Int32(1)\n"
                    if tma_dynamic_count > 0
                    else ""
                )
                + "            addresses[_dyn_slot] = _dyn_addr\n"
                + (
                    "        if cute.arch.vote_any_sync(_tma_changed != cutlass.Int32(0)):\n"
                    "            if (_thread % 32) == 0:\n"
                    f"                phase_counters[{tma_rebuild_slot}] = cutlass.Int32(1)\n"
                    if tma_dynamic_count > 0
                    else ""
                )
            )
            if (dynamic_slots and cache_tma_desc)
            else (
                f"        for _position in cutlass.range(_block * {plan.launch.threads_per_block} + _thread, {len(dynamic_slots)}, workers * {plan.launch.threads_per_block}, unroll=1):\n"
                "            addresses[dynamic_slot_table[_position]] = _dynamic[_position + 1]\n"
                if dynamic_slots
                else ""
            )
        )
    )
    # Phase barriers follow the address barrier and, with GEMMs, the
    # descriptor barrier.

    gemm_kernel_arguments = (
        "    gemm_table: cute.Tensor,\n"
        "    tma_descriptors: cute.Tensor,\n"
        "    gemm_values,\n"
        if has_gemm
        else ""
    )
    gemm_launch_arguments = (
        "    gemm_table: cute.Tensor,\n"
        "    tma_descriptors: cute.Tensor,\n"
        "    gemm_tensors: tuple[tuple[cute.Tensor, cute.Tensor, cute.Tensor], ...],\n"
        "    max_active_clusters: cutlass.Constexpr,\n"
        if has_gemm
        else ""
    )
    live_gemm_variants = sorted(
        {
            key[1]
            for key, entry in runner_variants.items()
            if len(key) == 2 and key[0] == "g0_range" and entry[0] in used_runner_ids
        }
    )
    if has_gemm and not live_gemm_variants:
        live_gemm_variants = list(range(len(gemm_shapes)))
    live_gemm_set = set(live_gemm_variants)
    first_live_gemm_symbol = f"_gemm_{live_gemm_variants[0]}" if live_gemm_variants else "_gemm_0"
    gemm_definitions = [
        defn
        for variant, defn in zip(gemm_variant_specs.keys(), gemm_definitions, strict=True)
        if variant in live_gemm_set
    ]
    persistent_mbar_init = ""
    if persistent_mbar:
        init_lines: list[str] = []
        seen_pools: set[tuple[tuple[int, int], bool]] = set()
        for v in live_gemm_variants:
            sig = (gemm_kernel_tiles[v], bool(gemm_variant_specs[v].get("paired")))
            if sig not in seen_pools:
                seen_pools.add(sig)
                init_lines.append(f"    _gemm_{v}.init_persistent_mbar(_gemm_scratch)")
        if init_lines:
            init_lines.append("    cute.arch.mbarrier_init_fence()")
            persistent_mbar_init = "\n".join(init_lines) + "\n"
    gemm_prepare = (
        "    gemm_values = (\n"
        + "".join(
            f"        _gemm_{variant}.prepare(\n"
            f"            gemm_tensors[{grouped_template_variant.get(variant, variant)}][0],\n"
            f"            gemm_tensors[{grouped_template_variant.get(variant, variant)}][1],\n"
            f"            gemm_tensors[{grouped_template_variant.get(variant, variant)}][2],\n"
            "            max_active_clusters,\n"
            "        ),\n"
            for variant in live_gemm_variants
        )
        + "    )\n"
        if has_gemm
        else ""
    )
    live_gemm_value_index = {v: i for i, v in enumerate(live_gemm_variants)}
    dispatch = _remap_gemm_value_indices(dispatch, live_gemm_value_index)
    flash_tma_only = bool(hoisted_flash and not has_gemm)
    flash_tma_kernel_arg = "    tma_descriptors: cute.Tensor,\n" if flash_tma_only else ""
    flash_tma_launch_arg = "    tma_descriptors: cute.Tensor,\n" if flash_tma_only else ""
    flash_tma_kernel_call = "        tma_descriptors,\n" if flash_tma_only else ""
    flash_kernel_arguments = flash_tma_kernel_arg + ("    flash_values,\n" if flash_specs else "")
    flash_kernel_call = flash_tma_kernel_call + ("        flash_values,\n" if flash_specs else "")
    flash_prepare = (
        "    flash_values = (\n"
        + "".join(f"        {symbol}.prepare(dynamic_addresses),\n" for symbol in flash_specs)
        + "    )\n"
        if flash_specs
        else ""
    )
    # Decode attention stages key and value rows in the ring's B slots and
    # epilogue stages: only a GEMM phase's B loader and epilogue write them,
    # and the producer warp fills only A pages, so outside GEMM phases they
    # are free (attention.py, ATTENTION_STAGING_SYMBOL).
    # The epilogue stages (sC) follow the B slots and are free there too.
    attention_staging_bytes = (
        ring_pages * ring_rows * 64 * 2 + ring_epilogue_bytes if ring_pages else 0
    )
    attention_staging = (
        "    _attention_staging = _gemm_scratch.sB.data_ptr()\n"
        if attention_staging_bytes
        else "    _attention_staging = None\n"
    )
    if quack_capacity is not None:
        if shared_union:
            # _WorkerScratch aliases _gemm_scratch, so staged attention keeps
            # its K/V staging buffer strictly past its own _WorkerScratch slice.
            attn_scratch = max(
                (
                    _phase_scratch_bytes(scratch_plan, p, scratch_elements)
                    for p in scratch_plan.phases
                    if p.body.provider in {"flash_decode", "attention"}
                ),
                default=0,
            )
            attn_offset = _round_up(attn_scratch, 1024)
            attention_staging_bytes = max(0, quack_capacity - attn_offset)
            attention_staging = (
                f"    _attention_staging = {gemm_impl.staging_pointer()} + {attn_offset}\n"
            )
        else:
            attention_staging_bytes = quack_capacity
            attention_staging = f"    _attention_staging = {gemm_impl.staging_pointer()}\n"
    if not attention_staging_bytes and staged_head_dim:
        # No ring to lend from (every decode projection a warp-row
        # contraction): union attention K/V staging inside _WorkerScratch past
        # attention's own scratch slice (just as shared_union does with quack),
        # so we neither inflate CTA SMEM nor starve FlashDecodeSm90 of stages.
        from .attention_common import (
            DECODE_STAGED_KEYS,
            DECODE_STAGED_MAX,
            DECODE_STAGED_MIN,
        )

        stage_bytes = DECODE_STAGED_KEYS * staged_head_dim * 2
        budget = target.max_shared_memory_per_cta if target is not None else 227 * 1024
        if shared_source:
            attn_scratch = max(
                (
                    _phase_scratch_bytes(scratch_plan, p, scratch_elements)
                    for p in scratch_plan.phases
                    if p.body.provider in {"flash_decode", "attention"}
                ),
                default=0,
            )
            attn_offset = _round_up(attn_scratch, 1024)
            generic_bytes = _generic_scratch_bytes(scratch_plan, scratch_elements)
            max_union_staging = max(0, budget - attn_offset - 1024)
            want_bytes = max(
                min(
                    max(128 * 1024 if flash_specs else 0, DECODE_STAGED_MAX * stage_bytes),
                    max_union_staging,
                ),
                min(max(0, generic_bytes - attn_offset), max_union_staging),
            )
            stages = want_bytes // stage_bytes
            if stages >= DECODE_STAGED_MIN:
                attention_staging_bytes = stages * stage_bytes
                total_attn_bytes = attn_offset + attention_staging_bytes
                shared_source = (
                    "@cute.struct\n"
                    "class _AttnStagingScratch:\n"
                    f"    data: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, {total_attn_bytes}], 1024]\n\n"
                    + shared_source.replace(
                        "class _WorkerScratch:\n",
                        "class _WorkerScratch:\n    _attn_staging_union: _AttnStagingScratch\n",
                        1,
                    )
                )
                shared_memory_bytes = max(shared_memory_bytes, total_attn_bytes + 1024)
                attention_staging = (
                    f"    _attention_staging = _worker_scratch._attn_staging_union.data.data_ptr() + {attn_offset}\n"
                )
        else:
            stages = min(DECODE_STAGED_MAX, (budget - shared_memory_bytes - 1024) // stage_bytes)
            if stages >= DECODE_STAGED_MIN:
                attention_staging_bytes = stages * stage_bytes
                shared_memory_bytes += attention_staging_bytes + 128
                attention_staging = (
                    "    _attention_staging = cutlass.utils.SmemAllocator().allocate_tensor(\n"
                    f"        cutlass.Int8, cute.make_layout({attention_staging_bytes}), 128\n"
                    "    ).iterator\n"
                )
    flash_import = ""
    flash_definitions = ""
    flash_persist_symbols: list[str] = []
    flash_mbar_standalone = False
    flash_mbar_alloc = ""
    if flash_specs:
        from .sm90.flash_attention import flash_decode_knobs
        from .sm90.quack_gemm import MAX_FLAGS, MAX_MBARRIERS

        flash_tree = getattr(getattr(plan, "mapping", None), "tree", None)
        flash_lines = ["from megabake.bodies.cuda.sm90.flash_decode import FlashDecodeSm90"]
        allow_standalone_mbar = (
            not has_gemm
            and not persistent_mbar
            and os.environ.get("MEGABAKE_PERSISTENT_MBAR", "1") == "1"
        )
        for symbol, spec in flash_specs.items():
            f_choice = (
                target_options.flash_choice_for(
                    spec["batch"],
                    spec["query_heads"],
                    spec["kv_heads"],
                    spec["head_dim"],
                    spec["capacity"],
                )
                if target_options is not None and hasattr(target_options, "flash_choice_for")
                else None
            )
            tile_n, num_stages = flash_decode_knobs(
                attention_staging_bytes,
                spec,
                plan.launch.grid_size,
                flash_tree,
                flash_choice=f_choice,
            )
            if tile_n < 64:
                raise UnsupportedCodegen(
                    "flash decode needs at least 64 keys per K/V stage of lent shared memory"
                )
            arguments = ", ".join(f"{key}={value!r}" for key, value in spec.items())
            _sq_env = os.environ.get("MEGABAKE_FLASH_SWAP_QK")
            swap_qk_flag = bool(
                (
                    (_sq_env == "1")
                    if _sq_env is not None
                    else (
                        f_choice is not None
                        and getattr(f_choice, "swap_qk", False)
                        and f_choice.split_mode in (0, 1)
                    )
                )
                and spec["query_heads"] // spec["kv_heads"] <= 8
                and spec["head_dim"] in (64, 128)
                and tile_n % 64 == 0
            )
            f_mbar_extra = ""
            if (
                swap_qk_flag
                and (persistent_mbar or allow_standalone_mbar)
                and next_mbar + 2 * num_stages <= MAX_MBARRIERS
                and next_flag + 4 <= MAX_FLAGS
            ):
                f_mbar_extra = f", mbar_offset={next_mbar}, flag_offset={next_flag}"
                next_mbar += 2 * num_stages
                next_flag += 4
                flash_persist_symbols.append(symbol)
                if allow_standalone_mbar:
                    flash_mbar_standalone = True
            flash_lines.append(
                f"{symbol} = FlashDecodeSm90({arguments}, tile_n={tile_n}, "
                f"num_stages={num_stages}"
                + (", swap_qk=True" if swap_qk_flag else "")
                + f_mbar_extra
                + ")"
            )
        flash_import = flash_lines[0] + "\n"
        flash_definitions = "\n".join(flash_lines[1:]) + "\n"
    if flash_persist_symbols:
        if flash_mbar_standalone:
            from .sm90.quack_gemm import MAX_FLAGS, MAX_MBARRIERS

            shared_source = (
                "@cute.struct\n"
                "class _FlashMbarStorage:\n"
                f"    mbar: cute.struct.MemRange[cutlass.Int64, {MAX_MBARRIERS}]\n"
                f"    flag: cute.struct.MemRange[cutlass.Int32, {MAX_FLAGS}]\n\n"
                + shared_source
            )
            flash_mbar_alloc = "    _flash_mbar = cutlass.utils.SmemAllocator().allocate(_FlashMbarStorage)\n"
            shared_memory_bytes += 512
            dispatch = dispatch.replace(_FLASH_MBAR_STORAGE, "_flash_mbar")
            persistent_mbar_init = (
                "".join(
                    f"    {sym}.init_persistent_mbar(_flash_mbar)\n"
                    for sym in flash_persist_symbols
                )
                + "    cute.arch.mbarrier_init_fence()\n"
                + "    cute.arch.sync_threads()\n"
            )
        else:
            dispatch = dispatch.replace(_FLASH_MBAR_STORAGE, "_gemm_scratch")
            if persistent_mbar_init:
                extra_init = "".join(
                    f"    {sym}.init_persistent_mbar(_gemm_scratch)\n" for sym in flash_persist_symbols
                )
                persistent_mbar_init = persistent_mbar_init.replace(
                    "    cute.arch.mbarrier_init_fence()\n",
                    extra_init + "    cute.arch.mbarrier_init_fence()\n",
                    1,
                )
    else:
        dispatch = dispatch.replace(_FLASH_MBAR_STORAGE, "None")
    if shared_union and shared_source:
        shared_source = (
            shared_source.replace(
                "class _WorkerScratch:\n",
                f"class _WorkerScratch:\n    _gemm_union: {first_live_gemm_symbol}.shared_storage\n",
                1,
            )
        )
        gemm_scratch = "    _gemm_scratch = _worker_scratch._gemm_union\n"
        # Ensure _worker_scratch is allocated before _gemm_scratch references it.
        gemm_scratch_after_prelude = True
    else:
        gemm_scratch_after_prelude = False
        gemm_scratch = (
            (
                "    _gemm_scratch = cutlass.utils.SmemAllocator().allocate(\n"
                "        union_shared_storage(("
                + "".join(f"_gemm_{variant}, " for variant in range(len(gemm_shapes)))
                + "))\n"
                "    )\n"
                if (paired_variants or ring_pages) and quack_capacity is None
                # quack variants of one launch share one storage struct.
                else f"    _gemm_scratch = cutlass.utils.SmemAllocator().allocate({first_live_gemm_symbol}.shared_storage)\n"
            )
            if has_gemm
            else ""
        )
    gemm_builds = "\n".join(
        f"            if gemm_variant == {variant}:\n"
        f"                build_table_descriptors(\n"
        f"                    gemm_values[{live_gemm_value_index[variant if variant in live_gemm_set else grouped_sibling_alias[variant]]}],\n"
        "                    tma_descriptors,\n"
        "                    gemm,\n"
        "                    addresses[gemm_table[gemm, 1]],\n"
        "                    addresses[gemm_table[gemm, 2]],\n"
        "                    addresses[gemm_table[gemm, 3]],\n"
        f"                    {shape[:3]!r},\n"
        f"                    {shape[3]!r},\n"
        f"                    {gemm_splits[variant]!r},\n"
        + (
            f"                    addresses[gemm_table[gemm, {GEMM_SECOND_A_COLUMN}] - 1],\n"
            if variant in paired_variants
            else ""
        )
        + (
            # The C operand: fused slot c_operand of the GEMM row.
            "                    epilogue_c_address=addresses[gemm_table[gemm, "
            f"{GEMM_SECOND_A_COLUMN + 2 + gemm_variant_specs[variant]['c_operand']}]],\n"
            if gemm_variant_specs[variant].get("c_operand") is not None
            else ""
        )
        + "                )"
        for variant, shape in enumerate(gemm_shapes)
        if not gemm_variant_specs[variant].get("segment_tiles")
        and (variant in live_gemm_set or variant in grouped_sibling_alias)
    )
    flash_prologue = ""
    if hoisted_flash:
        flash_base_i64 = len(gemm_rows) * TABLE_DESCRIPTORS_PER_GEMM * 16
        uniform_flash = len({(s, fi, kc, vc) for _, s, fi, kc, vc in hoisted_flash}) == 1
        if uniform_flash:
            _, sym, fidx, k_col, v_col = hoisted_flash[0]
            phase_map_lines = "\n".join(
                f"            if _fp == {slot_idx}:\n                _f_phase = cutlass.Int32({p_idx})"
                for slot_idx, (p_idx, _, _, _, _) in enumerate(hoisted_flash)
            )
            flash_prologue = (
                "    if _warp == 0:\n"
                f"        for _fp in cutlass.range(_block, {len(hoisted_flash)}, workers, unroll=1):\n"
                "            _f_phase = cutlass.Int32(0)\n"
                f"{phase_map_lines}\n"
                f"            {sym}.phase_descriptors(\n"
                f"                flash_values[{fidx}],\n"
                f"                _slot_address(addresses, _f_phase, {k_col}),\n"
                f"                _slot_address(addresses, _f_phase, {v_col}),\n"
                f"                (tma_descriptors.iterator + {flash_base_i64} + cutlass.Int64(_fp) * 32).toint(),\n"
                "                cutlass.Int32(0),\n"
                "            )\n"
            )
        else:
            branch_lines = "\n".join(
                f"            if _fp == {slot_idx}:\n"
                f"                {sym}.phase_descriptors(\n"
                f"                    flash_values[{fidx}],\n"
                f"                    _slot_address(addresses, {p_idx}, {k_col}),\n"
                f"                    _slot_address(addresses, {p_idx}, {v_col}),\n"
                f"                    (tma_descriptors.iterator + {flash_base_i64 + slot_idx * 32}).toint(),\n"
                "                    cutlass.Int32(0),\n"
                "                )"
                for slot_idx, (p_idx, sym, fidx, k_col, v_col) in enumerate(hoisted_flash)
            )
            flash_prologue = (
                "    if _warp == 0:\n"
                f"        for _fp in cutlass.range(_block, {len(hoisted_flash)}, workers, unroll=1):\n"
                f"{branch_lines}\n"
            )
    # Every body warp builds a strided slice of GEMM descriptors in parallel,
    # then a barrier publishes them to every TMA user.
    num_init_warps = max(1, plan.launch.threads_per_block // 32)
    gemm_build_block_cached = (
        f"        if _warp < {num_init_warps}:\n"
        f"            for gemm in cutlass.range(_block * {num_init_warps} + _warp, {len(gemm_rows)}, workers * {num_init_warps}, unroll=1):\n"
        "                gemm_variant = cute.arch.make_warp_uniform(gemm_table[gemm, 0])\n"
        f"{textwrap.indent(gemm_builds, '    ')}\n"
        "            cute.nvgpu.cpasync.fence_tma_desc_release()\n"
        if has_gemm
        else ""
    )
    gemm_build_block_uncached = (
        f"    if _warp < {num_init_warps}:\n"
        f"        for gemm in cutlass.range(_block * {num_init_warps} + _warp, {len(gemm_rows)}, workers * {num_init_warps}, unroll=1):\n"
        "            gemm_variant = cute.arch.make_warp_uniform(gemm_table[gemm, 0])\n"
        f"{gemm_builds}\n"
        "        cute.nvgpu.cpasync.fence_tma_desc_release()\n"
        if has_gemm
        else ""
    )
    if has_tma_descriptors and cache_tma_desc:
        indented_flash = (
            textwrap.indent(flash_prologue, "    ") if flash_prologue else ""
        )
        gemm_prologue = (
            f"    _need_tma = cute.arch.make_warp_uniform(phase_counters[{tma_rebuild_slot}])\n"
            "    if _need_tma != cutlass.Int32(0):\n"
            f"        _tma_target = cute.arch.make_warp_uniform(phase_counters[{tma_epoch_slot}]) + workers\n"
            "        _warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())\n"
            f"{indented_flash}"
            f"{gemm_build_block_cached}"
            f"        checked_counter_barrier(phase_counters, {tma_bar_slot}, _tma_target, _stall_base, _call, {stall_timeout})\n"
            "        if _block == 0:\n"
            "            if _thread == 0:\n"
            f"                phase_counters[{tma_epoch_slot}] = _tma_target\n"
            f"                phase_counters[{tma_valid_slot}] = cutlass.Int32(1)\n"
            f"                phase_counters[{tma_rebuild_slot}] = cutlass.Int32(0)\n"
            + (
                f"    cute.arch.barrier_arrive(barrier_id={PRODUCER_START_BARRIER}, "
                f"number_of_threads={plan.launch.threads_per_block + 32})\n"
                if role_split
                else ""
            )
        )
    else:
        gemm_prologue = (
            "    _warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())\n"
            f"{flash_prologue}"
            f"{gemm_build_block_uncached}"
            + (
                "    if _thread == 0:\n        _gemm_0.ring_init(_gemm_scratch, _stall_base)\n" if ring_pages else ""
            )
            + f"    {_grid_barrier('_ordinal + cutlass.Int32(1)', 'cutlass.Int32(-1)', stall_timeout)}\n"
            + (
                # Descriptors are published: release the producer warp.
                f"    cute.arch.barrier_arrive(barrier_id={PRODUCER_START_BARRIER}, "
                f"number_of_threads={plan.launch.threads_per_block + 32})\n"
                if role_split
                else ""
            )
            if has_tma_descriptors
            else ""
        )
    gemm_kernel_call = (
        "        gemm_table,\n"
        "        tma_descriptors,\n        gemm_values,\n"
        if has_gemm
        else ""
    )
    launch_smem = "" if has_gemm else f"        smem={shared_memory_bytes},\n"
    phase_barrier = (
        f"            {_grid_barrier('_ordinal + phase_table[phase, 1]', 'phase', stall_timeout, stall_inject)}\n"
    )
    if _cta_arrival_stamps(len(plan.phases)) and stall_inject is None:
        # CTA timer build: the same barrier, with its arrival stamped.
        phase_barrier = (
            f"            {_cta_timer_arrive(len(plan.phases))}\n"
            + f"            {_grid_barrier('_ordinal + phase_table[phase, 1]', 'phase', stall_timeout, wait_only=True)}\n"
        )
    phase_table_width = len(phase_table[0])
    gemm_import = (
        "from megabake.bodies.cuda.sm90.gemm import (\n"
        "    HopperWgmmaGemmPersistentKernel,\n"
        "    build_table_descriptors,\n"
        "    table_descriptors,\n"
        "    union_shared_storage,\n"
        ")\n"
        if has_gemm
        else ""
    )
    if gemm_impl is not None:
        gemm_import = gemm_impl.table_import()
        gemm_splits = list(gemm_impl.descriptor_splits(gemm_splits))
    unified_wg_setmaxnreg = (
        "    _wg_role = cute.arch.make_warp_uniform(cute.arch.warp_idx())\n"
        "    if _wg_role < 4:\n"
        "        cute.arch.setmaxregister_increase(232)\n"
        "    else:\n"
        "        cute.arch.setmaxregister_decrease(64)\n"
        if (
            quack_capacity is not None
            and not role_split
            and plan.launch.threads_per_block == 256
            and os.environ.get("MEGABAKE_WG_SETMAXNREG", "0") == "1"
        )
        else ""
    )
    source = f"""import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cute.tensor import _Tensor

from megabake.bodies.cuda.warp_mma import (
    a_fragment,
    accumulator_fragment,
    b_fragment,
    cp_async_16,
    ldmatrix_x4,
    mma_16816,
)
from megabake.bodies.cuda.runtime_ops import (
    checked_counter_barrier,
    checked_grid_barrier,
    checked_grid_wait,
    counting_grid_arrive,
    counting_grid_barrier,
    counting_grid_wait,
    bits_to_f32,
    f32_to_bits,
    poll_at_least,
    prefetch_l1,
    publish_stall_base,
    stall_base_from_counters,
    prefetch_tensormap,
    stamped_grid_arrive,
    trap_if,
)
{gemm_import}
{chr(10).join(epilogue_definitions)}
{chr(10).join(gemm_definitions)}
{flash_import}{flash_definitions}

# Shared bytes decode attention may stage rows in (the ring's B slots).
{ATTENTION_STAGING_SYMBOL} = {attention_staging_bytes}


@cute.jit
def _slot_address(addresses: cute.Tensor, phase: cutlass.Int32, column: cutlass.Constexpr):
    # A phase's resolved slot address (see _slot).
    return addresses[{len(tensor_arguments)} + phase * {slot_width} + column]


@cute.jit
def _slot(
    addresses: cute.Tensor,
    phase_table: cute.Tensor,
    phase: cutlass.Int32,
    column: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    layout: cutlass.Constexpr,
    alignment: cutlass.Constexpr,
):
    # The host appends each phase's resolved slot addresses to the table.
    address = addresses[{len(tensor_arguments)} + phase * {slot_width} + column]
    if cutlass.const_expr(dtype is cutlass.Boolean):
        # Boolean tensors are byte-backed, matching DLPack-bound tensors.
        storage = cute.make_tensor(
            cute.make_ptr(
                cutlass.Int8, address, cute.AddressSpace.gmem, assumed_align=alignment
            ),
            layout,
        )
        return _Tensor(storage, dtype=cutlass.Boolean)
    return cute.make_tensor(
        cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=alignment),
        layout,
    )


{shared_source}

@cute.kernel
def megabake_kernel(
    ready: cute.Tensor,
    workers: cutlass.Int32,
    addresses: cute.Tensor,
    phase_table: cute.Tensor,
    dynamic_addresses: cutlass.Int64,
    dynamic_slot_table: cute.Tensor,
    phase_floats: cute.Tensor,
    phase_counters: cute.Tensor,
{gemm_kernel_arguments}{flash_kernel_arguments}):
    _, _, _block = cute.arch.block_idx()
    _thread, _, _ = cute.arch.thread_idx()
{unified_wg_setmaxnreg}
    # Every CTA reads the call counter before the first barrier; block 0
    # advances it after that barrier, for the next launch on this stream.
    _call = ready[workers + {call_counter_offset()}]
    _ordinal = _call * cutlass.Int32({barrier_epochs})
    # Stall records (X0.3) go to the pinned tail of the dynamic-address ring.
    _stall_base = dynamic_addresses + cutlass.Int64({DYNAMIC_ADDRESS_RING * ring_words * 8})
{_prelude_allocations(scratch_prelude) + gemm_scratch + flash_mbar_alloc + attention_staging + _ROLE_SPLIT + _prelude_rest(scratch_prelude) if role_split else scratch_prelude + chr(10) + gemm_scratch + flash_mbar_alloc + attention_staging}
{"".join(body_definitions)}
    # Publish this call's boundary addresses before any phase reads them.
{dynamic_writes}
{stall_publish}{persistent_mbar_init}    {_grid_barrier('_ordinal', 'cutlass.Int32(-1)', stall_timeout)}
    if _block == 0:
        if _thread == 0:
            ready[workers + {call_counter_offset()}] = _call + cutlass.Int32(1)
{gemm_prologue}{_phase_timer_stamp(len(plan.phases), "    ")}{_cta_timer_stamp("0", "    ")}
    for phase in cutlass.range({num_table_phases}, unroll=1):
        if _thread == 0:
            if phase + 1 < {num_table_phases}:
                prefetch_l1(phase_table.iterator + (phase + 1) * {phase_table_width})
                prefetch_l1(addresses.iterator + {len(tensor_arguments)} + (phase + 1) * {slot_width})
        # Table entries are the same on every thread; saying so lets ptxas
        # treat the dispatch branches around the GEMM bodies as warp-uniform.
        variant = cute.arch.make_warp_uniform(phase_table[phase, 0])
        _rotation = cute.arch.make_warp_uniform(phase_table[phase, 2])
        _units = cute.arch.make_warp_uniform(phase_table[phase, {width}])
{_cta_timer_stamp(f"{1 + 2 * len(plan.phases)} + phase", "        ") if 3 * len(plan.phases) + 1 <= CTA_TIMER_STRIDE else ""}        _rotated = (_block + workers - _rotation) % workers
        _workers = workers
{_partition_source(cap_column) if partitions else ""}        _stride = phase_table[phase, {stride_column}]
        if _stride > 1:
            _rotated = _units
            if _block >= _rotation:
                _shifted = _block - _rotation
                _strided = _shifted // _stride
                if (_shifted % _stride) == 0:
                    if _strided < _units:
                        _rotated = _strided
            _workers = workers
        if _rotation < 0:
            # A recompute phase: this CTA runs every tile itself.
            _rotated = cutlass.Int32(0)
            _workers = cutlass.Int32(1)
{ts_sig_setup}        if _rotated < _units:
{norm_wait_setup}{dispatch}
{norm_signal_code}{_recompute_proxy_fence(plan)}{_descriptor_prefetch(runner_variants, paired_variants, num_table_phases, used_runner_ids)}{_cta_timer_stamp("1 + 2 * phase", "        ", synchronize=True)}        if phase_table[phase, 1] != 0:
{phase_barrier}{_phase_timer_stamp("phase", "            ")}{_interval_sync(skip_on_ts_signal=num_turnstiles > 0)}
{_cta_timer_stamp("2 + 2 * phase", "        ", ordered=True)}

@cute.jit
def launch(
    ready: cute.Tensor,
    workers: cutlass.Int32,
    addresses: cute.Tensor,
    phase_table: cute.Tensor,
    dynamic_addresses: cutlass.Int64,
    dynamic_slot_table: cute.Tensor,
    phase_floats: cute.Tensor,
    phase_counters: cute.Tensor,
{gemm_launch_arguments}{flash_tma_launch_arg}    stream: cuda.CUstream,
):
{gemm_prepare}{flash_prepare}    megabake_kernel(
        ready,
        workers,
        addresses,
        phase_table,
        dynamic_addresses,
        dynamic_slot_table,
        phase_floats,
        phase_counters,
{gemm_kernel_call}{flash_kernel_call}    ).launch(
        grid=[1, 1, workers],
        block=[{launch_threads}, 1, 1],
        cooperative=True,
{launch_smem}        stream=stream,
    )
"""
    if role_split and not producer:
        # quack launches: the producer warpgroup only meets the handshake.
        source = _split_roles(
            source,
            plan.launch.threads_per_block // 32,
            f"            cute.arch.barrier(barrier_id={PRODUCER_START_BARRIER}, "
            f"number_of_threads={plan.launch.threads_per_block + 32})\n",
        )
    if producer:
        source = _split_roles(
            source,
            plan.launch.threads_per_block // 32,
            _producer_source(
                plan.launch.threads_per_block + 32,
                num_table_phases,
                width,
                {
                    entry[0]: key[1]
                    for key, entry in runner_variants.items()
                    if len(key) == 2 and key[0] == "g0_range"
                },
                stride_column=stride_column,
            ),
        )
    launch_metadata = LaunchMetadata(
        "megabake_kernel",
        "launch",
        plan.launch.grid_size,
        plan.launch.threads_per_block,
        True,
        shared_memory_bytes,
        plan.launch.architecture,
        (
            "ready",
            "workers",
            "addresses",
            "phase_table",
            "dynamic_addresses",
            "dynamic_slot_table",
            "phase_floats",
            "phase_counters",
            *(
                (
                    "gemm_table",
                    "tma_descriptors",
                    "gemm_tensors",
                    "max_active_clusters",
                )
                if has_gemm
                else (("tma_descriptors",) if flash_tma_only else ())
            ),
            "stream",
        ),
        (),
        tensor_arguments,
        tuple(phase_records),
        launch_policy="megabake_cooperative_table",
        body_variant_count=len(variants),
        phase_runner_count=len(runner_variants),
        source_bytes=len(source.encode("utf-8")),
        phase_table=phase_table,
        dynamic_slots=dynamic_slots,
        resolved_slots=resolved_slots,
        barrier_epochs=barrier_epochs,
        gemm_table=tuple(gemm_rows),
        gemm_template_phases=tuple(gemm_template_phases),
        gemm_splits=tuple(gemm_splits),
        phase_float_elements=float_elements,
        phase_counter_count=counter_count,
        producer_warp=role_split,
        ring_pages=ring_pages,
        flash_descriptor_count=len(hoisted_flash),
        tma_valid_counter_slot=tma_valid_slot if cache_tma_desc else None,
        folded_regions=tuple(sorted({plan.phases[idx].region_id for idx in folded_norm_phases})),
    )
    return source, launch_metadata, _source_map(source, plan, phase_records)


# Placeholder in runner lines for the phase table's head-publish column,
# whose index is known only once every row is.
_HEAD_PUBLISH_COLUMN = "__HEAD_PUBLISH_COLUMN__"
_QUACK_PREFETCH_COLUMN = "__QUACK_PREFETCH_COLUMN__"
_SPLIT_WAIT_COLUMN = "__SPLIT_WAIT_COLUMN__"
_FLASH_DESC_COLUMN = "__FLASH_DESC_COLUMN__"
_FLASH_MBAR_STORAGE = "__FLASH_MBAR_STORAGE__"
_WR_TS_EPOCH_SLOT = "__WR_TS_EPOCH_SLOT__"
_WR_TS_WAIT_EPOCH = "__WR_TS_WAIT_EPOCH__"

# Table GEMM rows: variant, A, B, C, bias + 1, the second A slot + 1, the
# fused epilogue kind (0: plain), then the slots of that epilogue's tensors.
GEMM_SECOND_A_COLUMN = 5
GEMM_EPILOGUE_KIND_COLUMN = 6
GEMM_EPILOGUE_COLUMN = 7
# A GEMM phase's slot region (phase table columns from 6): the GEMM row index,
# the epilogue kind, then the resolved slots of C, the bias and the epilogue
# tensors.
GEMM_PHASE_KIND_COLUMN = 1
GEMM_PHASE_SLOT_COLUMN = 2




def _next_table_gemm_prefetch(
    plan: KernelPlan,
    gemm_of_phase: Mapping[int, int],
    gemm_rows: Sequence[tuple[int, ...]],
    gemm_shapes: Sequence[tuple[int, int, int, bool]],
    row_bytes: int = 2048,
) -> dict[int, tuple[int, int, int, int]]:
    """{phase index: (A slot, M, row stride bytes, row bytes to prefetch)}
    for the next table GEMM after that phase. A quack phase's otherwise idle
    warps prefetch those weight rows into L2 while it runs; the tile rows are
    the CTA's first-wave tile, so collectively CTAs cover the first
    ``workers`` tiles. (0, 0, 0, 0) when there is no later table GEMM."""
    gemm_phases = sorted(gemm_of_phase)
    rows: dict[int, tuple[int, int, int, int]] = {}
    next_gemm = len(gemm_phases)
    for phase in reversed(plan.phases):
        info = (0, 0, 0, 0)
        while next_gemm > 0 and gemm_phases[next_gemm - 1] > phase.index:
            next_gemm -= 1
        if next_gemm < len(gemm_phases):
            gemm = gemm_of_phase[gemm_phases[next_gemm]]
            row = gemm_rows[gemm]
            shape = gemm_shapes[gemm]
            stride = shape[2] * 2
            width = min(row_bytes, stride) // 128 * 128
            info = (row[1], shape[0], stride, width)
        rows[phase.index] = info
    return rows


_ROLE_SPLIT = "    # MEGABAKE_ROLE_SPLIT\n"


# setmaxnreg budgets (X1.1): 256 body threads x 216 + 128 producer x 64 =
# 63,488, leaving headroom in the 65,536-register file. 224 exactly filled
# it and ptxas dropped the setmaxnreg pair, hanging the FlashAttention body.
BODY_REGISTERS = 216
PRODUCER_REGISTERS = 64


def _prelude_allocations(prelude: str) -> str:
    """The shared-memory allocations of a scratch prelude. With a producer
    warp they run before the role split, so both roles see one layout."""
    return "".join(
        line + "\n" for line in prelude.splitlines()
        if line.startswith(("    _worker_scratch = ", "    _scratch_"))
    )


def _prelude_rest(prelude: str) -> str:
    return "".join(
        line + "\n" for line in prelude.splitlines()
        if line.strip() and not line.startswith(("    _worker_scratch = ", "    _scratch_"))
    )


def _producer_source(
    handshake_threads: int,
    phases: int,
    units_column: int,
    gemm_runners: Mapping[int, int],
    *,
    stride_column: int = 0,
) -> str:
    """The producer warp's program (X1.1): after the prologue, walk the phase
    table as the body warps do and, for every GEMM phase this CTA has tiles
    in, load their weights into the ring (produce_table). It waits only for
    free ring pages, never for a grid barrier."""
    dispatch = "".join(
        f"                        if variant == {runner_id}:\n"
        f"                            _page, _lap = _gemm_{gemm_variant}.produce_table(\n"
        f"                                gemm_values[{gemm_variant}],\n"
        "                                _gemm_scratch,\n"
        "                                table_descriptors(tma_descriptors, phase_table[phase, 6]),\n"
        "                                _rotated,\n"
        "                                _page,\n"
        "                                _lap,\n"
        "                            )\n"
        for runner_id, gemm_variant in sorted(gemm_runners.items())
    )
    return (
        f"            cute.arch.barrier(barrier_id={PRODUCER_START_BARRIER}, "
        f"number_of_threads={handshake_threads})\n"
        "            _page = cutlass.Int32(0)\n"
        "            _lap = cutlass.Int32(0)\n"
        f"            for phase in cutlass.range({phases}, unroll=1):\n"
        "                variant = cute.arch.make_warp_uniform(phase_table[phase, 0])\n"
        "                _rotation = cute.arch.make_warp_uniform(phase_table[phase, 2])\n"
        f"                _units = cute.arch.make_warp_uniform(phase_table[phase, {units_column}])\n"
        "                _rotated = (_block + workers - _rotation) % workers\n"
        + (
            f"                _stride = phase_table[phase, {stride_column}]\n"
            "                if _stride > 1:\n"
            "                    _strided = _block // _stride\n"
            "                    _rotated = _units\n"
            "                    if (_block % _stride) == 0:\n"
            "                        if _strided < _units:\n"
            "                            _rotated = _strided\n"
            if stride_column
            else ""
        )
        + "                if _rotation >= 0:\n"
        "                    if _rotated < _units:\n"
        + dispatch
    )


def _split_roles(source: str, producer_warp: int, producer: str) -> str:
    """Run everything after the role split in megabake_kernel on the body
    warpgroups only. The warpgroup after them lowers its register budget,
    and its first warp runs ``producer``; the other three warps idle out."""
    start = source.index(_ROLE_SPLIT)
    end = source.index("\n\n@cute.jit\ndef launch(")
    body = source[start + len(_ROLE_SPLIT) : end]
    return (
        source[:start]
        + "    _role = cute.arch.make_warp_uniform(cute.arch.warp_idx())\n"
        + f"    if _role >= {producer_warp}:\n"
        + f"        cute.arch.setmaxregister_decrease({PRODUCER_REGISTERS})\n"
        + f"        if _role == {producer_warp}:\n"
        + producer
        + "    else:\n"
        + f"        cute.arch.setmaxregister_increase({BODY_REGISTERS})\n"
        + "\n".join(("    " + line) if line.strip() else line for line in body.split("\n"))
        + source[end:]
    )


def _grid_barrier(
    ordinal: str, phase: str, stall_timeout: int, inject: int | None = None, wait_only: bool = False
) -> str:
    """One grid barrier (or its waiting half) as generated source. With stall
    diagnostics on (X0.3) its wait reports a timeout; ``inject`` names a phase
    whose barrier the last CTA does not arrive at (test hook)."""
    if stall_timeout <= 0:
        return (f"counting_grid_wait(ready, workers, {ordinal})" if wait_only
                else f"counting_grid_barrier(ready, workers, {ordinal})")
    common = f"ready, workers, {ordinal}, _stall_base, _call, {phase}, {stall_timeout}"
    if wait_only:
        return f"checked_grid_wait({common})"
    arrive = (
        f", (_block != workers - cutlass.Int32(1)) | ({phase} != cutlass.Int32({inject}))"
        if inject is not None
        else ""
    )
    return f"checked_grid_barrier({common}{arrive})"


def _remap_gemm_value_indices(dispatch: str, mapping: Mapping[int, int]) -> str:
    """Remap ``gemm_values[old]`` references to dense live indices."""
    return re.sub(
        r"gemm_values\[(\d+)\]",
        lambda m: f"gemm_values[{mapping[int(m.group(1))]}]",
        dispatch,
    )


def _descriptor_prefetch(
    runner_variants, paired_variants, phases: int, used_runner_ids=None
) -> str:
    """Before this phase's barrier, thread 0 prefetches the next phase's TMA
    weight and activation descriptors when it is a table GEMM, so its first
    TMA load does not fetch them from global memory after the barrier."""
    gemm_runners = {
        runner_id: variant in paired_variants
        for key, (runner_id, _, _) in runner_variants.items()
        if key[0] == "g0_range"
        and (used_runner_ids is None or runner_id in used_runner_ids)
        for variant in (key[1],)
    }
    if not gemm_runners:
        return ""
    stride = TABLE_DESCRIPTORS_PER_GEMM * 16
    lines = [
        "        if _thread == 0:",
        f"            if phase + 1 < {phases}:",
        "                _next = phase_table[phase + 1, 0]",
    ]
    for runner_id, paired in sorted(gemm_runners.items()):
        operands = (0, 1, 3) if paired else (0, 1)
        lines.append(f"                if _next == {runner_id}:")
        lines.append(
            "                    _descriptors = tma_descriptors.iterator.toint()"
            f" + cutlass.Int64(phase_table[phase + 1, 6]) * {stride * 8}"
        )
        for operand in operands:
            lines.append(
                f"                    prefetch_tensormap(_descriptors + {operand * 128})"
            )
    return "\n".join(lines) + "\n"


def _warp_row_norm_folds(
    plan: KernelPlan, selected: Mapping[str, SelectedBody], *, target_options: Any = None
) -> tuple[dict[int, str], set[int]]:
    """(reader phase index -> norm region, the norm's phase indices) for
    recomputed row norms whose every reader is a warp-row contraction taking
    the norm's output as its activation: q, k and v, or the paired gate.up,
    after an RMSNorm the schedule recomputes on every CTA. Each reader's body
    computes the norm while it stages its activation
    (contraction._stage_normalized_activation), which saves the norm's
    store of the row and the readers' load of it back, and the norm's phase
    runs no tiles. A norm stays a phase when any reader is something else,
    when an interval reads it without its own copy, or when its output is a
    graph output."""
    from .contraction import fusable_norm, norm_staging_enabled

    override = None
    if target_options is not None and getattr(target_options, "warp_row_choices", ()):
        override = any(choice.norm_staging for _, choice in target_options.warp_row_choices)
    if not norm_staging_enabled(override=override):
        return {}, set()
    outputs = set(plan.graph.outputs) if plan.graph is not None else set()
    copies: dict[str, list[ScheduledPhase]] = {}
    for phase in plan.phases:
        if phase.recompute:
            copies.setdefault(phase.region_id, []).append(phase)
    folds: dict[int, str] = {}
    skipped: set[int] = set()
    interval_of: dict[int, int] = {}
    interval = 0
    for phase in plan.phases:
        interval_of[phase.index] = interval
        if phase.barrier is not None:
            interval += 1
    values = plan.graph.values if plan.graph is not None else {}

    def storage(value_id: str) -> str:
        """The storage a value lives in (readers load reshaped views)."""
        value = values.get(value_id)
        return value.storage_relation.storage_id if value is not None else value_id

    for region, norm_phases in copies.items():
        norm = selected[region].program
        if norm.family != "reduction" or norm.store.value_id in outputs:
            continue
        normed = storage(norm.store.value_id)
        readers = [phase for phase in plan.phases if region in phase.dependencies]
        own_copy = {interval_of[phase.index] for phase in norm_phases}
        if not readers or any(
            phase.recompute
            or phase.counted
            or not is_warp_row_body(phase.body)
            or phase.body.provider != "contraction"
            or interval_of[phase.index] not in own_copy
            or storage(selected[phase.region_id].program.loads[0].value_id) != normed
            or any(storage(load.value_id) == normed for load in selected[phase.region_id].program.loads[1:])
            or fusable_norm(norm, selected[phase.region_id].program) is not None
            for phase in readers
        ):
            continue
        if (
            "MEGABAKE_NORM_STAGING" not in os.environ
            and target_options is not None
            and hasattr(target_options, "warp_row_choice_for")
        ):
            if len(readers) >= 2:
                tot_cols = sum(selected[r.region_id].program.store.shape[1] for r in readers)
                k_val = _reduction_size(selected[readers[0].region_id].program)
                wc = target_options.warp_row_choice_for(("sibling_group", tot_cols, k_val))
            else:
                r0 = selected[readers[0].region_id].program
                wc = None
                for cand_p in plan.phases:
                    if cand_p.counted == (readers[0].region_id,) and is_warp_row_body(cand_p.body):
                        cs = selected[cand_p.region_id].program
                        wc = target_options.warp_row_choice_for(
                            (
                                "counted_pair",
                                r0.store.shape[1],
                                _reduction_size(r0),
                                cs.store.shape[1],
                                _reduction_size(cs),
                            )
                        )
                        break
                if wc is None:
                    wc = target_options.warp_row_choice_for(
                        ("single", r0.store.shape[1], _reduction_size(r0), contraction_paired(r0))
                    )
            if wc is not None and not wc.norm_staging:
                continue
        folds.update((phase.index, region) for phase in readers)
        skipped.update(phase.index for phase in norm_phases)
    return folds, skipped


def _partition_counted_intervals(
    plan: KernelPlan, selected: dict[str, SelectedBody], *, target_options: Any = None
) -> dict[int, tuple[int, int]]:
    """Phase index -> (worker cap, first CTA within its interval's rotation).

    An interval whose only distributed phases are a warp-row producer with
    more tiles than CTAs (Llama-3.2-1B's paired gate.up: 512 tiles) and the
    warp-row consumer that counts on it (down) used to run the consumer on
    every CTA after that CTA's producer tiles: its weights streamed only once
    the producer was done, and its K loop then waited on the producer's last
    tiles. Here the producer gets the first CTAs and the consumer the rest,
    in proportion to their weight bytes, with one consumer tile per CTA, so
    the consumer streams its weights while the producer runs and consumes
    each activation block as it is published. ``selected`` gets the
    consumer's resized body."""
    from .contraction import WARP_ROW_PARTITION_MAX_ROWS, warp_row_with_columns

    env_part = os.environ.get("MEGABAKE_COUNTED_PARTITION")
    if env_part == "0":
        return {}
    has_opt_part = (
        env_part is None
        and target_options is not None
        and any(c.counted_mode == "partition" for _, c in getattr(target_options, "warp_row_choices", ()))
    )
    if env_part != "1" and not has_opt_part:
        return {}
    workers = plan.launch.grid_size
    partitions: dict[int, tuple[int, int]] = {}
    start = 0
    for position, phase in enumerate(plan.phases):
        interval = plan.phases[start : position + 1]
        if phase.barrier is None and position + 1 < len(plan.phases):
            continue
        start = position + 1
        distributed = [item for item in interval if not item.recompute]
        if len(distributed) != 2:
            continue
        producer, consumer = distributed
        if consumer.counted != (producer.region_id,) or producer.counted:
            continue
        if not (is_warp_row_body(producer.body) and is_warp_row_body(consumer.body)):
            continue
        if producer.body.provider != "contraction" or consumer.body.provider != "contraction":
            continue
        made, used = selected[producer.region_id], selected[consumer.region_id]
        produced = made.program.store.shape[1]
        if -(-produced // made.body.tiles.cta_shape[1]) <= workers:
            continue

        def weight_bytes(selection: SelectedBody) -> int:
            ways = 2 if "_paired" in selection.body.name else 1
            reduction = selection.body.tiles.reduction_tile[0]
            return ways * selection.program.store.shape[1] * reduction * 2

        pair_choice = None
        if env_part is None and target_options is not None and hasattr(target_options, "warp_row_choice_for"):
            p_red = _reduction_size(made.program)
            c_red = _reduction_size(used.program)
            pair_choice = target_options.warp_row_choice_for(
                ("counted_pair", made.program.store.shape[1], p_red, used.program.store.shape[1], c_red)
            )
            if pair_choice is not None and pair_choice.counted_mode != "partition":
                continue

        if pair_choice is not None and pair_choice.consumer_ctas > 0:
            consumer_ctas = min(workers - 1, max(1, int(pair_choice.consumer_ctas)))
        else:
            share = weight_bytes(used) / (weight_bytes(made) + weight_bytes(used))
            consumer_ctas = min(workers - 8, max(8, round(workers * share)))
        columns = used.program.store.shape[1]
        warps = used.body.participants.participating_threads // 32
        per_warp = -(-columns // (consumer_ctas * warps))
        if per_warp > WARP_ROW_PARTITION_MAX_ROWS:
            continue
        body = warp_row_with_columns(used.body, per_warp * warps, max_rows=per_warp)
        consumer_ctas = -(-columns // body.tiles.cta_shape[1])
        selected[consumer.region_id] = replace(used, body=body)
        producer_ctas = workers - consumer_ctas
        partitions[producer.index] = (producer_ctas, 0)
        partitions[consumer.index] = (consumer_ctas, producer_ctas)
    return partitions


def _partition_source(column: int) -> str:
    """A partitioned phase runs on its own share of the CTAs (its worker cap)."""
    return (
        f"        _cap = phase_table[phase, {column}]\n"
        "        if _cap > 0:\n"
        "            _workers = _cap\n"
        "            if _rotated >= _cap:\n"
        "                _rotated = _units\n"
    )


def _interval_row_columns(
    selections: list[SelectedBody],
    workers: int,
    max_rows: int | None = None,
    target: Any = None,
) -> int | None:
    """Columns per tile for warp-row bodies (one provider) that share an
    interval, so their tiles together fit one round over ``workers`` CTAs."""
    columns = [selection.program.store.shape[1] for selection in selections]
    return interval_warp_row_columns(
        columns,
        workers,
        any("_paired" in selection.body.name for selection in selections),
        max_rows=max_rows,
        target=target,
    )


def _with_row_columns(
    body: BodyConfig,
    columns: int,
    max_rows: int | None = None,
    target: Any = None,
) -> BodyConfig:
    return warp_row_with_columns(body, columns, max_rows=max_rows, target=target)


def _recompute_proxy_fence(plan: KernelPlan) -> str:
    """After a recompute phase whose interval contains a TMA consumer
    (rotation == -2), later TMA reads in its interval must see the
    generic-proxy writes; targets without TMA (sm80-sm89) read none."""
    target = plan.selection.target
    if target is not None and not target.supports_tma:
        return ""
    return (
        "        if phase_table[phase, 2] == -2:\n"
        "            # Later TMA reads in this interval see the generic-proxy writes.\n"
        '            cute.arch.fence_proxy("async.global")\n'
    )


def _self_publishing(body: Any) -> bool:
    """A body that publishes its own column-tile counters from its K-loop
    epilogue (a CUDA-core warp-row contraction), as opposed to a GEMM whose
    epilogue's TMA store publishes through the table GEMM's runner."""
    return body.sync.wait_mechanism == "self" and body.sync.publish_block_elements > 0


def _interval_sync(*, skip_on_ts_signal: bool = False) -> str:
    """The CTA sync after a phase without a grid barrier: independent phases
    share a barrier interval, and the next body may reuse this one's shared
    scratch. A CTA with no tile in the phase touched no scratch, so it skips
    the sync (it synchronized after the last phase it worked in); when a
    turnstile signal already synchronized the CTA at the end of the phase,
    skip the duplicate sync as well. The CTA timer build keeps it, since its
    stamps assume every CTA synchronizes."""
    if CTA_TIMER:
        condition = "else"
    elif skip_on_ts_signal:
        condition = "elif _rotated < _units and _ts_sig == 0"
    else:
        condition = "elif _rotated < _units"
    return (
        f"        {condition}:\n"
        "            # Independent phases share a barrier interval; the CTA still\n"
        "            # synchronizes before the next body reuses its shared scratch.\n"
        "            cute.arch.sync_threads()\n"
    )


def _cta_timer_stamp(
    offset: str, indent: str, *, synchronize: bool = False, ordered: bool = False
) -> str:
    """This CTA records a stamp at ``offset`` within its own timer row.

    ``synchronize`` first waits for every thread of the CTA, so a stamp taken
    after a body covers all of its warps. ``ordered`` (implied by
    ``synchronize``) is for a stamp that follows a CTA sync: bar.sync is
    BAR.SYNC.DEFER_BLOCKING, so a timer read right after it runs as soon as
    thread 0 arrives, before the other warps do; only the next memory
    instruction waits. A CTA fence first makes the stamp the sync's release
    (docs/decode-dataflow-plan.md §8.2)."""
    if not CTA_TIMER:
        return ""
    return (
        (f"{indent}cute.arch.sync_threads()\n" if synchronize else "")
        + f"{indent}if _thread == 0:\n"
        + (f"{indent}    cute.arch.fence_acq_rel_cta()\n" if synchronize or ordered else "")
        + f"{indent}    ready[workers + {2 + GRID_TIMER_SLOTS} + _block * {CTA_TIMER_STRIDE} + {offset}] = (\n"
        f"{indent}        cute.arch.globaltimer_lo()\n"
        f"{indent}    )\n"
    )


def _cta_arrival_stamps(phases: int) -> bool:
    """Whether the CTA timer row has room for two arrival stamps per phase
    after its done/left pairs and phase-start stamps."""
    return CTA_TIMER and 5 * phases + 1 <= CTA_TIMER_STRIDE


def _cta_timer_arrive(phases: int) -> str:
    """A phase barrier's arrival that stamps, per phase, when the CTA has
    synchronized (slot 1 + 4n + phase) and when its arrival reduction has
    issued (slot 1 + 3n + phase); see ``runtime.stamped_grid_arrive``."""
    return (
        f"stamped_grid_arrive(ready, workers, workers + {2 + GRID_TIMER_SLOTS} + _block * {CTA_TIMER_STRIDE}, "
        f"{1 + 4 * phases} + phase, {1 + 3 * phases} + phase)"
    )


def _phase_timer_stamp(slot: int | str, indent: str) -> str:
    """Block 0 records when every CTA has passed this barrier."""
    if not PHASE_TIMER_SLOTS:
        return ""
    if isinstance(slot, int) and slot >= GRID_TIMER_SLOTS:
        raise UnsupportedCodegen(
            f"phase timer holds {GRID_TIMER_SLOTS} stamps, plan needs {slot + 1}"
        )
    return (
        f"{indent}if _block == 0:\n"
        f"{indent}    if _thread == 0:\n"
        f"{indent}        ready[workers + 2 + {slot}] = cute.arch.globaltimer_lo()\n"
    )


def _value_layout(plan: KernelPlan, value_id: str) -> TensorBufferLayout | None:
    if plan.graph is None:
        return None
    value = plan.graph.values[value_id]
    if value.shape is None or value.strides is None or value.dtype is None:
        if value.users:
            raise UnsupportedCodegen(f"table launch needs a static layout for {value_id}")
        # Unused non-tensor inputs such as flags keep an empty slot.
        return None
    return TensorBufferLayout(value.dtype, value.shape, value.strides, DTYPE_BYTES[value.dtype])


def _layout_key(layout: Any) -> tuple[Any, ...]:
    return (layout.dtype, tuple(layout.shape), tuple(layout.strides))


def _slot_tensor_code(column: int, layout: Any) -> str:
    dtype = _CUTLASS_TYPES[layout.dtype]
    shape = tuple(layout.shape)
    strides = tuple(layout.strides)
    layout_code = (
        "cute.make_layout(1)" if not shape else f"cute.make_layout({shape!r}, stride={strides!r})"
    )
    alignment = DTYPE_BYTES[layout.dtype]
    return f"_slot(addresses, phase_table, phase, {column}, {dtype}, {layout_code}, {alignment})"


def _representative_scratch_plan(plan: KernelPlan, phases: Sequence[Any]) -> KernelPlan:
    indices = {phase.index for phase in phases}
    worker = plan.storage.worker_scratch[0]
    representative_worker = replace(
        worker,
        phases=tuple(
            layout
            for layout, phase in zip(worker.phases, plan.phases, strict=True)
            if phase.index in indices
        ),
    )
    return replace(
        plan,
        phases=tuple(phase for phase in plan.phases if phase.index in indices),
        storage=replace(
            plan.storage,
            worker_scratch=(representative_worker, *plan.storage.worker_scratch[1:]),
        ),
    )


def _widened_selection(selection: SelectedBody, threads: int) -> SelectedBody:
    """``selection`` with its body run by CTAs of the launch's ``threads``."""
    body = selection.body
    gemm_impl = table_gemm(body.provider)
    if gemm_impl is not None:
        return gemm_impl.widen_selection(selection, threads)
    if body.participants.participating_threads == threads:
        return selection
    return replace(selection, body=provider(body.provider).widen(selection.program, body, threads))


def _generate_device_body(
    selection: SelectedBody,
    *,
    workers: int | None = None,
    **counting: Any,
):
    """``workers`` is given for table launches, whose bodies may split work
    across CTAs through phase scratch. ``counting`` holds a counted phase's
    options (``wait_block`` for GEMVs, ``publish_heads`` for attention)."""
    return provider(selection.body.provider).emit(
        selection.program,
        selection.body,
        workers=workers,
        **counting,
    )


def _nested_body_source(source: str, symbol: str) -> str:
    parsed = ast.parse(source)
    function = next(
        node
        for node in parsed.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run"
    )
    source_lines = source.splitlines(keepends=True)
    decorator_line = min(
        (decorator.lineno for decorator in function.decorator_list),
        default=function.lineno,
    )
    body_source = "".join(source_lines[decorator_line - 1 : function.end_lineno])
    body_source = body_source.replace("@cute.kernel", "@cute.jit", 1)
    body_source = body_source.replace("def run(", f"def {symbol}(", 1)
    body_source = body_source.replace(
        "    work_iterator: cute.Tensor,",
        (
            "        block: cutlass.Int32,\n"
            "        thread: cutlass.Int32,"
            "\n        workers: cutlass.Int32,"
        ),
        1,
    )
    body_source = body_source.replace("    block, _, _ = cute.arch.block_idx()\n", "", 1)
    body_source = body_source.replace("    thread, _, _ = cute.arch.thread_idx()\n", "", 1)
    body_source = body_source.replace("    workers, _, _ = cute.arch.grid_dim()\n", "", 1)
    body_source = body_source.replace("    scratch: cute.Tensor,", "    scratch,", 1)
    body_source = body_source.replace("scratch[block,", "scratch[")
    return textwrap.indent(body_source, "    ") + "\n"


def _affine_work_iterator(body_source: str, step: int, tile_count: int) -> str:
    """Compute work-iterator entries instead of loading them.

    Table launches fill every work iterator with ``arange(0, tiles * step,
    step)``, and a body's first data access depends on its tile's entry: an
    L2 round trip per tile on the critical path. The tensor stays bound."""
    return body_source.replace("work_iterator[tile]", f"(cutlass.Int64(tile) * {step})").replace(
        "cute.size(work_iterator)", str(tile_count)
    )


def _generic_scratch_bytes(plan: KernelPlan, scratch_elements: Mapping[int, int]) -> int:
    sizes = []
    for phase in plan.phases:
        if is_table_gemm(phase.body.provider):
            continue
        offset = 0
        for _ in phase.body.pipeline.barriers:
            offset = _round_up(offset + 8, 8)
        for _ in phase.body.pipeline.descriptors:
            offset = _round_up(offset + 128, 128)
        alignment = max(1, phase.body.scratch.alignment_bytes)
        body_bytes = _phase_scratch_bytes(plan, phase, scratch_elements)
        offset = _round_up(offset, alignment) + body_bytes
        sizes.append(_round_up(offset, alignment))
    return max(sizes, default=0)


def _shared_scratch_source(plan: KernelPlan, scratch_elements: Mapping[int, int]) -> str:
    worker = plan.storage.worker_scratch[0]
    phase_structs: list[str] = []
    scratch_phase_indices: list[int] = []
    generic_phases = tuple(phase for phase in plan.phases if not is_table_gemm(phase.body.provider))
    if not any(_phase_has_scratch_fields(phase) for phase in generic_phases):
        return ""
    for phase_layout, phase in zip(worker.phases, plan.phases, strict=True):
        if is_table_gemm(phase.body.provider):
            continue
        fields: list[str] = []
        for index, name in enumerate(phase.body.pipeline.barriers):
            fields.append(
                f"    barrier_{index}: cute.struct.Align[\n"
                f"        cute.struct.MemRange[cutlass.Int64, 1], 8\n"
                f"    ]"
            )
        descriptor_offsets = sorted(
            phase_layout.descriptor_offsets.items(), key=lambda item: item[1]
        )
        for index, (name, offset) in enumerate(descriptor_offsets):
            next_offset = (
                descriptor_offsets[index + 1][1]
                if index + 1 < len(descriptor_offsets)
                else phase_layout.body_data_offset_bytes
            )
            size = max(0, next_offset - offset)
            if size:
                fields.append(
                    f"    descriptor_{index}: cute.struct.Align[\n"
                    f"        cute.struct.MemRange[cutlass.UInt8, {size}], 128\n"
                    f"    ]"
                )
        if phase.index in scratch_elements or phase.body.scratch.size_bytes:
            body_scratch_elements = _phase_scratch_elements(plan, phase, scratch_elements)
        else:
            body_scratch_elements = 0
        if body_scratch_elements:
            accumulator_dtype = next(
                selection.program.accumulator_dtype
                for selection in plan.selection.selections
                if selection.region_id == phase.region_id
            )
            cutlass_type = _CUTLASS_TYPES[accumulator_dtype]
            fields.append(
                f"    body: cute.struct.Align[\n"
                f"        cute.struct.MemRange[{cutlass_type}, {body_scratch_elements}],\n"
                f"        {phase.body.scratch.alignment_bytes}\n"
                f"    ]"
            )
        if fields:
            scratch_phase_indices.append(phase.index)
            phase_structs.append(
                f"@cute.struct\nclass _Phase{phase.index}Scratch:\n" + "\n".join(fields)
            )
    if not phase_structs:
        return ""
    union_fields = "\n".join(
        f"    phase_{index}: _Phase{index}Scratch" for index in scratch_phase_indices
    )
    return "\n\n".join(phase_structs) + "\n\n\n@cute.union\nclass _WorkerScratch:\n" + union_fields


def _scratch_prelude(
    plan: KernelPlan,
    scratch_elements: Mapping[int, int],
    shared_union: bool = False,
) -> str:
    generic_phases = tuple(phase for phase in plan.phases if not is_table_gemm(phase.body.provider))
    if not any(_phase_has_scratch_fields(phase) for phase in generic_phases):
        return ""
    lines = ["    _worker_scratch = cutlass.utils.SmemAllocator().allocate(_WorkerScratch)"]
    for phase in plan.phases:
        if is_table_gemm(phase.body.provider):
            continue
        if _phase_has_scratch_fields(phase):
            elements = _phase_scratch_elements(plan, phase, scratch_elements)
            lines.append(
                f"    _scratch_{phase.index} = _worker_scratch.phase_{phase.index}.body"
                f".get_tensor(cute.make_layout({elements}))"
            )
    if not shared_union:
        for phase in plan.phases:
            if is_table_gemm(phase.body.provider):
                continue
            if _phase_has_scratch_fields(phase):
                for index in range(len(phase.body.pipeline.barriers)):
                    lines.extend(
                        (
                            "    if _thread == 0:",
                            f"        _worker_scratch.phase_{phase.index}.barrier_{index}[0] = 0",
                            "    cute.arch.sync_threads()",
                        )
                    )
    return "\n".join(lines) + "\n"


def _phase_scratch_elements(
    plan: KernelPlan, phase: Any, scratch_elements: Mapping[int, int]
) -> int:
    accumulator_dtype = next(
        selection.program.accumulator_dtype
        for selection in plan.selection.selections
        if selection.region_id == phase.region_id
    )
    return _phase_scratch_bytes(plan, phase, scratch_elements) // DTYPE_BYTES[accumulator_dtype]


def _phase_scratch_bytes(plan: KernelPlan, phase: Any, scratch_elements: Mapping[int, int]) -> int:
    if phase.index in scratch_elements:
        accumulator_dtype = next(
            selection.program.accumulator_dtype
            for selection in plan.selection.selections
            if selection.region_id == phase.region_id
        )
        return scratch_elements[phase.index] * DTYPE_BYTES[accumulator_dtype]
    return phase.body.scratch.size_bytes


def _phase_has_scratch_fields(phase: Any) -> bool:
    return bool(
        phase.body.pipeline.barriers
        or phase.body.pipeline.descriptors
        or phase.body.scratch.size_bytes
    )


def _tensor_name(
    arguments: tuple[TensorArgument, ...],
    value_id: str,
    region_id: str,
    role: str,
) -> str:
    candidates = [
        argument
        for argument in arguments
        if argument.value_id == value_id and region_id in argument.region_ids
    ]
    if not candidates:
        raise UnsupportedCodegen(f"region {region_id} has no tensor argument for {value_id}")
    if role == "output":
        outputs = [argument for argument in candidates if argument.kind in {"workspace", "output"}]
        if outputs:
            return outputs[0].name
    return candidates[0].name


def _tensor_argument_index(arguments: tuple[TensorArgument, ...], name: str) -> int:
    return next(index for index, argument in enumerate(arguments) if argument.name == name)


def _source_map(
    source: str,
    plan: KernelPlan,
    phase_records: tuple[PhaseEmission, ...],
) -> tuple[SourceMapEntry, ...]:
    selected = {selection.region_id: selection for selection in plan.selection.selections}
    entries: list[SourceMapEntry] = []
    for record in phase_records:
        if record.provider == "g0_range":
            source_path = Path(inspect.getsourcefile(HopperWgmmaGemmPersistentKernel))
            lines, line_start = inspect.getsourcelines(HopperWgmmaGemmPersistentKernel.run)
            entries.append(
                SourceMapEntry(
                    record.body_symbol,
                    "device_body",
                    line_start,
                    line_start + len(lines) - 1,
                    record.index,
                    record.region_id,
                    record.provider,
                    record.body_name,
                    selected[record.region_id].source_op_ids,
                    str(source_path),
                )
            )
        elif (gemm_impl := table_gemm(record.provider)) is not None:
            source_object = gemm_impl.source_object()
            source_path = Path(inspect.getsourcefile(source_object))
            lines, line_start = inspect.getsourcelines(source_object)
            entries.append(
                SourceMapEntry(
                    record.body_symbol,
                    "device_body",
                    line_start,
                    line_start + len(lines) - 1,
                    record.index,
                    record.region_id,
                    record.provider,
                    record.body_name,
                    selected[record.region_id].source_op_ids,
                    str(source_path),
                )
            )
        else:
            lines = _symbol_lines(source, record.body_symbol)
            entries.append(
                SourceMapEntry(
                    record.body_symbol,
                    "device_body",
                    lines[0],
                    lines[1],
                    record.index,
                    record.region_id,
                    record.provider,
                    record.body_name,
                    selected[record.region_id].source_op_ids,
                )
            )
        for symbol in record.conversion_symbols:
            lines = _symbol_lines(source, symbol)
            entries.append(
                SourceMapEntry(
                    symbol,
                    "layout_conversion",
                    lines[0],
                    lines[1],
                    record.index,
                    record.region_id,
                    "generic",
                    "layout_conversion",
                    (f"conversion:{record.region_id}",),
                )
            )
        if record.barrier:
            source_lines = source.splitlines()
            line = next(
                index
                for index, line in enumerate(source_lines, 1)
                if "counting_grid_barrier(ready, workers, _ordinal + phase_table[phase, 1])" in line
                or "checked_grid_barrier(ready, workers, _ordinal + phase_table[phase, 1]," in line
                or "counting_grid_arrive(ready, workers)" in line
                or "stamped_grid_arrive(ready, workers," in line
            )
            entries.append(
                SourceMapEntry(
                    record.barrier,
                    "phase_barrier",
                    line,
                    line,
                    record.index,
                    record.region_id,
                    record.provider,
                    record.body_name,
                    selected[record.region_id].source_op_ids,
                )
            )
    kernel_lines = _symbol_lines(source, "megabake_kernel")
    entries.append(
        SourceMapEntry(
            "megabake_kernel",
            "enclosing_kernel",
            kernel_lines[0],
            kernel_lines[1],
            None,
            None,
            None,
            None,
        )
    )
    launch_lines = _symbol_lines(source, "launch")
    entries.append(
        SourceMapEntry(
            "launch",
            "host_launch_wrapper",
            launch_lines[0],
            launch_lines[1],
            None,
            None,
            None,
            None,
        )
    )
    return tuple(entries)


def _symbol_lines(source: str, symbol: str) -> tuple[int, int]:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == symbol:
            return node.lineno, node.end_lineno
    raise UnsupportedCodegen(f"generated symbol {symbol} is missing")


def _json_default(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        result = {}
        for field in value.__dataclass_fields__:
            result[field] = getattr(value, field)
        return result
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)
