"""Structured CuTe Python source emitter built with ``CodeWriter``.

Reads a verified ``CudaTableSchedule`` strictly read-only, uses named
``PhaseTableSchema`` columns everywhere (zero magic column literals), emits
only the runtime primitive imports actually referenced by the generated
module, and tracks exact source-map line spans directly via ``CodeWriter``
with zero post-hoc ``ast.parse`` recovery.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ....codegen import LaunchMetadata, SourceMapEntry, UnsupportedCodegen
from ....graph import DTYPE_BYTES
from ..bodies.attention.common import ATTENTION_STAGING_SYMBOL
from ..config import CTA_TIMER_STRIDE, GRID_TIMER_SLOTS, cta_timer_enabled, phase_timer_slots
from ..runtime.metadata import CudaLaunchMetadata
from ..runtime.primitives import CUTLASS_TYPES
from ..runtime.state import DYNAMIC_ADDRESS_RING, STALL_COUNTER_SLOTS, call_counter_offset
from .ir import (
    GEMM_A_COLUMN,
    GEMM_B_COLUMN,
    GEMM_C_COLUMN,
    GEMM_FUSED_START_COLUMN,
    GEMM_PHASE_KIND_COLUMN,
    GEMM_PHASE_SLOT_COLUMN,
    GEMM_SECOND_A_COLUMN,
    GEMM_VARIANT_COLUMN,
    CudaTableSchedule,
    GemmRunnerSpec,
    NonGemmRunnerSpec,
)
from .scratch import _build_source_map
from .smem import SmemRendered, render_smem_code
from .writer import CodeWriter

_BODY_RUNTIME_PRIMITIVES: tuple[str, ...] = (
    "a_fragment",
    "accumulator_fragment",
    "b_fragment",
    "bf16_mul_add_rn",
    "bits_to_f32",
    "cp_async_16",
    "f32_argmax_key",
    "f32_to_bits",
    "ldmatrix_x4",
    "mbarrier_arrive_expect_tx",
    "mbarrier_init_raw",
    "mbarrier_wait_parity",
    "mma_16816",
    "pack_p_bfrag_i32x2",
    "poll_at_least",
    "prefetch_l1",
    "split_arrive_is_last",
    "split_reset_counter",
    "stall_base_from_counters",
    "trap_if",
    "warp_wait_at_least",
    "warp_wait_equal_and_reset",
)

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


# ---------------------------------------------------------------------------
# Small expression helpers
# ---------------------------------------------------------------------------


def _slot_tensor_code(column: int, layout: Any, *, slot_phase: str = "phase") -> str:
    dtype = CUTLASS_TYPES[layout.dtype]
    shape = tuple(layout.shape)
    strides = tuple(layout.strides)
    layout_code = (
        "cute.make_layout(1)" if not shape else f"cute.make_layout({shape!r}, stride={strides!r})"
    )
    alignment = DTYPE_BYTES[layout.dtype]
    return f"_slot(addresses, phase_table, {slot_phase}, {column}, {dtype}, {layout_code}, {alignment})"


def _grid_barrier_call(
    w: CodeWriter,
    ordinal: str,
    phase: str,
    stall_timeout: int,
    inject: int | None = None,
    *,
    wait_only: bool = False,
) -> str:
    if stall_timeout <= 0:
        fn = "counting_grid_wait" if wait_only else "counting_grid_barrier"
        w.add_runtime_import(fn)
        return f"{fn}(ready, workers, {ordinal})"
    if wait_only:
        w.add_runtime_import("checked_grid_wait")
        return (
            f"checked_grid_wait(ready, workers, {ordinal}, _stall_base, _call, {phase}, {stall_timeout})"
        )
    w.add_runtime_import("checked_grid_barrier")
    common = f"ready, workers, {ordinal}, _stall_base, _call, {phase}, {stall_timeout}"
    arrive = (
        ""
        if inject is None
        else f", arrive=cutlass.Boolean(({phase} != {inject}) | (_block != workers - 1))"
    )
    return f"checked_grid_barrier({common}{arrive})"


def _cta_arrival_stamps(phases: int) -> bool:
    return cta_timer_enabled() and 5 * phases + 1 <= CTA_TIMER_STRIDE


def _emit_cta_timer_stamp(
    w: CodeWriter, offset: str, *, synchronize: bool = False, ordered: bool = False
) -> None:
    if not cta_timer_enabled():
        return
    if synchronize:
        w.line("cute.arch.sync_threads()")
    with w.block("if _thread == 0:"):
        if synchronize or ordered:
            w.line("cute.arch.fence_acq_rel_cta()")
        w.line(
            f"ready[workers + {2 + GRID_TIMER_SLOTS} + _block * {CTA_TIMER_STRIDE} + {offset}] = ("
        )
        with w.indent():
            w.line("cute.arch.globaltimer_lo()")
        w.line(")")


def _emit_phase_timer_stamp(w: CodeWriter, slot: int | str) -> None:
    if not phase_timer_slots():
        return
    if isinstance(slot, int) and slot >= GRID_TIMER_SLOTS:
        raise UnsupportedCodegen(
            f"phase timer holds {GRID_TIMER_SLOTS} stamps, plan needs {slot + 1}"
        )
    with w.block("if _block == 0:"), w.block("if _thread == 0:"):
        w.line(f"ready[workers + 2 + {slot}] = cute.arch.globaltimer_lo()")


# ---------------------------------------------------------------------------
# Focused emission stages (all driven by CodeWriter)
# ---------------------------------------------------------------------------


def _register_embedded_body_imports(w: CodeWriter, schedule: CudaTableSchedule) -> None:
    """Register imports referenced inside opaque embedded device-body / epilogue sources."""
    opaque_chunks = [src for _, src in schedule.runners.body_definitions]
    opaque_chunks.extend(schedule.gemm.epilogue_definitions)
    if not opaque_chunks:
        return
    tokens = set(_IDENT_RE.findall("\n".join(opaque_chunks)))
    if "llvm" in tokens:
        w.add_import("from cutlass._mlir.dialects import llvm")
    if "_Tensor" in tokens:
        w.add_import("from cutlass.cute.tensor import _Tensor")
    for sym in _BODY_RUNTIME_PRIMITIVES:
        if sym in tokens:
            w.add_runtime_import(sym)


def _emit_imports(w: CodeWriter, body_writer: CodeWriter, schedule: CudaTableSchedule) -> None:
    """Emit minimal structured imports collected on ``body_writer``."""
    w.line("import cutlass")
    w.line("import cutlass.cute as cute")
    w.line("from cuda.bindings import driver as cuda")
    for stmt in body_writer.imports:
        w.line(stmt)

    used_primitives = sorted(body_writer.runtime_imports)
    if used_primitives:
        w.line("")
        w.line("from megabake.backends.cuda.runtime.primitives import (")
        with w.indent():
            for sym in used_primitives:
                w.line(f"{sym},")
        w.line(")")

    if schedule.gemm.adapter is not None:
        w.raw_block(schedule.gemm.adapter.table_import_spec().rstrip())

    if schedule.smem.flash_instantiations:
        assert schedule.flash.adapter is not None
        w.raw_block(schedule.flash.adapter.flash_import_spec().rstrip())
    w.line("")


def _emit_module_preamble(
    w: CodeWriter, schedule: CudaTableSchedule, smem_code: SmemRendered
) -> None:
    """Emit module-level epilogues, GEMM/Flash instances, slot helpers, and SMEM structs."""
    num_args = len(schedule.table.tensor_arguments)
    schema = schedule.table.schema

    for epilogue_src in schedule.gemm.epilogue_definitions:
        w.raw_block(epilogue_src.rstrip())
        w.line("")
    for gemm_def in schedule.gemm.gemm_definitions:
        w.raw_block(gemm_def.rstrip())
        w.line("")
    for flash_def in smem_code.flash_definitions:
        w.line(flash_def)
    if smem_code.flash_definitions:
        w.line("")

    w.line("# Shared bytes decode attention may stage rows in (the ring's B slots).")
    w.line(f"{ATTENTION_STAGING_SYMBOL} = {schedule.smem.attention_staging_bytes}")
    w.line("")
    w.line("")
    w.line("@cute.jit")
    with w.block(
        "def _slot_address(addresses: cute.Tensor, phase: cutlass.Int32, column: cutlass.Constexpr):"
    ):
        w.line("# A phase's resolved slot address (see _slot).")
        w.line(f"return addresses[{num_args} + phase * {schema.slot_width} + column]")
    w.line("")
    w.line("")
    w.add_import("from cutlass.cute.tensor import _Tensor")
    w.line("@cute.jit")
    w.line("def _slot(")
    with w.indent():
        w.line("addresses: cute.Tensor,")
        w.line("phase_table: cute.Tensor,")
        w.line("phase: cutlass.Int32,")
        w.line("column: cutlass.Constexpr,")
        w.line("dtype: cutlass.Constexpr,")
        w.line("layout: cutlass.Constexpr,")
        w.line("alignment: cutlass.Constexpr,")
    with w.block("):"):
        w.line("# The host appends each phase's resolved slot addresses to the table.")
        w.line(f"address = addresses[{num_args} + phase * {schema.slot_width} + column]")
        with w.block("if cutlass.const_expr(dtype is cutlass.Boolean):"):
            w.line("# Boolean tensors are byte-backed, matching DLPack-bound tensors.")
            w.line("storage = cute.make_tensor(")
            with w.indent():
                w.line("cute.make_ptr(")
                with w.indent():
                    w.line("cutlass.Int8, address, cute.AddressSpace.gmem, assumed_align=alignment")
                w.line("),")
                w.line("layout,")
            w.line(")")
            w.line("return _Tensor(storage, dtype=cutlass.Boolean)")
        w.line("return cute.make_tensor(")
        with w.indent():
            w.line("cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=alignment),")
            w.line("layout,")
        w.line(")")
    w.line("")
    if smem_code.shared_source:
        w.line("")
        w.raw_block(smem_code.shared_source.rstrip())
        w.line("")


def _emit_smem_and_bodies(
    w: CodeWriter,
    schedule: CudaTableSchedule,
    smem_code: SmemRendered,
    body_spans: dict[str, tuple[int, int]],
) -> None:
    """Emit SMEM allocations, staging pointers, and nested ``@cute.jit`` device bodies."""
    if smem_code.scratch_prelude:
        w.lines(smem_code.scratch_prelude)
        w.line("")
    if smem_code.gemm_scratch_line:
        w.line(smem_code.gemm_scratch_line)
    if smem_code.flash_mbar_alloc:
        w.line(smem_code.flash_mbar_alloc)
    w.lines(smem_code.attention_staging_lines)
    w.line("")
    for symbol, body_source in schedule.runners.body_definitions:
        start_line = w.current_line
        lines = body_source.splitlines()
        def_offset = next((i for i, text in enumerate(lines) if text.startswith("def ")), 0)
        w.raw_block(body_source)
        end_line = w.current_line - 1
        body_spans[symbol] = (start_line + def_offset, end_line)
        w.line("")


def _emit_dynamic_ring_and_tma_rebuild(
    w: CodeWriter,
    schedule: CudaTableSchedule,
    smem_code: SmemRendered,
    *,
    use_gemm_only_rebuild: bool,
) -> None:
    """Emit per-call dynamic address-ring publishing, TMA change flags, stall
    base publishing, persistent mbarrier init, and the entry grid barrier."""
    table = schedule.table
    tma = schedule.tma
    ts = schedule.turnstiles

    w.add_runtime_import("publish_dynamic_ring")
    w.line("# Publish this call's boundary addresses before any phase reads them.")
    w.line("publish_dynamic_ring(")
    with w.indent():
        w.line("_block, _thread, workers, _call,")
        w.line("addresses, dynamic_addresses, dynamic_slot_table, phase_counters,")
        w.line(f"{schedule.body_threads}, {len(table.dynamic_slots)}, {DYNAMIC_ADDRESS_RING},")
        w.line(
            f"{tma.cache_descriptors!r}, {tma.dynamic_count}, {tma.flash_dynamic_count}, "
            f"{use_gemm_only_rebuild!r},"
        )
        w.line(f"{tma.valid_slot}, {tma.rebuild_slot}, {tma.gemm_rebuild_slot},")
    w.line(")")

    w.line("")
    if schedule.stall_timeout_ns > 0:
        w.add_runtime_import("publish_stall_base")
        with w.block("if _block == 0:"), w.block("if _thread == 0:"):
            w.line("publish_stall_base(phase_counters, _stall_base)")
    if table.wait_counters:
        wait_hdr = (
            f"for _wait in cutlass.range(_block * {schedule.body_threads} + _thread, "
            f"{table.wait_counters}, workers * {schedule.body_threads}, unroll=1):"
        )
        with w.block(wait_hdr):
            w.line(f"phase_counters[{STALL_COUNTER_SLOTS} + _wait] = cutlass.Int32(0)")
    if ts.count > 0:
        with w.block("if _block == 0:"), w.block("if _thread == 0:"):
            w.line(f"phase_counters[{ts.epoch_slot}] = _call * cutlass.Int32({ts.count})")
    w.lines(smem_code.persistent_mbar_init)
    w.line(_grid_barrier_call(w, "_ordinal", "cutlass.Int32(-1)", schedule.stall_timeout_ns))
    with w.block("if _block == 0:"), w.block("if _thread == 0:"):
        w.line(f"ready[workers + {call_counter_offset()}] = _call + cutlass.Int32(1)")


def _emit_gemm_descriptor_call(
    w: CodeWriter,
    schedule: CudaTableSchedule,
    variant: int,
    shape: tuple[int, int, int, bool],
    live_gemm_value_index: Mapping[int, int],
) -> None:
    gemm = schedule.gemm
    live_set = set(gemm.live_gemm_variants)
    live_idx = live_gemm_value_index[
        variant if variant in live_set else gemm.grouped_sibling_alias[variant]
    ]
    w.line("build_table_descriptors(")
    with w.indent():
        w.line(f"gemm_values[{live_idx}],")
        w.line("tma_descriptors,")
        w.line("gemm,")
        w.line(f"addresses[gemm_table[gemm, {GEMM_A_COLUMN}]],")
        w.line(f"addresses[gemm_table[gemm, {GEMM_B_COLUMN}]],")
        w.line(f"addresses[gemm_table[gemm, {GEMM_C_COLUMN}]],")
        w.line(f"{shape[:3]!r},")
        w.line(f"{shape[3]!r},")
        w.line(f"{gemm.gemm_splits[variant]!r},")
        if variant in gemm.paired_variants:
            w.line(f"addresses[gemm_table[gemm, {GEMM_SECOND_A_COLUMN}] - 1],")
        c_op = gemm.gemm_variant_specs[variant].get("c_operand")
        if c_op is not None:
            w.line(f"epilogue_c_address=addresses[gemm_table[gemm, {GEMM_FUSED_START_COLUMN + c_op}]],")
    w.line(")")


def _emit_gemm_builds_loop(
    w: CodeWriter,
    schedule: CudaTableSchedule,
    live_gemm_value_index: Mapping[int, int],
    buildable_gemm_variants: set[int],
) -> None:
    gemm = schedule.gemm
    if not gemm.has_gemm:
        return
    num_init_warps = max(1, schedule.body_threads // 32)
    with w.block(f"if _warp < {num_init_warps}:"):
        loop_hdr = (
            f"for gemm in cutlass.range(_block * {num_init_warps} + _warp, "
            f"{len(gemm.gemm_rows)}, workers * {num_init_warps}, unroll=1):"
        )
        with w.block(loop_hdr):
            w.line(f"gemm_variant = cute.arch.make_warp_uniform(gemm_table[gemm, {GEMM_VARIANT_COLUMN}])")
            for variant, shape in enumerate(gemm.gemm_shapes):
                if variant not in buildable_gemm_variants:
                    continue
                with w.block(f"if gemm_variant == {variant}:"):
                    _emit_gemm_descriptor_call(w, schedule, variant, shape, live_gemm_value_index)
        w.line("cute.nvgpu.cpasync.fence_tma_desc_release()")


def _emit_flash_prologue(w: CodeWriter, schedule: CudaTableSchedule) -> None:
    hoisted = schedule.flash.hoisted
    if not hoisted:
        return
    flash_base_i64 = len(schedule.gemm.gemm_rows) * schedule.gemm.descriptors_per_gemm * 16
    uniform_flash = len({(e.symbol, e.flash_index, e.k_col, e.v_col) for e in hoisted}) == 1
    with (
        w.block("if _warp == 0:"),
        w.block(f"for _fp in cutlass.range(_block, {len(hoisted)}, workers, unroll=1):"),
    ):
            if uniform_flash:
                e0 = hoisted[0]
                w.line("_f_phase = cutlass.Int32(0)")
                for slot_idx, entry in enumerate(hoisted):
                    with w.block(f"if _fp == {slot_idx}:"):
                        w.line(f"_f_phase = cutlass.Int32({entry.phase_index})")
                w.line(f"{e0.symbol}.phase_descriptors(")
                with w.indent():
                    w.line(f"flash_values[{e0.flash_index}],")
                    w.line(f"_slot_address(addresses, _f_phase, {e0.k_col}),")
                    w.line(f"_slot_address(addresses, _f_phase, {e0.v_col}),")
                    w.line(
                        f"(tma_descriptors.iterator + {flash_base_i64} + cutlass.Int64(_fp) * 32).toint(),"
                    )
                    w.line("cutlass.Int32(0),")
                w.line(")")
            else:
                for slot_idx, entry in enumerate(hoisted):
                    with w.block(f"if _fp == {slot_idx}:"):
                        w.line(f"{entry.symbol}.phase_descriptors(")
                        with w.indent():
                            w.line(f"flash_values[{entry.flash_index}],")
                            w.line(f"_slot_address(addresses, {entry.phase_index}, {entry.k_col}),")
                            w.line(f"_slot_address(addresses, {entry.phase_index}, {entry.v_col}),")
                            w.line(
                                f"(tma_descriptors.iterator + {flash_base_i64 + slot_idx * 32}).toint(),"
                            )
                            w.line("cutlass.Int32(0),")
                        w.line(")")


def _emit_flash_acquire(w: CodeWriter, schedule: CudaTableSchedule) -> None:
    hoisted = schedule.flash.hoisted
    if not hoisted:
        return
    flash_base_i64 = len(schedule.gemm.gemm_rows) * schedule.gemm.descriptors_per_gemm * 16
    acq_sym = hoisted[0].symbol
    with w.block("if _warp == 0:"), w.block(f"for _fa in cutlass.range(0, {len(hoisted)}, unroll=1):"):
        w.line(
            f"{acq_sym}.acquire_descriptors("
            f"(tma_descriptors.iterator + {flash_base_i64} + cutlass.Int64(_fa) * 32).toint())"
        )


def _emit_tma_prologue(
    w: CodeWriter,
    schedule: CudaTableSchedule,
    live_gemm_value_index: Mapping[int, int],
    buildable_gemm_variants: set[int],
    *,
    use_gemm_only_rebuild: bool,
) -> None:
    """Emit cached or uncached TMA descriptor prologue for GEMM and FlashDecode phases."""
    tma = schedule.tma
    if not tma.has_descriptors:
        return
    stall_timeout = schedule.stall_timeout_ns

    if tma.cache_descriptors:
        w.line(f"_need_tma = cute.arch.make_warp_uniform(phase_counters[{tma.rebuild_slot}])")
        if use_gemm_only_rebuild:
            w.line(
                f"_need_gemm_tma = cute.arch.make_warp_uniform(phase_counters[{tma.gemm_rebuild_slot}])"
            )
        with w.block("if _need_tma != cutlass.Int32(0):"):
            w.line(
                f"_tma_target = cute.arch.make_warp_uniform(phase_counters[{tma.epoch_slot}]) + workers"
            )
            w.line("_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
            _emit_flash_prologue(w, schedule)
            _emit_gemm_builds_loop(w, schedule, live_gemm_value_index, buildable_gemm_variants)
            w.add_runtime_import("checked_counter_barrier")
            w.line(
                f"checked_counter_barrier(phase_counters, {tma.bar_slot}, _tma_target, "
                f"_stall_base, _call, {stall_timeout})"
            )
            _emit_flash_acquire(w, schedule)
            with w.block("if _block == 0:"), w.block("if _thread == 0:"):
                w.line(f"phase_counters[{tma.epoch_slot}] = _tma_target")
                w.line(f"phase_counters[{tma.valid_slot}] = cutlass.Int32(1)")
                w.line(f"phase_counters[{tma.rebuild_slot}] = cutlass.Int32(0)")
                if use_gemm_only_rebuild:
                    w.line(f"phase_counters[{tma.gemm_rebuild_slot}] = cutlass.Int32(0)")
        if use_gemm_only_rebuild:
            num_init_warps = max(1, schedule.body_threads // 32)
            dyn_rows = tuple(
                row_idx
                for row_idx in schedule.gemm.dynamic_gemm_rows
                if schedule.gemm.gemm_rows[row_idx][GEMM_VARIANT_COLUMN] in buildable_gemm_variants
            )
            with w.block("elif _need_gemm_tma != cutlass.Int32(0):"):
                w.line(
                    f"_tma_target = cute.arch.make_warp_uniform(phase_counters[{tma.epoch_slot}]) + workers"
                )
                w.line("_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
                if 0 < len(dyn_rows) <= 8:
                    with w.block(f"if _warp < {num_init_warps}:"):
                        w.line(f"_g_warp = _block * {num_init_warps} + _warp")
                        for idx, row_idx in enumerate(dyn_rows):
                            var_id = schedule.gemm.gemm_rows[row_idx][GEMM_VARIANT_COLUMN]
                            with w.block(f"if _g_warp == {idx}:"):
                                w.line(f"gemm = cutlass.Int32({row_idx})")
                                _emit_gemm_descriptor_call(
                                    w,
                                    schedule,
                                    var_id,
                                    schedule.gemm.gemm_shapes[var_id],
                                    live_gemm_value_index,
                                )
                                w.line("cute.nvgpu.cpasync.fence_tma_desc_release()")
                else:
                    _emit_gemm_builds_loop(w, schedule, live_gemm_value_index, buildable_gemm_variants)
                w.add_runtime_import("checked_counter_barrier")
                w.line(
                    f"checked_counter_barrier(phase_counters, {tma.bar_slot}, _tma_target, "
                    f"_stall_base, _call, {stall_timeout})"
                )
                with w.block("if _block == 0:"), w.block("if _thread == 0:"):
                    w.line(f"phase_counters[{tma.epoch_slot}] = _tma_target")
                    w.line(f"phase_counters[{tma.gemm_rebuild_slot}] = cutlass.Int32(0)")
    else:
        w.line("_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
        _emit_flash_prologue(w, schedule)
        _emit_gemm_builds_loop(w, schedule, live_gemm_value_index, buildable_gemm_variants)
        w.line(
            _grid_barrier_call(w, "_ordinal + cutlass.Int32(1)", "cutlass.Int32(-1)", stall_timeout)
        )
        _emit_flash_acquire(w, schedule)


def _emit_non_gemm_runner(
    w: CodeWriter, spec: NonGemmRunnerSpec, schedule: CudaTableSchedule
) -> None:
    schema = schedule.table.schema
    ts = schedule.turnstiles
    ts_epoch_expr = f"cutlass.Int32({ts.epoch_slot})" if ts.count > 0 else "cutlass.Int32(0)"
    ts_wait_expr = "_norm_wait_epoch" if ts.count > 0 else "cutlass.Int32(0)"

    slot_phase = "_slot_phase" if schedule.table.has_batched_u1 else "phase"
    is_batched = (
        schedule.table.has_batched_u1 and spec.runner_id in schedule.table.batchable_u1_runners
    )
    rot_arg = "_call_rot" if is_batched else "_rotated"
    workers_arg = "_call_workers" if is_batched else "_workers"
    tensors = ", ".join(
        _slot_tensor_code(offset, layout, slot_phase=slot_phase)
        for offset, layout in enumerate(spec.slot_layouts)
    )

    if spec.extra_kind == "argmax_or_split_k":
        extra_arg = (
            f"(phase_floats, phase_counters, phase_table[phase, {schema.aux0}], "
            f"phase_table[phase, {schema.aux1}], {ts_epoch_expr}, {ts_wait_expr}),"
            if spec.wr_turnstile_eligible
            else f"(phase_floats, phase_counters, phase_table[phase, {schema.aux0}], phase_table[phase, {schema.aux1}]),"
        )
    elif spec.extra_kind == "counted":
        extra_arg = (
            f"(phase_counters, phase_table[phase, {schema.aux0}], phase_table[phase, {schema.aux1}], "
            f"{ts_epoch_expr}, {ts_wait_expr}),"
            if spec.wr_turnstile_eligible
            else f"(phase_counters, phase_table[phase, {schema.aux0}], phase_table[phase, {schema.aux1}]),"
        )
    elif spec.extra_kind == "wr_turnstile":
        extra_arg = f"(phase_counters, {ts_epoch_expr}, {ts_wait_expr}),"
    elif spec.extra_kind == "phase_scratch":
        parts = [
            "phase_floats",
            "phase_counters",
            f"phase_table[phase, {schema.aux0}]",
            f"phase_table[phase, {schema.aux1}]",
        ]
        if spec.has_head_publish:
            parts.append(f"phase_table[phase, {schema.head_publish}]")
        if spec.has_staging:
            parts.append("_attention_staging")
        if spec.flash_index is not None:
            parts.append(f"flash_values[{spec.flash_index}]")
            if spec.has_flash_desc:
                parts.append(
                    f"(tma_descriptors.iterator + phase_table[phase, {schema.flash_desc}]).toint()"
                )
            parts.append(schedule.smem.flash_mbar_storage)
        if spec.internal_turnstile:
            parts.extend((ts_epoch_expr, ts_wait_expr))
        extra_arg = f"({', '.join(parts)}),"
    else:
        extra_arg = "None,"

    if spec.runner_id in ts.pre_body_runners and ts.count > 0:
        w.add_runtime_import("turnstile_wait_epoch")
        w.line(f"turnstile_wait_epoch(_thread, phase_counters, {ts.epoch_slot}, _norm_wait_epoch)")

    w.line(f"{spec.body_symbol}(")
    with w.indent():
        w.line(f"{rot_arg},")
        w.line("_thread,")
        w.line(f"{workers_arg},")
        w.line(f"({tensors},),")
        w.line(f"{spec.scratch_name},")
        w.line(extra_arg)
    w.line(")")


def _emit_gemm_runner(
    w: CodeWriter,
    spec: GemmRunnerSpec,
    schedule: CudaTableSchedule,
    live_gemm_value_index: Mapping[int, int],
) -> None:
    schema = schedule.table.schema
    ts = schedule.turnstiles
    g_spec = spec.spec
    val_idx = live_gemm_value_index[spec.gemm_variant]
    uses_shared = schedule.gemm.uses_shared_capacity

    if spec.is_grouped:
        w.line(f"{spec.symbol}.run_grouped_table(")
        with w.indent():
            w.line(f"gemm_values[{val_idx}],")
            w.line("_gemm_scratch,")
            w.line("tma_descriptors,")
            w.line(f"phase_table[phase, {schema.slots_start}],")
            w.line("_rotated,")
            if ts.count > 0 and uses_shared:
                w.line(
                    f"norm_wait=(phase_counters, cutlass.Int32({ts.epoch_slot}), _norm_wait_epoch),"
                )
            if schedule.smem.persistent_mbar:
                w.line("persistent_mbar=True,")
            if schedule.tma.cache_descriptors and uses_shared:
                w.line("tma_rebuilt=_need_tma,")
        w.line(")")
        return

    w.line(f"{spec.symbol}.run_table(")
    with w.indent():
        w.line(f"gemm_values[{val_idx}],")
        w.line("_gemm_scratch,")
        w.line(f"table_descriptors(tma_descriptors, phase_table[phase, {schema.slots_start}]),")
        w.line("_rotated,")
        if g_spec["splits"] > 1:
            w.line("(")
            with w.indent():
                w.line("phase_floats,")
                w.line("phase_counters,")
                w.line(f"phase_table[phase, {schema.aux0}],")
                w.line(f"phase_table[phase, {schema.aux1}],")
            w.line("),")
        if g_spec["bias"]:
            if g_spec["splits"] == 1:
                w.line("None,")
            w.line(f"_slot_address(addresses, phase, {GEMM_PHASE_SLOT_COLUMN + 1}),")
        if g_spec["swap_ab"] and not uses_shared:
            w.line(f"c_address=_slot_address(addresses, phase, {GEMM_PHASE_SLOT_COLUMN}),")
        if spec.epilogue_kinds:
            w.line("epilogue_state=lambda: (")
            with w.indent():
                w.line(f"phase_table[phase, {schema.slots_start + GEMM_PHASE_KIND_COLUMN}],")
                w.line("(")
                with w.indent():
                    base_col = GEMM_PHASE_SLOT_COLUMN + (2 if g_spec["bias"] else 1)
                    for _, layouts in spec.epilogue_kinds:
                        items = "".join(
                            _slot_tensor_code(base_col + position, layout) + ", "
                            for position, layout in enumerate(layouts)
                        )
                        w.line(f"({items}),")
                w.line("),")
            w.line("),")
        if g_spec.get("stream_k") or g_spec.get("hybrid_tail"):
            w.line(
                f"stream_k_sem=(phase_floats, phase_counters, "
                f"phase_table[phase, {schema.aux0}], phase_table[phase, {schema.aux1}]),"
            )
        if ts.count > 0 and uses_shared:
            w.line(f"norm_wait=(phase_counters, cutlass.Int32({ts.epoch_slot}), _norm_wait_epoch),")
        if schedule.smem.persistent_mbar:
            w.line("persistent_mbar=True,")
        if schedule.tma.cache_descriptors and uses_shared:
            w.line("tma_rebuilt=_need_tma,")
        if spec.has_publish:
            w.line(
                f"publish=(phase_counters, phase_table[phase, {schema.aux0}], "
                f"phase_table[phase, {schema.aux1}]),"
            )
    w.line(")")


def _emit_phase_dispatch(
    w: CodeWriter,
    schedule: CudaTableSchedule,
    live_gemm_value_index: Mapping[int, int],
) -> None:
    """Emit batched-u1 setup, turnstile wait epoch setup, and runner dispatch arms."""
    table = schedule.table
    schema = table.schema
    ts = schedule.turnstiles
    runners = schedule.runners

    if table.has_batched_u1:
        b_cond = " or ".join(f"variant == {r}" for r in sorted(table.batchable_u1_runners))
        w.line(f"_slot_phase = cute.arch.make_warp_uniform(phase_table[phase, {schema.slot_row}])")
        w.line("_call_rot = _rotated")
        w.line("_call_workers = _workers")
        with (
            w.block(
                f"if cute.arch.make_warp_uniform(phase_table[phase, {schema.aux0}]) == cutlass.Int32(1):"
            ),
            w.block(f"if {b_cond}:"),
        ):
            w.line("_slot_phase = _slot_phase + _rotated")
            w.line("_call_rot = cutlass.Int32(0)")
            w.line("_call_workers = cutlass.Int32(1)")

    if ts.count > 0:
        w.line(
            f"_norm_wait_ord = cute.arch.make_warp_uniform(phase_table[phase, {schema.ts_wait}])"
        )
        w.line("_norm_wait_epoch = cutlass.Int32(0)")
        with w.block("if _norm_wait_ord != 0:"):
            w.line(f"_norm_wait_epoch = _call * cutlass.Int32({ts.count}) + _norm_wait_ord")

    for idx_r, runner_id in enumerate(sorted(runners.used_runner_ids)):
        branch = "if" if idx_r == 0 else "elif"
        with w.block(f"{branch} variant == {runner_id}:"):
            if runner_id in runners.non_gemm_runners:
                _emit_non_gemm_runner(w, runners.non_gemm_runners[runner_id], schedule)
            else:
                _emit_gemm_runner(w, runners.gemm_runners[runner_id], schedule, live_gemm_value_index)


def _emit_turnstile_signal(w: CodeWriter, schedule: CudaTableSchedule) -> None:
    """Emit the active-CTA-only L0 turnstile arrival & epoch publish."""
    ts = schedule.turnstiles
    if ts.count <= 0:
        return
    w.add_runtime_import("turnstile_signal")
    with w.block("if _ts_sig != 0:"):
        w.line(
            f"turnstile_signal(_thread, _rotated, _units, _workers, _call, _ts_sig, "
            f"phase_counters, {ts.arrived_slot}, {ts.epoch_slot}, {ts.count})"
        )


def _emit_sync_and_barriers(
    w: CodeWriter,
    schedule: CudaTableSchedule,
    *,
    stall_inject: int | None,
) -> None:
    """Emit recompute proxy fence, TMA descriptor prefetch, grid barrier,
    and interval CTA sync."""
    schema = schedule.table.schema
    ts = schedule.turnstiles
    num_phases = len(schedule.table.phase_table)
    plan_phase_count = len(schedule.plan.phases)

    target = schedule.plan.selection.target
    if target is None or target.supports_tma:
        with w.block(f"if phase_table[phase, {schema.rotation}] == -2:"):
            w.line("# Later TMA reads in this interval see the generic-proxy writes.")
            w.line('cute.arch.fence_proxy("async.global")')

    live_gemm_runners = {
        runner_id: spec.gemm_variant in schedule.gemm.paired_variants
        for runner_id, spec in schedule.runners.gemm_runners.items()
        if runner_id in schedule.runners.used_runner_ids
    }
    if live_gemm_runners:
        w.add_runtime_import("prefetch_tensormap")
        stride = schedule.gemm.descriptors_per_gemm * 16
        with w.block("if _thread == 0:"), w.block(f"if phase + 1 < {num_phases}:"):
            w.line(f"_next = phase_table[phase + 1, {schema.variant}]")
            for runner_id, paired in sorted(live_gemm_runners.items()):
                operands = (0, 1, 3) if paired else (0, 1)
                with w.block(f"if _next == {runner_id}:"):
                    w.line(
                        "_descriptors = tma_descriptors.iterator.toint()"
                        f" + cutlass.Int64(phase_table[phase + 1, {schema.slots_start}]) * {stride * 8}"
                    )
                    for operand in operands:
                        w.line(f"prefetch_tensormap(_descriptors + {operand * 128})")

    _emit_cta_timer_stamp(w, "1 + 2 * phase", synchronize=True)
    with w.block(f"if phase_table[phase, {schema.barrier}] != 0:"):
        w.mark("phase_barrier")
        if _cta_arrival_stamps(plan_phase_count) and stall_inject is None:
            w.add_runtime_import("stamped_grid_arrive")
            w.line(
                f"stamped_grid_arrive(ready, workers, "
                f"workers + {2 + GRID_TIMER_SLOTS} + _block * {CTA_TIMER_STRIDE}, "
                f"{1 + 4 * plan_phase_count} + phase, {1 + 3 * plan_phase_count} + phase)"
            )
            w.line(
                _grid_barrier_call(
                    w,
                    f"_ordinal + phase_table[phase, {schema.barrier}]",
                    "phase",
                    schedule.stall_timeout_ns,
                    wait_only=True,
                )
            )
        else:
            w.line(
                _grid_barrier_call(
                    w,
                    f"_ordinal + phase_table[phase, {schema.barrier}]",
                    "phase",
                    schedule.stall_timeout_ns,
                    stall_inject,
                )
            )
        _emit_phase_timer_stamp(w, "phase")

    if cta_timer_enabled():
        sync_cond = "else:"
    elif ts.count > 0:
        sync_cond = "elif _rotated < _units and _ts_sig == 0:"
    else:
        sync_cond = "elif _rotated < _units:"
    with w.block(sync_cond):
        w.line("# Independent phases share a barrier interval; the CTA still")
        w.line("# synchronizes before the next body reuses its shared scratch.")
        w.line("cute.arch.sync_threads()")

    _emit_cta_timer_stamp(w, "2 + 2 * phase", ordered=True)


def _emit_launch_wrapper(
    w: CodeWriter,
    schedule: CudaTableSchedule,
    *,
    flash_tma_only: bool,
) -> tuple[int, int]:
    """Emit the host-callable ``@cute.jit def launch(...)`` wrapper and return its line span."""
    gemm = schedule.gemm
    flash = schedule.flash
    w.line("@cute.jit")
    def_line = w.line("def launch(")
    with w.indent():
        w.line("ready: cute.Tensor,")
        w.line("workers: cutlass.Int32,")
        w.line("addresses: cute.Tensor,")
        w.line("phase_table: cute.Tensor,")
        w.line("dynamic_addresses: cutlass.Int64,")
        w.line("dynamic_slot_table: cute.Tensor,")
        w.line("phase_floats: cute.Tensor,")
        w.line("phase_counters: cute.Tensor,")
        if gemm.has_gemm:
            w.line("gemm_table: cute.Tensor,")
            w.line("tma_descriptors: cute.Tensor,")
            w.line("gemm_tensors: tuple[tuple[cute.Tensor, cute.Tensor, cute.Tensor], ...],")
            w.line("max_active_clusters: cutlass.Constexpr,")
        elif flash_tma_only:
            w.line("tma_descriptors: cute.Tensor,")
        w.line("stream: cuda.CUstream,")
    with w.block("):"):
        if gemm.has_gemm:
            w.line("gemm_values = (")
            with w.indent():
                for variant in gemm.live_gemm_variants:
                    t_idx = gemm.grouped_template_variant.get(variant, variant)
                    w.line(f"_gemm_{variant}.prepare(")
                    with w.indent():
                        w.line(f"gemm_tensors[{t_idx}][0],")
                        w.line(f"gemm_tensors[{t_idx}][1],")
                        w.line(f"gemm_tensors[{t_idx}][2],")
                        w.line("max_active_clusters,")
                    w.line("),")
            w.line(")")
        if flash.specs:
            w.line("flash_values = (")
            with w.indent():
                for symbol in flash.specs:
                    w.line(f"{symbol}.prepare(dynamic_addresses),")
            w.line(")")
        w.line("megabake_kernel(")
        with w.indent():
            w.line("ready,")
            w.line("workers,")
            w.line("addresses,")
            w.line("phase_table,")
            w.line("dynamic_addresses,")
            w.line("dynamic_slot_table,")
            w.line("phase_floats,")
            w.line("phase_counters,")
            if gemm.has_gemm:
                w.line("gemm_table,")
                w.line("tma_descriptors,")
                w.line("gemm_values,")
            elif flash_tma_only:
                w.line("tma_descriptors,")
            if flash.specs:
                w.line("flash_values,")
        w.line(").launch(")
        with w.indent():
            w.line("grid=[1, 1, workers],")
            w.line(f"block=[{schedule.launch_threads}, 1, 1],")
            w.line("cooperative=True,")
            if not gemm.has_gemm:
                w.line(f"smem={schedule.smem.shared_memory_bytes},")
            w.line("stream=stream,")
        w.line(")")
    return def_line, w.current_line - 1


def _emit_kernel_function(
    w: CodeWriter,
    schedule: CudaTableSchedule,
    smem_code: SmemRendered,
    body_spans: dict[str, tuple[int, int]],
    *,
    flash_tma_only: bool,
) -> tuple[int, int]:
    """Emit ``@cute.kernel def megabake_kernel(...)`` and return its line span."""
    table = schedule.table
    schema = table.schema
    gemm = schedule.gemm
    flash = schedule.flash
    tma = schedule.tma
    ts = schedule.turnstiles

    num_table_phases = len(table.phase_table)
    plan_phase_count = len(schedule.plan.phases)
    num_args = len(table.tensor_arguments)
    ring_words = len(table.dynamic_slots) + 1
    live_gemm_value_index = {v: i for i, v in enumerate(gemm.live_gemm_variants)}
    live_gemm_set = set(gemm.live_gemm_variants)
    buildable_gemm_variants = {
        variant
        for variant in range(len(gemm.gemm_shapes))
        if not gemm.gemm_variant_specs[variant].get("segment_tiles")
        and (variant in live_gemm_set or variant in gemm.grouped_sibling_alias)
    }
    use_gemm_only_rebuild = bool(
        tma.cache_descriptors
        and gemm.has_gemm
        and tma.dynamic_count > tma.flash_dynamic_count
        and (
            bool(flash.hoisted)
            or (
                bool(gemm.dynamic_gemm_rows)
                and len(gemm.dynamic_gemm_rows) < len(gemm.gemm_rows)
            )
        )
    )
    stall_inject = schedule.stall_inject_phase
    if stall_inject is not None:
        stall_inject = [
            row_idx for row_idx, row in enumerate(table.phase_table) if row[schema.barrier] != 0
        ][stall_inject]

    w.line("@cute.kernel")
    def_line = w.line("def megabake_kernel(")
    with w.indent():
        w.line("ready: cute.Tensor,")
        w.line("workers: cutlass.Int32,")
        w.line("addresses: cute.Tensor,")
        w.line("phase_table: cute.Tensor,")
        w.line("dynamic_addresses: cutlass.Int64,")
        w.line("dynamic_slot_table: cute.Tensor,")
        w.line("phase_floats: cute.Tensor,")
        w.line("phase_counters: cute.Tensor,")
        if gemm.has_gemm:
            w.line("gemm_table: cute.Tensor,")
            w.line("tma_descriptors: cute.Tensor,")
            w.line("gemm_values,")
        elif flash_tma_only:
            w.line("tma_descriptors: cute.Tensor,")
        if flash.specs:
            w.line("flash_values,")
    with w.block("):"):
        w.line("_, _, _block = cute.arch.block_idx()")
        w.line("_thread, _, _ = cute.arch.thread_idx()")
        w.line("")
        w.line("# Every CTA reads the call counter before the first barrier; block 0")
        w.line("# advances it after that barrier, for the next launch on this stream.")
        w.line(f"_call = ready[workers + {call_counter_offset()}]")
        w.line(f"_ordinal = _call * cutlass.Int32({table.barrier_epochs})")
        w.line("# Stall records go to the pinned tail of the dynamic-address ring.")
        w.line(f"_stall_base = dynamic_addresses + cutlass.Int64({DYNAMIC_ADDRESS_RING * ring_words * 8})")

        _emit_smem_and_bodies(w, schedule, smem_code, body_spans)
        _emit_dynamic_ring_and_tma_rebuild(
            w, schedule, smem_code, use_gemm_only_rebuild=use_gemm_only_rebuild
        )
        _emit_tma_prologue(
            w,
            schedule,
            live_gemm_value_index,
            buildable_gemm_variants,
            use_gemm_only_rebuild=use_gemm_only_rebuild,
        )
        _emit_phase_timer_stamp(w, plan_phase_count)
        _emit_cta_timer_stamp(w, "0")
        w.line("")

        w.add_runtime_import("prefetch_l1", "phase_worker_assignment")
        with w.block(f"for phase in cutlass.range({num_table_phases}, unroll=1):"):
            with w.block("if _thread == 0:"), w.block(f"if phase + 1 < {num_table_phases}:"):
                w.line(
                    f"prefetch_l1(phase_table.iterator + (phase + 1) * {schema.total_width})"
                )
                if table.has_batched_u1:
                    w.line(
                        f"prefetch_l1(addresses.iterator + {num_args} + "
                        f"phase_table[phase + 1, {schema.slot_row}] * {schema.slot_width})"
                    )
                else:
                    w.line(
                        f"prefetch_l1(addresses.iterator + {num_args} + (phase + 1) * {schema.slot_width})"
                    )
            w.line("# Table entries are the same on every thread; saying so lets ptxas")
            w.line("# treat the dispatch branches around the GEMM bodies as warp-uniform.")
            w.line(f"variant = cute.arch.make_warp_uniform(phase_table[phase, {schema.variant}])")
            w.line(f"_rotation = cute.arch.make_warp_uniform(phase_table[phase, {schema.rotation}])")
            w.line(f"_units = cute.arch.make_warp_uniform(phase_table[phase, {schema.units}])")
            if 3 * plan_phase_count + 1 <= CTA_TIMER_STRIDE:
                _emit_cta_timer_stamp(w, f"{1 + 2 * plan_phase_count} + phase")
            cap_expr = (
                f"phase_table[phase, {schema.worker_cap}]"
                if schema.has_worker_cap
                else "cutlass.Int32(0)"
            )
            w.line(
                f"_rotated, _workers = phase_worker_assignment("
                f"_block, workers, _rotation, _units, phase_table[phase, {schema.stride}], "
                f"{cap_expr}, {schema.has_worker_cap!r})"
            )
            if ts.count > 0:
                w.line(
                    f"_ts_sig = cute.arch.make_warp_uniform(phase_table[phase, {schema.ts_signal}])"
                )
            with w.block("if _rotated < _units:"):
                _emit_phase_dispatch(w, schedule, live_gemm_value_index)
                _emit_turnstile_signal(w, schedule)
            _emit_sync_and_barriers(w, schedule, stall_inject=stall_inject)

    return def_line, w.current_line - 1


def emit_cuda_module(
    schedule: CudaTableSchedule,
) -> tuple[str, LaunchMetadata, tuple[SourceMapEntry, ...]]:
    """Emit one complete CuTe Python module, ``LaunchMetadata``, and exact
    ``CodeWriter``-tracked ``SourceMapEntry`` records from ``schedule``."""
    from ..backend import table_gemm_adapter

    plan = schedule.plan
    table = schedule.table
    runners = schedule.runners
    gemm = schedule.gemm
    flash = schedule.flash
    tma = schedule.tma
    smem = schedule.smem
    ts = schedule.turnstiles

    smem_code = render_smem_code(schedule)
    flash_tma_only = bool(flash.hoisted and not gemm.has_gemm)

    body_writer = CodeWriter()
    _register_embedded_body_imports(body_writer, schedule)
    body_spans: dict[str, tuple[int, int]] = {}
    _emit_module_preamble(body_writer, schedule, smem_code)
    body_writer.line("")
    kernel_span = _emit_kernel_function(
        body_writer, schedule, smem_code, body_spans, flash_tma_only=flash_tma_only
    )
    body_writer.line("")
    body_writer.line("")
    launch_span = _emit_launch_wrapper(body_writer, schedule, flash_tma_only=flash_tma_only)

    header_writer = CodeWriter()
    _emit_imports(header_writer, body_writer, schedule)
    source, line_offset = body_writer.render_with_header(header_writer)

    shifted_body_spans = {
        sym: (start + line_offset, end + line_offset) for sym, (start, end) in body_spans.items()
    }
    shifted_kernel_span = (kernel_span[0] + line_offset, kernel_span[1] + line_offset)
    shifted_launch_span = (launch_span[0] + line_offset, launch_span[1] + line_offset)
    raw_barrier_line = body_writer.mark_line("phase_barrier")
    shifted_barrier_line = (
        raw_barrier_line + line_offset if raw_barrier_line is not None else None
    )

    phase_by_index = {phase.index: phase for phase in plan.phases}
    ordered_gemm_runners = sorted(runners.gemm_runners.values(), key=lambda r: r.gemm_variant)
    launch_metadata = LaunchMetadata(
        kernel_name="megabake_kernel",
        worker_count=plan.launch.worker_count,
        threads_per_worker=schedule.body_threads,
        cooperative=True,
        scratch_bytes=smem.shared_memory_bytes,
        architecture=plan.launch.architecture,
        arguments=(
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
                if gemm.has_gemm
                else (("tma_descriptors",) if flash_tma_only else ())
            ),
            "stream",
        ),
        tensors=table.tensor_arguments,
        phases=table.phase_records,
        launch_policy="megabake_cooperative_table",
        body_variant_count=runners.body_variant_count,
        phase_runner_count=runners.phase_runner_count,
        source_bytes=len(source.encode("utf-8")),
        folded_regions=tuple(
            sorted(
                {
                    phase_by_index[idx].region_id
                    for idx in (schedule.folded_norm_phases | schedule.folded_argmax_phases)
                }
            )
        ),
        target_metadata=CudaLaunchMetadata(
            phase_table=table.phase_table,
            dynamic_slots=table.dynamic_slots,
            resolved_slots=table.resolved_slots,
            tma_slots=tma.slots,
            tma_dynamic_count=tma.dynamic_count,
            gemm_rows=gemm.gemm_rows,
            gemm_splits=gemm.gemm_splits,
            gemm_template_phases=gemm.gemm_template_phases,
            barrier_epochs=table.barrier_epochs,
            tma_descriptors_per_gemm=gemm.descriptors_per_gemm,
            phase_float_elements=table.float_elements,
            phase_counter_count=table.counter_count,
            flash_descriptor_count=len(flash.hoisted),
            tma_valid_counter_slot=tma.valid_slot if tma.cache_descriptors else None,
            turnstile_count=ts.count,
            phase_row_sources=table.phase_row_sources,
            gemm_realizations=tuple(
                {
                    "tile_m": int(runner.tile[0]),
                    "tile_n": int(runner.tile[1]),
                    "splits": int(runner.spec.get("splits", 1)),
                    "stream_k": bool(runner.spec.get("stream_k", False)),
                    "add_to_output": bool(runner.spec.get("add_to_output", False)),
                    "hybrid_tail": runner.spec.get("hybrid_tail") is not None,
                    "is_grouped": bool(runner.is_grouped),
                }
                for runner in ordered_gemm_runners
            ),
            flash_realizations=flash.realizations,
            has_split_k_contraction=table.has_split_k_contraction,
        ),
    )

    source_map = _build_source_map(
        plan,
        table.phase_records,
        body_spans=shifted_body_spans,
        kernel_span=shifted_kernel_span,
        launch_span=shifted_launch_span,
        barrier_line=shifted_barrier_line,
        gemm_adapter_lookup=table_gemm_adapter,
    )
    return source, launch_metadata, source_map


__all__ = ["emit_cuda_module"]
