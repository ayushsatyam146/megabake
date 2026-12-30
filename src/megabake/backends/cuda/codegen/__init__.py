"""Mechanical CUDA table-launch codegen pipeline.

1. ``ir.py``: composed ``CudaTableSchedule`` and ``PhaseTableSchema`` IR.
2. ``passes.py``: read-only mechanical lowering from ``plan.target_execution``.
3. ``smem.py``: protocol-driven SMEM, staging, and persistent mbarrier planner.
4. ``emitter.py``: ``CodeWriter``-backed CuTe syntax emitter.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from ....codegen import GeneratedKernelModule, UnsupportedCodegen
from ....graph import DTYPE_BYTES
from ....memory import verify_plan
from ....plan import KernelPlan
from ..planning.execution_ir import SiblingGroup
from .emitter import emit_cuda_module
from .ir import (
    CODEGEN_ARCHITECTURES,
    GEMM_PHASE_KIND_COLUMN,
    GEMM_PHASE_SLOT_COLUMN,
    GEMM_SECOND_A_COLUMN,
    CudaTableSchedule,
    FlashInstantiation,
    FlashTablePlan,
    GemmRunnerSpec,
    GemmTablePlan,
    HoistedFlashEntry,
    MutableGemmRow,
    MutablePhaseRow,
    NonGemmRunnerSpec,
    PhaseTableSchema,
    RunnerRegistry,
    SharedMemoryPlan,
    TableLayout,
    TmaPlan,
    TurnstileTablePlan,
)
from .passes import lower_to_cuda_schedule
from .scratch import _json_default, _phase_scratch_bytes


def verify_cuda_schedule(schedule: CudaTableSchedule) -> None:
    """Verify CUDA SMEM capacity, turnstile slots, and packed table bounds
    (barrier elisions are already verified in ``planning.scheduler``)."""
    smem = schedule.smem
    target = schedule.plan.selection.target
    if target is not None and smem.shared_memory_bytes > target.max_shared_memory_per_cta:
        raise UnsupportedCodegen(
            f"generated kernel requires {smem.shared_memory_bytes} shared-memory bytes"
        )

    staging_offset = smem.attention_staging_offset
    if staging_offset is not None and smem.scratch_plan is not None:
        max_attn_scratch = 0
        for phase in smem.scratch_plan.phases:
            if phase.body.provider not in {"attention", "flash_decode"}:
                continue
            sel = schedule.selected[phase.region_id]
            planned_bytes = _phase_scratch_bytes(smem.scratch_plan, phase, smem.scratch_elements)
            widened_bytes = sel.body.scratch.size_bytes
            if widened_bytes > planned_bytes:
                elem_bytes = DTYPE_BYTES[sel.program.accumulator_dtype]
                widened_bytes = -(-widened_bytes // elem_bytes) * elem_bytes
            max_attn_scratch = max(max_attn_scratch, planned_bytes, widened_bytes)
        if staging_offset < max_attn_scratch:
            raise UnsupportedCodegen(
                f"_attention_staging (+{staging_offset} B) overlaps attention scratch "
                f"({max_attn_scratch} B)"
            )

    table = schedule.table
    ts = schedule.turnstiles
    if ts.count > 0:
        if ts.arrived_slot < 0 or ts.epoch_slot < 0:
            raise UnsupportedCodegen("turnstile counter slots must be non-negative")
        if ts.arrived_slot + ts.count > ts.epoch_slot:
            raise UnsupportedCodegen(
                f"turnstile arrived slots [{ts.arrived_slot}, {ts.arrived_slot + ts.count}) "
                f"overlap epoch slot {ts.epoch_slot}"
            )
        if ts.epoch_slot >= table.counter_count:
            raise UnsupportedCodegen(
                f"turnstile epoch slot {ts.epoch_slot} exceeds counter_count {table.counter_count}"
            )

    schema = table.schema
    if not table.phase_table:
        raise UnsupportedCodegen("phase_table cannot be empty")
    runners = schedule.runners
    known_runners = set(runners.non_gemm_runners) | set(runners.gemm_runners)
    num_args = len(table.tensor_arguments)
    workers = schedule.plan.launch.worker_count
    signaled: set[int] = set()
    for row_idx, row in enumerate(table.phase_table):
        if len(row) != schema.total_width:
            raise UnsupportedCodegen(
                f"phase_table row {row_idx} width {len(row)} != schema width {schema.total_width}"
            )
        variant = row[schema.variant]
        units = row[schema.units]
        barrier = row[schema.barrier]
        if units > 0 and variant not in known_runners:
            raise UnsupportedCodegen(
                f"phase_table row {row_idx} references unknown runner variant {variant}"
            )
        if row[schema.rotation] < 0 and units > 0 and variant in runners.non_gemm_runners:
            runner = runners.non_gemm_runners[variant]
            if runner.extra_kind in {"phase_scratch", "argmax_or_split_k"}:
                raise UnsupportedCodegen(
                    f"recomputed phase_table row {row_idx} (rotation={row[schema.rotation]}) "
                    "cannot use cross-CTA phase scratch or atomic counters"
                )
        if barrier < 0 or barrier >= table.barrier_epochs:
            raise UnsupportedCodegen(
                f"phase_table row {row_idx} barrier ordinal {barrier} out of range "
                f"[0, {table.barrier_epochs})"
            )
        if schema.has_worker_cap:
            cap = row[schema.worker_cap]
            if cap < 0 or cap > workers:
                raise UnsupportedCodegen(
                    f"phase_table row {row_idx} worker_cap {cap} exceeds worker_count {workers}"
                )
        if units > 0 and variant in runners.gemm_runners:
            gemm_idx = row[schema.slots_start]
            if gemm_idx < 0 or gemm_idx >= len(schedule.gemm.gemm_rows):
                raise UnsupportedCodegen(
                    f"phase_table row {row_idx} GEMM index {gemm_idx} out of range "
                    f"[0, {len(schedule.gemm.gemm_rows)})"
                )
        ts_sig = row[schema.ts_signal]
        ts_wait = row[schema.ts_wait]
        if ts_sig < 0 or ts_sig > ts.count:
            raise UnsupportedCodegen(
                f"phase_table row {row_idx} ts_signal {ts_sig} out of range [0, {ts.count}]"
            )
        if ts_wait < 0 or ts_wait > ts.count:
            raise UnsupportedCodegen(
                f"phase_table row {row_idx} ts_wait {ts_wait} out of range [0, {ts.count}]"
            )
        if ts.count > 0:
            if ts_wait > 0 and ts_wait not in signaled:
                raise UnsupportedCodegen(
                    f"phase_table row {row_idx} waits on turnstile {ts_wait} before it is signaled"
                )
            if ts_sig > 0:
                signaled.add(ts_sig)

    for pos, slot in enumerate(table.resolved_slots):
        if slot < 0 or slot >= num_args:
            raise UnsupportedCodegen(
                f"resolved_slots[{pos}] = {slot} out of range [0, {num_args})"
            )
    total_addr_entries = num_args + len(table.resolved_slots)
    for pos, slot in enumerate(table.dynamic_slots):
        if slot < 0 or slot >= total_addr_entries:
            raise UnsupportedCodegen(
                f"dynamic_slots[{pos}] = {slot} out of range [0, {total_addr_entries})"
            )


def emit_cute(
    plan: KernelPlan,
    output_dir: Path | str | None = None,
) -> GeneratedKernelModule:
    """Verify ``plan``, mechanically lower ``plan.target_execution``, and emit one CuTe module."""
    if plan.launch.architecture not in CODEGEN_ARCHITECTURES:
        raise UnsupportedCodegen(
            "codegen supports Ampere SM80/86, Ada SM89, Hopper SM90 and Blackwell plans only"
        )

    verify_plan(plan)
    schedule = lower_to_cuda_schedule(plan)
    verify_cuda_schedule(schedule)
    source, launch, source_map = emit_cuda_module(schedule)

    module_name = f"megabake_{hashlib.sha256((source + repr(launch)).encode()).hexdigest()[:16]}"
    base_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(tempfile.gettempdir()) / "megabake_generated"
    )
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
    return GeneratedKernelModule(
        source=source,
        module_name=module_name,
        source_path=source_path,
        source_map_path=source_map_path,
        source_map=source_map,
        launch=launch,
    )


__all__ = [
    "CODEGEN_ARCHITECTURES",
    "GEMM_PHASE_KIND_COLUMN",
    "GEMM_PHASE_SLOT_COLUMN",
    "GEMM_SECOND_A_COLUMN",
    "CudaTableSchedule",
    "FlashInstantiation",
    "FlashTablePlan",
    "GemmRunnerSpec",
    "GemmTablePlan",
    "HoistedFlashEntry",
    "MutableGemmRow",
    "MutablePhaseRow",
    "NonGemmRunnerSpec",
    "PhaseTableSchema",
    "RunnerRegistry",
    "SharedMemoryPlan",
    "SiblingGroup",
    "TableLayout",
    "TmaPlan",
    "TurnstileTablePlan",
    "emit_cuda_module",
    "emit_cute",
    "lower_to_cuda_schedule",
    "verify_cuda_schedule",
]
