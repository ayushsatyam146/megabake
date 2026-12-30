"""Shared-memory scratch union layout, sizing, and CodeWriter-backed source-map builders."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from ....codegen import PhaseEmission, SourceMapEntry, UnsupportedCodegen
from ....graph import DTYPE_BYTES
from ....memory import _round_up
from ....plan import KernelPlan
from ..bodies.writer import CodeWriter
from ..interface import TableGemmAdapter
from ..runtime.primitives import CUTLASS_TYPES

SMEM_UNION_THRESHOLD_BYTES = 40 * 1024
DEFAULT_SMEM_BUDGET_BYTES = 227 * 1024


def _is_table_gemm(provider_name: str) -> bool:
    from ..backend import is_table_gemm

    return is_table_gemm(provider_name)


def _representative_scratch_plan(plan: KernelPlan, phases: Sequence[Any]) -> KernelPlan:
    indices = {phase.index for phase in phases}
    worker = plan.storage.worker_scratch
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
        storage=replace(plan.storage, worker_scratch=representative_worker),
    )


def _phase_scratch_bytes(
    plan: KernelPlan, phase: Any, scratch_elements: Mapping[int, int]
) -> int:
    if phase.index in scratch_elements:
        elements = scratch_elements[phase.index]
        if elements <= 0:
            return 0
        accumulator_dtype = next(
            selection.program.accumulator_dtype
            for selection in plan.selection.selections
            if selection.region_id == phase.region_id
        )
        return elements * DTYPE_BYTES[accumulator_dtype]
    return phase.body.scratch.size_bytes


def _phase_scratch_elements(
    plan: KernelPlan, phase: Any, scratch_elements: Mapping[int, int]
) -> int:
    total_bytes = _phase_scratch_bytes(plan, phase, scratch_elements)
    if total_bytes <= 0:
        return 0
    accumulator_dtype = next(
        selection.program.accumulator_dtype
        for selection in plan.selection.selections
        if selection.region_id == phase.region_id
    )
    return total_bytes // DTYPE_BYTES[accumulator_dtype]


def _phase_has_scratch_fields(
    phase: Any, scratch_elements: Mapping[int, int] | None = None
) -> bool:
    return bool(
        phase.body.pipeline.barriers
        or phase.body.pipeline.descriptors
        or phase.body.scratch.size_bytes
        or (scratch_elements and scratch_elements.get(phase.index, 0))
    )


def _generic_scratch_bytes(plan: KernelPlan, scratch_elements: Mapping[int, int]) -> int:
    sizes: list[int] = []
    for phase in plan.phases:
        if _is_table_gemm(phase.body.provider):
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


def _phase_scratch_spec(
    plan: KernelPlan,
    phase_layout: Any,
    phase: Any,
    scratch_elements: Mapping[int, int],
) -> tuple[tuple[str, ...], int, int]:
    """Return ``(struct_field_decls, body_elements, barrier_count)`` for one phase."""
    fields: list[str] = []
    barrier_count = len(phase.body.pipeline.barriers)
    for index in range(barrier_count):
        fields.append(
            f"barrier_{index}: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]"
        )
    descriptor_offsets = sorted(phase_layout.descriptor_offsets.items(), key=lambda item: item[1])
    for index, (_name, offset) in enumerate(descriptor_offsets):
        next_offset = (
            descriptor_offsets[index + 1][1]
            if index + 1 < len(descriptor_offsets)
            else phase_layout.body_data_offset_bytes
        )
        size = max(0, next_offset - offset)
        if size:
            fields.append(
                f"descriptor_{index}: cute.struct.Align[cute.struct.MemRange[cutlass.UInt8, {size}], 128]"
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
        cutlass_type = CUTLASS_TYPES[accumulator_dtype]
        fields.append(
            f"body: cute.struct.Align["
            f"cute.struct.MemRange[{cutlass_type}, {body_scratch_elements}], "
            f"{phase.body.scratch.alignment_bytes}]"
        )
    return tuple(fields), body_scratch_elements, barrier_count


def _scratch_variants(
    plan: KernelPlan, scratch_elements: Mapping[int, int]
) -> tuple[list[tuple[int, tuple[str, ...], int, int]], dict[int, int]]:
    """Deduplicate identical per-phase scratch layouts into compact variants."""
    worker = plan.storage.worker_scratch
    by_fields: dict[tuple[str, ...], int] = {}
    variants: list[tuple[int, tuple[str, ...], int, int]] = []
    phase_to_variant: dict[int, int] = {}
    for phase_layout, phase in zip(worker.phases, plan.phases, strict=True):
        if _is_table_gemm(phase.body.provider):
            continue
        fields, body_elements, barrier_count = _phase_scratch_spec(
            plan, phase_layout, phase, scratch_elements
        )
        if not fields:
            continue
        vid = by_fields.get(fields)
        if vid is None:
            vid = len(variants)
            by_fields[fields] = vid
            variants.append((vid, fields, body_elements, barrier_count))
        phase_to_variant[phase.index] = vid
    return variants, phase_to_variant


def _shared_scratch_source(
    plan: KernelPlan,
    scratch_elements: Mapping[int, int],
    *,
    extra_structs: Sequence[str] = (),
    extra_union_fields: Sequence[str] = (),
) -> str:
    generic_phases = tuple(phase for phase in plan.phases if not _is_table_gemm(phase.body.provider))
    if not any(_phase_has_scratch_fields(phase, scratch_elements) for phase in generic_phases):
        return ""
    variants, _ = _scratch_variants(plan, scratch_elements)
    if not variants:
        return ""
    w = CodeWriter()
    for extra in extra_structs:
        w.raw_block(extra.rstrip())
        w.line("")
    for vid, fields, _, _ in variants:
        w.line("@cute.struct")
        with w.block(f"class _ScratchVariant{vid}:"):
            for decl in fields:
                w.line(decl)
        w.line("")
    w.line("")
    w.line("@cute.union")
    with w.block("class _WorkerScratch:"):
        for extra_field in extra_union_fields:
            w.line(extra_field.strip())
        for vid, _, _, _ in variants:
            w.line(f"variant_{vid}: _ScratchVariant{vid}")
    return w.render(trailing_newline=False)


def _scratch_prelude_lines(
    plan: KernelPlan,
    scratch_elements: Mapping[int, int],
    *,
    shared_union: bool = False,
) -> tuple[str, ...]:
    """Unindented statements allocating ``_worker_scratch`` and binding phase aliases."""
    generic_phases = tuple(phase for phase in plan.phases if not _is_table_gemm(phase.body.provider))
    if not any(_phase_has_scratch_fields(phase, scratch_elements) for phase in generic_phases):
        return ()
    variants, phase_to_variant = _scratch_variants(plan, scratch_elements)
    if not variants:
        return ()
    w = CodeWriter()
    w.line("_worker_scratch = cutlass.memory.SmemAllocator().allocate(_WorkerScratch)")
    for vid, _, body_elements, _ in variants:
        if body_elements:
            w.line(
                f"_scratch_variant_{vid} = _worker_scratch.variant_{vid}.body"
                f".get_tensor(cute.make_layout({body_elements}))"
            )
    for phase in plan.phases:
        if _is_table_gemm(phase.body.provider):
            continue
        if _phase_has_scratch_fields(phase, scratch_elements):
            vid = phase_to_variant[phase.index]
            if variants[vid][2]:
                w.line(f"_scratch_{phase.index} = _scratch_variant_{vid}")
    if not shared_union:
        for vid, _, _, barrier_count in variants:
            for index in range(barrier_count):
                with w.block("if _thread == 0:"):
                    w.line(f"_worker_scratch.variant_{vid}.barrier_{index}[0] = 0")
                w.line("cute.arch.sync_threads()")
    return tuple(w.render(trailing_newline=False).splitlines())


def _build_source_map(
    plan: KernelPlan,
    phase_records: tuple[PhaseEmission, ...],
    *,
    body_spans: Mapping[str, tuple[int, int]],
    kernel_span: tuple[int, int],
    launch_span: tuple[int, int],
    barrier_line: int | None,
    gemm_adapter_lookup: Callable[[str], TableGemmAdapter | None],
) -> tuple[SourceMapEntry, ...]:
    """Construct exact ``SourceMapEntry`` records directly from ``CodeWriter`` line spans."""
    selected = {selection.region_id: selection for selection in plan.selection.selections}
    entries: list[SourceMapEntry] = []
    for record in phase_records:
        adapter = gemm_adapter_lookup(record.provider)
        if adapter is not None:
            source_object = adapter.source_object()
            source_file = inspect.getsourcefile(source_object)
            source_path = str(Path(source_file)) if source_file is not None else "module.py"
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
                    source_path,
                )
            )
        else:
            span = body_spans.get(record.body_symbol)
            if span is None:
                raise UnsupportedCodegen(f"generated symbol {record.body_symbol} is missing")
            entries.append(
                SourceMapEntry(
                    record.body_symbol,
                    "device_body",
                    span[0],
                    span[1],
                    record.index,
                    record.region_id,
                    record.provider,
                    record.body_name,
                    selected[record.region_id].source_op_ids,
                )
            )
        if record.barrier:
            if barrier_line is None:
                raise UnsupportedCodegen("generated barrier call is missing")
            entries.append(
                SourceMapEntry(
                    record.barrier,
                    "phase_barrier",
                    barrier_line,
                    barrier_line,
                    record.index,
                    record.region_id,
                    record.provider,
                    record.body_name,
                    selected[record.region_id].source_op_ids,
                )
            )
    entries.append(
        SourceMapEntry(
            "megabake_kernel",
            "enclosing_kernel",
            kernel_span[0],
            kernel_span[1],
            None,
            None,
            None,
            None,
        )
    )
    entries.append(
        SourceMapEntry(
            "launch",
            "host_launch_wrapper",
            launch_span[0],
            launch_span[1],
            None,
            None,
            None,
            None,
        )
    )
    return tuple(entries)


def _json_default(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {field_name: getattr(value, field_name) for field_name in value.__dataclass_fields__}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)


__all__ = [
    "DEFAULT_SMEM_BUDGET_BYTES",
    "SMEM_UNION_THRESHOLD_BYTES",
    "_build_source_map",
    "_generic_scratch_bytes",
    "_json_default",
    "_phase_has_scratch_fields",
    "_phase_scratch_bytes",
    "_phase_scratch_elements",
    "_representative_scratch_plan",
    "_scratch_prelude_lines",
    "_shared_scratch_source",
]
