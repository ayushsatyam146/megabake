"""Kernel modules and their launch metadata: the records a target backend's
code generator produces and the compiler binds, and ``emit_cute``, which
asks the plan's target backend (``bodies.catalog``) to emit one.

The CUDA backend's generator (CuTe DSL) is ``bodies/cuda/codegen.py``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .plan import KernelPlan
    from .schedule import EventSchedule


class UnsupportedCodegen(ValueError):
    pass


@dataclass(frozen=True)
class WorkIteratorBinding:
    name: str
    phase_index: int
    region_id: str
    dtype: str
    length: int
    start: int
    step: int
    encoding: str


@dataclass(frozen=True)
class TensorArgument:
    name: str
    value_id: str
    storage_id: str
    kind: str
    layout: Any
    binding_name: str | None
    region_ids: tuple[str, ...]


@dataclass(frozen=True)
class PhaseEmission:
    index: int
    region_id: str
    body_symbol: str
    body_variant_id: int
    provider: str
    body_name: str
    work_item_count: int
    device_tile_count: int
    conversion_symbols: tuple[str, ...]
    barrier: str | None


@dataclass(frozen=True)
class LaunchMetadata:
    kernel_name: str
    launch_function_name: str
    grid_size: int
    threads_per_block: int
    cooperative: bool
    shared_memory_bytes: int
    architecture: str
    arguments: tuple[str, ...]
    work_iterators: tuple[WorkIteratorBinding, ...]
    tensors: tuple[TensorArgument, ...]
    phases: tuple[PhaseEmission, ...]
    launch_policy: str = "megabake_cooperative"
    body_variant_count: int = 0
    phase_runner_count: int = 0
    source_bytes: int = 0
    # Table-driven launches read tensor addresses and phase records from
    # device memory instead of passing one kernel parameter per tensor.
    phase_table: tuple[tuple[int, ...], ...] = ()
    dynamic_slots: tuple[int, ...] = ()
    # Slots whose addresses the host appends to the address table, one per
    # (phase, tensor column) of table launches (see _slot).
    resolved_slots: tuple[int, ...] = ()
    barrier_epochs: int = 0
    # Table-launched TMA GEMMs: one row per GEMM phase (variant, A, B, and C
    # address slots), and the phase whose tensors build each variant's
    # descriptor templates on the host.
    gemm_table: tuple[tuple[int, ...], ...] = ()
    gemm_template_phases: tuple[int, ...] = ()
    # Weight streaming: per barrier that streams, three columns per CTA (the
    # GEMM row + 1 whose stages it loads, 0 for none; that row's variant;
    # the CTA's rotated block index in its phase). Row 0 is all zero; empty
    # without streaming.
    stream_table: tuple[tuple[int, ...], ...] = ()
    # K splits per GEMM variant (split-K).
    gemm_splits: tuple[int, ...] = ()
    # Phase scratch: FP32 and Int32 global buffers for bodies whose CTAs
    # cooperate within a phase (split-K GEMMs, split-context attention).
    # Counters start at zero and each phase leaves them at zero. Phases of
    # one barrier interval get disjoint regions; columns 4 and 5 of a phase
    # row hold its float and counter offsets.
    phase_float_elements: int = 0
    phase_counter_count: int = 0
    # Producer warp (X1.1): one extra warpgroup after threads_per_block,
    # outside every CTA-wide barrier, whose first warp produces.
    producer_warp: bool = False
    # Weight pages of the producer's ring per CTA.
    ring_pages: int = 0
    # Shared per-phase (desc_K, desc_V) pairs appended to tma_descriptors for
    # prologue-hoisted FlashDecodeSm90 phases (2 tensormaps per phase).
    flash_descriptor_count: int = 0
    # Recomputed norm regions folded directly into consumer warp-row bodies
    # (their global output buffer is never written).
    folded_regions: tuple[str, ...] = ()

    @property
    def launch_threads(self) -> int:
        return self.threads_per_block + (128 if self.producer_warp else 0)


@dataclass(frozen=True)
class SourceMapEntry:
    symbol: str
    kind: str
    line_start: int
    line_end: int
    phase_index: int | None
    region_id: str | None
    body_provider: str | None
    body_name: str | None
    source_op_ids: tuple[str, ...] = ()
    source_path: str = "module.py"


@dataclass(frozen=True)
class GeneratedCuTeModule:
    source: str
    module_name: str
    source_path: Path
    source_map_path: Path
    source_map: tuple[SourceMapEntry, ...]
    launch: LaunchMetadata

# A target-neutral name for the generated module record.
GeneratedKernelModule = GeneratedCuTeModule


def emit_cute(
    plan: KernelPlan,
    output_dir: Path | str | None = Path("artifacts/generated"),
    *,
    event_schedule: EventSchedule | None = None,
    table: bool = False,
) -> GeneratedCuTeModule:
    """Emit one kernel module for ``plan`` with its target's backend.

    ``table`` selects the table-driven launch (tensor addresses and phase
    records in device memory) even when the plan's bodies would pass their
    descriptors as kernel parameters; it is required once per-phase kernel
    parameters would exceed the launch's parameter limit."""
    from .bodies.catalog import backend_for_architecture

    return backend_for_architecture(plan.launch.architecture).emit(
        plan, output_dir, event_schedule=event_schedule, table=table
    )


emit_kernel = emit_cute
