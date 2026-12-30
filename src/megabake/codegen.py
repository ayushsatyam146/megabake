"""Target-agnostic kernel module records and ``emit_kernel`` dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .backends.registry import backend_for_architecture, backend_for_target

if TYPE_CHECKING:
    from .plan import KernelPlan


class UnsupportedCodegen(ValueError):
    pass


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
    barrier: str | None


@dataclass(frozen=True)
class LaunchMetadata:
    kernel_name: str
    worker_count: int
    threads_per_worker: int
    cooperative: bool
    scratch_bytes: int
    architecture: str
    arguments: tuple[str, ...]
    tensors: tuple[TensorArgument, ...]
    phases: tuple[PhaseEmission, ...]
    launch_policy: str = "megabake_cooperative"
    body_variant_count: int = 0
    phase_runner_count: int = 0
    source_bytes: int = 0
    folded_regions: tuple[str, ...] = ()
    target_metadata: Any = None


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
class GeneratedKernelModule:
    source: str
    module_name: str
    source_path: Path
    source_map_path: Path
    source_map: tuple[SourceMapEntry, ...]
    launch: LaunchMetadata


def emit_kernel(
    plan: KernelPlan,
    output_dir: Path | str | None = None,
) -> GeneratedKernelModule:
    """Emit one kernel module for ``plan`` using its target's backend."""
    backend = (
        backend_for_target(plan.selection.target)
        if plan.selection.target is not None
        else backend_for_architecture(plan.launch.architecture)
    )
    return backend.emit(plan, output_dir)
