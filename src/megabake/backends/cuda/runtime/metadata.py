"""CUDA-specific launch metadata attached to ``LaunchMetadata.target_metadata``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CudaLaunchMetadata:
    """CUDA table-launch metadata carried opaquely on ``LaunchMetadata.target_metadata``."""

    phase_table: tuple[tuple[int, ...], ...] = ()
    dynamic_slots: tuple[int, ...] = ()
    resolved_slots: tuple[int, ...] = ()
    tma_slots: tuple[int, ...] = ()
    tma_dynamic_count: int = 0
    gemm_rows: tuple[tuple[int, ...], ...] = ()
    gemm_splits: tuple[int, ...] = ()
    gemm_template_phases: tuple[int, ...] = ()
    barrier_epochs: int = 0
    tma_descriptors_per_gemm: int = 0
    phase_float_elements: int = 0
    phase_counter_count: int = 0
    flash_descriptor_count: int = 0
    tma_valid_counter_slot: int | None = None
    turnstile_count: int = 0
    phase_row_sources: tuple[tuple[int, ...], ...] = ()
    gemm_realizations: tuple[dict[str, Any], ...] = ()
    flash_realizations: tuple[dict[str, Any], ...] = ()
    has_split_k_contraction: bool = False


_EMPTY_CUDA_METADATA = CudaLaunchMetadata()


def cuda_metadata(launch: Any) -> CudaLaunchMetadata:
    """Return the ``CudaLaunchMetadata`` attached to ``launch`` (or an empty default)."""
    meta = getattr(launch, "target_metadata", None)
    if isinstance(meta, CudaLaunchMetadata):
        return meta
    return _EMPTY_CUDA_METADATA


__all__ = ["CudaLaunchMetadata", "cuda_metadata"]
