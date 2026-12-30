"""Calibrated CUDA device mapping and analytical cost estimate attached to a ``KernelPlan``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..hardware.device import DeviceTree
    from .costmodel import PlanEstimate


@dataclass(frozen=True)
class KernelMapping:
    """CUDA implementation of core's ``backends.interface.PlanMapping`` protocol."""

    device: str = ""
    kv_valid_length: int | None = None
    profile: DeviceTree | None = None
    estimate: PlanEstimate | None = None

    @property
    def tree(self) -> DeviceTree | None:
        """Compatibility alias for tools and diagnostics expecting ``mapping.tree``."""
        return self.profile

    def report(self) -> dict[str, Any]:
        bounds_us = None
        if self.estimate is not None:
            bounds = self.estimate.bounds
            bounds_us = {
                "b0": bounds.b0 * 1e6,
                "b2": bounds.b2 * 1e6,
                "b3": bounds.b3 * 1e6,
            }
        return {
            "device": self.device,
            "kv_valid_length": self.kv_valid_length,
            "predicted_us": None if self.estimate is None else self.estimate.total_s * 1e6,
            "bounds_us": bounds_us,
        }


__all__ = ["KernelMapping"]
