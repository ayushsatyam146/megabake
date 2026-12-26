"""What the planner decides about a kernel's staging and cost estimate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StagePlan:
    """What the producer moves ahead of need, per leaf."""

    producer: bool = False
    ring_pages: int = 0
    page_bytes: int = 0
    reason: str = ""

    @property
    def bytes_per_leaf(self) -> int:
        return self.ring_pages * self.page_bytes


@dataclass(frozen=True)
class KernelMapping:
    staging: StagePlan
    device: str = ""
    estimate: Any = None
    kv_valid_length: int | None = None
    tree: Any = None

    def report(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "staging": {
                "producer": self.staging.producer,
                "ring_pages": self.staging.ring_pages,
                "bytes_per_leaf": self.staging.bytes_per_leaf,
                "reason": self.staging.reason,
            },
            "predicted_us": None if self.estimate is None else self.estimate.total_s * 1e6,
            "bounds_us": None
            if self.estimate is None
            else {
                name: getattr(self.estimate.bounds, name) * 1e6
                for name in ("b0", "b1", "b2", "b3")
            },
        }
