"""Environment checks behind `megabake doctor`."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Literal

import torch

from .frontend import PINNED_TORCH, torch_version

Status = Literal["ok", "warn", "fail"]

SUPPORTED_PYTHON = ((3, 12), (3, 14))


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


def _check_python() -> Check:
    version = sys.version_info[:2]
    low, high = SUPPORTED_PYTHON
    detail = f"{sys.version.split()[0]} ({sys.executable})"
    if low <= version <= high:
        return Check("python", "ok", detail)
    return Check("python", "fail", f"{detail}; need {low[0]}.{low[1]}-{high[0]}.{high[1]}")


def _check_torch() -> Check:
    detail = torch.__version__
    if torch_version() == PINNED_TORCH:
        return Check("torch", "ok", detail)
    return Check("torch", "fail", f"{detail}; need {PINNED_TORCH[0]}.{PINNED_TORCH[1]}")


def run_checks(*, require_cuda: bool = False) -> list[Check]:
    """Check the environment. The device backends' checks (driver, GPU,
    toolkit) warn unless `require_cuda` is set."""
    from .bodies.catalog import doctor_checks

    required: Status = "fail" if require_cuda else "warn"
    return [_check_python(), _check_torch(), *doctor_checks(required)]


def format_checks(checks: list[Check]) -> str:
    width = max(len(check.name) for check in checks)
    return "\n".join(
        f"[{check.status:>4}] {check.name:<{width}}  {check.detail}" for check in checks
    )
