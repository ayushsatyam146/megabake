"""Target-agnostic runtime admission and phase-plan execution.

All device-specific runtime state (sync buffers, timers, device streams, graph
capture) lives inside each target backend under ``backends/<target>/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .backends.registry import backend_for_target
from .memory import verify_plan
from .plan import KernelPlan


class InvalidRuntime(ValueError):
    pass


class PhaseKernel(Protocol):
    def __call__(self, stream: Any) -> None: ...


@dataclass(frozen=True)
class RuntimeAdmission:
    plan: KernelPlan
    max_workers: int


def admit_runtime(plan: KernelPlan) -> RuntimeAdmission:
    verify_plan(plan)
    if not plan.launch.cooperative:
        raise InvalidRuntime("phase plans require a cooperative launch")

    target = plan.target
    if target is None:
        raise InvalidRuntime("phase plan is missing target facts")

    max_workers = backend_for_target(target).verify_runtime_device(plan)
    if plan.launch.worker_count > max_workers:
        raise InvalidRuntime(
            f"cooperative worker count {plan.launch.worker_count} exceeds capacity {max_workers}"
        )
    return RuntimeAdmission(plan=plan, max_workers=max_workers)


def execute_phase_plan(
    plan: KernelPlan,
    kernel: PhaseKernel,
    stream: Any = None,
    *,
    admission: RuntimeAdmission | None = None,
    synchronize: bool = True,
    capturable: bool = False,
) -> None:
    """Launch ``kernel`` on ``stream`` through the plan's ``TargetBackend``."""
    backend = backend_for_target(plan.target)
    active_stream = stream if stream is not None else backend.current_stream()
    device = getattr(active_stream, "device", None)
    if admission is None:
        with backend.device_context(device):
            admit_runtime(plan)

    if not capturable and backend.is_stream_capturing(active_stream):
        raise InvalidRuntime("device graph capture is not supported for this plan")
    with backend.stream_context(active_stream):
        kernel(active_stream)
        if synchronize:
            backend.synchronize(active_stream)
