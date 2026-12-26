"""Target-agnostic runtime admission and phase-plan execution.

Device-specific runtime state (ready buffers, timers, stall diagnostics,
device streams) lives inside each target backend under ``bodies/<target>/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .memory import verify_plan
from .plan import KernelPlan


class InvalidRuntime(ValueError):
    pass


_MAX_INT32 = 2**31 - 1


class PhaseKernel(Protocol):
    def __call__(
        self,
        ready: Any,
        epoch: int,
        stream: Any,
    ) -> None: ...


@dataclass(frozen=True)
class RuntimeAdmission:
    plan: KernelPlan
    barrier_count: int
    max_workers: int


@dataclass(frozen=True)
class RuntimeInvocation:
    epoch: int
    barrier_count: int


def admit_runtime(plan: KernelPlan) -> RuntimeAdmission:
    verify_plan(plan)
    if not plan.launch.cooperative:
        raise InvalidRuntime("phase plans require a cooperative launch")

    target = plan.target
    if target is None:
        raise InvalidRuntime("phase plan is missing target facts")
    from .bodies.catalog import backend_for_target

    max_workers = backend_for_target(target).verify_runtime_device(plan)
    if plan.launch.grid_size > max_workers:
        raise InvalidRuntime(
            f"cooperative grid {plan.launch.grid_size} exceeds capacity {max_workers}"
        )

    barrier_count = sum(phase.barrier is not None for phase in plan.phases)
    if barrier_count > _MAX_INT32:
        raise InvalidRuntime("phase epoch values would overflow int32")
    return RuntimeAdmission(plan, barrier_count, max_workers)


def execute_phase_plan(
    plan: KernelPlan,
    kernel: PhaseKernel,
    stream: Any = None,
    *,
    admission: RuntimeAdmission | None = None,
    ready: Any = None,
    epoch: int | None = None,
    synchronize: bool = True,
    capturable: bool = False,
) -> RuntimeInvocation:
    """Launch ``kernel`` on ``stream`` through the plan's ``TargetBackend``."""
    from .bodies.catalog import backend_for_target

    backend = backend_for_target(plan.target)
    active_stream = stream or backend.current_stream()
    device = active_stream.device
    selected_admission = admission
    if selected_admission is None:
        with backend.device_context(device):
            selected_admission = admit_runtime(plan)

    if not capturable and backend.is_stream_capturing(active_stream):
        raise InvalidRuntime("device graph capture is not supported for this plan")
    with backend.stream_context(active_stream):
        selected_ready = (
            ready if ready is not None else backend.make_ready(plan.launch.grid_size, device)
        )
        selected_epoch = 0 if epoch is None else epoch
        kernel(selected_ready, selected_epoch, active_stream)
        if synchronize:
            backend.synchronize(active_stream)

    return RuntimeInvocation(selected_epoch, selected_admission.barrier_count)
