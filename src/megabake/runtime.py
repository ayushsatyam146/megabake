from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from .memory import verify_plan
from .plan import KernelPlan
from .schedule import EventSchedule, simulate_event_schedule


class InvalidRuntime(ValueError):
    pass


_MAX_INT32 = 2**31 - 1


# MEGABAKE_PHASE_TIMER=1 makes table launches stamp the global timer after
# every grid barrier (see tools/phase_profile.py). The stamps follow the
# barrier state in the ready buffer, so the kernel signature is unchanged.
# MEGABAKE_PHASE_TIMER=cta also stamps every CTA: once when it starts its
# first phase, then for every phase when its work is done and when it leaves
# the phase's barrier (or CTA synchronization). These follow the block-0
# stamps, CTA_TIMER_STRIDE slots per CTA.
_PHASE_TIMER_MODE = os.environ.get("MEGABAKE_PHASE_TIMER")
GRID_TIMER_SLOTS = 8192
CTA_TIMER_PHASES = 2048
CTA_TIMER_WORKERS = 160
CTA_TIMER_STRIDE = 1 + 2 * CTA_TIMER_PHASES
CTA_TIMER = _PHASE_TIMER_MODE == "cta"
PHASE_TIMER_SLOTS = (
    GRID_TIMER_SLOTS + CTA_TIMER_WORKERS * CTA_TIMER_STRIDE
    if CTA_TIMER
    else GRID_TIMER_SLOTS
    if _PHASE_TIMER_MODE == "1"
    else 0
)


def ready_slots(workers: int) -> int:
    """Barrier state: per-worker slots, the release flag, the arrival counter,
    any phase-timer stamps, and the call counter."""
    return workers + 3 + PHASE_TIMER_SLOTS


# Host-mapped buffers holding table launches' per-call boundary addresses;
# launch ``n`` reads entry ``n % DYNAMIC_ADDRESS_RING``.
DYNAMIC_ADDRESS_RING = 64


def call_counter_offset() -> int:
    """Offset of the call counter from ``workers`` in the ready buffer.

    Table launches derive their barrier epochs from this counter, which the
    kernel advances itself, so no kernel argument changes between calls.
    """
    return 2 + PHASE_TIMER_SLOTS


def _arrival_counter(ready: torch.Tensor) -> int:
    return ready.numel() - 2 - PHASE_TIMER_SLOTS


def make_ready(workers: int, device: torch.device | str) -> torch.Tensor:
    ready = torch.full((ready_slots(workers),), -1, dtype=torch.int32, device=device)
    ready[_arrival_counter(ready)] = 0
    ready[-1] = 0
    return ready


def reset_ready(ready: torch.Tensor) -> None:
    ready.fill_(-1)
    ready[_arrival_counter(ready)] = 0
    ready[-1] = 0


# --------------------------------------------------------------------------
# Stall diagnostics (X0.3)
#
# Every spin wait of a table megakernel polls on all lanes of one warp and
# reads %globaltimer. Past the timeout, lane 0 writes one record for its CTA
# into a host-mapped region: {1, call, kind, phase, counter, target, observed,
# time}. The warp then waits a grace period, so that every other stuck CTA
# also reports, and traps. A trap leaves the context unusable, so the region
# lives in pinned host memory: the tail of the dynamic-address ring, which
# every table launch already receives. The host reads it with plain loads
# (``stall_records``) and prints a table on the way out (``install_stall_hook``).
#
# MEGABAKE_STALL_TIMEOUT_S (default 2) sets the timeout when the kernel is
# generated; 0 compiles the checks out. The device side (``stall_report``,
# ``poll_at_least``, ...) is the target's (bodies/cuda/runtime_ops.py).

STALL_WORDS = 8
STALL_GRACE_NS = 200_000_000
# Phase-counter scratch slots 0 and 1 hold the stall region's address (low,
# high), so a body that only receives its scratch can report too. Every
# phase's counters start after them.
STALL_COUNTER_SLOTS = 2
STALL_KINDS = {
    1: "grid barrier",
    2: "attention split exchange",
    3: "ring page full",
    4: "ring page empty",
}
STALL_GRID_BARRIER = 1
STALL_ATTENTION_EXCHANGE = 2
# Producer ring (X1.1): a GEMM waiting for a page's data (full) or for a
# page to be released (empty); the counter is the page, the target its parity.
STALL_RING_FULL = 3
STALL_RING_EMPTY = 4


def stall_timeout_ns() -> int:
    return int(float(os.environ.get("MEGABAKE_STALL_TIMEOUT_S", "2")) * 1e9)


# Test hook: MEGABAKE_STALL_INJECT=<k> makes the last CTA skip its arrival
# at the k-th phase grid barrier (read when the kernel is generated), so every
# CTA stalls there with the counter one arrival short.
def stall_inject_phase() -> int | None:
    value = os.environ.get("MEGABAKE_STALL_INJECT")
    return int(value) if value not in (None, "") else None


def plan_with_tree() -> bool:
    """Whether launches are planned with the device tree (default). With
    MEGABAKE_PLAN_WITH_TREE=0 the planner uses its fixed rules, for A/B runs."""
    return os.environ.get("MEGABAKE_PLAN_WITH_TREE", "1") == "1"


def stall_region_words(workers: int) -> int:
    return workers * STALL_WORDS


def stall_records(region) -> list[dict]:
    """Decode a stall region (an int64 numpy array or tensor, workers × 8)."""
    import numpy as np

    words = np.asarray(region).reshape(-1, STALL_WORDS)
    records = []
    for cta, row in enumerate(words):
        if row[0] != 1:
            continue
        call, kind, phase, counter, target, observed, time = (int(value) for value in row[1:])
        records.append({
            "cta": cta, "call": call, "kind": STALL_KINDS.get(kind, str(kind)), "phase": phase,
            "counter": counter, "target": target, "observed": observed, "time_ns": time,
        })
    return records


def format_stall_report(
    records: list[dict], workers: int | None = None, phase_names: dict[int, str] | None = None
) -> str:
    """One line per (kind, phase, counter, target, observed) with its CTAs.
    The counter is the barrier ordinal for grid barriers and the phase-counter
    index for attention exchanges (their phase is -1: bodies do not know it)."""
    if not records:
        return "MegaBake stall report: no CTA reported a stall."
    groups: dict[tuple, list[int]] = {}
    for record in records:
        key = (record["call"], record["kind"], record["phase"], record["counter"],
               record["target"], record["observed"])
        groups.setdefault(key, []).append(record["cta"])
    lines = [f"MegaBake stall report: {len(records)}"
             + (f" of {workers}" if workers is not None else "") + " CTAs timed out waiting"]
    lines.append(f"  {'call':>5} {'kind':<26} {'phase':>5} {'counter':>8} {'target':>10} {'observed':>10}  CTAs")
    for (call, kind, phase, counter, target, observed), ctas in sorted(groups.items()):
        name = (phase_names or {}).get(phase)
        lines.append(f"  {call:>5} {kind:<26} {phase:>5} {counter:>8} {target:>10} {observed:>10}  "
                     f"{_ranges(sorted(ctas))}" + (f"  (closes after {name})" if name else ""))
    if workers is not None and len(records) < workers:
        silent = sorted(set(range(workers)) - {record["cta"] for record in records})
        lines.append(f"  no report from CTAs {_ranges(silent)} (running, or stuck in a wait without a check)")
    return "\n".join(lines)


def _ranges(values: list[int]) -> str:
    parts, start = [], None
    for index, value in enumerate(values):
        if start is None:
            start = value
        if index + 1 == len(values) or values[index + 1] != value + 1:
            parts.append(str(start) if start == value else f"{start}-{value}")
            start = None
    return ",".join(parts)


# Live stall regions: (the ring view that owns the pinned allocation, region
# offset in int64 words, workers, phase names). Strong references: a failing
# call's runtime state is freed while its exception unwinds, before the hook
# runs. Each ring is a few KB of pinned memory; the newest 256 are kept (one
# per CUDA-graph capture adds up). The hook prints a report for every region
# with a record when the process dies on an error.
_STALL_REGIONS: list = []
_STALL_REGION_LIMIT = 256
_STALL_HOOK_INSTALLED = False


def register_stall_region(
    owner: torch.Tensor, offset: int, workers: int, phase_names: dict[int, str] | None = None
) -> None:
    _STALL_REGIONS.append((owner, offset, workers, phase_names))
    del _STALL_REGIONS[:-_STALL_REGION_LIMIT]
    install_stall_hook()


def pending_stall_reports() -> list[str]:
    reports = []
    for owner, offset, workers, phase_names in _STALL_REGIONS:
        region = torch.empty(0, dtype=torch.int64, device="cpu").set_(
            owner.untyped_storage(), offset, (stall_region_words(workers),)
        )
        records = stall_records(region.numpy())
        if records:
            reports.append(format_stall_report(records, workers, phase_names))
    return reports


def install_stall_hook() -> None:
    """Print pending stall reports before an uncaught exception's traceback."""
    global _STALL_HOOK_INSTALLED
    if _STALL_HOOK_INSTALLED:
        return
    import sys

    previous = sys.excepthook

    def hook(kind, value, traceback):
        for report in pending_stall_reports():
            print(report, file=sys.stderr)
        previous(kind, value, traceback)

    sys.excepthook = hook
    _STALL_HOOK_INSTALLED = True


# Runtime sessions launched by the graph capture in progress
# (``compiler.graphed``); None outside a capture.
_GRAPH_CAPTURE: list | None = None


def note_graph_launch(session: object) -> None:
    """Record that ``session`` launched inside the graph capture in progress."""
    if _GRAPH_CAPTURE is not None:
        _GRAPH_CAPTURE.append(session)


@contextlib.contextmanager
def recording_graph_launches() -> Iterator[list]:
    """Collect the runtime sessions that launch while the block runs."""
    global _GRAPH_CAPTURE
    _GRAPH_CAPTURE = []
    try:
        yield _GRAPH_CAPTURE
    finally:
        _GRAPH_CAPTURE = None


class PhaseKernel(Protocol):
    def __call__(
        self,
        ready: torch.Tensor,
        epoch: int,
        stream: Any,
    ) -> None: ...


class EventKernel(Protocol):
    def __call__(
        self,
        events: torch.Tensor,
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


@dataclass(frozen=True)
class EventRuntimeAdmission:
    schedule: EventSchedule
    event_count: int
    max_invocations: int


@dataclass(frozen=True)
class EventRuntimeInvocation:
    epoch: int
    event_count: int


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
    ready: torch.Tensor | None = None,
    epoch: int | None = None,
    synchronize: bool = True,
    capturable: bool = False,
) -> RuntimeInvocation:
    """Launch ``kernel`` on ``stream``. With ``synchronize=False`` the call
    returns once the launch is enqueued; its results are stream-ordered.
    ``capturable`` declares that ``kernel`` takes its epochs from the device,
    so a CUDA graph may capture it."""
    backend = _backend(plan.target)
    active_stream = stream or backend.current_stream()
    device = active_stream.device
    selected_admission = admission
    if selected_admission is None:
        with backend.device_context(device):
            selected_admission = admit_runtime(plan)

    if not capturable and backend.is_stream_capturing(active_stream):
        raise InvalidRuntime("CUDA Graph capture is not supported for phase plans")
    with backend.stream_context(active_stream):
        selected_ready = ready if ready is not None else make_ready(plan.launch.grid_size, device)
        selected_epoch = 0 if epoch is None else epoch
        kernel(selected_ready, selected_epoch, active_stream)
        if synchronize:
            backend.synchronize(active_stream)

    return RuntimeInvocation(selected_epoch, selected_admission.barrier_count)


def admit_event_runtime(schedule: EventSchedule) -> EventRuntimeAdmission:
    if not isinstance(schedule, EventSchedule):
        raise InvalidRuntime("admit_event_runtime expects an EventSchedule")
    simulate_event_schedule(schedule)
    event_count = len(schedule.events)
    if event_count > _MAX_INT32:
        raise InvalidRuntime("event IDs would overflow int32")
    if any(event.trigger_count < 1 for event in schedule.events):
        raise InvalidRuntime("event plans require at least one producer per event")
    max_invocations = min(
        (_MAX_INT32 // event.trigger_count for event in schedule.events),
        default=_MAX_INT32,
    )
    if max_invocations < 1:
        raise InvalidRuntime("event counters would overflow int32")
    return EventRuntimeAdmission(schedule, event_count, max_invocations)


def execute_event_plan(
    schedule: EventSchedule,
    kernel: EventKernel,
    stream: Any = None,
    *,
    admission: EventRuntimeAdmission | None = None,
    events: torch.Tensor | None = None,
    epoch: int | None = None,
    validate_counters: bool = True,
    synchronize: bool = True,
) -> EventRuntimeInvocation:
    # An event schedule names no target: it runs on the default device's backend.
    backend = _backend(None)
    active_stream = stream or backend.current_stream()
    device = active_stream.device
    selected_admission = admission
    if selected_admission is None:
        with backend.device_context(device):
            selected_admission = admit_event_runtime(schedule)

    if backend.is_stream_capturing(active_stream):
        raise InvalidRuntime("CUDA Graph capture is not supported for event plans")
    with backend.stream_context(active_stream):
        selected_events = (
            events
            if events is not None
            else torch.zeros(
                selected_admission.event_count,
                dtype=torch.int32,
                device=device,
            )
        )
        if tuple(selected_events.shape) != (selected_admission.event_count,):
            raise InvalidRuntime("event tensor shape does not match the event plan")
        if selected_events.dtype != torch.int32 or selected_events.device != device:
            raise InvalidRuntime("event tensor must be an int32 tensor on the stream device")
        if epoch is not None and not 0 <= epoch < selected_admission.max_invocations:
            raise InvalidRuntime("event epoch would overflow int32 counters")
        selected_epoch = 0 if epoch is None else epoch
        if events is not None and validate_counters:
            if selected_epoch == 0:
                if selected_events.count_nonzero():
                    raise InvalidRuntime("the first event invocation requires zeroed counters")
            else:
                for event in schedule.events:
                    if selected_events[event.id].item() != selected_epoch * event.trigger_count:
                        raise InvalidRuntime(
                            f"event {event.id} counters do not match epoch {selected_epoch}"
                        )
        kernel(selected_events, selected_epoch, active_stream)
        if synchronize:
            backend.synchronize(active_stream)

    return EventRuntimeInvocation(
        selected_epoch,
        selected_admission.event_count,
    )


def _backend(target) -> Any:
    """The target backend that runs ``target``'s plans (the default backend's
    when ``target`` is None)."""
    from .bodies.catalog import backend_for_target

    return backend_for_target(target)
