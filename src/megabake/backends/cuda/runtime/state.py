"""CUDA persistent-megakernel runtime state: cooperative ready buffers,
global-timer phase stamps, dynamic address rings, and CTA stall diagnostics.

All environment-variable reads go through ``backends/cuda/config.py``.
"""

from __future__ import annotations

import sys
import weakref

import torch

from ..config import (
    CTA_TIMER_PHASES,
    CTA_TIMER_STRIDE,
    CTA_TIMER_WORKERS,
    GRID_TIMER_SLOTS,
    cta_timer_enabled,
    phase_timer_mode,
    phase_timer_slots,
    plan_with_tree,
    stall_inject_phase,
    stall_timeout_ns,
)

# Host-mapped buffers holding table launches' per-call boundary addresses;
# launch ``n`` reads entry ``n % DYNAMIC_ADDRESS_RING``.
DYNAMIC_ADDRESS_RING = 64


def ready_slots(workers: int) -> int:
    """Barrier state: per-worker slots, the release flag, the arrival counter,
    any phase-timer stamps, and the call counter."""
    return workers + 3 + phase_timer_slots()


def call_counter_offset() -> int:
    """Offset of the call counter from ``workers`` in the ready buffer."""
    return 2 + phase_timer_slots()


def _arrival_counter(ready: torch.Tensor) -> int:
    return ready.numel() - 2 - phase_timer_slots()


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
# Stall diagnostics
#
# Every spin wait of a table megakernel polls on all lanes of one warp and
# reads %globaltimer. Past the timeout, lane 0 writes one record for its CTA
# into a host-mapped region: {1, call, kind, phase, counter, target, observed,
# time}, waits a grace period, and traps.

STALL_WORDS = 8
STALL_GRACE_NS = 200_000_000
STALL_COUNTER_SLOTS = 2
STALL_KINDS = {
    1: "grid barrier",
    2: "attention split exchange",
}
STALL_GRID_BARRIER = 1
STALL_ATTENTION_EXCHANGE = 2


def stall_region_words(workers: int) -> int:
    return workers * STALL_WORDS


def stall_records(region) -> list[dict]:
    """Decode a stall region (an int64 numpy array or tensor, workers x 8)."""
    import numpy as np

    words = np.asarray(region).reshape(-1, STALL_WORDS)
    records = []
    for cta, row in enumerate(words):
        if row[0] != 1:
            continue
        call, kind, phase, counter, target, observed, time_ns = (int(value) for value in row[1:])
        records.append(
            {
                "cta": cta,
                "call": call,
                "kind": STALL_KINDS.get(kind, str(kind)),
                "phase": phase,
                "counter": counter,
                "target": target,
                "observed": observed,
                "time_ns": time_ns,
            }
        )
    return records


def format_stall_report(
    records: list[dict], workers: int | None = None, phase_names: dict[int, str] | None = None
) -> str:
    """One line per (kind, phase, counter, target, observed) with its CTAs."""
    if not records:
        return "MegaBake stall report: no CTA reported a stall."
    groups: dict[tuple, list[int]] = {}
    for record in records:
        key = (
            record["call"],
            record["kind"],
            record["phase"],
            record["counter"],
            record["target"],
            record["observed"],
        )
        groups.setdefault(key, []).append(record["cta"])
    lines = [
        f"MegaBake stall report: {len(records)}"
        + (f" of {workers}" if workers is not None else "")
        + " CTAs timed out waiting"
    ]
    lines.append(
        f"  {'call':>5} {'kind':<26} {'phase':>5} {'counter':>8} {'target':>10} {'observed':>10}  CTAs"
    )
    for (call, kind, phase, counter, target, observed), ctas in sorted(groups.items()):
        name = (phase_names or {}).get(phase)
        lines.append(
            f"  {call:>5} {kind:<26} {phase:>5} {counter:>8} {target:>10} {observed:>10}  "
            f"{_ranges(sorted(ctas))}" + (f"  (closes after {name})" if name else "")
        )
    if workers is not None and len(records) < workers:
        silent = sorted(set(range(workers)) - {record["cta"] for record in records})
        lines.append(
            f"  no report from CTAs {_ranges(silent)} (running, or stuck in a wait without a check)"
        )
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


_STALL_REGIONS: list[tuple[weakref.ref[torch.Tensor], int, int, dict[int, str] | None]] = []
_HARVESTED_STALL_REPORTS: list[str] = []
_STALL_REGION_LIMIT = 32
_STALL_HOOK_INSTALLED = False


def _read_stall_report(
    storage: torch.UntypedStorage, offset: int, workers: int, phase_names: dict[int, str] | None
) -> str | None:
    region = torch.empty(0, dtype=torch.int64, device="cpu").set_(
        storage, offset, (stall_region_words(workers),)
    )
    records = stall_records(region.numpy())
    if not records:
        return None
    return format_stall_report(records, workers, phase_names)


def _harvest_stall_report(
    storage: torch.UntypedStorage, offset: int, workers: int, phase_names: dict[int, str] | None
) -> None:
    if sys.is_finalizing():
        return
    try:
        report = _read_stall_report(storage, offset, workers, phase_names)
    except RuntimeError:
        return
    if report:
        _HARVESTED_STALL_REPORTS.append(report)
        del _HARVESTED_STALL_REPORTS[:-_STALL_REGION_LIMIT]


def register_stall_region(
    owner: torch.Tensor, offset: int, workers: int, phase_names: dict[int, str] | None = None
) -> None:
    _STALL_REGIONS[:] = [entry for entry in _STALL_REGIONS if entry[0]() is not None]
    _STALL_REGIONS.append((weakref.ref(owner), offset, workers, phase_names))
    del _STALL_REGIONS[:-_STALL_REGION_LIMIT]
    weakref.finalize(
        owner,
        _harvest_stall_report,
        owner.untyped_storage(),
        offset,
        workers,
        phase_names,
    )
    install_stall_hook()


def pending_stall_reports() -> list[str]:
    reports = list(_HARVESTED_STALL_REPORTS)
    _HARVESTED_STALL_REPORTS.clear()
    live: list[tuple[weakref.ref[torch.Tensor], int, int, dict[int, str] | None]] = []
    for ref, offset, workers, phase_names in _STALL_REGIONS:
        owner = ref()
        if owner is None:
            continue
        live.append((ref, offset, workers, phase_names))
        report = _read_stall_report(owner.untyped_storage(), offset, workers, phase_names)
        if report:
            reports.append(report)
    _STALL_REGIONS[:] = live
    return reports


def install_stall_hook() -> None:
    """Print pending stall reports before an uncaught exception's traceback."""
    global _STALL_HOOK_INSTALLED
    if _STALL_HOOK_INSTALLED:
        return

    previous = sys.excepthook

    def hook(kind, value, traceback):
        for report in pending_stall_reports():
            print(report, file=sys.stderr)
        previous(kind, value, traceback)

    sys.excepthook = hook
    _STALL_HOOK_INSTALLED = True


__all__ = [
    "CTA_TIMER_PHASES",
    "CTA_TIMER_STRIDE",
    "CTA_TIMER_WORKERS",
    "DYNAMIC_ADDRESS_RING",
    "GRID_TIMER_SLOTS",
    "STALL_ATTENTION_EXCHANGE",
    "STALL_COUNTER_SLOTS",
    "STALL_GRACE_NS",
    "STALL_GRID_BARRIER",
    "STALL_KINDS",
    "STALL_WORDS",
    "call_counter_offset",
    "cta_timer_enabled",
    "format_stall_report",
    "install_stall_hook",
    "make_ready",
    "pending_stall_reports",
    "phase_timer_mode",
    "phase_timer_slots",
    "plan_with_tree",
    "ready_slots",
    "register_stall_region",
    "reset_ready",
    "stall_inject_phase",
    "stall_records",
    "stall_region_words",
    "stall_timeout_ns",
]
