"""CUDA persistent-megakernel runtime state: cooperative ready buffers,
global-timer phase stamps, dynamic address rings, and CTA stall diagnostics.
"""

from __future__ import annotations

import os
import sys

import torch

# MEGABAKE_PHASE_TIMER=1 makes table launches stamp the global timer after
# every grid barrier (see tools/phase_profile.py). The stamps follow the
# barrier state in the ready buffer, so the kernel signature is unchanged.
# MEGABAKE_PHASE_TIMER=cta also stamps every CTA: once when it starts its
# first phase, then for every phase when its work is done and when it leaves
# the phase's barrier (or CTA synchronization).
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

# Host-mapped buffers holding table launches' per-call boundary addresses;
# launch ``n`` reads entry ``n % DYNAMIC_ADDRESS_RING``.
DYNAMIC_ADDRESS_RING = 64


def ready_slots(workers: int) -> int:
    """Barrier state: per-worker slots, the release flag, the arrival counter,
    any phase-timer stamps, and the call counter."""
    return workers + 3 + PHASE_TIMER_SLOTS


def call_counter_offset() -> int:
    """Offset of the call counter from ``workers`` in the ready buffer."""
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
    3: "ring page full",
    4: "ring page empty",
}
STALL_GRID_BARRIER = 1
STALL_ATTENTION_EXCHANGE = 2
STALL_RING_FULL = 3
STALL_RING_EMPTY = 4


def stall_timeout_ns() -> int:
    return int(float(os.environ.get("MEGABAKE_STALL_TIMEOUT_S", "2")) * 1e9)


def stall_inject_phase() -> int | None:
    value = os.environ.get("MEGABAKE_STALL_INJECT")
    return int(value) if value not in (None, "") else None


def plan_with_tree() -> bool:
    """Whether CUDA launches are planned with the calibrated DeviceTree."""
    return os.environ.get("MEGABAKE_PLAN_WITH_TREE", "1") == "1"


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
        records.append({
            "cta": cta,
            "call": call,
            "kind": STALL_KINDS.get(kind, str(kind)),
            "phase": phase,
            "counter": counter,
            "target": target,
            "observed": observed,
            "time_ns": time_ns,
        })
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

    previous = sys.excepthook

    def hook(kind, value, traceback):
        for report in pending_stall_reports():
            print(report, file=sys.stderr)
        previous(kind, value, traceback)

    sys.excepthook = hook
    _STALL_HOOK_INSTALLED = True
