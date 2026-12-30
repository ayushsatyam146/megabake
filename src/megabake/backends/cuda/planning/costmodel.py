"""Unified CUDA analytical cost and speed-of-light (SOL) model from a ``DeviceTree``.

Models a kernel plan as a sequence of barrier-delimited ``Interval``s, each
holding the ``Work`` of its active regions:

    t_item = fixed + max(bytes / min(share(k), rate_cap), flops / engine)
    T_interval = max_leaf(sum_work start + sum_items t_item) + sync

Reads ``plan.target_execution`` (``CudaExecutionPlan``) directly—never
recomputing sibling groups, norm folds, or argmax folds—and computes physical
HBM SOL bounds using actual tensor dtype byte widths.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import inf
from typing import Any

from ....graph import DTYPE_BYTES
from ..bodies.attention.common import (
    DecodeRates,
    decode_split_seconds,
    default_decode_rates,
)
from ..hardware.device import DeviceTree


@dataclass(frozen=True)
class Work:
    """One region's work in an interval, expressed as equal work items."""

    name: str
    items: int
    item_bytes: float = 0.0  # bytes one item moves over the root edge
    item_flops: float = 0.0
    item_fixed_s: float = 0.0  # per-item latency not explained by bytes/FLOPs
    start_s: float = 0.0  # paid once per leaf that executes this work
    rate_cap: float = inf  # bytes/s the body can sustain on one leaf
    dtype: str = "bfloat16"
    # A recomputed (folded) producer: every leaf runs all of its items.
    every_worker: bool = False


@dataclass(frozen=True)
class Interval:
    """Work between two synchronization points (``grid``, ``counter``, or ``none``)."""

    work: tuple[Work, ...]
    workers: int
    sync: str = "grid"


@dataclass(frozen=True)
class IntervalEstimate:
    critical_s: float  # slowest leaf's execution time
    sync_s: float
    active: int  # leaves that move bytes
    bytes: float
    flops: float

    @property
    def total_s(self) -> float:
        return self.critical_s + self.sync_s


def _queues(interval: Interval) -> list[list[Work]]:
    """Each leaf's work items in rotation order across the interval."""
    queues: list[list[Work]] = [[] for _ in range(interval.workers)]
    offset = 0
    for work in interval.work:
        if work.every_worker:
            continue
        for item in range(work.items):
            queues[(offset + item) % interval.workers].append(work)
        offset += work.items
    return queues


def sync_time(interval: Interval, tree: DeviceTree) -> float:
    if interval.sync == "grid":
        return tree.barrier_s(interval.workers) + tree.sync.interval_skew_s
    if interval.sync == "counter":
        return tree.sync.counter_round_trip_s
    return 0.0


def interval_time(
    interval: Interval, tree: DeviceTree, form: str = "full"
) -> IntervalEstimate:
    """Estimated time of one interval (``form="full"`` or ``form="roofline"``)."""
    total_bytes = sum(
        work.items * work.item_bytes * (interval.workers if work.every_worker else 1)
        for work in interval.work
    )
    total_flops = sum(work.items * work.item_flops for work in interval.work)
    queues = _queues(interval)
    movers = sum(1 for queue in queues if any(work.item_bytes for work in queue))
    if any(work.every_worker and work.item_bytes for work in interval.work):
        movers = interval.workers

    if form == "roofline":
        peak = min((tree.flops_per_s(work.dtype) for work in interval.work), default=inf)
        time = max(
            total_bytes / tree.read_bandwidth(),
            total_flops / (peak * tree.workers) if total_flops else 0.0,
        )
        return IntervalEstimate(time, 0.0, movers, total_bytes, total_flops)

    def item_time(work: Work, active: int) -> float:
        rate = min(tree.read_share(active), work.rate_cap)
        stream = work.item_bytes / rate if work.item_bytes else 0.0
        compute = work.item_flops / tree.flops_per_s(work.dtype) if work.item_flops else 0.0
        return work.item_fixed_s + max(stream, compute)

    shared = sum(
        work.start_s + work.items * item_time(work, interval.workers)
        for work in interval.work
        if work.every_worker
    )
    depth = max((len(queue) for queue in queues), default=0)
    active_at = [sum(1 for queue in queues if len(queue) > pos) for pos in range(depth)]
    critical = shared
    for queue in queues:
        started: set[str] = set()
        time = shared
        for pos, work in enumerate(queue):
            if work.name not in started:
                started.add(work.name)
                time += work.start_s
            time += item_time(work, active_at[pos])
        critical = max(critical, time)
    return IntervalEstimate(critical, sync_time(interval, tree), movers, total_bytes, total_flops)


@dataclass(frozen=True)
class Bounds:
    """Progressive lower bounds on a plan's execution time (seconds).

    - ``b0`` (``compulsory_s``): bytes at full-device bandwidth, FLOPs at peak.
    - ``b2`` (``tile_s``): using the bandwidth reached by the plan's active leaves.
    - ``b3`` (``schedule_s``): adding one hand-off latency per dependent interval.
    """

    b0: float
    b2: float
    b3: float

    @property
    def compulsory_s(self) -> float:
        return self.b0

    @property
    def tile_s(self) -> float:
        return self.b2

    @property
    def schedule_s(self) -> float:
        return self.b3


@dataclass(frozen=True)
class PlanEstimate:
    """Complete plan estimate conforming to ``backends.interface.PlanEstimate``."""

    intervals: tuple[IntervalEstimate, ...]
    bounds: Bounds

    @property
    def total_s(self) -> float:
        return sum(interval.total_s for interval in self.intervals)

    @property
    def sync_s(self) -> float:
        return sum(interval.sync_s for interval in self.intervals)

    @property
    def bytes(self) -> float:
        return sum(interval.bytes for interval in self.intervals)


def plan_bounds(intervals: Sequence[Interval], tree: DeviceTree) -> Bounds:
    b0 = b2 = b3 = 0.0
    for interval in intervals:
        timed = interval_time(interval, tree)
        peak = min((tree.flops_per_s(work.dtype) for work in interval.work), default=inf)
        needed = sum(work.items * work.item_bytes for work in interval.work)
        compute = timed.flops / (peak * tree.workers) if timed.flops else 0.0
        active = max(1, timed.active)
        covered = max(
            needed / tree.read_bandwidth(active),
            timed.flops / (peak * active) if timed.flops else 0.0,
        )
        b0 += max(needed / tree.read_bandwidth(), compute)
        b2 += covered
        b3 += covered + (tree.sync.handoff_s if interval.sync != "none" else 0.0)
    return Bounds(b0, b2, b3)


def estimate(
    intervals: Sequence[Interval], tree: DeviceTree, form: str = "full"
) -> PlanEstimate:
    return PlanEstimate(
        tuple(interval_time(interval, tree, form) for interval in intervals),
        plan_bounds(intervals, tree),
    )


# --------------------------------------------------------------------------
# Per-family work constructors


def split_fixup_seconds(tree: DeviceTree, splits: int) -> float:
    """Serial split-K fixup cost per output tile."""
    return max(0, splits - 1) * tree.body("gemm").get("split_fixup_s", 0.0)


def gemm_work(
    name: str,
    tree: DeviceTree,
    *,
    tiles: int,
    tile_bytes: float,
    tile_flops: float = 0.0,
    splits: int = 1,
    staged: bool = False,
    depth_bytes: float | None = None,
) -> Work:
    """Persistent tensor-core or warp-row GEMM work descriptor."""
    rates = tree.body("gemm")
    cap = rates.get("bytes_per_s", inf)
    if depth_bytes:
        cap = min(cap, depth_bytes / tree.mechanism().latency_s)
    start = rates.get("staged_start_s" if staged else "start_s", 0.0)
    fixed = rates.get("tile_s", 0.0)
    if splits > 1:
        fixed += rates.get("split_exchange_s", tree.sync.counter_round_trip_s)
        fixed += split_fixup_seconds(tree, splits) / splits
    return Work(
        name=name,
        items=tiles * splits,
        item_bytes=tile_bytes / splits,
        item_flops=tile_flops / splits,
        item_fixed_s=fixed,
        start_s=start,
        rate_cap=cap,
    )


def attention_key_seconds(tree: DeviceTree, heads: int, head_dim: int) -> float:
    """Seconds one decode-attention item spends per visible key."""
    rates = tree.body("attention_decode")
    measured = sorted(
        (int(key.removeprefix("key_s_")), value)
        for key, value in rates.items()
        if key.startswith("key_s_")
    )
    if not measured:
        return 0.0
    exact = dict(measured).get(head_dim)
    if exact is None:
        nearest, value = min(measured, key=lambda item: abs(item[0] - head_dim))
        exact = value * head_dim / nearest
    return exact + (heads - 1) * rates.get("head_key_s", 0.0)


def attention_item_seconds(
    tree: DeviceTree,
    *,
    keys: int,
    chunks: int,
    heads: int,
    head_dim: int,
    item_extra_s: float = 0.0,
) -> float:
    """Time of one split-context decode attention work item."""
    rates = tree.body("attention_decode")
    work = max(
        rates.get("item_min_work_s", 0.0),
        attention_key_seconds(tree, heads, head_dim) * -(-keys // chunks),
    )
    exchange = 0.0
    if chunks > 1:
        exchange = rates.get("exchange_s", 0.0) + chunks * (
            rates.get("merge_head_s", 0.0) * heads + rates.get("merge_dim_s", 0.0) * head_dim
        )
    return rates.get("item_fixed_s", 0.0) + work + exchange + item_extra_s


def attention_work(
    name: str,
    tree: DeviceTree,
    *,
    rows: int,
    chunks: int,
    keys: int,
    heads: int,
    head_dim: int,
    row_bytes: float = 0.0,
    item_extra_s: float = 0.0,
) -> Work:
    """Decode attention over ``keys`` cached keys."""
    return Work(
        name=name,
        items=rows * chunks,
        item_bytes=row_bytes / chunks,
        item_fixed_s=attention_item_seconds(
            tree,
            keys=keys,
            chunks=chunks,
            heads=heads,
            head_dim=head_dim,
            item_extra_s=item_extra_s,
        ),
        start_s=tree.body("attention_decode").get("pass_s", 0.0),
        rate_cap=inf,
    )


def generic_work(
    name: str,
    tree: DeviceTree,
    *,
    items: int,
    rounds: int,
    item_bytes: float = 0.0,
    every_worker: bool = False,
) -> Work:
    """Latency-bound map, reduction, gather, or copy work descriptor."""
    rates = tree.body("generic")
    return Work(
        name=name,
        items=items,
        item_bytes=item_bytes,
        item_fixed_s=rates.get("round_s", 0.0) * max(1, rounds) / max(1, items),
        start_s=rates.get("start_s", 0.0),
        every_worker=every_worker,
    )


def generic_phase_work(
    program: object, config: object, ctx: Any, rounds: int | None = None
) -> Work:
    """Describe a phase as ``generic_work`` with ``rounds`` latency rounds."""
    del program, config
    return generic_work(
        ctx.region_id,
        ctx.tree,
        items=ctx.items,
        rounds=ctx.items if rounds is None else rounds,
        item_bytes=ctx.bytes_moved / max(1, ctx.items),
        every_worker=ctx.every_worker,
    )


# --------------------------------------------------------------------------
# Autotune interval-class physical HBM SOL lower bound (dtype-accurate)


def _resolve_elem_bytes(
    spec: Any,
    key: str = "elem_bytes",
    dtype_key: str = "dtype",
    override: int | None = None,
    default: int = 2,
) -> int:
    if override is not None and override > 0:
        return int(override)
    explicit = spec.param(key)
    if isinstance(explicit, int) and explicit > 0:
        return explicit
    dtype = spec.param(dtype_key)
    if isinstance(dtype, str) and dtype in DTYPE_BYTES:
        return DTYPE_BYTES[dtype]
    return default


def spec_sol_seconds(
    spec: Any,
    tree: DeviceTree,
    workers: int,
    *,
    elem_bytes: int | None = None,
) -> float:
    """Physical HBM read-SOL lower bound (seconds) for one interval of ``spec``.

    Uses each interval class's actual element byte width (from ``elem_bytes`` /
    ``dtype`` parameters or explicit ``elem_bytes`` override) instead of
    assuming 2-byte BF16.
    """
    bw = max(1.0, float(tree.read_bandwidth(workers)))
    kind = spec.kind
    eb = _resolve_elem_bytes(spec, "elem_bytes", "dtype", elem_bytes)

    if kind == "wr_counted_pair":
        p_eb = _resolve_elem_bytes(spec, "prod_elem_bytes", "prod_dtype", elem_bytes, default=eb)
        c_eb = _resolve_elem_bytes(spec, "cons_elem_bytes", "cons_dtype", elem_bytes, default=eb)
        total_bytes = (
            2 * int(spec.param("prod_cols")) * int(spec.param("prod_k")) * p_eb
            + int(spec.param("cons_cols")) * int(spec.param("cons_k")) * c_eb
        )
    elif kind == "wr_attn_pair":
        kv_eb = _resolve_elem_bytes(spec, "kv_elem_bytes", "kv_dtype", elem_bytes, default=eb)
        cons_eb = _resolve_elem_bytes(spec, "cons_elem_bytes", "cons_dtype", elem_bytes, default=eb)
        kv_bytes = (
            int(spec.param("batch"))
            * int(spec.param("kv_heads"))
            * int(spec.param("valid_keys"))
            * int(spec.param("head_dim"))
            * 2
            * kv_eb
        )
        o_bytes = int(spec.param("cons_cols")) * int(spec.param("cons_k")) * cons_eb
        total_bytes = kv_bytes + o_bytes
    elif kind == "wr_sibling_group":
        total_bytes = int(spec.param("total_cols")) * int(spec.param("k")) * eb
    elif kind == "flash_attn":
        kv_eb = _resolve_elem_bytes(spec, "kv_elem_bytes", "kv_dtype", elem_bytes, default=eb)
        total_bytes = (
            int(spec.param("batch"))
            * int(spec.param("kv_heads"))
            * int(spec.param("valid_keys"))
            * int(spec.param("head_dim"))
            * 2
            * kv_eb
        )
    elif kind in {"quack_single", "quack_wide"}:
        total_bytes = int(spec.param("n")) * int(spec.param("k")) * eb
    elif kind == "quack_paired":
        total_bytes = 2 * int(spec.param("n")) * int(spec.param("k")) * eb
    elif kind == "quack_sibling":
        total_bytes = sum(int(c) for c in spec.param("cols")) * int(spec.param("k")) * eb
    else:
        return 0.0
    return float(total_bytes) / bw


# --------------------------------------------------------------------------
# KernelPlan -> PlannedIntervals (read-only over plan.target_execution)


@dataclass(frozen=True)
class PlannedInterval:
    """One interval of a ``KernelPlan`` alongside its contributing phase indices."""

    interval: Interval
    phase_indices: tuple[int, ...] = ()


def _describe_phase_work(
    backend: Any,
    program: Any,
    body: Any,
    context: Any,
) -> Work:
    describe_fn = getattr(backend, "describe_work", None)
    if callable(describe_fn):
        return describe_fn(program, body, context)
    lookup = getattr(backend, "provider_by_name", None)
    provider = lookup(body.provider) if callable(lookup) else None
    if provider is not None:
        prov_describe = getattr(provider, "describe_work", None)
        if callable(prov_describe):
            return prov_describe(program, body, context)
    return generic_phase_work(program, body, context)


def plan_intervals(
    plan: Any,
    tree: DeviceTree,
    kv_valid_length: int | None = None,
) -> list[PlannedInterval]:
    """Convert a ``KernelPlan``'s barrier intervals into model ``Interval``s.

    Reads ``plan.target_execution`` (``CudaExecutionPlan``) directly so folded
    and sibling-follower phases are skipped, finalized bodies are costed, and
    turnstile-elided barriers use ``sync="counter"`` instead of ``sync="grid"``.
    """
    from ....accounting import phase_traffic
    from ...registry import backend_for_target
    from ..interface import WorkContext

    backend = backend_for_target(plan.target)
    workers = plan.launch.worker_count
    threads_per_worker = plan.launch.threads_per_worker

    execution = getattr(plan, "target_execution", None)
    if execution is not None:
        selections = execution.selected
        cleared_barriers = execution.sync.cleared_barriers
        phase_units = execution.phase_units
    else:
        selections = {selected.region_id: selected for selected in plan.selection.selections}
        cleared_barriers = frozenset()
        phase_units = None

    result: list[PlannedInterval] = []
    work: list[Work] = []
    indices: list[int] = []
    for pos, phase in enumerate(plan.phases):
        if phase_units is not None and phase_units.get(phase.index, 0) <= 0:
            if phase.barrier is not None and pos not in cleared_barriers and work:
                result.append(
                    PlannedInterval(Interval(tuple(work), workers, "grid"), tuple(indices))
                )
                work, indices = [], []
            continue
        selected = selections[phase.region_id]
        traffic = phase_traffic(plan, phase, kv_valid_length, selection_by_region=selections)
        items = (
            max(1, phase_units[phase.index])
            if phase_units is not None
            else max(1, phase.work_item_count)
        )
        context = WorkContext(
            region_id=phase.region_id,
            items=items,
            bytes_moved=float(traffic.bytes_moved),
            flops=float(traffic.flops),
            workers=workers,
            threads_per_worker=threads_per_worker,
            tree=tree,
            kv_valid_length=kv_valid_length,
            every_worker=phase.recompute,
            target_options=plan.selection.target_options,
        )
        work.append(_describe_phase_work(backend, selected.program, selected.body, context))
        indices.append(phase.index)
        has_grid_barrier = phase.barrier is not None and pos not in cleared_barriers
        has_turnstile_boundary = phase.barrier is not None and pos in cleared_barriers
        if has_grid_barrier or has_turnstile_boundary or phase is plan.phases[-1]:
            sync = (
                "grid"
                if has_grid_barrier
                else ("counter" if has_turnstile_boundary else "none")
            )
            result.append(
                PlannedInterval(
                    Interval(tuple(work), workers, sync),
                    tuple(indices),
                )
            )
            work, indices = [], []
    return result


__all__ = [
    "Bounds",
    "DecodeRates",
    "Interval",
    "IntervalEstimate",
    "PlanEstimate",
    "PlannedInterval",
    "Work",
    "attention_item_seconds",
    "attention_key_seconds",
    "attention_work",
    "decode_split_seconds",
    "default_decode_rates",
    "estimate",
    "gemm_work",
    "generic_phase_work",
    "generic_work",
    "interval_time",
    "plan_bounds",
    "plan_intervals",
    "spec_sol_seconds",
    "split_fixup_seconds",
    "sync_time",
]
