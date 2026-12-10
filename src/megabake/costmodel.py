"""Estimated time of a kernel plan from a ``DeviceTree``.

The model works on a neutral description of a plan: a kernel is a list of
barrier ``Interval``s, and an interval holds the ``Work`` of its regions.
``plan_intervals`` builds that description from a ``KernelPlan``; tests and
the decision checks build it by hand.

One work item on one leaf, with ``k`` leaves active::

    t_item = fixed + max(bytes / min(share(k), rate_cap), flops / engine)

A leaf's time is a start cost per work it takes part in plus its items; an
interval takes its slowest leaf plus synchronization; the kernel is the sum
of its intervals::

    T_interval = max_leaf(Σ_work start + Σ_items t_item) + barrier + skew

Three things separate this from a roofline (``form="roofline"``), and each
decided a measured outcome (docs/memory-planner-research.md §2):

- ``share(k)`` comes from the measured curve, wave by wave, so a tail wave
  on few leaves streams faster and extra leaves add little once the edge
  saturates;
- ``fixed`` and ``start`` do not scale with bytes: pipeline fill, the first
  load's latency, statistics exchanges, dispatch;
- synchronization has a price, so recomputing a small producer on every
  leaf can beat a barrier.

The model ranks plans. It does not replace measuring the best few: whole
kernel register allocation alone moves decode by several percent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil, inf

from .device import DeviceTree


@dataclass(frozen=True)
class Work:
    """One region's work in an interval, as a set of equal items."""

    name: str
    items: int
    item_bytes: float = 0.0  # bytes one item moves over the root edge
    item_flops: float = 0.0
    item_fixed_s: float = 0.0  # latency per item that bytes do not explain
    start_s: float = 0.0  # once per leaf that has items of this work
    rate_cap: float = inf  # bytes/s the body can issue on one leaf
    dtype: str = "bfloat16"
    # A recomputed (folded) producer: every leaf runs all the items.
    every_worker: bool = False
    # Capacity-aware lower bound on the bytes of one item (einsum bound).
    bound_bytes: float | None = None
    # The item's bytes arrive through the producer's staged pages.
    paged: bool = False


@dataclass(frozen=True)
class Interval:
    """The work between two synchronization points. ``sync`` is how the
    interval hands its results on: a grid barrier, a counter, or nothing."""

    work: tuple[Work, ...]
    workers: int
    sync: str = "grid"


@dataclass(frozen=True)
class IntervalEstimate:
    critical_s: float  # the slowest leaf's work
    sync_s: float
    active: int  # leaves that move bytes
    bytes: float
    flops: float

    @property
    def total_s(self) -> float:
        return self.critical_s + self.sync_s


def _queues(interval: Interval) -> list[list[Work]]:
    """Each leaf's items in order. Regions of one interval are dealt to the
    leaves end to end, each starting where the previous one stopped, as
    codegen rotates them."""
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


def interval_time(interval: Interval, tree: DeviceTree, form: str = "full") -> IntervalEstimate:
    """Estimated time of one interval.

    ``form`` selects the model: ``"full"`` (this module's), ``"x23"`` (the
    2026-11-07 starting form: 2.0 µs per tile plus bytes at the leaf's share,
    plus 1.45 µs) or ``"roofline"`` (bytes at the device's bandwidth, FLOPs
    at its peak). The simpler forms exist to be compared against."""
    total_bytes = sum(work.items * work.item_bytes * (interval.workers if work.every_worker else 1)
                      for work in interval.work)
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

    if form == "x23":
        share = tree.read_share(max(1, movers))
        critical = max(
            (sum(2.0e-6 + work.item_bytes / share for work in queue) for queue in queues),
            default=0.0,
        )
        return IntervalEstimate(critical, 1.45e-6, movers, total_bytes, total_flops)

    def item_time(work: Work, active: int) -> float:
        rate = min(tree.read_share(active), work.rate_cap)
        stream = work.item_bytes / rate if work.item_bytes else 0.0
        compute = work.item_flops / tree.flops_per_s(work.dtype) if work.item_flops else 0.0
        return work.item_fixed_s + max(stream, compute)

    # Every leaf first runs the recomputed producers.
    shared = sum(
        work.start_s + work.items * item_time(work, interval.workers)
        for work in interval.work
        if work.every_worker
    )
    depth = max((len(queue) for queue in queues), default=0)
    # Leaves still streaming at each position of their queues: a tail wave
    # shares the edge among fewer leaves.
    active_at = [sum(1 for queue in queues if len(queue) > position) for position in range(depth)]
    critical = shared
    for queue in queues:
        started: set[str] = set()
        time = shared
        for position, work in enumerate(queue):
            if work.name not in started:
                started.add(work.name)
                time += work.start_s
            time += item_time(work, active_at[position])
        critical = max(critical, time)
    return IntervalEstimate(critical, sync_time(interval, tree), movers, total_bytes, total_flops)


@dataclass(frozen=True)
class Bounds:
    """Lower bounds on a plan's time, each adding one constraint.

    - ``b0``: bytes at the device's bandwidth, FLOPs at its peak.
    - ``b1``: with the bytes a leaf of this capacity must move (einsum bound).
    - ``b2``: with the bandwidth the plan's active leaves reach.
    - ``b3``: plus one hand-off between dependent intervals.
    """

    b0: float
    b1: float
    b2: float
    b3: float


@dataclass(frozen=True)
class PlanEstimate:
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
    b0 = b1 = b2 = b3 = 0.0
    for interval in intervals:
        timed = interval_time(interval, tree)
        peak = min((tree.flops_per_s(work.dtype) for work in interval.work), default=inf)
        # What the interval must move: every item once. A recomputed producer
        # is read by every leaf in the plan, but need not be.
        needed = sum(work.items * work.item_bytes for work in interval.work)
        floor = max(
            needed,
            sum(
                work.items * (work.item_bytes if work.bound_bytes is None else work.bound_bytes)
                for work in interval.work
            ),
        )
        compute = timed.flops / (peak * tree.workers) if timed.flops else 0.0
        active = max(1, timed.active)
        covered = max(
            floor / tree.read_bandwidth(active),
            timed.flops / (peak * active) if timed.flops else 0.0,
        )
        b0 += max(needed / tree.read_bandwidth(), compute)
        b1 += max(floor / tree.read_bandwidth(), compute)
        b2 += covered
        b3 += covered + (tree.sync.handoff_s if interval.sync != "none" else 0.0)
    return Bounds(b0, b1, b2, b3)


def estimate(intervals: Sequence[Interval], tree: DeviceTree, form: str = "full") -> PlanEstimate:
    return PlanEstimate(
        tuple(interval_time(interval, tree, form) for interval in intervals),
        plan_bounds(intervals, tree),
    )


# --------------------------------------------------------------------------
# Work of each body family. Rates come from ``tree.bodies``; the keys are
# documented in megabake/devices/h100.yaml.


def split_fixup_seconds(tree: DeviceTree, splits: int) -> float:
    """Serial split-K's fixup cost per output tile: one turnstile wait and
    partial hand-off for every split after the first."""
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
    paged: bool = False,
    depth_bytes: float | None = None,
    bound_bytes: float | None = None,
    stream_k: bool = False,
) -> Work:
    """A persistent tensor-core GEMM: ``tiles`` output tiles, each split
    ``splits`` ways along K (or balanced across ``tree.workers`` with hybrid
    DP + Stream-K when ``stream_k=True``). A staged GEMM finds its first weight
    stage in shared memory (the producer loaded it), so it starts sooner.

    ``depth_bytes`` is what the body keeps in flight (its pipeline stages or
    its ring pages). A copy takes the mechanism's latency to arrive, so the
    body cannot stream faster than ``depth_bytes / latency``."""
    rates = tree.body("gemm")
    cap = rates.get("bytes_per_s", inf)
    if depth_bytes:
        cap = min(cap, depth_bytes / tree.mechanism().latency_s)
    start = rates.get("staged_start_s" if staged else "start_s", 0.0)
    fixed = rates.get("tile_s", 0.0)
    if stream_k:
        assert splits == 1, "stream_k and uniform split_k are mutually exclusive"
        workers = max(1, tree.workers)
        share = tiles / workers
        item_fixed = fixed * share
        if tiles % workers != 0:
            exchange = rates.get("split_exchange_s", tree.sync.counter_round_trip_s)
            item_fixed += exchange + rates.get("split_fixup_s", 0.0)
        return Work(
            name=name,
            items=workers,
            item_bytes=tile_bytes * share,
            item_flops=tile_flops * share,
            item_fixed_s=item_fixed,
            start_s=start,
            rate_cap=cap,
            bound_bytes=None if bound_bytes is None else bound_bytes * share,
            paged=paged,
        )
    if splits > 1:
        # Each split stores FP32 partials and hands off through a counter.
        fixed += rates.get("split_exchange_s", tree.sync.counter_round_trip_s)
        # A serial split fixes up every output tile after its last split;
        # spread that per-tile cost over the tile's ``splits`` work items.
        fixed += split_fixup_seconds(tree, splits) / splits
    return Work(
        name=name,
        items=tiles * splits,
        item_bytes=tile_bytes / splits,
        item_flops=tile_flops / splits,
        item_fixed_s=fixed,
        start_s=start,
        rate_cap=cap,
        bound_bytes=None if bound_bytes is None else bound_bytes / splits,
        paged=paged,
    )


def stream_k_work(
    name: str,
    tree: DeviceTree,
    *,
    tiles: int,
    tile_bytes: float,
    tile_flops: float = 0.0,
    staged: bool = False,
    paged: bool = False,
    depth_bytes: float | None = None,
    bound_bytes: float | None = None,
) -> Work:
    """Hybrid DP + Stream-K GEMM across ``tree.workers`` leaves."""
    return gemm_work(
        name,
        tree,
        tiles=tiles,
        tile_bytes=tile_bytes,
        tile_flops=tile_flops,
        splits=1,
        staged=staged,
        paged=paged,
        depth_bytes=depth_bytes,
        bound_bytes=bound_bytes,
        stream_k=True,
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
    """Time of one item of split-context decode attention: a fixed cost, its
    keys (at least one load round), and for a split row the statistics
    exchange and value merge. ``item_extra_s`` is a body's own extra cost
    per item (a deeper pipeline than the rates were measured with)."""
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
    """Decode attention over ``keys`` cached keys: ``rows`` query rows of
    ``heads`` packed heads, each split into ``chunks`` items."""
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
        # The body is issue-bound: its key work is already in ``fixed``.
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
    """A generated map, reduction, gather or copy body: latency-bound, a few
    rounds of dependent memory accesses per item."""
    rates = tree.body("generic")
    return Work(
        name=name,
        items=items,
        item_bytes=item_bytes,
        item_fixed_s=rates.get("round_s", 0.0) * max(1, rounds) / max(1, items),
        start_s=rates.get("start_s", 0.0),
        every_worker=every_worker,
    )


# --------------------------------------------------------------------------
# From a KernelPlan


@dataclass(frozen=True)
class PlannedInterval:
    """An interval of a real plan with the phases it came from."""

    interval: Interval
    phase_indices: tuple[int, ...] = ()


def plan_intervals(
    plan, tree: DeviceTree, kv_valid_length: int | None = None, *, staged: bool | None = None
) -> list[PlannedInterval]:
    """The barrier intervals of a ``KernelPlan`` as model ``Interval``s.

    ``staged`` says whether a producer stages the plan's ring pages; by
    default the plan's own staging decision (``plan.mapping``), else no
    staging. Each phase's work comes from its body's provider
    (``catalog.describe_work``)."""
    from .accounting import phase_traffic
    from .bodies.catalog import describe_work
    from .bodies.interface import WorkContext

    workers = plan.launch.grid_size
    mapping = getattr(plan, "mapping", None)
    if staged is None:
        staged = bool(mapping is not None and mapping.staging.producer)
    ring_pages = mapping.staging.ring_pages if (mapping is not None and staged) else 0
    selections = {selected.region_id: selected for selected in plan.selection.selections}
    result: list[PlannedInterval] = []
    work: list[Work] = []
    indices: list[int] = []
    for phase in plan.phases:
        selected = selections[phase.region_id]
        traffic = phase_traffic(plan, phase, kv_valid_length)
        context = WorkContext(
            region_id=phase.region_id,
            items=max(1, len(phase.work_items)),
            bytes_moved=float(traffic.bytes_moved),
            flops=float(traffic.flops),
            workers=workers,
            threads_per_worker=plan.launch.threads_per_block,
            tree=tree,
            kv_valid_length=kv_valid_length,
            staged=staged,
            ring_pages=ring_pages,
            every_worker=phase.recompute,
        )
        work.append(describe_work(selected.program, phase.body, context))
        indices.append(phase.index)
        if phase.barrier is not None or phase is plan.phases[-1]:
            result.append(
                PlannedInterval(
                    Interval(
                        tuple(work),
                        workers,
                        "grid" if phase.barrier is not None else "none",
                    ),
                    tuple(indices),
                )
            )
            work, indices = [], []
    return result


def estimate_plan(plan, tree: DeviceTree, kv_valid_length: int | None = None) -> PlanEstimate:
    return estimate(
        [planned.interval for planned in plan_intervals(plan, tree, kv_valid_length)], tree
    )


# --------------------------------------------------------------------------
# Hardware-adaptive TD-VM planners (zero hardcoded SM / shape cutoffs).
# Every decision derives from DeviceTree curves + workload shapes.


@dataclass(frozen=True)
class GemmShape:
    """Workload shape of one contraction phase (swapAB or standard)."""

    rows: int
    cols: int
    k_dim: int
    tile_m: int = 64
    token_tile: int = 32
    tile_k: int = 64
    paired: bool = False
    elem_bytes: int = 2

    @property
    def tiles_m(self) -> int:
        return max(1, ceil(self.cols / self.tile_m))

    @property
    def tiles_n(self) -> int:
        return max(1, ceil(self.rows / self.token_tile))

    @property
    def output_tiles(self) -> int:
        return self.tiles_m * self.tiles_n

    @property
    def k_tiles(self) -> int:
        return max(1, ceil(self.k_dim / self.tile_k))

    @property
    def weight_mult(self) -> int:
        return 2 if self.paired else 1

    @property
    def total_bytes(self) -> float:
        w = self.weight_mult * self.cols * self.k_dim * self.elem_bytes
        act = (self.rows * self.k_dim + self.rows * self.cols) * self.elem_bytes
        return float(w + act)

    @property
    def total_flops(self) -> float:
        return float(2 * self.weight_mult * self.rows * self.cols * self.k_dim)


def _hybrid_sk_split_boundaries(workers: int, sk_tiles: int, k_tiles: int) -> int:
    """Exact count of inter-CTA partial-sum handoffs produced by ``_stream_k_init``."""
    total_iters = sk_tiles * k_tiles
    if workers <= 1 or total_iters <= 0 or k_tiles <= 1:
        return 0
    base = total_iters // workers
    rem = total_iters - base * workers
    splits = 0
    for c in range(1, workers):
        sk_start = c * base + (c if c < rem else rem)
        if sk_start < total_iters and (sk_start % k_tiles) != 0:
            splits += 1
    return splits


def gemm_dp_vs_stream_k(tree: DeviceTree, shape: GemmShape) -> tuple[bool, float, float]:
    """Price DP vs Hybrid DP + Stream-K purely from ``tree`` and ``shape``.

    Returns ``(use_stream_k, dp_seconds, sk_seconds)``.
    """
    workers = max(1, tree.workers)
    tiles = shape.output_tiles
    k_tiles = shape.k_tiles
    tile_bytes = shape.total_bytes / tiles
    tile_flops = shape.total_flops / tiles

    dp_s = interval_time(
        Interval(
            (gemm_work("dp", tree, tiles=tiles, tile_bytes=tile_bytes, tile_flops=tile_flops),),
            workers,
            "none",
        ),
        tree,
    ).critical_s

    # Physical prerequisites for Stream-K: non-divisible tiles and >= 1 K-tile per SM.
    if workers <= 1 or tiles % workers == 0 or k_tiles < 2 or tiles * k_tiles < workers:
        return False, dp_s, inf

    full_waves = tiles // workers
    dp_tiles = (full_waves - 1) * workers if full_waves > 1 else 0
    sk_tiles = tiles - dp_tiles

    rates = tree.body("gemm")
    # Exact FP32 partial-sum HBM write + read traffic across split tile boundaries.
    splits = _hybrid_sk_split_boundaries(workers, sk_tiles, k_tiles)
    partial_bytes_per_split = 2.0 * shape.tile_m * shape.token_tile * 4.0 * shape.weight_mult
    extra_per_sk_tile = (splits * partial_bytes_per_split) / max(1, sk_tiles)

    dp_prefix_s = 0.0
    if dp_tiles > 0:
        # Full waves share the single phase start_s with the SK tail below.
        pre = interval_time(
            Interval(
                (gemm_work("dp_pre", tree, tiles=dp_tiles, tile_bytes=tile_bytes, tile_flops=tile_flops),),
                workers,
                "none",
            ),
            tree,
        ).critical_s
        dp_prefix_s = max(0.0, pre - rates.get("start_s", 0.0))

    sk_tail_s = interval_time(
        Interval(
            (
                stream_k_work(
                    "sk",
                    tree,
                    tiles=sk_tiles,
                    tile_bytes=tile_bytes + extra_per_sk_tile,
                    tile_flops=tile_flops,
                ),
            ),
            workers,
            "none",
        ),
        tree,
    ).critical_s
    sk_s = dp_prefix_s + sk_tail_s
    return sk_s < dp_s, dp_s, sk_s


@dataclass(frozen=True)
class PairPlan:
    """Joint schedule for a coupled producer -> consumer GEMM pair."""

    prod_sk: bool
    cons_sk: bool
    overlap: bool
    rot_add: int
    est_s: float
    cons_sk_workers: int = 0  # 0 = all tree.workers; >0 = tail-excluding Stream-K on free SMs


def _coupled_overlap_makespan(
    tree: DeviceTree,
    *,
    prod_full_s: float,
    prod_tail_sms: int,
    prod_tail_tile_bytes: float,
    prod_tail_tile_flops: float,
    prod_tail_fixed_s: float,
    cons: GemmShape,
    cons_sk: bool,
    cons_sk_workers: int = 0,
) -> float:
    """Estimated critical-path makespan when ``free_sms = workers - prod_tail_sms``
    early SMs enter ``cons`` during the producer's tail wave via per-tile counters.

    Key critical-path physics:
    - If ``cons`` runs DP with ``cons_tiles <= free_sms``, or tail-excluding
      Stream-K with ``cons_sk_workers == free_sms``, the ``prod_tail_sms`` late
      SMs perform ZERO tiles of ``cons`` — so ``cons`` runs exclusively on the
      early SMs with the full ``t_prod_tail`` head start.
    - If ``cons`` runs full-grid Stream-K (``cons_sk_workers == 0``), the late
      SMs STILL receive ``1 / workers`` of ``cons`` AFTER ``t_prod_tail``,
      putting a full ``1 / workers`` consumer slice on the critical path after
      the producer finishes!
    """
    workers = max(1, tree.workers)
    free_sms = workers - prod_tail_sms
    rates = tree.body("gemm")
    c_start = rates.get("start_s", 0.0)
    c_tile_s = rates.get("tile_s", 0.0)
    leaf_flops = tree.flops_per_s("bfloat16")

    c_tiles = cons.output_tiles
    c_bytes = cons.total_bytes
    c_tile_bytes = c_bytes / c_tiles
    c_tile_flops = cons.total_flops / c_tiles

    if cons_sk:
        sk_w = cons_sk_workers if cons_sk_workers > 0 else workers
        full_waves = c_tiles // sk_w
        dp_tiles = (full_waves - 1) * sk_w if full_waves > 1 else 0
        sk_tiles = c_tiles - dp_tiles
        splits = _hybrid_sk_split_boundaries(sk_w, sk_tiles, cons.k_tiles)
        partial_bytes = splits * 2.0 * cons.tile_m * cons.token_tile * 4.0 * cons.weight_mult
        exchange = rates.get("split_exchange_s", tree.sync.counter_round_trip_s)
        c_fixed = c_tile_s * (c_tiles / sk_w) + exchange + rates.get("split_fixup_s", 0.0)

        c_early = min(free_sms, sk_w)
        active_ov = max(1, min(workers, prod_tail_sms + c_early))
        share_ov = tree.read_share(active_ov)
        t_prod_tail = prod_tail_fixed_s + max(
            prod_tail_tile_bytes / share_ov if prod_tail_tile_bytes else 0.0,
            prod_tail_tile_flops / leaf_flops if prod_tail_tile_flops else 0.0,
        )

        # Early SMs retire bytes during the producer's tail window.
        c_work_window = max(0.0, t_prod_tail - c_start)
        done_c_bytes = min(c_bytes, c_work_window * c_early * share_ov)
        rem_bytes = max(0.0, c_bytes - done_c_bytes) + partial_bytes
        rem_flops = cons.total_flops * (max(0.0, c_bytes - done_c_bytes) / max(1.0, c_bytes))
        bw_after = tree.read_bandwidth(sk_w)
        t_early_after = max(
            tree.sync.handoff_s,
            max(rem_bytes / bw_after, rem_flops / (leaf_flops * sk_w)) + c_fixed,
        )

        if sk_w <= free_sms:
            # Tail-excluding Stream-K: late SMs do 0 consumer work!
            t_after = t_early_after
        else:
            # Late SMs arrive AFTER t_prod_tail and STILL must execute their 1/sk_w slice!
            late_slice_bytes = (c_bytes + partial_bytes) / sk_w
            late_slice_flops = cons.total_flops / sk_w
            t_late_after = (
                c_start
                + c_fixed
                + max(late_slice_bytes / tree.read_share(sk_w), late_slice_flops / leaf_flops)
            )
            t_after = max(t_early_after, t_late_after)
        return prod_full_s + t_prod_tail + t_after

    # Consumer runs DP rotated onto SMs starting at rot_add = free_sms.
    c_early = min(free_sms, c_tiles)
    active_ov = max(1, min(workers, prod_tail_sms + c_early))
    share_ov = tree.read_share(active_ov)
    t_prod_tail = prod_tail_fixed_s + max(
        prod_tail_tile_bytes / share_ov if prod_tail_tile_bytes else 0.0,
        prod_tail_tile_flops / leaf_flops if prod_tail_tile_flops else 0.0,
    )
    c_work_window = max(0.0, t_prod_tail - c_start)
    done_c_bytes = min(c_bytes, c_work_window * c_early * share_ov)
    rem_bytes = max(0.0, c_bytes - done_c_bytes)
    active_after = min(workers, c_tiles)
    wave_factor = (ceil(c_tiles / workers) * workers / c_tiles) if c_tiles > workers else 1.0
    bw_after = tree.read_bandwidth(active_after)
    rem_flops = cons.total_flops * (rem_bytes / max(1.0, c_bytes))
    t_rem = wave_factor * max(rem_bytes / bw_after, rem_flops / (leaf_flops * active_after))
    c_fixed = c_tile_s * ceil(c_tiles / workers)
    t_early_after = max(tree.sync.handoff_s, t_rem + c_fixed)

    if c_tiles <= free_sms:
        t_after = t_early_after
    else:
        # Late SMs also run >= 1 DP tile of cons after finishing producer's tail!
        late_tiles = ceil((c_tiles - free_sms) / workers)
        t_late_after = (
            c_start
            + late_tiles
            * (c_tile_s + max(c_tile_bytes / tree.read_share(active_after), c_tile_flops / leaf_flops))
        )
        t_after = max(t_early_after, t_late_after)
    return prod_full_s + t_prod_tail + t_after


def plan_gemm_pair(
    tree: DeviceTree,
    prod: GemmShape,
    cons: GemmShape,
    *,
    can_overlap: bool = True,
) -> PairPlan:
    """Choose optimal ``(prod_sk, cons_sk, overlap, rot_add, cons_sk_workers)``
    for a coupled GEMM -> GEMM pair purely from ``tree``."""
    workers = max(1, tree.workers)
    _, p_dp_s, p_sk_s = gemm_dp_vs_stream_k(tree, prod)
    _, c_dp_s, c_sk_s = gemm_dp_vs_stream_k(tree, cons)
    barrier_s = tree.barrier_s(workers) + tree.sync.interval_skew_s

    candidates: list[PairPlan] = [
        PairPlan(False, False, False, 0, p_dp_s + barrier_s + c_dp_s),
    ]
    if c_sk_s < inf:
        candidates.append(PairPlan(False, True, False, 0, p_dp_s + barrier_s + c_sk_s))
    if p_sk_s < inf:
        candidates.append(PairPlan(True, False, False, 0, p_sk_s + barrier_s + c_dp_s))
        if c_sk_s < inf:
            candidates.append(PairPlan(True, True, False, 0, p_sk_s + barrier_s + c_sk_s))

    p_tiles = prod.output_tiles
    tail_sms = p_tiles % workers
    if can_overlap and tail_sms > 0 and workers > tail_sms:
        free_sms = workers - tail_sms
        rot_add = free_sms
        full_tiles = p_tiles - tail_sms
        p_tile_bytes = prod.total_bytes / p_tiles
        p_tile_flops = prod.total_flops / p_tiles
        rates = tree.body("gemm")
        if full_tiles > 0:
            p_full_s = interval_time(
                Interval(
                    (gemm_work("p_full", tree, tiles=full_tiles, tile_bytes=p_tile_bytes, tile_flops=p_tile_flops),),
                    workers,
                    "none",
                ),
                tree,
            ).critical_s
            p_tail_fixed = rates.get("tile_s", 0.0)
        else:
            p_full_s = 0.0
            p_tail_fixed = rates.get("start_s", 0.0) + rates.get("tile_s", 0.0)

        # Overlapped Candidate 1: P=DP, C=DP rotated onto free SMs
        ov_dp_s = _coupled_overlap_makespan(
            tree,
            prod_full_s=p_full_s,
            prod_tail_sms=tail_sms,
            prod_tail_tile_bytes=p_tile_bytes,
            prod_tail_tile_flops=p_tile_flops,
            prod_tail_fixed_s=p_tail_fixed,
            cons=cons,
            cons_sk=False,
        )
        candidates.append(PairPlan(False, False, True, rot_add, ov_dp_s))

        # Overlapped Candidate 2: P=DP, C=Tail-excluding Stream-K exclusively on free_sms
        # (uses all free_sms early SMs while late SMs do 0 consumer work!).
        c_tiles = cons.output_tiles
        if (
            free_sms > c_tiles
            and free_sms > 1
            and cons.k_tiles >= 2
            and c_tiles * cons.k_tiles >= free_sms
            and c_tiles % free_sms != 0
        ):
            ov_tail_sk_s = _coupled_overlap_makespan(
                tree,
                prod_full_s=p_full_s,
                prod_tail_sms=tail_sms,
                prod_tail_tile_bytes=p_tile_bytes,
                prod_tail_tile_flops=p_tile_flops,
                prod_tail_fixed_s=p_tail_fixed,
                cons=cons,
                cons_sk=True,
                cons_sk_workers=free_sms,
            )
            candidates.append(PairPlan(False, True, True, rot_add, ov_tail_sk_s, cons_sk_workers=free_sms))

    return min(candidates, key=lambda p: p.est_s)


def should_fold_rmsnorm(
    tree: DeviceTree,
    *,
    rows: int,
    width: int,
    cons_cols: Sequence[int],
    tile_m: int = 64,
    elem_bytes: int = 2,
) -> bool:
    """Decide whether folding RMSNorm into ``producer -> consumer`` GEMMs beats
    keeping RMSNorm standalone, purely from ``tree`` rates and consumer waves."""
    workers = max(1, tree.workers)
    gen = tree.body("generic")
    gemm = tree.body("gemm")
    # Standalone RMSNorm reads x and w and writes y, plus one grid barrier.
    rms_bytes = (2.0 * rows * width + width) * elem_bytes
    active = min(workers, max(1, rows))
    standalone_s = (
        gen.get("start_s", 0.3e-6)
        + rms_bytes / tree.read_bandwidth(active)
        + tree.barrier_s(workers)
        + tree.sync.interval_skew_s
    )
    # Folding adds a lightweight per-tile epilogue scale across consumer waves
    # (~15% of tile_s per wave) plus producer sum-of-squares reduction.
    cons_waves = sum(ceil(ceil(c / tile_m) / workers) for c in cons_cols)
    fold_wave_s = gemm.get("tile_s", 0.55e-6) * 0.25
    fold_s = cons_waves * fold_wave_s + tree.sync.handoff_s * 0.5
    return fold_s < standalone_s


def should_overlap_qkv_flash(
    tree: DeviceTree,
    qkv: GemmShape,
    flash_rows: int,
) -> bool:
    """Decide whether per-tile ``QKV -> FlashDecode`` counters beat a global
    barrier between QKV and FlashDecode.

    Per-head waiting only overlaps work when QKV runs multiple waves
    (``qkv_tiles > workers``) so early waves complete full KV heads ahead of
    QKV's final wave; for single-wave QKV all tiles finish together and
    per-item counter polling + fences cost more than one grid barrier.
    """
    workers = max(1, tree.workers)
    qkv_tiles = qkv.output_tiles
    return qkv_tiles > workers and (qkv_tiles % workers) != 0 and flash_rows > 0


@dataclass(frozen=True)
class FlashDecodePlan:
    """Hardware- and workload-adaptive schedule for ``FlashDecodeSm90``."""

    tile_n: int
    num_stages: int
    max_splits: int
    full_rows: int
    head_major: bool
    overlap_consumer: bool
    cons_sk: bool
    rot_add: int
    est_s: float
    cons_sk_workers: int = 0


def _select_flash_tile_and_stages(
    tree: DeviceTree,
    *,
    head_dim: int,
    capacity: int,
    avail_smem: int,
    shared_bytes_fn: Callable[[int, int], int],
    full_split: bool,
    active_sms: int,
) -> tuple[int, int]:
    """Select ``(tile_n, num_stages)`` via Little's Law (``3 * share * tma_lat``)
    within ``avail_smem`` — never hardcoding stage caps, yet avoiding excess
    mbarriers beyond pipeline saturation."""
    cand_tiles = (64,) if full_split else ((64, 96, 128) if head_dim <= 128 else (64, 96))
    tma_lat = tree.mechanism().latency_s
    share = tree.read_share(max(1, active_sms))
    rates = tree.body("attention_decode")
    tile_overhead_s = rates.get("item_fixed_s", 1.2e-6) * 0.25
    est_keys = max(64, capacity)

    best: tuple[float, int, int] | None = None
    for tile_n in cand_tiles:
        stage_bytes = 2 * tile_n * head_dim * 2
        # Little's Law pipeline depth: 3x latency-bandwidth product covers
        # TMA in-flight + active MMA + intra-warpgroup K/V overlap without
        # allocating redundant mbarriers that add per-layer init/inval cost.
        littles_law_stages = max(2, ceil(3.0 * share * tma_lat / max(1, stage_bytes)))
        max_useful = min(8, littles_law_stages, max(2, ceil(est_keys / tile_n)))
        fit_stages = 0
        for s in range(max_useful, 1, -1):
            f_sb = ((shared_bytes_fn(head_dim, s) + 1023) // 1024) * 1024
            if s * stage_bytes <= avail_smem - f_sb - 1024:
                fit_stages = s
                break
        if fit_stages < 2:
            continue
        depth_bytes = fit_stages * stage_bytes
        eff_rate = min(share, depth_bytes / max(1e-9, tma_lat))
        n_blocks = est_keys / tile_n + 0.5
        eff_kv_bytes = n_blocks * stage_bytes
        item_s = eff_kv_bytes / max(1.0, eff_rate) + n_blocks * tile_overhead_s
        if best is None or item_s < best[0]:
            best = (item_s, tile_n, fit_stages)

    if best is not None:
        return best[1], best[2]

    f_sb = ((shared_bytes_fn(head_dim, 2) + 1023) // 1024) * 1024
    lent = max(32 * 1024, avail_smem - f_sb - 1024)
    tile_n = max(64, min(224, lent // (4 * head_dim * 2)) // 16 * 16)
    return tile_n, 2


def plan_flash_decode(
    tree: DeviceTree,
    *,
    batch: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    capacity: int,
    avail_smem: int,
    shared_bytes_fn: Callable[[int, int], int],
    cons_gemm: GemmShape | None = None,
    can_overlap_consumer: bool = False,
) -> FlashDecodePlan:
    """Jointly choose ``(tile_n, num_stages, max_splits, full_rows)`` and
    optional ``O-proj`` overlap/Stream-K purely from ``tree`` and workload."""
    workers = max(1, tree.workers)
    rows = batch * kv_heads
    group = max(1, q_heads // max(1, kv_heads))
    rates = tree.body("attention_decode")
    pass_s = rates.get("pass_s", 1.4e-6)
    item_fixed = rates.get("item_fixed_s", 1.2e-6)
    exchange_s = rates.get("exchange_s", 2.2e-6)
    barrier_s = tree.barrier_s(workers) + tree.sync.interval_skew_s

    est_keys = max(1, capacity)
    kv_bytes_per_row = 2.0 * est_keys * head_dim * 2.0
    flops_per_row = 4.0 * group * est_keys * head_dim
    leaf_flops = tree.flops_per_s("bfloat16")

    # Consumer standalone DP vs SK costs (when coupled with O-proj).
    if cons_gemm is not None:
        c_use_sk, c_dp_s, c_sk_s = gemm_dp_vs_stream_k(tree, cons_gemm)
        c_best_s = c_sk_s if c_use_sk else c_dp_s
    else:
        c_use_sk, c_dp_s, c_sk_s, c_best_s = False, 0.0, inf, 0.0

    def _row_time(active: int, tile_n: int, num_stages: int, split_div: int = 1) -> float:
        depth = num_stages * 2.0 * tile_n * head_dim * 2.0
        rate = min(tree.read_share(max(1, active)), depth / max(1e-9, tree.mechanism().latency_s))
        padded_keys = ceil(est_keys / (tile_n * split_div)) * tile_n
        b_item = 2.0 * padded_keys * head_dim * 2.0
        f_item = flops_per_row / split_div
        return item_fixed + max(b_item / max(1.0, rate), f_item / leaf_flops)

    # Case 1: Under-occupied decode (rows < workers) -> full Stream-KV split.
    if rows < workers:
        max_s = min(16, workers // max(1, rows))
        best_plan: FlashDecodePlan | None = None
        for s in range(1, max_s + 1):
            full_split = s > 1
            tn, ns = _select_flash_tile_and_stages(
                tree,
                head_dim=head_dim,
                capacity=capacity,
                avail_smem=avail_smem,
                shared_bytes_fn=shared_bytes_fn,
                full_split=full_split,
                active_sms=min(workers, rows * s),
            )
            if full_split and capacity < 2 * tn:
                continue
            active = min(workers, rows * s)
            t_flash = pass_s + _row_time(active, tn, ns, split_div=s) + (exchange_s if full_split else 0.0)
            tot_s = t_flash + (barrier_s + c_best_s if cons_gemm is not None else 0.0)
            plan = FlashDecodePlan(
                tile_n=tn,
                num_stages=ns,
                max_splits=s,
                full_rows=0,
                head_major=False,
                overlap_consumer=False,
                cons_sk=c_use_sk,
                rot_add=0,
                est_s=tot_s,
            )
            if best_plan is None or plan.est_s < best_plan.est_s:
                best_plan = plan
        assert best_plan is not None
        return best_plan

    # Case 2: Multi-wave decode (rows >= workers).
    tn, ns = _select_flash_tile_and_stages(
        tree,
        head_dim=head_dim,
        capacity=capacity,
        avail_smem=avail_smem,
        shared_bytes_fn=shared_bytes_fn,
        full_split=False,
        active_sms=workers,
    )
    full_waves = rows // workers
    rem = rows % workers
    full_rows_cand = rows - rem
    t_full_waves = pass_s + full_waves * _row_time(workers, tn, ns, split_div=1)

    candidates: list[FlashDecodePlan] = []

    # Candidate A: Unsplit FlashDecode (with or without consumer overlap).
    t_tail_alone = _row_time(rem, tn, ns, split_div=1) if rem > 0 else 0.0
    candidates.append(
        FlashDecodePlan(
            tile_n=tn,
            num_stages=ns,
            max_splits=1,
            full_rows=0,
            head_major=False,
            overlap_consumer=False,
            cons_sk=c_use_sk,
            rot_add=0,
            est_s=t_full_waves + t_tail_alone + (barrier_s + c_best_s if cons_gemm is not None else 0.0),
        )
    )

    if cons_gemm is not None and can_overlap_consumer and rem > 0:
        free_sms = workers - rem
        rot_add = free_sms
        ov_dp_s = _coupled_overlap_makespan(
            tree,
            prod_full_s=t_full_waves,
            prod_tail_sms=rem,
            prod_tail_tile_bytes=kv_bytes_per_row,
            prod_tail_tile_flops=flops_per_row,
            prod_tail_fixed_s=item_fixed,
            cons=cons_gemm,
            cons_sk=False,
        )
        candidates.append(
            FlashDecodePlan(
                tile_n=tn,
                num_stages=ns,
                max_splits=1,
                full_rows=0,
                head_major=True,
                overlap_consumer=True,
                cons_sk=False,
                rot_add=rot_add,
                est_s=ov_dp_s,
            )
        )
        c_tiles = cons_gemm.output_tiles
        if (
            free_sms > c_tiles
            and free_sms > 1
            and cons_gemm.k_tiles >= 2
            and c_tiles * cons_gemm.k_tiles >= free_sms
            and c_tiles % free_sms != 0
        ):
            ov_sk_s = _coupled_overlap_makespan(
                tree,
                prod_full_s=t_full_waves,
                prod_tail_sms=rem,
                prod_tail_tile_bytes=kv_bytes_per_row,
                prod_tail_tile_flops=flops_per_row,
                prod_tail_fixed_s=item_fixed,
                cons=cons_gemm,
                cons_sk=True,
                cons_sk_workers=free_sms,
            )
            candidates.append(
                FlashDecodePlan(
                    tile_n=tn,
                    num_stages=ns,
                    max_splits=1,
                    full_rows=0,
                    head_major=True,
                    overlap_consumer=True,
                    cons_sk=True,
                    rot_add=rot_add,
                    est_s=ov_sk_s,
                    cons_sk_workers=free_sms,
                )
            )

    # Candidate B: Tail-split Stream-KV (no hardcoded rows <= 2*W or rem <= W//4 caps!).
    if rem > 0 and (full_rows_cand % kv_heads == 0) and capacity >= 2 * tn:
        max_ts = min(8, workers // rem)
        for ts in range(2, max_ts + 1):
            tail_active = min(workers, rem * ts)
            t_tail_split = _row_time(tail_active, tn, ns, split_div=ts) + exchange_s
            tot_s = t_full_waves + t_tail_split + (barrier_s + c_best_s if cons_gemm is not None else 0.0)
            candidates.append(
                FlashDecodePlan(
                    tile_n=tn,
                    num_stages=ns,
                    max_splits=ts,
                    full_rows=full_rows_cand,
                    head_major=False,
                    overlap_consumer=False,
                    cons_sk=c_use_sk,
                    rot_add=0,
                    est_s=tot_s,
                )
            )

    return min(candidates, key=lambda p: p.est_s)
