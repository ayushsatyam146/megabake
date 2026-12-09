"""CUDA device-side runtime primitives of the megakernel (CuTe DSL): grid
barriers, events, stall diagnostics, prefetches and bit casts, plus the
launch knobs the CUDA bodies and codegen read when a kernel is generated.

``megabake.runtime`` keeps the hardware-neutral half: ready-buffer layout,
admission, launch helpers and stall-report decoding."""

from __future__ import annotations

import contextlib
import os

import torch

from ...runtime import (
    STALL_GRACE_NS,
    STALL_GRID_BARRIER,
    STALL_WORDS,
)
from .platform import cuda, cute, cutlass, dsl_user_op, llvm

# Weight streaming into shared memory (see codegen._weight_stream_schedule):
# at the grid barrier before a GEMM interval, each CTA loads the weight
# operand of the first K tiles of its first tile in that interval into the
# GEMM's pipeline stages, so the loads overlap the barrier wait and the norms
# folded into the interval. At most this many stages per CTA (the GEMM's
# stage count bounds it); 0 disables streaming.
# Off by default: against the same kernel with the streaming code compiled in
# but never preloading, the preloads changed decode by -0.7% to +1.5% on a
# 60-SM H200 slice (artifacts/step3_2026-10-21). Issuing them blocks warp 0
# once the SM's TMA queue is full, so they overlap little beyond the barrier
# wait.
WEIGHT_STREAM_STAGES = int(os.environ.get("MEGABAKE_WEIGHT_STREAM_STAGES", "0"))


@dsl_user_op
def nanosleep(ns: cutlass.Int32, *, loc=None, ip=None) -> None:
    """Sleep the calling threads for up to ``ns`` nanoseconds while polling."""
    from cutlass._mlir.dialects import nvvm as _nvvm

    _nvvm.nanosleep(ns.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)


@cute.jit
def grid_barrier(ready: cute.Tensor, workers: cutlass.Int32, epoch: cutlass.Int32):
    # One arrival atomic per CTA. The last arrival clears the counter before
    # releasing the epoch flag, so the counter is zero between barriers and no
    # CTA can arrive at the next barrier before the clear. The previous design
    # polled every worker's flag serially from one thread, which cost one
    # acquire round trip per worker (13 us per barrier at 60 workers).
    thread, _, _ = cute.arch.thread_idx()
    cute.arch.sync_threads()
    if thread == 0:
        arrived = cute.arch.atomic_add(
            ready.iterator + workers + 1,
            cutlass.Int32(1),
            sem="acq_rel",
            scope="gpu",
        )
        if arrived == workers - 1:
            cute.arch.atomic_exch(
                ready.iterator + workers + 1,
                cutlass.Int32(0),
                sem="relaxed",
                scope="gpu",
            )
            cute.arch.atomic_exch(
                ready.iterator + workers,
                epoch,
                sem="release",
                scope="gpu",
            )
        else:
            released = False
            while not released:
                seen = cute.arch.atomic_cas(
                    ready.iterator + workers,
                    cmp=epoch,
                    val=epoch,
                    sem="acquire",
                    scope="gpu",
                )
                released = seen == epoch
    cute.arch.sync_threads()


@cute.jit
def trap_if(condition):
    """Trap the kernel when ``condition`` holds on any lane of this warp.

    The warp votes before it branches, so the trap sits behind a warp-uniform
    branch. Behind a per-lane branch, lanes may leave a warp early as far as
    ptxas can tell, and it then serializes every wgmma of the megakernel
    (C7519, "WG.AR in divergent path"). Every lane of the warp must reach the
    call.
    """
    if cute.arch.vote_any_sync(condition):
        llvm.intr_trap()


# --------------------------------------------------------------------------
# Producer warp (X1.1)
#
# Unless MEGABAKE_PRODUCER_WARP=0 (read when the kernel is generated), table
# kernels whose GEMMs fit the page ring launch with one extra warpgroup after
# the body threads; its first warp is the producer. It never takes part in
# CTA-wide synchronization: while such a kernel compiles, every CTA-wide
# barrier (``cute.arch.sync_threads``, CUTLASS's ``agent_sync``, ...) becomes
# ``bar.sync 0, <body threads>`` (``consumer_cta_sync``). The body threads
# release it once the kernel prologue is done through named barrier
# ``PRODUCER_START_BARRIER``.

PRODUCER_START_BARRIER = 7


def producer_warp_enabled() -> bool:
    """On by default (2026-11-09: 11 of 11 decode cells faster, outputs
    bit-identical); MEGABAKE_PRODUCER_WARP=0 turns it off."""
    return os.environ.get("MEGABAKE_PRODUCER_WARP", "1") == "1"


def ring_split_enabled() -> bool:
    """Whether the producer ring also takes split-K GEMMs and 32- or 64-row
    token tiles (step 1); MEGABAKE_RING_SPLIT=0 keeps it to unsplit 16-row
    GEMMs, so a split GEMM takes the producer from the whole kernel."""
    return os.environ.get("MEGABAKE_RING_SPLIT", "1") == "1"


RING_TOKEN_ROWS = (16, 32, 64)


def split_spread_enabled() -> bool:
    """Whether split-K GEMMs spread the fixup over their splits (every split
    sums and stores 1/splits of its tile) instead of a fixed owner summing
    and storing the whole tile; MEGABAKE_SPLIT_SPREAD=0 keeps the owner."""
    return os.environ.get("MEGABAKE_SPLIT_SPREAD", "1") == "1"


def ring_token_rows() -> tuple[int, ...]:
    """The swapAB token tiles (WGMMA N) whose GEMMs can use the ring."""
    return RING_TOKEN_ROWS if ring_split_enabled() else (16,)


def producer_ring_pages() -> int:
    """Weight pages (8 KiB of A plus a B slot of the token rows each) of
    the producer's ring at most; MEGABAKE_RING_PAGES (default 20), even. Codegen fits it
    to the shared memory left next to the other bodies."""
    pages = int(os.environ.get("MEGABAKE_RING_PAGES", "20"))
    return pages + pages % 2


def ring_pages_forced() -> bool:
    """Whether MEGABAKE_RING_PAGES fixes the ring size (an experiment knob);
    otherwise the staging planner sizes it from the plan and the device."""
    return "MEGABAKE_RING_PAGES" in os.environ


def attention_staged_enabled() -> bool:
    """Whether long-context decode attention stages its key and value rows
    through shared memory with ``cp.async`` (default on; read when the body
    is generated). MEGABAKE_ATTENTION_STAGED=0 keeps register loads."""
    return os.environ.get("MEGABAKE_ATTENTION_STAGED", "1") == "1"


@contextlib.contextmanager
def consumer_cta_sync(threads: int):
    """While active, an argument-less barrier (a CTA-wide sync) is emitted as
    barrier 0 over the first ``threads`` threads only."""
    from cutlass.cute.arch import nvvm_wrappers

    nvvm = nvvm_wrappers.nvvm
    original = nvvm.barrier

    def barrier(*args, barrier_id=None, number_of_threads=None, loc=None, ip=None, **kwargs):
        if not args and barrier_id is None and number_of_threads is None:
            barrier_id = cutlass.Int32(0).ir_value(loc=loc, ip=ip)
            number_of_threads = cutlass.Int32(threads).ir_value(loc=loc, ip=ip)
        return original(
            *args, barrier_id=barrier_id, number_of_threads=number_of_threads, loc=loc, ip=ip, **kwargs
        )

    shadowed = "barrier" in vars(nvvm)
    nvvm.barrier = barrier
    try:
        yield
    finally:
        if shadowed:
            nvvm.barrier = original
        else:
            del nvvm.barrier


# --------------------------------------------------------------------------
# Stall diagnostics (X0.3); the record layout and decoding are in
# ``megabake.runtime``.


@cute.jit
def stall_base_from_counters(counters: cute.Tensor) -> cutlass.Int64:
    low = counters[0].to(cutlass.Int64) & cutlass.Int64(0xFFFFFFFF)
    high = counters[1].to(cutlass.Int64)
    return low | (high << 32)


@cute.jit
def publish_stall_base(counters: cute.Tensor, stall_base: cutlass.Int64):
    """Thread 0 of block 0, before the first barrier: put the stall region's
    address where bodies can find it."""
    counters[0] = (stall_base & cutlass.Int64(0xFFFFFFFF)).to(cutlass.Int32)
    counters[1] = (stall_base >> 32).to(cutlass.Int32)


@cute.jit
def stall_report(
    stall_base: cutlass.Int64,
    call: cutlass.Int32,
    kind: cutlass.Constexpr,
    phase: cutlass.Int32,
    counter: cutlass.Int64,
    target: cutlass.Int32,
    observed: cutlass.Int32,
):
    """Called by every lane of one warp of a stuck CTA: record, wait, trap."""
    _, _, block = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    now = cute.arch.globaltimer()
    if lane == 0:
        record = cute.make_ptr(
            cutlass.Int64,
            stall_base + block.to(cutlass.Int64) * (STALL_WORDS * 8),
            cute.AddressSpace.gmem,
            assumed_align=8,
        )
        cute.arch.store(record + 1, call.to(cutlass.Int64), scope="sys", sem="relaxed")
        cute.arch.store(record + 2, cutlass.Int64(kind), scope="sys", sem="relaxed")
        cute.arch.store(record + 3, phase.to(cutlass.Int64), scope="sys", sem="relaxed")
        cute.arch.store(record + 4, counter, scope="sys", sem="relaxed")
        cute.arch.store(record + 5, target.to(cutlass.Int64), scope="sys", sem="relaxed")
        cute.arch.store(record + 6, observed.to(cutlass.Int64), scope="sys", sem="relaxed")
        cute.arch.store(record + 7, now, scope="sys", sem="relaxed")
        cute.arch.store(record, cutlass.Int64(1), scope="sys", sem="release")
        cute.arch.fence_acq_rel_sys()
    # Grace period: the other stuck CTAs reach their own timeouts and report.
    waiting = cute.arch.vote_any_sync(cute.arch.globaltimer() - now < cutlass.Int64(STALL_GRACE_NS))
    while waiting:
        waiting = cute.arch.vote_any_sync(
            cute.arch.globaltimer() - now < cutlass.Int64(STALL_GRACE_NS)
        )
    trap_if(True)


@cute.jit
def poll_at_least(
    address,
    target: cutlass.Int32,
    stall_base: cutlass.Int64,
    call: cutlass.Int32,
    kind: cutlass.Constexpr,
    phase: cutlass.Int32,
    counter: cutlass.Int64,
    timeout_ns: cutlass.Constexpr,
):
    """Acquire-poll an Int32 counter until it reaches ``target``. Every lane of
    the calling warp polls, and the loop and the trap are warp-uniform (C7519:
    a spin or trap behind a per-lane branch serializes every wgmma)."""
    seen = cute.arch.load(address, cutlass.Int32, sem="acquire", scope="gpu")
    unmet = cute.arch.vote_any_sync(seen < target)
    if unmet:
        iters = cutlass.Int32(0)
        start = cutlass.Int64(0)
        waiting = unmet
        while waiting:
            seen = cute.arch.load(address, cutlass.Int32, sem="acquire", scope="gpu")
            unmet = cute.arch.vote_any_sync(seen < target)
            iters = iters + cutlass.Int32(1)
            in_time = cutlass.Boolean(True)
            if iters == cutlass.Int32(128):
                start = cute.arch.globaltimer()
            elif iters > cutlass.Int32(128):
                if (iters & cutlass.Int32(127)) == cutlass.Int32(0):
                    in_time = cute.arch.vote_all_sync(
                        cute.arch.globaltimer() - start <= cutlass.Int64(timeout_ns)
                    )
            waiting = unmet & in_time
        # Still unmet after the loop: it ended on the timeout.
        if unmet:
            stall_report(stall_base, call, kind, phase, counter, target, seen)


@cute.jit
def checked_mbarrier_wait(
    bar,
    parity,
    stall_base: cutlass.Int64,
    kind: cutlass.Constexpr,
    page,
    timeout_ns: cutlass.Constexpr,
):
    """``cute.arch.mbarrier_wait`` for a whole warp, reporting a stall past
    ``timeout_ns`` (0: a plain wait). The fast path is one try_wait and one
    vote; the loop and the trap are warp-uniform."""
    if cutlass.const_expr(timeout_ns <= 0):
        cute.arch.mbarrier_wait(bar, parity)
    else:
        unmet = cute.arch.vote_any_sync(cute.arch.mbarrier_try_wait(bar, parity) == False)  # noqa: E712
        if unmet:
            start = cute.arch.globaltimer()
            waiting = unmet
            while waiting:
                unmet = cute.arch.vote_any_sync(
                    cute.arch.mbarrier_try_wait(bar, parity) == False  # noqa: E712
                )
                in_time = cute.arch.vote_all_sync(
                    cute.arch.globaltimer() - start <= cutlass.Int64(timeout_ns)
                )
                waiting = unmet & in_time
            if unmet:
                stall_report(
                    stall_base,
                    cutlass.Int32(-1),
                    kind,
                    cutlass.Int32(-1),
                    cutlass.Int32(page).to(cutlass.Int64),
                    cutlass.Int32(parity),
                    cutlass.Int32(-1),
                )


@cute.jit
def counting_grid_barrier(ready: cute.Tensor, workers: cutlass.Int32, ordinal: cutlass.Int32):
    """Grid barrier on an arrival counter that only grows.

    Barrier ``ordinal`` (counted densely from the last ready reset) completes
    once the counter reaches ``(ordinal + 1) * workers``. Each CTA arrives
    with one release reduction and polls with acquire loads, so the last
    arrival is itself the release: one memory round trip on the critical
    path instead of an arrival, a counter reset, and a flag release. The
    caller keeps ``(ordinal + 1) * workers`` within int32 and resets the
    ready buffer before it would wrap.
    """
    counting_grid_arrive(ready, workers)
    counting_grid_wait(ready, workers, ordinal)


@cute.jit
def counting_grid_arrive(ready: cute.Tensor, workers: cutlass.Int32):
    """The arrival half of ``counting_grid_barrier``: once every thread of
    the CTA is done, thread 0 arrives. The CTA may issue work that does not
    depend on other CTAs (weight loads) before ``counting_grid_wait``."""
    thread, _, _ = cute.arch.thread_idx()
    cute.arch.sync_threads()
    if thread == 0:
        counter = ready.iterator + workers + 1
        cute.arch.red(counter, cutlass.Int32(1), op="add", dtype="s32", sem="release", scope="gpu")


@cute.jit
def stamped_grid_arrive(
    ready: cute.Tensor,
    workers: cutlass.Int32,
    row: cutlass.Int32,
    synced_slot: cutlass.Int32,
    arrived_slot: cutlass.Int32,
):
    """``counting_grid_arrive`` for the CTA timer build (MEGABAKE_PHASE_TIMER=cta):
    thread 0 also reads the global timer once the CTA has synchronized and
    once its arrival reduction has issued, and stores both into its timer
    row after the reduction. The release compiles to MEMBAR.ALL.GPU before
    the reduction, so the second stamp includes the wait for this CTA's
    earlier memory operations. The CTA fence orders the first read after the
    sync's release (see codegen._cta_timer_stamp)."""
    thread, _, _ = cute.arch.thread_idx()
    cute.arch.sync_threads()
    if thread == 0:
        cute.arch.fence_acq_rel_cta()
        synced = cute.arch.globaltimer_lo()
        counter = ready.iterator + workers + 1
        cute.arch.red(counter, cutlass.Int32(1), op="add", dtype="s32", sem="release", scope="gpu")
        arrived = cute.arch.globaltimer_lo()
        ready[row + synced_slot] = synced
        ready[row + arrived_slot] = arrived


@cute.jit
def counting_grid_wait(ready: cute.Tensor, workers: cutlass.Int32, ordinal: cutlass.Int32):
    """The waiting half of ``counting_grid_barrier``."""
    thread, _, _ = cute.arch.thread_idx()
    if thread == 0:
        counter = ready.iterator + workers + 1
        target = (ordinal + cutlass.Int32(1)) * workers
        seen = cute.arch.load(counter, cutlass.Int32, sem="acquire", scope="gpu")
        while seen < target:
            seen = cute.arch.load(counter, cutlass.Int32, sem="acquire", scope="gpu")
    cute.arch.sync_threads()


@cute.jit
def checked_grid_barrier(
    ready: cute.Tensor,
    workers: cutlass.Int32,
    ordinal: cutlass.Int32,
    stall_base: cutlass.Int64,
    call: cutlass.Int32,
    phase: cutlass.Int32,
    timeout_ns: cutlass.Constexpr,
    arrive: cutlass.Boolean = True,
):
    """``counting_grid_barrier`` whose wait reports a stall (X0.3).
    ``arrive=False`` skips this CTA's arrival (the injection test only); it
    must be the same on every thread of the CTA."""
    if arrive:
        counting_grid_arrive(ready, workers)
    else:
        cute.arch.sync_threads()
    checked_grid_wait(ready, workers, ordinal, stall_base, call, phase, timeout_ns)


@cute.jit
def checked_grid_wait(
    ready: cute.Tensor,
    workers: cutlass.Int32,
    ordinal: cutlass.Int32,
    stall_base: cutlass.Int64,
    call: cutlass.Int32,
    phase: cutlass.Int32,
    timeout_ns: cutlass.Constexpr,
):
    """``counting_grid_wait`` with stall diagnostics: warp 0 polls on every
    lane. The report's counter is the barrier ordinal."""
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if warp == 0:
        poll_at_least(
            ready.iterator + workers + 1,
            (ordinal + cutlass.Int32(1)) * workers,
            stall_base,
            call,
            STALL_GRID_BARRIER,
            phase,
            ordinal.to(cutlass.Int64),
            timeout_ns,
        )
    cute.arch.sync_threads()


@cute.jit
def prefetch_l1(pointer):
    """Prefetch the line holding a global ``pointer`` into L1."""
    cute.arch.prefetch(pointer.llvm_ptr, cache_level="L1")


@dsl_user_op
def f32_to_bits(value, *, loc=None, ip=None):
    """The IEEE-754 bits of Float32 ``value`` as an Int32 (a bitcast, not a
    conversion): argmax orders values through their integer bits."""
    from .platform import ir

    bits = llvm.bitcast(
        ir.IntegerType.get_signless(32), cutlass.Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    return cutlass.Int32(bits)


@dsl_user_op
def bits_to_f32(bits, *, loc=None, ip=None):
    """The Float32 whose IEEE-754 bits are Int32 ``bits`` (a bitcast, the
    inverse of ``f32_to_bits``): split argmax parks 32-bit key halves in
    Float32 phase scratch without changing a bit."""
    from .platform import ir

    value = llvm.bitcast(
        ir.F32Type.get(), cutlass.Int32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    return cutlass.Float32(value)


@cute.jit
def prefetch_tensormap(address: cutlass.Int64):
    """Prefetch the TMA descriptor at a global ``address``, so a later TMA
    copy does not fetch it on its critical path."""
    pointer = cute.make_ptr(cutlass.Int8, address, cute.AddressSpace.generic, assumed_align=64)
    cute.arch.prefetch(pointer.llvm_ptr, tensormap=True)


@cute.jit
def cooperative_worker_loop(
    ready: cute.Tensor,
    workers: cutlass.Int32,
    epoch_base: cutlass.Int32,
    phases: cutlass.Constexpr,
):
    for phase_index, run_phase, drain, publish in phases:
        run_phase(phase_index)
        drain()
        publish(epoch_base)


@cute.jit
def cooperative_event_worker_loop(
    events: cute.Tensor,
    workers: cutlass.Int32,
    epoch: cutlass.Int32,
    phases: cutlass.Constexpr,
):
    for phase_index, wait, run, publish in phases:
        wait(epoch)
        run(phase_index)
        publish()


@cute.jit
def publish_event(
    events: cute.Tensor,
    event_id: cutlass.Int32,
):
    """Publish one producer CTA after the caller has drained async body work."""
    cute.arch.sync_threads()
    thread, _, _ = cute.arch.thread_idx()
    if thread == 0:
        cute.arch.atomic_add(
            events.iterator + event_id,
            1,
            sem="release",
            scope="gpu",
        )
    cute.arch.sync_threads()


@cute.jit
def wait_for_event(
    events: cute.Tensor,
    event_id: cutlass.Int32,
    trigger_count: cutlass.Int32,
    epoch: cutlass.Int32,
):
    thread, _, _ = cute.arch.thread_idx()
    cute.arch.sync_threads()
    if thread == 0:
        target = (epoch + 1) * trigger_count
        count = 0
        while count < target:
            count = cute.arch.atomic_cas(
                events.iterator + event_id,
                cmp=target,
                val=target,
                sem="acquire",
                scope="gpu",
            )
    cute.arch.sync_threads()


# --------------------------------------------------------------------------
# Host-side device queries (the CUDA driver API)


def architecture_number(architecture: str) -> str:
    """``sm90a`` -> ``90``."""
    return architecture.removeprefix("sm").removesuffix("a")


def cooperative_launch_supported() -> bool:
    device = cuda.cuDeviceGet(torch.cuda.current_device())[1]
    status, supported = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,
        device,
    )
    return int(status) == 0 and int(supported) == 1


def stream_is_capturing(stream: torch.cuda.Stream) -> bool:
    status, capture = cuda.cuStreamIsCapturing(cuda.CUstream(stream.cuda_stream))
    return int(status) == 0 and int(capture) == int(
        cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
    )
