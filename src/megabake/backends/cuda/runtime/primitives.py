"""Unified CUDA device-side runtime primitives (CuTe DSL + inline PTX),
warp-level tensor-core building blocks, GMEM TMA descriptor table helpers,
and cooperative ``@cute.jit`` body formatting/embedding.
"""

from __future__ import annotations

import torch

from ..config import attention_staged_enabled, counted_gemv_enabled
from ..platform import (
    TensorMapManager,
    TensorMapUpdateMode,
    cuda,
    cute,
    cutlass,
    dsl_user_op,
    ir,
    llvm,
)
from .state import (
    STALL_GRACE_NS,
    STALL_GRID_BARRIER,
    STALL_WORDS,
)

# --------------------------------------------------------------------------
# Cooperative @cute.jit body formatting & embedding

CUTLASS_TYPES: dict[str, str] = {
    "torch.bool": "cutlass.Boolean",
    "torch.uint8": "cutlass.UInt8",
    "torch.int8": "cutlass.Int8",
    "torch.int16": "cutlass.Int16",
    "torch.int32": "cutlass.Int32",
    "torch.int64": "cutlass.Int64",
    "torch.float16": "cutlass.Float16",
    "torch.bfloat16": "cutlass.BFloat16",
    "torch.float32": "cutlass.Float32",
    "torch.float64": "cutlass.Float64",
}


def format_jit_body(
    body: str,
    *,
    binding_type: str | None = None,
    symbol: str = "run",
) -> str:
    """Wrap cooperative device body statements in the canonical ``@cute.jit`` header."""
    tb = f"tensor_bindings: tuple[{binding_type}]" if binding_type else "tensor_bindings"
    return (
        "@cute.jit\n"
        f"def {symbol}(\n"
        "    block: cutlass.Int32,\n"
        "    thread: cutlass.Int32,\n"
        "    workers: cutlass.Int32,\n"
        f"    {tb},\n"
        "    scratch,\n"
        "    epilogue,\n"
        "):\n"
        f"{body}"
    )


# --------------------------------------------------------------------------
# Persistent-CTA table-launch control-flow helpers (@cute.jit)


@cute.jit
def publish_dynamic_ring(
    block: cutlass.Int32,
    thread: cutlass.Int32,
    workers: cutlass.Int32,
    call: cutlass.Int32,
    addresses: cute.Tensor,
    dynamic_addresses: cutlass.Int64,
    dynamic_slot_table: cute.Tensor,
    phase_counters: cute.Tensor,
    body_threads: cutlass.Constexpr,
    num_dynamic_slots: cutlass.Constexpr,
    ring_size: cutlass.Constexpr,
    cache_descriptors: cutlass.Constexpr,
    tma_dynamic_count: cutlass.Constexpr,
    tma_flash_dynamic_count: cutlass.Constexpr,
    use_gemm_only_rebuild: cutlass.Constexpr,
    valid_slot: cutlass.Constexpr,
    rebuild_slot: cutlass.Constexpr,
    gemm_rebuild_slot: cutlass.Constexpr,
):
    """Publish this call's dynamic boundary addresses and set TMA rebuild flags."""
    ring_words = num_dynamic_slots + 1
    dynamic_ctas = max(1, -(-num_dynamic_slots // body_threads))
    if block < cutlass.Int32(dynamic_ctas):
        dynamic = cute.make_tensor(
            cute.make_ptr(
                cutlass.Int64,
                dynamic_addresses + cutlass.Int64(call % ring_size) * (ring_words * 8),
                cute.AddressSpace.gmem,
                assumed_align=8,
            ),
            cute.make_layout(ring_words),
        )
        if block == cutlass.Int32(0):
            trap_if(
                (dynamic[0] != cutlass.Int64(call)) & (dynamic[0] != cutlass.Int64(-1))
            )
            if cutlass.const_expr(cache_descriptors):
                if thread == cutlass.Int32(0):
                    if phase_counters[valid_slot] == cutlass.Int32(0):
                        phase_counters[rebuild_slot] = cutlass.Int32(1)
        if cutlass.const_expr(num_dynamic_slots > 0 and cache_descriptors):
            track_full = not use_gemm_only_rebuild or tma_flash_dynamic_count > 0
            tma_full_changed = cutlass.Int32(0)
            tma_gemm_changed = cutlass.Int32(0)
            for position in cutlass.range(
                block * body_threads + thread,
                num_dynamic_slots,
                workers * body_threads,
                unroll=1,
            ):
                dyn_slot = dynamic_slot_table[position]
                dyn_addr = dynamic[position + 1]
                if cutlass.const_expr(use_gemm_only_rebuild):
                    if cutlass.const_expr(tma_flash_dynamic_count > 0):
                        if position < cutlass.Int32(tma_flash_dynamic_count):
                            if addresses[dyn_slot] != dyn_addr:
                                tma_full_changed = cutlass.Int32(1)
                        elif position < cutlass.Int32(tma_dynamic_count):
                            if addresses[dyn_slot] != dyn_addr:
                                tma_gemm_changed = cutlass.Int32(1)
                    else:
                        if position < cutlass.Int32(tma_dynamic_count):
                            if addresses[dyn_slot] != dyn_addr:
                                tma_gemm_changed = cutlass.Int32(1)
                elif cutlass.const_expr(tma_dynamic_count > 0):
                    if position < cutlass.Int32(tma_dynamic_count):
                        if addresses[dyn_slot] != dyn_addr:
                            tma_full_changed = cutlass.Int32(1)
                addresses[dyn_slot] = dyn_addr
            if cutlass.const_expr(tma_dynamic_count > 0 and track_full):
                if cute.arch.vote_any_sync(tma_full_changed != cutlass.Int32(0)):
                    if (thread % 32) == cutlass.Int32(0):
                        phase_counters[rebuild_slot] = cutlass.Int32(1)
            if cutlass.const_expr(use_gemm_only_rebuild):
                if cute.arch.vote_any_sync(tma_gemm_changed != cutlass.Int32(0)):
                    if (thread % 32) == cutlass.Int32(0):
                        phase_counters[gemm_rebuild_slot] = cutlass.Int32(1)
        elif cutlass.const_expr(num_dynamic_slots > 0):
            for position in cutlass.range(
                block * body_threads + thread,
                num_dynamic_slots,
                workers * body_threads,
                unroll=1,
            ):
                addresses[dynamic_slot_table[position]] = dynamic[position + 1]


@cute.jit
def phase_worker_assignment(
    block: cutlass.Int32,
    workers: cutlass.Int32,
    rotation: cutlass.Int32,
    units: cutlass.Int32,
    stride: cutlass.Int32,
    cap: cutlass.Int32,
    has_worker_cap: cutlass.Constexpr,
):
    """Map physical ``block`` to logical ``(rotated, active_workers)`` for one phase."""
    rotated = (block + workers - rotation) % workers
    active_workers = workers
    if cutlass.const_expr(has_worker_cap):
        if cap > cutlass.Int32(0):
            active_workers = cap
            if rotated >= cap:
                rotated = units
    if stride > cutlass.Int32(1):
        rotated = units
        if block >= rotation:
            shifted = block - rotation
            strided = shifted // stride
            if (shifted % stride) == cutlass.Int32(0):
                if strided < units:
                    rotated = strided
        active_workers = workers
    if rotation < cutlass.Int32(0):
        rotated = cutlass.Int32(0)
        active_workers = cutlass.Int32(1)
    return rotated, active_workers


@cute.jit
def turnstile_signal(
    thread: cutlass.Int32,
    rotated: cutlass.Int32,
    units: cutlass.Int32,
    workers: cutlass.Int32,
    call: cutlass.Int32,
    ts_sig: cutlass.Int32,
    phase_counters: cute.Tensor,
    arrived_slot: cutlass.Constexpr,
    epoch_slot: cutlass.Constexpr,
    ts_count: cutlass.Constexpr,
):
    """Active-CTA L0 turnstile arrival & monotonic epoch publish."""
    cute.arch.sync_threads()
    if thread == cutlass.Int32(0):
        my_rows = (units - rotated + workers - cutlass.Int32(1)) // workers
        ts_slot = cutlass.Int32(arrived_slot) + ts_sig - cutlass.Int32(1)
        arr = cute.arch.atomic_add(
            phase_counters.iterator + ts_slot, my_rows, sem="acq_rel", scope="gpu"
        )
        if arr + my_rows == units:
            cute.arch.atomic_exch(
                phase_counters.iterator + ts_slot,
                cutlass.Int32(0),
                sem="relaxed",
                scope="gpu",
            )
            cute.arch.atomic_exch(
                phase_counters.iterator + epoch_slot,
                call * cutlass.Int32(ts_count) + ts_sig,
                sem="release",
                scope="gpu",
            )


@cute.jit
def turnstile_wait_epoch(
    thread: cutlass.Int32,
    phase_counters: cute.Tensor,
    epoch_slot: cutlass.Constexpr,
    target_epoch: cutlass.Int32,
):
    """Block-wide acquire spin-wait until turnstile epoch reaches ``target_epoch``."""
    if target_epoch != cutlass.Int32(0):
        if thread == cutlass.Int32(0):
            while (
                cute.arch.load(
                    phase_counters.iterator + cutlass.Int32(epoch_slot),
                    cutlass.Int32,
                    sem="acquire",
                    scope="gpu",
                )
                < target_epoch
            ):
                pass
        cute.arch.sync_threads()


# --------------------------------------------------------------------------
# Shared GMEM TMA tensormap descriptor table helpers (SM90 & SM100)

TENSORMAP_BYTES = 128
TENSORMAP_INT64_STRIDE = TENSORMAP_BYTES // 8
DESCRIPTORS_PER_GEMM = 4

# Shared persistent-mbarrier header capacity (mbar[112] + flag[32] = 1024 B).
PERSISTENT_MAX_MBARRIERS = 112
PERSISTENT_MAX_FLAGS = 32


def make_tensormap_manager():
    """Return a GMEM 128-byte CUTLASS ``TensorMapManager``."""
    return TensorMapManager(TensorMapUpdateMode.GMEM, TENSORMAP_BYTES)


def table_descriptor(descriptors, row, slot, address_space=cute.AddressSpace.generic):
    """Generic or GMEM tensormap pointer for ``(row, slot)`` in a 4-slot table."""
    return make_tensormap_manager().get_tensormap_ptr(
        descriptors.iterator + (row * DESCRIPTORS_PER_GEMM + slot) * TENSORMAP_INT64_STRIDE,
        address_space,
    )


def table_descriptors(descriptors, row):
    """Generic tensormap pointers ``(slot0, slot1, slot2, slot3)`` for ``row``."""
    return tuple(
        table_descriptor(descriptors, row, slot, cute.AddressSpace.generic)
        for slot in range(DESCRIPTORS_PER_GEMM)
    )


# --------------------------------------------------------------------------
# Warp-level tensor-core building blocks in pure CuTe DSL (sm80-sm121)


@cute.jit
def cp_async_16(
    shared_address: cutlass.Int32,
    global_address: cutlass.Int64,
    valid: cutlass.Boolean,
    element: cutlass.Constexpr,
):
    """16 bytes from ``global_address`` to ``shared_address`` with
    ``cp.async`` (cache mode GLOBAL). Predicated off lowers to ``src-size = 0``,
    zero-filling the 16 bytes asynchronously."""
    destination = cute.make_tensor(
        cute.make_ptr(element, shared_address, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout(((8, 1), 1)),
    )
    source = cute.make_tensor(
        cute.make_ptr(element, global_address, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout(((8, 1), 1)),
    )
    predicate = cute.make_rmem_tensor(cute.make_layout((1, 1)), cutlass.Boolean)
    predicate[0] = valid
    atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
        element,
        num_bits_per_copy=128,
    )
    cute.copy(atom, source, destination, pred=predicate)


def a_fragment(element):
    """A register fragment for one lane's 8 A (or ldmatrix) elements."""
    return cute.make_rmem_tensor(cute.make_layout((8, 1, 1)), element)


def b_fragment(element):
    """A register fragment for one lane's 4 B elements."""
    return cute.make_rmem_tensor(cute.make_layout((4, 1, 1)), element)


def accumulator_fragment():
    """One lane's 4 FP32 accumulators, zeroed."""
    fragment = cute.make_rmem_tensor(cute.make_layout((4, 1, 1)), cutlass.Float32)
    fragment.fill(0.0)
    return fragment


@cute.jit
def ldmatrix_x4(
    fragment: cute.Tensor,
    shared_address: cutlass.Int32,
    transpose: cutlass.Constexpr,
    element: cutlass.Constexpr,
):
    """``ldmatrix.sync.aligned.m8n8.x4`` (``.trans`` when ``transpose``) of
    the 16-byte row at ``shared_address`` into ``fragment`` (8 elements)."""
    atom = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(transpose, 4), element)
    source = cute.make_tensor(
        cute.make_ptr(element, shared_address, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout(8),
    )
    cute.copy(atom, source, cute.make_tensor(fragment.iterator, cute.make_layout(8)))


@cute.jit
def mma_16816(
    accumulator: cute.Tensor, a: cute.Tensor, b: cute.Tensor, element: cutlass.Constexpr
):
    """``accumulator += A @ B`` with one ``mma.sync.m16n8k16`` (FP32
    accumulate, BF16 or FP16 operands)."""
    atom = cute.make_mma_atom(cute.nvgpu.warp.MmaF16BF16Op(element, cutlass.Float32, (16, 8, 16)))
    cute.gemm(atom, accumulator, a, b, accumulator)


# --------------------------------------------------------------------------
# Split-K / Split-KV arrival, warp-uniform spin waits, and traps


@cute.jit
def split_arrive_is_last(
    counters: cute.Tensor,
    counter_index: cutlass.Int32,
    expected_splits: cutlass.Int32,
    flag_smem: cute.Tensor,
    flag_index: cutlass.Int32 = 0,
    use_warp_sync: cutlass.Constexpr = False,
    fence_gpu: cutlass.Constexpr = True,
) -> cutlass.Boolean:
    """Arrive on a Split-K / Split-KV merge counter and return True on the
    last CTA of ``expected_splits`` to arrive (broadcast via ``flag_smem``)."""
    tidx, _, _ = cute.arch.thread_idx()
    if cutlass.const_expr(fence_gpu):
        cute.arch.fence_acq_rel_gpu()
    if cutlass.const_expr(use_warp_sync):
        cute.arch.sync_warp()
    else:
        cute.arch.sync_threads()
    flag_cell = cute.make_tensor(
        cute.recast_ptr(flag_smem.iterator + flag_index, dtype=cutlass.Int32),
        cute.make_layout(1),
    )
    if tidx == cutlass.Int32(0):
        arrived = cute.arch.atomic_add(
            counters.iterator + counter_index,
            cutlass.Int32(1),
            sem="acq_rel",
            scope="gpu",
        )
        flag_cell[0] = (
            cutlass.Int32(1)
            if arrived == expected_splits - cutlass.Int32(1)
            else cutlass.Int32(0)
        )
    if cutlass.const_expr(use_warp_sync):
        cute.arch.sync_warp()
    else:
        cute.arch.sync_threads()
    is_last = flag_cell[0] != cutlass.Int32(0)
    if cutlass.const_expr(fence_gpu):
        if is_last:
            cute.arch.fence_acq_rel_gpu()
    return is_last


@cute.jit
def split_reset_counter(
    counters: cute.Tensor,
    counter_index: cutlass.Int32,
):
    """Reset a Split-K / Split-KV merge counter from thread 0 after the final merge."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == cutlass.Int32(0):
        cute.arch.atomic_exch(
            counters.iterator + counter_index,
            cutlass.Int32(0),
            sem="relaxed",
            scope="gpu",
        )


@cute.jit
def warp_wait_at_least(ptr, target: cutlass.Int32):
    """Warp-uniform acquire spin-wait on ``*ptr >= target``.

    Only lane 0 loads ``ptr`` (avoiding L2 cache-line thrashing), while all 32
    lanes evaluate the ``while`` condition via ``vote_any_sync`` so ptxas never
    flags divergent-path WGMMA serialization (C7519) and already-ready waits
    exit without entering the loop body.
    """
    lane = cute.arch.lane_idx()
    waiting = cutlass.Boolean(False)
    if lane == cutlass.Int32(0):
        waiting = cute.arch.load(ptr, cutlass.Int32, sem="acquire", scope="gpu") < target
    while cute.arch.vote_any_sync(waiting):
        if lane == cutlass.Int32(0):
            waiting = cute.arch.load(ptr, cutlass.Int32, sem="acquire", scope="gpu") < target


@cute.jit
def warp_wait_equal_and_reset(ptr, target: cutlass.Int32):
    """Warp-uniform acquire spin-wait on ``*ptr == target``, then lane 0 resets ``*ptr = 0``."""
    lane = cute.arch.lane_idx()
    waiting = cutlass.Boolean(False)
    if lane == cutlass.Int32(0):
        waiting = cute.arch.load(ptr, cutlass.Int32, sem="acquire", scope="gpu") != target
    while cute.arch.vote_any_sync(waiting):
        if lane == cutlass.Int32(0):
            waiting = cute.arch.load(ptr, cutlass.Int32, sem="acquire", scope="gpu") != target
    if lane == cutlass.Int32(0):
        cute.arch.store(ptr, cutlass.Int32(0), sem="relaxed", scope="gpu")


@cute.jit
def trap_if(condition):
    """Trap the kernel when ``condition`` holds on any lane of this warp.

    The warp votes before branching so the trap sits behind a warp-uniform
    branch (preventing ptxas C7519 WGMMA serialization).
    """
    if cute.arch.vote_any_sync(condition):
        llvm.intr_trap()


# --------------------------------------------------------------------------
# Stall diagnostics (device half; record layout & decoding are in state.py)


@cute.jit
def stall_base_from_counters(counters: cute.Tensor) -> cutlass.Int64:
    low = counters[0].to(cutlass.Int64) & cutlass.Int64(0xFFFFFFFF)
    high = counters[1].to(cutlass.Int64)
    return low | (high << 32)


@cute.jit
def publish_stall_base(counters: cute.Tensor, stall_base: cutlass.Int64):
    """Thread 0 of block 0, before the first barrier: publish stall region address."""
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
    """Acquire-poll an Int32 counter until it reaches ``target`` (warp-uniform)."""
    seen = cute.arch.load(address, cutlass.Int32, sem="acquire", scope="gpu")
    unmet = cute.arch.vote_any_sync(seen < target)
    if unmet:
        start = cute.arch.globaltimer()
        waiting = unmet
        while waiting:
            seen = cute.arch.load(address, cutlass.Int32, sem="acquire", scope="gpu")
            unmet = cute.arch.vote_any_sync(seen < target)
            in_time = cute.arch.vote_all_sync(
                cute.arch.globaltimer() - start <= cutlass.Int64(timeout_ns)
            )
            waiting = unmet & in_time
        if unmet:
            stall_report(stall_base, call, kind, phase, counter, target, seen)


# --------------------------------------------------------------------------
# Cooperative grid barriers


@cute.jit
def counting_grid_barrier(ready: cute.Tensor, workers: cutlass.Int32, ordinal: cutlass.Int32):
    """Grid barrier on a monotonically growing arrival counter."""
    counting_grid_arrive(ready, workers)
    counting_grid_wait(ready, workers, ordinal)


@cute.jit
def counting_grid_arrive(ready: cute.Tensor, workers: cutlass.Int32):
    """The arrival half of ``counting_grid_barrier``."""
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
    """``counting_grid_arrive`` for the CTA timer build (``MEGABAKE_PHASE_TIMER=cta``)."""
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
    """``counting_grid_barrier`` whose wait reports a stall on timeout."""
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
    """``counting_grid_wait`` with stall diagnostics: warp 0 polls on every lane."""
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
def checked_counter_barrier(
    counters: cute.Tensor,
    bar_slot: cutlass.Constexpr,
    target: cutlass.Int32,
    stall_base: cutlass.Int64,
    call: cutlass.Int32,
    timeout_ns: cutlass.Constexpr,
):
    """Grid barrier on a dedicated Int32 arrival counter inside ``counters``,
    independent of ``ready``'s dense barrier ordinals."""
    thread, _, _ = cute.arch.thread_idx()
    cute.arch.sync_threads()
    if thread == 0:
        cute.arch.red(
            counters.iterator + bar_slot,
            cutlass.Int32(1),
            op="add",
            dtype="s32",
            sem="release",
            scope="gpu",
        )
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    if cutlass.const_expr(timeout_ns > 0):
        if warp == 0:
            poll_at_least(
                counters.iterator + bar_slot,
                target,
                stall_base,
                call,
                STALL_GRID_BARRIER,
                cutlass.Int32(-1),
                cutlass.Int64(-1),
                timeout_ns,
            )
    else:
        if thread == 0:
            seen = cute.arch.load(
                counters.iterator + bar_slot, cutlass.Int32, sem="acquire", scope="gpu"
            )
            while seen < target:
                seen = cute.arch.load(
                    counters.iterator + bar_slot, cutlass.Int32, sem="acquire", scope="gpu"
                )
    cute.arch.sync_threads()


# --------------------------------------------------------------------------
# Prefetches, bitcasts, exact rounding, and fragment packing


@cute.jit
def prefetch_l1(pointer):
    """Prefetch the line holding a global ``pointer`` into L1."""
    cute.arch.prefetch(pointer.llvm_ptr, cache_level="L1")


@dsl_user_op
def f32_to_bits(value, *, loc=None, ip=None):
    """IEEE-754 bits of Float32 ``value`` as Int32 (bitcast)."""
    bits = llvm.bitcast(
        ir.IntegerType.get_signless(32),
        cutlass.Float32(value).ir_value(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(bits)


@cute.jit
def f32_argmax_key(value, index):
    """IEEE-754 total-order Float32 -> Int64 argmax key
    (NaN > +inf > ... > 0 == -0 > ... > -inf, lowest index wins)."""
    bits = f32_to_bits(value)
    if (bits & cutlass.Int32(0x7FFFFFFF)) > cutlass.Int32(0x7F800000):
        bits = cutlass.Int32(0x7FC00000)
    if bits == cutlass.Int32(-2147483648):
        bits = cutlass.Int32(0)
    if bits < cutlass.Int32(0):
        bits = bits ^ cutlass.Int32(0x7FFFFFFF)
    return (cutlass.Int64(bits) << 32) | (cutlass.Int64(0xFFFFFFFF) - cutlass.Int64(index))


@dsl_user_op
def bits_to_f32(bits, *, loc=None, ip=None):
    """Inverse of ``f32_to_bits``: Float32 whose IEEE-754 bits are Int32 ``bits``."""
    value = llvm.bitcast(
        ir.F32Type.get(), cutlass.Int32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    return cutlass.Float32(value)


@dsl_user_op
def bf16_mul_add_rn(a, b, c, d, *, loc=None, ip=None):
    """Exact ``bf16(bf16(a * b) + bf16(c * d))`` without ptxas FMA contraction.

    Preserves both intermediate BF16 rounding points bit-for-bit across
    sm_80/sm_90/sm_100 via explicit PTX 7.0+ ``mul.rn.f32`` + ``cvt.rn.bf16.f32``
    + ``add.rn.f32``.
    """
    i16 = ir.IntegerType.get_signless(16)
    bf16 = ir.BF16Type.get()
    af = cutlass.Float32(a).ir_value(loc=loc, ip=ip)
    bf = cutlass.Float32(b).ir_value(loc=loc, ip=ip)
    cf = cutlass.Float32(c).ir_value(loc=loc, ip=ip)
    df = cutlass.Float32(d).ir_value(loc=loc, ip=ip)
    res16 = llvm.inline_asm(
        i16,
        [af, bf, cf, df],
        "{\n"
        "\t.reg .f32 p0, p1, r0, r1, s;\n"
        "\t.reg .b16 h0, h1, z;\n"
        "\tmov.b16 z, 0;\n"
        "\tmul.rn.f32 p0, $1, $2;\n"
        "\tcvt.rn.bf16.f32 h0, p0;\n"
        "\tmov.b32 r0, {z, h0};\n"
        "\tmul.rn.f32 p1, $3, $4;\n"
        "\tcvt.rn.bf16.f32 h1, p1;\n"
        "\tmov.b32 r1, {z, h1};\n"
        "\tadd.rn.f32 s, r0, r1;\n"
        "\tcvt.rn.bf16.f32 $0, s;\n"
        "\t}",
        "=h,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.BFloat16(llvm.bitcast(bf16, res16, loc=loc, ip=ip))


@dsl_user_op
def pack_p_bfrag_i32x2(p00, p01, p10, p11, lane, *, loc=None, ip=None):
    """Pack per-lane FP32 softmax probabilities ``(p00, p01, p10, p11)`` from the
    C-fragment of ``mma.sync.m16n8k16`` (M=16 keys, N=8 query heads) directly
    into the 2xInt32 B-fragment of ``mma.sync.m16n8k16`` (M=head_dim, N=8 query
    heads, K=16 keys) via ``cvt.rn.bf16x2.f32`` + warp shuffles + ``prmt.b32``
    with zero SMEM traffic. Works across sm80-sm121."""
    i32 = ir.IntegerType.get_signless(32)
    ret_ty = llvm.StructType.get_literal([i32, i32])
    res = llvm.inline_asm(
        ret_ty,
        [
            cutlass.Float32(p00).ir_value(loc=loc, ip=ip),
            cutlass.Float32(p01).ir_value(loc=loc, ip=ip),
            cutlass.Float32(p10).ir_value(loc=loc, ip=ip),
            cutlass.Float32(p11).ir_value(loc=loc, ip=ip),
            cutlass.Int32(lane).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "\t.reg .b32 pk0, pk1, snd, rcv, a, b, blo, bhi, g, t, g_odd, g_half, src;\n"
        "\t.reg .pred p_odd;\n"
        "\tcvt.rn.bf16x2.f32 pk0, $4, $2;\n"
        "\tcvt.rn.bf16x2.f32 pk1, $5, $3;\n"
        "\tand.b32 g_odd, $6, 4;\n"
        "\tsetp.ne.u32 p_odd, g_odd, 0;\n"
        "\tselp.b32 snd, pk0, pk1, p_odd;\n"
        "\tshfl.sync.bfly.b32 rcv, snd, 4, 31, -1;\n"
        "\tselp.b32 a, rcv, pk0, p_odd;\n"
        "\tselp.b32 b, pk1, rcv, p_odd;\n"
        "\tprmt.b32 blo, a, b, 0x5410;\n"
        "\tprmt.b32 bhi, a, b, 0x7632;\n"
        "\tshr.u32 g, $6, 2;\n"
        "\tand.b32 t, $6, 3;\n"
        "\tand.b32 g_odd, g, 1;\n"
        "\tshr.u32 g_half, g, 1;\n"
        "\tshl.b32 t, t, 3;\n"
        "\tshl.b32 g_odd, g_odd, 2;\n"
        "\tadd.u32 src, t, g_odd;\n"
        "\tadd.u32 src, src, g_half;\n"
        "\tshfl.sync.idx.b32 $0, blo, src, 31, -1;\n"
        "\tshfl.sync.idx.b32 $1, bhi, src, 31, -1;\n"
        "}",
        "=r,=r,f,f,f,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    b0 = llvm.extractvalue(i32, res, [0], loc=loc, ip=ip)
    b1 = llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)
    return cutlass.Int32(b0), cutlass.Int32(b1)


@cute.jit
def prefetch_tensormap(address: cutlass.Int64):
    """Prefetch the TMA descriptor at a global ``address``."""
    pointer = cute.make_ptr(cutlass.Int8, address, cute.AddressSpace.generic, assumed_align=64)
    cute.arch.prefetch(pointer.llvm_ptr, tensormap=True)


# --------------------------------------------------------------------------
# Hopper / Blackwell (sm90a+) raw mbarrier primitives


@dsl_user_op
def mbarrier_init_raw(
    mbar_addr: cutlass.Int32,
    count: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [mbar_addr.ir_value(loc=loc, ip=ip), count.ir_value(loc=loc, ip=ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_arrive_expect_tx(
    mbar_addr: cutlass.Int32,
    nbytes: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [mbar_addr.ir_value(loc=loc, ip=ip), nbytes.ir_value(loc=loc, ip=ip)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbarrier_wait_parity(
    mbar_addr: cutlass.Int32,
    parity: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [mbar_addr.ir_value(loc=loc, ip=ip), parity.ir_value(loc=loc, ip=ip)],
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1;\n"
        "@!P1 bra LAB_WAIT;\n"
        "}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# --------------------------------------------------------------------------
# Host-side CUDA driver queries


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


__all__ = [
    "CUTLASS_TYPES",
    "DESCRIPTORS_PER_GEMM",
    "PERSISTENT_MAX_FLAGS",
    "PERSISTENT_MAX_MBARRIERS",
    "TENSORMAP_BYTES",
    "TENSORMAP_INT64_STRIDE",
    "a_fragment",
    "accumulator_fragment",
    "architecture_number",
    "attention_staged_enabled",
    "b_fragment",
    "bf16_mul_add_rn",
    "bits_to_f32",
    "checked_counter_barrier",
    "checked_grid_barrier",
    "checked_grid_wait",
    "cooperative_launch_supported",
    "counted_gemv_enabled",
    "counting_grid_arrive",
    "counting_grid_barrier",
    "counting_grid_wait",
    "cp_async_16",
    "f32_argmax_key",
    "f32_to_bits",
    "format_jit_body",
    "ldmatrix_x4",
    "make_tensormap_manager",
    "mbarrier_arrive_expect_tx",
    "mbarrier_init_raw",
    "mbarrier_wait_parity",
    "mma_16816",
    "pack_p_bfrag_i32x2",
    "phase_worker_assignment",
    "poll_at_least",
    "prefetch_l1",
    "prefetch_tensormap",
    "publish_dynamic_ring",
    "publish_stall_base",
    "split_arrive_is_last",
    "split_reset_counter",
    "stall_base_from_counters",
    "stall_report",
    "stamped_grid_arrive",
    "stream_is_capturing",
    "table_descriptor",
    "table_descriptors",
    "trap_if",
    "turnstile_signal",
    "turnstile_wait_epoch",
    "warp_wait_at_least",
    "warp_wait_equal_and_reset",
]
