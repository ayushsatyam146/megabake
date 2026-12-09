"""Persistent shared-memory weight ring for Hopper table-GEMM bodies.

The producer warpgroup fills ``ring_pages`` 64x64 weight pages in shared memory
across GEMM phases and barrier intervals, waiting only for empty pages. Each
phase's B-load warp fills the matching activation slots (after any counted
wait), and the MMA warpgroup consumes ``full`` pages and releases ``empty``
pages back to the ring.

Supports both G0 (``cutlass_gemm.py``) and upstream quack (``quack_gemm.py``
via ``RingPipeline``, a ``PipelineTmaAsync``-compatible consumer view).
"""

from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Int32, const_expr
from cutlass.pipeline import PipelineState

# Slots in the per-CTA ring state array: [stall_lo, stall_hi, page, lap].
RING_CURSOR_SLOT = 2


def advance_page(page: int | Int32, lap: int | Int32, step: int, ring_pages: int):
    """Advance ``(page, lap)`` by ``step`` pages modulo ``ring_pages`` without
    branches (keeps WGMMA loops free of branch-induced serialization)."""
    wrapped = (page + step) // ring_pages
    return page + step - wrapped * ring_pages, lap ^ wrapped


def align_even_page(page: int | Int32, lap: int | Int32, ring_pages: int):
    """Align ``(page, lap)`` to an even page for paired (128-row) stages (branchless)."""
    return advance_page(page, lap, page % 2, ring_pages)


@cute.jit
def init_ring_storage(
    bars,
    state,
    ring_pages: cutlass.Constexpr,
    consumer_warps: cutlass.Constexpr,
    cursor_slot: cutlass.Constexpr = RING_CURSOR_SLOT,
    stall_base=None,
):
    """Initialize persistent ring mbarriers (full count=1, empty count=consumer_warps),
    the consumer cursor ``(page=0, lap=0)``, and optional stall region address."""
    if const_expr(stall_base is not None):
        state[0] = (stall_base & cutlass.Int64(0xFFFFFFFF)).to(Int32)
        state[1] = (stall_base >> 32).to(Int32)
    for page in cutlass.range_constexpr(ring_pages):
        cute.arch.mbarrier_init(bars + page, 1)
        cute.arch.mbarrier_init(bars + ring_pages + page, consumer_warps)
    state[cursor_slot] = Int32(0)
    state[cursor_slot + 1] = Int32(0)
    cute.arch.mbarrier_init_fence()


@cute.jit
def read_stall_base(state):
    low = state[0].to(cutlass.Int64) & cutlass.Int64(0xFFFFFFFF)
    return low | (state[1].to(cutlass.Int64) << 32)


class RingPipeline:
    """``PipelineTmaAsync``-compatible consumer view over persistent ring mbarriers
    for ``quack.GemmSm90.mma``.

    In unpaired mode, ``state.index`` is ``page`` (`0 .. ring_pages - 1`).
    In paired mode, each stage spans 2 pages, so ``state.index`` is ``page // 2``
    (`0 .. ring_pages // 2 - 1`) and both pages ``2*idx`` and ``2*idx + 1`` are
    waited on and released together.
    """

    def __init__(self, full, empty, *, paired: bool = False):
        self.full = full
        self.empty = empty
        self.paired = paired

    def __extract_mlir_values__(self):
        return cutlass.extract_mlir_values(self.full) + cutlass.extract_mlir_values(self.empty)

    def __new_from_mlir_values__(self, values):
        n_full = len(cutlass.extract_mlir_values(self.full))
        full = cutlass.new_from_mlir_values(self.full, values[:n_full])
        empty = cutlass.new_from_mlir_values(self.empty, values[n_full:])
        return RingPipeline(full, empty, paired=self.paired)

    @cute.jit
    def consumer_try_wait(self, state: PipelineState) -> Boolean:
        if const_expr(self.paired):
            page = Int32(2) * state.index
            ok0 = cute.arch.mbarrier_try_wait(self.full + page, state.phase)
            ok1 = cute.arch.mbarrier_try_wait(self.full + page + Int32(1), state.phase)
            return ok0 & ok1
        return cute.arch.mbarrier_try_wait(self.full + state.index, state.phase)

    @cute.jit
    def consumer_wait(self, state: PipelineState, try_wait_token=None):
        page = Int32(2) * state.index if const_expr(self.paired) else state.index
        if const_expr(try_wait_token is not None):
            if try_wait_token == Boolean(False):
                cute.arch.mbarrier_wait(self.full + page, state.phase)
                if const_expr(self.paired):
                    cute.arch.mbarrier_wait(self.full + page + Int32(1), state.phase)
        else:
            cute.arch.mbarrier_wait(self.full + page, state.phase)
            if const_expr(self.paired):
                cute.arch.mbarrier_wait(self.full + page + Int32(1), state.phase)

    @cute.jit
    def consumer_release(self, state: PipelineState):
        page = Int32(2) * state.index if const_expr(self.paired) else state.index
        if const_expr(os.environ.get("MEGABAKE_STALL_INJECT_RING") == "1"):
            if page != Int32(0):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(self.empty + page)
        else:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(self.empty + page)
        if const_expr(self.paired):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(self.empty + page + Int32(1))


class WeightRing:
    """Persistent ring controller shared by the producer warpgroup and consumer warps."""

    def __init__(
        self,
        ring_pages: int,
        *,
        paired: bool = False,
        num_consumer_warps: int = 4,
    ):
        self.ring_pages = ring_pages
        self.paired = paired
        self.num_consumer_warps = num_consumer_warps

    def __extract_mlir_values__(self):
        return []

    def __new_from_mlir_values__(self, values):
        return self

    @cute.jit
    def advance(self, page, lap, step: cutlass.Constexpr):
        return advance_page(page, lap, step, self.ring_pages)

    @cute.jit
    def align(self, page, lap):
        return align_even_page(page, lap, self.ring_pages)

    @cute.jit
    def wait(self, bar, parity, kind: cutlass.Constexpr, page, stall_base):
        cute.arch.mbarrier_wait(bar, parity)

    @cute.jit
    def release(self, empty, page):
        if const_expr(os.environ.get("MEGABAKE_STALL_INJECT_RING") == "1"):
            if page != Int32(0):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(empty + page)
        else:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(empty + page)
        if const_expr(self.paired):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(empty + page + Int32(1))

    def consumer_pipeline(self, full, empty) -> RingPipeline:
        return RingPipeline(full, empty, paired=self.paired)

    @cute.jit
    def consumer_state(self, page: Int32, lap: Int32) -> PipelineState:
        stages = self.ring_pages // 2 if const_expr(self.paired) else self.ring_pages
        idx = page // Int32(2) if const_expr(self.paired) else page
        return PipelineState(stages, Int32(0), idx, lap)
