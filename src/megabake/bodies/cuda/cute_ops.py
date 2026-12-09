"""Minimal CuTe-DSL device primitives for MegaBake v2 (TD-VM) on CUDA."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm, nvvm

TABLE_DESCRIPTORS_PER_GEMM = 4
_TABLE_TENSORMAPS = cutlass.utils.TensorMapManager(
    cutlass.utils.TensorMapUpdateMode.GMEM, 128
)


@dsl_user_op
def nanosleep(ns: int = 128, *, loc=None, ip=None) -> None:
    """Warp-level sleep instruction to avoid L2 polling contention."""
    nvvm.nanosleep(Int32(ns).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)


@dsl_user_op
def globaltimer_ns(*, loc=None, ip=None) -> Int64:
    """Read GPU 64-bit nanosecond global timer (%globaltimer)."""
    res = llvm.inline_asm(
        cutlass.Int64.mlir_type,
        [],
        "mov.u64 $0, %globaltimer;",
        "=l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return Int64(res)


@dsl_user_op
def trap_if(condition, *, loc=None, ip=None) -> None:
    """Warp-uniform trap on fatal runtime invariant failure."""
    llvm.inline_asm(
        None,
        [Int32(condition).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred %p; setp.ne.s32 %p, $0, 0; @%p trap; }",
        "r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def table_descriptor(
    descriptors: cute.Tensor,
    gemm: Int32,
    operand: cutlass.Constexpr,
    space: cutlass.Constexpr = cute.AddressSpace.generic,
):
    """Pointer to the A (0), B (1), C (2), or second A (3) TMA descriptor."""
    return _TABLE_TENSORMAPS.get_tensormap_ptr(
        descriptors.iterator + (gemm * TABLE_DESCRIPTORS_PER_GEMM + operand) * 16, space
    )


@cute.jit
def table_descriptors(descriptors: cute.Tensor, gemm: Int32):
    return (
        table_descriptor(descriptors, gemm, 0),
        table_descriptor(descriptors, gemm, 1),
        table_descriptor(descriptors, gemm, 2),
        table_descriptor(descriptors, gemm, 3),
    )


@cute.jit
def body_sync():
    """Synchronize the 256 body threads (warpgroups 0-1) without blocking the ring producer."""
    cute.arch.barrier(barrier_id=8, number_of_threads=256)


@cute.jit
def wait_epoch(counters: cute.Tensor, cid: Int32, target: Int32, thread: Int32):
    """Block until monotonic L2 atomic epoch counter ``counters[cid] >= target``."""
    if thread == Int32(0):
        done = Int32(0)
        while done == Int32(0):
            val = cute.arch.load(counters.iterator + cid, Int32, sem="acquire", scope="gpu")
            if val >= target:
                done = Int32(1)
            else:
                nanosleep(32)
    body_sync()


@cute.jit
def signal_epoch(counters: cute.Tensor, cid: Int32, delta: Int32, thread: Int32):
    """Release-add ``delta`` to monotonic L2 atomic epoch counter ``counters[cid]``."""
    body_sync()
    if thread == Int32(0):
        cute.arch.red(
            counters.iterator + cid,
            delta,
            op="add",
            dtype="s32",
            sem="release",
            scope="gpu",
        )
