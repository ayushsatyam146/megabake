"""Warp-level tensor-core building blocks in pure CuTe DSL (sm80-sm121).

The per-lane forms the CUDA-core bodies need: a 16-byte ``cp.async`` into
shared memory (``CopyG2SOp``) that zero-fills when predicated off, an
``ldmatrix.x4`` (``LdMatrix8x8x16bOp``) into an 8-element register fragment,
and one ``mma.sync.m16n8k16`` (``MmaF16BF16Op``) on per-lane fragments, with
PTX's fragment conventions (checked against torch, 2026-11-30):

A predicated-off ``cp_async_16`` zero-fills through the copy itself
(``cp.async.cg.shared.global [s], [g], 16, 0``, checked in the PTX).

- A (16 x 16, row): ``ldmatrix_x4`` of matrices (rows 0-7, k 0-7),
  (rows 8-15, k 0-7), (rows 0-7, k 8-15), (rows 8-15, k 8-15), lanes
  8j..8j+7 giving the rows of matrix j; 8 elements per lane.
- B (16 x 8, col): lane (g = lane / 4, t = lane % 4) holds k = 2t, 2t + 1,
  2t + 8, 2t + 9 of column g; 4 elements per lane (``b_fragment``).
- C/D: rows g and g + 8, columns 2t and 2t + 1; 4 FP32 per lane.

Fragments are ``(V, 1, 1)`` register tensors, the per-thread partition
``cute.gemm`` expects of an atom. These replace the inline-PTX helpers
``runtime.cp_async_shared``, ``ldmatrix_x4``, ``mma_bf16_16816`` and
``pack_bf16x2``.
"""

from __future__ import annotations

from .platform import cute, cutlass


@cute.jit
def cp_async_16(
    shared_address: cutlass.Int32,
    global_address: cutlass.Int64,
    valid: cutlass.Boolean,
    element: cutlass.Constexpr,
):
    """16 bytes from ``global_address`` to ``shared_address`` with
    ``cp.async`` (cache mode GLOBAL). The copy is predicated rather than
    branched around: ``valid`` false lowers to ``src-size = 0``, so the
    copy itself zero-fills the 16 bytes and reads nothing (``global_address``
    must still be a mapped address; callers clamp it). Every write to the
    slot is then one asynchronous copy ordered by ``cp.async.wait_group``;
    a synchronous zero store next to in-flight copies of other tiles is
    what left stale bytes behind."""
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
    the 16-byte row at ``shared_address`` this lane supplies, into
    ``fragment`` (8 elements)."""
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
