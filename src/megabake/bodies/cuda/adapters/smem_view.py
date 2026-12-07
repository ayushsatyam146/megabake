"""Typed, aligned views of the shared-memory slice a phase's scratch union
gives a body (codegen's ``_WorkerScratch`` member), so an adapted kernel
allocates its buffers inside MegaBake's slice instead of its own
``SmemAllocator`` region."""

from __future__ import annotations

from ..platform import cute


class SmemSliceAllocator:
    """Bump allocator over ``capacity`` bytes at shared address ``base``
    (an Int32, e.g. ``scratch.iterator.toint()``); allocations are checked
    against the capacity when the body is traced."""

    def __init__(self, base, capacity: int):
        self.base = base
        self.capacity = capacity
        self.offset = 0

    def _take(self, size_bytes: int, alignment: int) -> int:
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"alignment {alignment} is not a power of two")
        start = -(-self.offset // alignment) * alignment
        if start + size_bytes > self.capacity:
            raise ValueError(
                f"shared slice of {self.capacity} bytes cannot hold {size_bytes} more at {start}"
            )
        self.offset = start + size_bytes
        return start

    def address(self, size_bytes: int, alignment: int = 16):
        """The shared address of ``size_bytes`` fresh bytes."""
        return self.base + self._take(size_bytes, alignment)

    def allocate_tensor(self, dtype, layout, alignment: int = 16):
        """A tensor of ``dtype`` with ``layout`` in fresh bytes of the slice."""
        size = cute.cosize(layout) * dtype.width // 8
        start = self._take(size, alignment)
        pointer = cute.make_ptr(dtype, self.base + start, cute.AddressSpace.smem, assumed_align=alignment)
        return cute.make_tensor(pointer, layout)

    @property
    def remaining(self) -> int:
        return self.capacity - self.offset
