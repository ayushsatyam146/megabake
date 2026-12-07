"""Persistent tile scheduling for one megakernel phase, in pure CuTe DSL.

``MegaBakeDynamicTileScheduler`` duck-types CUTLASS's
``StaticPersistentTileScheduler`` (``initial_work_tile_info``,
``get_current_work``, ``advance_to_next_work``), so an upstream persistent
kernel's tile loop runs over a MegaBake phase unchanged:

- One round (``total_tiles <= workers``): CTA ``rotated_block`` takes tile
  ``rotated_block`` and stops; no atomic.
- Several rounds: the first round is static as above; every later tile comes
  from a work queue, an Int32 counter in the phase's counter scratch that a
  CTA's thread 0 bumps (``atomic_add``, relaxed, gpu scope) when it finishes
  a tile, so a CTA whose tiles ran fast takes more and no SM idles through
  the tail wave. Counter values ``0 .. total - workers - 1`` are tiles
  ``workers ..``; every CTA's last fetch is past them, ``total`` fetches in
  all, so the CTA whose fetch returns ``total - 1`` knows every other fetch
  is done and resets the counter for the next call.

Linear tile indices map to (m, n) tile coordinates with group-M swizzling
(``swizzled_tile_coordinates``): ``group_m`` consecutive M tiles walk N
together, so CTAs working at once share their A and B tiles in L2.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..platform import cute, cutlass

try:  # the DSL's loop-carried value protocol and CUTLASS's own work-tile record
    from cutlass.cutlass_dsl import extract_mlir_values, new_from_mlir_values
    from cutlass.utils.static_persistent_tile_scheduler import WorkTileInfo
except ImportError:  # pragma: no cover - CPU-only installs without CuTe
    extract_mlir_values = new_from_mlir_values = WorkTileInfo = None


@dataclass(frozen=True)
class TileSchedulerParams:
    """A phase's tile grid (``tiles_m`` x ``tiles_n``, ``total_tiles`` of
    them) and its swizzle group."""

    tiles_m: int
    tiles_n: int
    group_m: int = 8

    @property
    def total_tiles(self) -> int:
        return self.tiles_m * self.tiles_n


@cute.jit
def swizzled_tile_coordinates(
    linear: cutlass.Int32, tiles_m: cutlass.Constexpr, tiles_n: cutlass.Constexpr, group_m: cutlass.Constexpr
):
    """(m, n) of linear tile ``linear`` with group-M swizzling."""
    per_group = group_m * tiles_n
    group = linear // per_group
    first_m = group * group_m
    rows = cutlass.min(cutlass.Int32(tiles_m) - first_m, cutlass.Int32(group_m))
    within = linear % per_group
    return first_m + within % rows, within // rows


class MegaBakeDynamicTileScheduler:
    """Scheduler of one CTA of one phase (see module docstring), a loop-carried
    DSL value like CUTLASS's own schedulers. ``counters`` is the phase's Int32
    counter scratch and ``slot`` its queue counter; ``broadcast`` a
    one-element Int32 shared tensor through which thread 0 hands each fetched
    tile to the CTA."""

    def __init__(self, params, current, workers, counters=None, slot=0, broadcast=None):
        self.params = params
        self.counters = counters
        self.slot = slot
        self.broadcast = broadcast
        self.current = cutlass.Int32(current)
        self.workers = cutlass.Int32(workers)

    @staticmethod
    def create(params, rotated_block, workers, counters=None, slot=0, broadcast=None):
        return MegaBakeDynamicTileScheduler(params, rotated_block, workers, counters, slot, broadcast)

    def __extract_mlir_values__(self):
        return extract_mlir_values(self.current) + extract_mlir_values(self.workers)

    def __new_from_mlir_values__(self, values):
        return MegaBakeDynamicTileScheduler(
            self.params,
            new_from_mlir_values(self.current, [values[0]]),
            new_from_mlir_values(self.workers, [values[1]]),
            self.counters,
            self.slot,
            self.broadcast,
        )

    def _info(self, linear):
        params = self.params
        m, n = swizzled_tile_coordinates(
            cutlass.min(linear, cutlass.Int32(params.total_tiles - 1)),
            params.tiles_m,
            params.tiles_n,
            params.group_m,
        )
        return WorkTileInfo((m, n, cutlass.Int32(0)), linear < cutlass.Int32(params.total_tiles))

    def initial_work_tile_info(self):
        return self._info(self.current)

    def get_current_work(self):
        return self._info(self.current)

    def advance_to_next_work(self, advance_count: int = 1):
        del advance_count
        self.current = next_tile(
            self.current, self.workers, self.params.total_tiles, self.counters, self.slot, self.broadcast
        )


@cute.jit
def next_tile(
    current: cutlass.Int32,
    workers: cutlass.Int32,
    total_tiles: cutlass.Constexpr,
    counters,
    slot,
    broadcast,
) -> cutlass.Int32:
    """The tile after ``current`` for this CTA (every thread calls it). One
    round: ``total_tiles`` (done). Several: a queue fetch by thread 0, handed
    to the CTA through ``broadcast``."""
    thread, _, _ = cute.arch.thread_idx()
    result = cutlass.Int32(total_tiles)
    if cutlass.const_expr(counters is not None):
        if total_tiles > workers:
            cute.arch.sync_threads()
            if thread == 0:
                taken = cute.arch.atomic_add(
                    counters.iterator + slot, cutlass.Int32(1), sem="relaxed", scope="gpu"
                )
                if taken == cutlass.Int32(total_tiles) - cutlass.Int32(1):
                    # The last of the phase's ``total_tiles`` fetches: reset.
                    cute.arch.atomic_exch(counters.iterator + slot, cutlass.Int32(0), sem="relaxed", scope="gpu")
                broadcast[0] = workers + taken
            cute.arch.sync_threads()
            result = broadcast[0]
    return result
