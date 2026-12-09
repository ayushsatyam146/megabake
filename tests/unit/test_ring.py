"""Unit tests for persistent weight-ring page and lap arithmetic."""

from __future__ import annotations

from megabake.bodies.cuda.ring import advance_page, align_even_page


def test_advance_page_unpaired_wraps_and_flips_lap():
    page, lap = 0, 0
    seen = []
    for _ in range(16):
        seen.append((page, lap))
        page, lap = advance_page(page, lap, 1, 8)
    assert seen[:8] == [(i, 0) for i in range(8)]
    assert seen[8:] == [(i, 1) for i in range(8)]
    assert (page, lap) == (0, 0)


def test_advance_page_paired_and_align_even():
    page, lap = align_even_page(7, 0, 8)
    assert (page, lap) == (0, 1)
    page, lap = advance_page(page, lap, 2, 8)
    assert (page, lap) == (2, 1)
    page, lap = align_even_page(2, 1, 8)
    assert (page, lap) == (2, 1)
