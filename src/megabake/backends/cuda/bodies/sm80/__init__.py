"""Ampere and Ada (sm80, sm86, sm89): pure CuTe-DSL contractions (cp.async
warp-row decode GEMVs) and softmax attention on CUDA cores and warp-level MMA.
No TMA, WGMMA, or cluster launch."""

from __future__ import annotations

from ...interface import Generation
from ..attention import AttentionProviderBase
from ..contraction import UniversalContractionProvider

AMPERE_ARCHITECTURES = frozenset({"sm80", "sm86", "sm89"})

GENERATION = Generation(
    architectures=AMPERE_ARCHITECTURES,
    providers=(
        UniversalContractionProvider(),
        AttentionProviderBase(
            provider_name="attention",
            staged_rows=False,
            supported_architectures=AMPERE_ARCHITECTURES,
        ),
    ),
)

__all__ = ["AMPERE_ARCHITECTURES", "GENERATION"]
