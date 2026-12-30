"""Blackwell (sm100, sm103, sm120, sm121): SM100 tcgen05 TMA table GEMMs,
warp-MMA GEMMs, warp-row contractions, and softmax attention."""

from __future__ import annotations

from ...interface import Generation
from ..attention import AttentionProviderBase
from ..contraction import UniversalContractionProvider
from .gemm import BLACKWELL_ARCHITECTURES, BlackwellGemmBodyProvider
from .table import SM100_TABLE_ADAPTER

GENERATION = Generation(
    architectures=BLACKWELL_ARCHITECTURES,
    providers=(
        BlackwellGemmBodyProvider(),
        UniversalContractionProvider(),
        AttentionProviderBase(
            provider_name="attention",
            staged_rows=False,
            supported_architectures=BLACKWELL_ARCHITECTURES,
        ),
    ),
    table_gemm_adapters=(SM100_TABLE_ADAPTER,),
)

__all__ = [
    "BLACKWELL_ARCHITECTURES",
    "GENERATION",
    "SM100_TABLE_ADAPTER",
    "BlackwellGemmBodyProvider",
]
