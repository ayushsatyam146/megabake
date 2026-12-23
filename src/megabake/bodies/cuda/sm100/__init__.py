"""Blackwell bodies: SM100 CUTLASS GEMM and warp-MMA fallback."""

from ...interface import Generation
from ..contraction import UniversalContractionProvider
from ..sm80.attention import AttentionBodyProvider as WarpMmaAttentionProvider
from . import table as table
from .attention import AttentionBodyProvider
from .gemm import BLACKWELL_ARCHITECTURES, BlackwellGemmProvider

GENERATION = Generation(
    architectures=BLACKWELL_ARCHITECTURES,
    providers=(
        BlackwellGemmProvider(),
        UniversalContractionProvider(),
        AttentionBodyProvider(),
        WarpMmaAttentionProvider(),
    ),
)
