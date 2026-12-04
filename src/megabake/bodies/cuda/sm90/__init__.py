"""Hopper (sm90a): TMA/WGMMA GEMMs, GEMVs and softmax attention."""

from ...interface import Generation
from ..contraction import UniversalContractionProvider
from .attention import AttentionBodyProvider
from .flash_attention import FlashDecodeBodyProvider
from .gemm import G0RangeBodyProvider, launch_options
from .gemv import GemvBodyProvider

GENERATION = Generation(
    architectures=frozenset({"sm90a"}),
    providers=(
        G0RangeBodyProvider(),
        UniversalContractionProvider(),
        GemvBodyProvider(),
        FlashDecodeBodyProvider(),
        AttentionBodyProvider(),
    ),
    launch_options=launch_options,
)
