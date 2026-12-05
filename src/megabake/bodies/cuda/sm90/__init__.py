"""Hopper (sm90a): TMA/WGMMA GEMMs, GEMVs and softmax attention."""

from ...interface import Generation
from ..contraction import UniversalContractionProvider
from .attention import AttentionBodyProvider
from .flash_attention import FlashDecodeBodyProvider
from .gemm import G0RangeBodyProvider, QuackGemmBodyProvider, launch_options
from .gemv import GemvBodyProvider
from . import quack_table  # noqa: F401  (bodies.catalog.table_gemm)

GENERATION = Generation(
    architectures=frozenset({"sm90a"}),
    providers=(
        # Before G0: with MEGABAKE_QUACK_GEMM=1 its candidate ties G0's and wins.
        QuackGemmBodyProvider(),
        G0RangeBodyProvider(),
        UniversalContractionProvider(),
        GemvBodyProvider(),
        FlashDecodeBodyProvider(),
        AttentionBodyProvider(),
    ),
    launch_options=launch_options,
)
