"""Hopper (sm90a): TMA/WGMMA GEMMs, GEMVs and softmax attention."""

from ...interface import Generation
from ..contraction import UniversalContractionProvider
from .attention import AttentionBodyProvider
from .flash_attention import FlashDecodeBodyProvider
from .gemm import (
    G0RangeBodyProvider,
    HopperLaunchOptions,
    QuackGemmBodyProvider,
    launch_options,
    split_variants,
)
from .gemv import GemvBodyProvider
from . import autotune  # noqa: F401
from . import quack_table  # noqa: F401  (bodies.catalog.table_gemm)


def _quack_gemm_enabled() -> bool:
    from .quack_gemm import quack_gemm_enabled

    return quack_gemm_enabled()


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
    autotune_options=autotune.autotune_hopper_options,
    # The row scale rides quack's multiplicative column-vector epilogue;
    # G0's per-element epilogue makes it slower than the norm phase.
    norm_absorption=lambda: _quack_gemm_enabled(),
    option_variants=lambda options, graph, workers: (
        split_variants(options, graph, workers)
        if isinstance(options, HopperLaunchOptions)
        else ()
    ),
)
