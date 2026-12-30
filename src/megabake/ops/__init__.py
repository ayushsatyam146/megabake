"""MegaBake's semantic operation families: what each fused region computes.

Each module owns one family: its typed descriptor, which device bodies read
instead of re-deriving the computation from the graph, and how regions
recognize it in the canonicalized lowered graph.
"""

from .attention import (
    FLEX_NUMERICS,
    SDPA_NUMERICS,
    Attention,
    CacheEffects,
    HeadGrouping,
    Mask,
    NumericalPolicy,
    Prologue,
    PrologueStage,
)
from .elementwise import ScalarChain
from .flex_mod import RAW_SCORE
from .gemm import GemmEpilogue, ViewPlusGemm
from .norm import RMSNorm
from .rope import Rope
from .tile_block_builder import TileBlock

# The typed semantic descriptor a region or fusion candidate carries, if any.
Semantics = (
    Attention | GemmEpilogue | RMSNorm | Rope | ScalarChain | TileBlock | ViewPlusGemm
)

__all__ = [
    "FLEX_NUMERICS",
    "RAW_SCORE",
    "SDPA_NUMERICS",
    "Attention",
    "CacheEffects",
    "GemmEpilogue",
    "HeadGrouping",
    "Mask",
    "NumericalPolicy",
    "Prologue",
    "PrologueStage",
    "RMSNorm",
    "Rope",
    "ScalarChain",
    "Semantics",
    "TileBlock",
    "ViewPlusGemm",
]
