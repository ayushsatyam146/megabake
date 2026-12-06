"""MegaBake's semantic operation families: what each fused region computes.

Each module owns one family: its typed descriptor, which device bodies read
instead of re-deriving the computation from the graph, and how regions
recognize it in the lowered graph. Every family is recognized in the
captured post-grad FX graph; none is declared by the model.

A computation earns a family when a generic body cannot make it fast and its
variants fit in a descriptor's fields; everything else stays per-op regions
and elementwise chains.
"""

from .attention import (
    FLEX_NUMERICS,
    HF_EAGER_NUMERICS,
    SDPA_NUMERICS,
    Attention,
    CacheEffects,
    HeadGrouping,
    Mask,
    NumericalPolicy,
    Prologue,
)
from .elementwise import ScalarChain
from .flex_mod import RAW_SCORE
from .gemm import GemmEpilogue, ViewPlusGemm
from .norm import RMSNorm, Rstd
from .prologue import ReductionPrologue
from .rope import Rope

# The descriptor a region or fusion candidate carries, if any.
Semantics = Attention | GemmEpilogue | ReductionPrologue | RMSNorm | Rstd | Rope | ScalarChain | ViewPlusGemm

__all__ = [
    "FLEX_NUMERICS",
    "HF_EAGER_NUMERICS",
    "RAW_SCORE",
    "Attention",
    "CacheEffects",
    "GemmEpilogue",
    "HeadGrouping",
    "Mask",
    "NumericalPolicy",
    "Prologue",
    "RMSNorm",
    "Rstd",
    "Rope",
    "ReductionPrologue",
    "SDPA_NUMERICS",
    "ScalarChain",
    "Semantics",
    "ViewPlusGemm",
]
