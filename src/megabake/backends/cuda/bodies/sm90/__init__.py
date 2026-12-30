"""Hopper (sm90a): TMA/WGMMA GEMMs, warp-row contractions, FlashAttention,
and staged softmax attention."""

from __future__ import annotations

from typing import Any

from ...interface import Generation
from ..attention import AttentionProviderBase
from ..contraction import UniversalContractionProvider
from .flash_attention import FLASH_DECODE_ADAPTER, FlashAttentionBodyProvider
from .gemm import QuackGemmBodyProvider, launch_options
from .quack_table import QUACK_TABLE_ADAPTER

HOPPER_ARCHITECTURES = frozenset({"sm90a"})


def _autotune_hopper_options(
    graph: Any, target: Any, policy: Any, example_inputs: Any = ()
) -> tuple[Any, ...]:
    from ...planning.autotune.runner import autotune_hopper_options

    return tuple(autotune_hopper_options(graph, target, policy, example_inputs))


GENERATION = Generation(
    architectures=HOPPER_ARCHITECTURES,
    providers=(
        QuackGemmBodyProvider(),
        UniversalContractionProvider(),
        FlashAttentionBodyProvider(),
        AttentionProviderBase(
            provider_name="attention",
            staged_rows=True,
            supported_architectures=HOPPER_ARCHITECTURES,
        ),
    ),
    table_gemm_adapters=(QUACK_TABLE_ADAPTER,),
    flash_adapters=(FLASH_DECODE_ADAPTER,),
    launch_options=launch_options,
    autotune_options=_autotune_hopper_options,
)

__all__ = [
    "GENERATION",
    "HOPPER_ARCHITECTURES",
    "QUACK_TABLE_ADAPTER",
    "QuackGemmBodyProvider",
    "launch_options",
]
