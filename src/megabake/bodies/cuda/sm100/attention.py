"""Blackwell (sm100) softmax attention: the same CuTe bodies as Hopper
(``attention_common``: online-tiled rows, split-context decode with absorbed
K/V scatters and prologues, flex score/mask mods, the captured numerics),
behind the ``sm100_attention`` provider. Only staging K/V rows in memory the
Hopper producer ring lends is Hopper's; here decode reads rows from global
memory."""

from __future__ import annotations

from ...interface import TargetFacts
from ..attention_common import (
    AttentionProviderBase,
    GeneratedAttentionBody,
    UnsupportedAttentionBody,
    emit_attention_body,
)

__all__ = [
    "AttentionBodyProvider",
    "GeneratedAttentionBody",
    "UnsupportedAttentionBody",
    "emit_attention_body",
]


class AttentionBodyProvider(AttentionProviderBase):
    provider_name = "sm100_attention"
    staged_rows = False

    def target_supported(self, target: TargetFacts) -> str | None:
        if target.architecture != "sm100":
            return "provider targets sm100 only"
        if target.threads_per_warp != 32:
            return "provider requires 32-thread warps"
        return None
