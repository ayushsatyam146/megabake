"""Hopper (sm90a) softmax attention: the shared CuTe bodies of
``attention_common`` behind the ``attention`` provider."""

from __future__ import annotations

from ...interface import TargetFacts
from ..attention_common import (
    ATTENTION_STAGING_SYMBOL,
    DECODE_STAGED_KEYS,
    DECODE_STAGED_MIN,
    PREFILL_KV_TILE,
    AttentionProviderBase,
    GeneratedAttentionBody,
    UnsupportedAttentionBody,
    decode_packed_heads,
    decode_row_split,
    decode_split_steps,
    emit_attention_body,
    row_scratch_bytes,
    row_tile,
    split_decode_head_dim,
)

__all__ = [
    "ATTENTION_STAGING_SYMBOL",
    "DECODE_STAGED_KEYS",
    "DECODE_STAGED_MIN",
    "PREFILL_KV_TILE",
    "AttentionBodyProvider",
    "GeneratedAttentionBody",
    "UnsupportedAttentionBody",
    "decode_packed_heads",
    "decode_row_split",
    "decode_split_steps",
    "emit_attention_body",
    "row_scratch_bytes",
    "row_tile",
    "split_decode_head_dim",
]


class AttentionBodyProvider(AttentionProviderBase):
    provider_name = "attention"
    staged_rows = True

    def target_supported(self, target: TargetFacts) -> str | None:
        if target.architecture != "sm90a" or not target.supports_wgmma:
            return "provider targets WGMMA-capable sm90a only"
        return None
