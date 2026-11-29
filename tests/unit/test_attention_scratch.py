"""The attention row body keeps constant shared scratch whatever the key
count: it walks each row's keys in tiles of PREFILL_KV_TILE (online
statistics), so a 16,384-key prefill fits as a 128-key one does."""

from __future__ import annotations

import ast

import pytest
import torch

from megabake.bodies import SelectionPolicy, TargetFacts
from megabake.bodies.cuda.attention_common import PREFILL_KV_TILE, row_scratch_bytes
from megabake.bodies.cuda.sm90.attention import AttentionBodyProvider
from megabake.graph import Region
from tests.unit.test_bodies import _regions


class _Attention(torch.nn.Module):
    def forward(self, query, key, value):
        return torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True)


def _target():
    return TargetFacts("sm90a", 32, 1024, 232448, 255, 132, True, True)


def _attention_region(keys: int) -> Region:
    query = torch.randn(1, 4, keys, 64, dtype=torch.bfloat16)
    key = torch.randn(1, 4, keys, 64, dtype=torch.bfloat16)
    regions = _regions(_Attention(), query, key, key)
    for region in regions:
        for candidate in region.fusion_candidates:
            if candidate.tensor_program is not None and candidate.tensor_program.family == "attention":
                return Region(
                    id=candidate.id, source_op_ids=candidate.source_op_ids,
                    external_inputs=candidate.external_inputs, live_outputs=candidate.live_outputs,
                    tensor_programs=(candidate.tensor_program,), semantics=candidate.semantics,
                )
    raise AssertionError("no attention region")


@pytest.mark.parametrize("keys", [1024, 16384])
def test_prefill_scratch_does_not_grow_with_the_keys(keys):
    region = _attention_region(keys)
    provider = AttentionBodyProvider()
    proposed = provider.get_candidates(region, _target(), SelectionPolicy(mode="prefill"))
    assert proposed.rejections == ()
    (config,) = proposed.configurations
    assert config.name == "attention_prefill_rows"
    # Four warps, each a tile of scores and its query row: 3 KiB at any length.
    assert config.scratch.size_bytes == row_scratch_bytes(64, keys) == 4 * (PREFILL_KV_TILE + 64) * 4
    widened = provider.widen(region.tensor_programs[0], config, 256)
    assert widened.scratch.size_bytes == 8 * (PREFILL_KV_TILE + 64) * 4
    body = provider.emit(region.tensor_programs[0], widened)
    ast.parse(body.source)
    assert f"cutlass.range(key_start, key_stop, {PREFILL_KV_TILE})" in body.source
    # The causal bound stops each row's key loop at its own query.
    assert "causal_stop" in body.source
