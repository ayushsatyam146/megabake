"""Which captured numerics policies FlashAttention decode may serve: PyTorch
SDPA's and flex_attention's, and nothing else, not even a policy one field
away from them."""

from __future__ import annotations

from dataclasses import fields, replace

import pytest

from megabake.bodies.cuda.sm90.flash_attention import (
    FLASH_MAX_TILE_N,
    FLASH_MIN_TILE_N,
    FLASH_NUMERICS,
    FLASH_STAGE_COUNTS,
    flash_decode_knobs,
    flash_numerics_rejection,
    flash_tile_n,
)
from megabake.bodies.cuda.device import load_spec
from megabake.ops.attention import FLEX_NUMERICS, HF_EAGER_NUMERICS, SDPA_NUMERICS

FLASH_SPEC = {
    "batch": 32,
    "query_heads": 32,
    "kv_heads": 8,
    "head_dim": 64,
    "capacity": 1123,
}


def test_flash_serves_sdpa_and_flex_numerics():
    assert FLASH_NUMERICS == {SDPA_NUMERICS, FLEX_NUMERICS}
    assert flash_numerics_rejection(SDPA_NUMERICS) is None
    assert flash_numerics_rejection(FLEX_NUMERICS) is None


def test_flash_refuses_hf_eager_numerics():
    reason = flash_numerics_rejection(HF_EAGER_NUMERICS)
    assert reason is not None
    assert "scores torch.bfloat16" in reason


@pytest.mark.parametrize("accepted", [SDPA_NUMERICS, FLEX_NUMERICS], ids=["sdpa", "flex"])
@pytest.mark.parametrize("field", [field.name for field in fields(SDPA_NUMERICS)])
@pytest.mark.parametrize("dtype", ["torch.float16", "torch.bfloat16", "torch.float8_e4m3fn", None])
def test_flash_refuses_any_other_policy(accepted, field, dtype):
    changed = replace(accepted, **{field: dtype})
    if changed in FLASH_NUMERICS:
        # The one change that turns SDPA's policy into flex's (probabilities
        # rounded to BF16), or a no-op.
        return
    assert flash_numerics_rejection(changed) is not None


def test_flash_decode_knobs_keep_the_default_and_honor_the_test_override(monkeypatch):
    monkeypatch.delenv("MEGABAKE_FLASH_TILE_N", raising=False)
    tree = load_spec("h100")
    assert flash_tile_n(96 * 1024, 64) == 192
    assert flash_decode_knobs(96 * 1024, FLASH_SPEC, tree.workers, tree) == (192, 2)
    monkeypatch.setenv("MEGABAKE_FLASH_TILE_N", "144")
    assert flash_decode_knobs(96 * 1024, FLASH_SPEC, tree.workers, tree) == (144, 2)


def test_flash_decode_knobs_stay_inside_the_lent_memory(monkeypatch):
    monkeypatch.delenv("MEGABAKE_FLASH_TILE_N", raising=False)
    tree = load_spec("h100")
    for lent in (96 * 1024, 160 * 1024, 200 * 1024):
        tile, stages = flash_decode_knobs(lent, FLASH_SPEC, tree.workers, tree)
        assert stages in FLASH_STAGE_COUNTS
        assert tile % 16 == 0 and FLASH_MIN_TILE_N <= tile <= FLASH_MAX_TILE_N
        assert 2 * stages * tile * FLASH_SPEC["head_dim"] * 2 <= lent
