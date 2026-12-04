"""Which captured numerics policies FlashAttention decode may serve: PyTorch
SDPA's and flex_attention's, and nothing else, not even a policy one field
away from them."""

from __future__ import annotations

from dataclasses import fields, replace

import pytest

from megabake.bodies.cuda.sm90.flash_attention import FLASH_NUMERICS, flash_numerics_rejection
from megabake.ops.attention import FLEX_NUMERICS, HF_EAGER_NUMERICS, SDPA_NUMERICS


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
