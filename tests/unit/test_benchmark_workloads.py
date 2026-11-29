from __future__ import annotations

import torch

from benchmarks.workloads import transformer_block


def test_transformer_block_workload_covers_prefill_and_decode():
    prefill_model, prefill_inputs = transformer_block("prefill", 1, 2, device="cpu")
    assert prefill_model.training is False
    assert prefill_inputs[0].shape == (1, 2, 576)
    assert prefill_inputs[-1].shape == (1, 1, 2, 2)

    decode_model, decode_inputs = transformer_block("decode", 1, 1, device="cpu")
    key_cache = decode_inputs[-3]
    before = key_cache.clone()
    with torch.no_grad():
        outputs = decode_model(*decode_inputs)
    assert outputs[0].shape == (1, 1, 576)
    # The step writes its key at slot cache_position (0) of the static
    # cache, in place, and leaves the other slots and the position alone.
    assert key_cache.shape == (1, 3, 1024, 64)
    assert int(decode_inputs[-1].item()) == 0
    assert not torch.equal(key_cache[:, :, 0], before[:, :, 0])
    assert torch.equal(key_cache[:, :, 1:], before[:, :, 1:])
