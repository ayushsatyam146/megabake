"""The unmodified Hugging Face model decoding over a ``StaticCache`` under
``backend="megabake"``: each layer's ``index_put_`` KV scatters fold into its
decode attention, which also computes the query and new key RoPE itself, so
no scatter or RoPE phase is left, for SDPA, flex_attention and eager
attention. Each step matches eager Hugging Face, the KV caches and counters
included, also when the layers' counters differ: a layer then writes inside
the keys it reads (Hugging Face's mask follows layer 0's counter), or past
them. A cache of at least DECODE_STAGED_MIN_KEYS slots compiles the staged
body (cp.async rows, mma.sync scores and value sums), which then reads the
rows the write pass stored."""

from __future__ import annotations

import os
import re

import pytest
import torch


def _sm90_available() -> bool:
    if os.environ.get("MEGABAKE_RUN_GPU_TESTS") != "1":
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (9, 0)


pytestmark = pytest.mark.skipif(
    not _sm90_available(), reason="StaticCache decode absorption requires an SM90 CUDA device"
)

LAYERS = 3
STEPS = 3
# (capacity, context): the register loops, and the staged body, which needs
# a cache of at least DECODE_STAGED_MIN_KEYS (256) slots.
SHAPES = {"registers": (40, 20), "staged": (320, 264)}


def _model(attention: str, capacity: int) -> torch.nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    if attention == "flex_attention":
        # transformers passes torch's deprecated ``_compile=True`` to
        # create_block_mask, whose warning breaks fullgraph (benchmarks/backend_compare.py).
        from torch.nn.attention.flex_attention import create_block_mask
        from transformers import masking_utils

        masking_utils.create_block_mask = lambda *a, _compile=False, **k: create_block_mask(*a, **k)
    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size=512,
        intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_hidden_layers=LAYERS,
        # Wide enough that the in-graph argmax splits over CTAs.
        vocab_size=8192,
        max_position_embeddings=max(256, capacity),
    )
    with torch.device("cuda"):
        model = LlamaForCausalLM(config)
    model.set_attn_implementation(attention)
    model.config.use_cache = False
    return model.to(torch.bfloat16).eval()


class _Greedy(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, **kwargs):
        logits = self.inner(**kwargs).logits
        return logits.argmax(dim=-1), logits


def _filled_cache(model, counters, capacity):
    from transformers import StaticCache

    cache = StaticCache(config=model.config, max_cache_len=capacity)
    with torch.no_grad():  # allocates the cache tensors outside the compiled graph
        model(**_step_inputs(cache, 0))
    generator = torch.Generator(device="cuda").manual_seed(1)
    for layer, counter in zip(cache.layers, counters, strict=True):
        for tensor in (layer.keys, layer.values):
            tensor.copy_(torch.randn(tensor.shape, generator=generator, device="cuda").to(tensor.dtype))
        layer.cumulative_length.fill_(counter)
    return cache


def _step_inputs(cache, position: int) -> dict:
    positions = torch.tensor([[position]], device="cuda")
    return {
        "input_ids": torch.full((1, 1), 504, device="cuda"),
        "position_ids": positions,
        "cache_position": positions.view(-1),
        "past_key_values": cache,
        "use_cache": True,
    }


# Layer 1's counter against layer 0's, whose counter Hugging Face's mask follows.
@pytest.mark.parametrize("ragged", [0, -3, 3], ids=["lockstep", "ragged", "ahead"])
@pytest.mark.parametrize("attention", ["sdpa", "flex_attention", "eager"])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_static_cache_decode_absorbs_scatters_and_rope(shape, attention, ragged):
    from megabake import make_backend
    from megabake.backends.cuda.bodies.attention.common import (
        ATTENTION_STAGING_SYMBOL,
        DECODE_STAGED_KEYS,
        DECODE_STAGED_MIN,
    )

    capacity, context = SHAPES[shape]
    torch.backends.cuda.enable_cudnn_sdp(False)
    model = _Greedy(_model(attention, capacity)).eval()
    # Ragged: layer 1 writes three slots below the keys layer 0's mask shows,
    # so inside them. Ahead: past them, a slot no item reads.
    counters = [context, context + ragged, context]
    reference_cache = _filled_cache(model.inner, counters, capacity)
    cache = _filled_cache(model.inner, counters, capacity)
    torch._dynamo.reset()
    backend = make_backend(mode="decode", compile_kernel=True, cache=False)
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        for step in range(STEPS):
            _, expected = model(**_step_inputs(reference_cache, context + step))
            token, logits = compiled(**_step_inputs(cache, context + step))
            torch.cuda.synchronize()
            # The in-graph argmax picks the compiled logits' maximum exactly.
            assert torch.equal(token, logits.argmax(dim=-1))
            torch.testing.assert_close(logits.float(), expected.float(), atol=LOGIT_ATOL, rtol=0)

    for layer, reference in zip(cache.layers, reference_cache.layers, strict=True):
        assert int(layer.cumulative_length) == int(reference.cumulative_length)
        torch.testing.assert_close(layer.keys, reference.keys, atol=CACHE_ATOL, rtol=0)
        torch.testing.assert_close(layer.values, reference.values, atol=CACHE_ATOL, rtol=0)

    compiled_kernel = backend.megabake_last_compiled
    phases = compiled_kernel.plan.phases
    assert compiled_kernel.generated.launch.launch_policy == "megabake_cooperative_table"
    assert not [phase.region_id for phase in phases if "index_put" in phase.region_id]
    assert not [phase.region_id for phase in phases if phase.region_id.endswith(":rope")]
    # FlashAttention serves SDPA's and flex_attention's numerics; HF eager's
    # BF16 scores stay on the attention provider.
    expected_provider = (
        "flash_decode"
        if attention in {"sdpa", "flex_attention"} and shape == "staged"
        else "attention"
    )
    attention_phases = [phase for phase in phases if phase.body.provider == expected_provider]
    assert len(attention_phases) == LAYERS
    assert not [
        phase
        for phase in phases
        if phase.body.provider in {"attention", "flash_decode"}
        and phase.body.provider != expected_provider
    ]
    assert all(
        phase.region_id.endswith(":static_cache:attention_prologue") for phase in attention_phases
    ), [phase.region_id for phase in attention_phases]
    selections = {selected.region_id: selected for selected in compiled_kernel.plan.selection.selections}
    for phase in attention_phases:
        selected = selections[phase.region_id]
        semantics = selected.body.semantic.semantics
        assert set(semantics.prologues) == {"attention:q", "attention:new_k"}
        # The two index_copy_ scatters are absorbed, as generic in-place writes
        # into the caches the graph mutates.
        scatters = selected.program.absorbed_scatters
        assert {scatter.source_load_id for scatter in scatters} == {"attention:new_k", "attention:new_v"}
        assert {scatter.target_value_id for scatter in scatters} <= set(selected.inputs)
    # The argmax over the 8,192-entry row runs on several CTAs.
    source = compiled_kernel.generated.source
    assert "split_arrive_is_last(" in source and "f32_to_bits(" in source
    # The kernel lends the staged body enough shared memory exactly when the
    # cache is long enough to stage (head_dim 64: a stage is 64 rows of 128 B).
    lent = re.search(rf"^{ATTENTION_STAGING_SYMBOL} = (\d+)$", source, re.MULTILINE)
    stages = int(lent.group(1)) // (DECODE_STAGED_KEYS * 64 * 2) if lent else 0
    if expected_provider == "flash_decode":
        assert "FlashDecodeSm90(" in source
        assert ".prepare(dynamic_addresses)" in source
        assert "phase_descriptors(" in source
    else:
        assert (stages >= DECODE_STAGED_MIN and "mma_16816(" in source) == (shape == "staged")


# Measured on an H200: logits within 0.02 of eager Hugging Face and written
# cache rows within 0.014 (BF16 rounding of the projections), while writing
# the ragged layer's row at layer 0's slot instead moves the logits by 0.48.
LOGIT_ATOL = 0.0625
CACHE_ATOL = 0.0625


def test_direct_cudagraph_zero_copy_ring_wraparound():
    """Direct CUDAGraph replay patches the 64-slot pinned dynamic-address ring
    in-place across >64 calls with distinct caller pointers (no DtoD copy) and
    falls back cleanly when a caller passes a non-contiguous input tensor."""
    import megabake
    from megabake.backends.cuda.runtime.state import DYNAMIC_ADDRESS_RING

    class _AddScale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16) / 32.0
            )

        def forward(self, x, bias):
            return (x @ self.weight.t()) + bias

    torch.manual_seed(7)
    model = _AddScale().eval()
    torch._dynamo.reset()
    backend = megabake.make_backend(
        compile_kernel=True,
        cache=False,
        mode="decode",
        capture_graph=True,
    )
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    # Run > DYNAMIC_ADDRESS_RING calls with fresh allocations every step so
    # ring wrap-around, per-slot CUDA event guards, and keepalives are tested.
    with torch.no_grad():
        for step in range(DYNAMIC_ADDRESS_RING + 12):
            x = torch.randn(1, 1024, device="cuda", dtype=torch.bfloat16)
            bias = torch.randn(1, 1024, device="cuda", dtype=torch.bfloat16)
            if step == DYNAMIC_ADDRESS_RING + 5:
                # Non-contiguous view triggers the copy-buffer fallback cleanly.
                x = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16).t()[::1, :1].t()
            actual = compiled(x, bias)
            expected = model(x, bias)
            assert torch.allclose(actual, expected, atol=0.0625, rtol=0.05), f"step {step}"

