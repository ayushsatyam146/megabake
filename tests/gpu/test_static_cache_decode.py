"""The unmodified Hugging Face model decoding over a ``StaticCache`` under
``backend="megabake"``: each layer's ``index_put_`` KV scatters fold into its
decode attention, which also computes the query and new key RoPE itself, so
no scatter or RoPE phase is left, for SDPA, flex_attention and eager
attention. Each step matches eager Hugging Face, the KV caches and counters
included, also when the layers' counters differ: a layer then writes inside
the keys it reads (Hugging Face's mask follows layer 0's counter)."""

from __future__ import annotations

import os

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
CONTEXT = 20
STEPS = 3
CAPACITY = 40


@pytest.fixture(autouse=True)
def table_launch(monkeypatch):
    from megabake import compiler

    # The absorbed attention runs the table launch's split-context body.
    monkeypatch.setattr(compiler, "_TABLE_LAUNCH_OPS", 0)


def _model(attention: str) -> torch.nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    if attention == "flex_attention":
        # transformers passes torch's deprecated ``_compile=True`` to
        # create_block_mask, whose warning breaks fullgraph (benchmarks/full_model.py).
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
        max_position_embeddings=256,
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


def _filled_cache(model, counters):
    from transformers import StaticCache

    cache = StaticCache(config=model.config, max_cache_len=CAPACITY)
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
    return dict(
        input_ids=torch.full((1, 1), 504, device="cuda"),
        position_ids=positions,
        cache_position=positions.view(-1),
        past_key_values=cache,
        use_cache=True,
    )


@pytest.mark.parametrize("ragged", [False, True], ids=["lockstep", "ragged"])
@pytest.mark.parametrize("attention", ["sdpa", "flex_attention", "eager"])
def test_static_cache_decode_absorbs_scatters_and_rope(attention, ragged):
    from megabake import make_backend

    torch.backends.cuda.enable_cudnn_sdp(False)
    model = _Greedy(_model(attention)).eval()
    # Ragged: layer 1 writes three slots below the keys layer 0's mask shows.
    counters = [CONTEXT, CONTEXT - 3 if ragged else CONTEXT, CONTEXT]
    reference_cache = _filled_cache(model.inner, counters)
    cache = _filled_cache(model.inner, counters)
    torch._dynamo.reset()
    backend = make_backend(mode="decode", compile_kernel=True, cache=False, scheduler="phase")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        for step in range(STEPS):
            expected_token, expected = model(**_step_inputs(reference_cache, CONTEXT + step))
            token, logits = compiled(**_step_inputs(cache, CONTEXT + step))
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
    attention_phases = [phase for phase in phases if phase.body.provider == "attention"]
    assert len(attention_phases) == LAYERS
    assert all(
        phase.region_id.endswith(":static_cache:attention_prologue") for phase in attention_phases
    ), [phase.region_id for phase in attention_phases]
    selections = {selected.region_id: selected for selected in compiled_kernel.plan.selection.selections}
    for phase in attention_phases:
        semantics = selections[phase.region_id].body.semantic.semantics
        assert set(semantics.prologues) == {"attention:q", "attention:new_k"}
        assert semantics.kv_state is not None
    # The argmax over the 8,192-entry row runs on several CTAs.
    assert "bits_to_f32(low_i32)" in compiled_kernel.generated.source


# Measured on an H200: logits within 0.02 of eager Hugging Face and written
# cache rows within 0.014 (BF16 rounding of the projections), while writing
# the ragged layer's row at layer 0's slot instead moves the logits by 0.48.
LOGIT_ATOL = 0.0625
CACHE_ATOL = 0.0625
