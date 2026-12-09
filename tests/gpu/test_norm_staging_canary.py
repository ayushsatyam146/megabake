"""Norm staging (MEGABAKE_NORM_STAGING) on the Llama-3.2-1B-layout canary:
8 random-init layers decoding one token at 1,024 cached keys. The warp-row
q/k/v and gate.up bodies compute their RMSNorm while staging the activation,
so the norm's phase runs no tiles and its output is never written. The plan
must still pass the compiler's checks, including the teacher-forced
region-by-region check (which must skip the unwritten norm outputs,
``LaunchMetadata.folded_region_ids``)."""

from __future__ import annotations

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("MEGABAKE_RUN_GPU_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0) != (9, 0),
    reason="the norm staging canary requires an SM90 CUDA device",
)

LAYERS = 8
CONTEXT = 1024
CAPACITY = 1088
# Relative L2 of the logits against eager BF16, as the plan check allows.
LOGIT_RELATIVE_L2 = 0.05


def _canary():
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(
        "llama",
        num_hidden_layers=LAYERS,
        vocab_size=128256,
        hidden_size=2048,
        intermediate_size=8192,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        max_position_embeddings=8192,
    )
    torch.manual_seed(0)
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa", dtype=torch.bfloat16)
    model.config.use_cache = False
    return model.eval()


def _cache(model):
    from transformers import StaticCache

    cache = StaticCache(config=model.config, max_cache_len=CAPACITY)
    token = torch.full((1, 1), 504, device="cuda")
    position = torch.tensor([[0]], device="cuda")
    with torch.no_grad():
        model(input_ids=token, position_ids=position, cache_position=position.view(-1),
              past_key_values=cache, use_cache=True)
    generator = torch.Generator().manual_seed(0)
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            tensor.zero_()
            rows = torch.randn(tensor[:, :, :CONTEXT].shape, generator=generator) * 0.02
            tensor[:, :, :CONTEXT].copy_(rows.to(tensor.dtype))
        layer.cumulative_length.fill_(CONTEXT)
    return cache


def _step(cache):
    token = torch.full((1, 1), 504, device="cuda")
    position = torch.tensor([[CONTEXT]], device="cuda")
    return dict(input_ids=token, position_ids=position, cache_position=position.view(-1),
                past_key_values=cache, use_cache=True)


def test_norm_staging_canary_passes_the_plan_checks(monkeypatch):
    from megabake import compiler, make_backend

    monkeypatch.setattr(compiler, "_TABLE_LAUNCH_OPS", 0)
    # On by default; pinned so the canary keeps covering it.
    monkeypatch.setenv("MEGABAKE_NORM_STAGING", "1")
    model = _canary()
    reference_cache, cache = _cache(model), _cache(model)
    torch._dynamo.reset()
    backend = make_backend(mode="decode", compile_kernel=True, cache=False, scheduler="phase")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        expected = model(**_step(reference_cache)).logits.float()
        actual = compiled(**_step(cache)).logits.float()
        torch.cuda.synchronize()

    kernel = backend.megabake_last_compiled
    assert kernel is not None, "the canary fell back from the megakernel"
    # The norms the warp-row readers stage ran no phase of their own.
    folded = kernel.generated.launch.folded_region_ids
    assert folded, [phase.body.name for phase in kernel.plan.phases]
    error = ((actual - expected).norm() / expected.norm()).item()
    assert error < LOGIT_RELATIVE_L2, error
