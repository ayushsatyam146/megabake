"""FlashAttention decode inside the megakernel: the SDPA body is selected,
its CuTe object is prepared by codegen, and one CTA can run several
(batch, KV head) items at a long context.

The shape deliberately has 256 attention items (batch 32 x 8 KV heads) and a
144-key K/V stage, the combination that hung when ptxas dropped the
``setmaxnreg`` pair at a 224-register body budget.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0),
    reason="FlashAttention decode requires an SM90 CUDA device",
)

BATCH = 32
LAYERS = 1
CONTEXT = 264
CAPACITY = 320
LOGIT_ATOL = 0.0625


def _model() -> torch.nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(7)
    config = LlamaConfig(
        hidden_size=2048,
        intermediate_size=512,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=LAYERS,
        vocab_size=128,
        max_position_embeddings=CAPACITY,
    )
    with torch.device("cuda"):
        model = LlamaForCausalLM(config)
    model.set_attn_implementation("sdpa")
    model.config.use_cache = False
    return model.to(torch.bfloat16).eval()


def _step_inputs(cache, position: int) -> dict:
    positions = torch.full((BATCH, 1), position, device="cuda")
    return {
        "input_ids": torch.full((BATCH, 1), 1, device="cuda"),
        "position_ids": positions,
        "cache_position": positions[0],
        "past_key_values": cache,
        "use_cache": True,
    }


def _filled_cache(model, capacity: int) -> object:
    from transformers import StaticCache

    cache = StaticCache(config=model.config, max_cache_len=capacity)
    with torch.no_grad():  # allocate outside the compiled graph
        model(**_step_inputs(cache, 0))
    generator = torch.Generator(device="cuda").manual_seed(1)
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            tensor.copy_(
                torch.randn(tensor.shape, generator=generator, device="cuda").to(tensor.dtype)
            )
        layer.cumulative_length.fill_(CONTEXT)
    return cache


def test_flash_decode_runs_many_items_at_a_long_context(monkeypatch):
    from megabake import compiler, make_backend

    # The flash body is table-launch only.
    monkeypatch.setattr(compiler, "_TABLE_LAUNCH_OPS", 0)
    # Pin the stage size that used to deadlock with the too-tight register
    # budget. If the lent shared memory cannot hold it, codegen lowers it and
    # the tile_n assertion below fails rather than silently skipping the path.
    monkeypatch.setenv("MEGABAKE_FLASH_TILE_N", "144")
    torch.backends.cuda.enable_cudnn_sdp(False)
    model = _model()
    reference_cache = _filled_cache(model, CAPACITY)
    cache = _filled_cache(model, CAPACITY)

    torch._dynamo.reset()
    backend = make_backend(mode="decode", compile_kernel=True, cache=False, scheduler="phase")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        expected = model(**_step_inputs(reference_cache, CONTEXT)).logits
        actual = compiled(**_step_inputs(cache, CONTEXT)).logits
        torch.cuda.synchronize()

    torch.testing.assert_close(actual.float(), expected.float(), atol=LOGIT_ATOL, rtol=0)

    compiled_kernel = backend.megabake_last_compiled
    phases = compiled_kernel.plan.phases
    assert compiled_kernel.generated.launch.launch_policy == "megabake_cooperative_table"
    flash_phases = [phase for phase in phases if phase.body.provider == "flash_decode"]
    assert len(flash_phases) == LAYERS
    assert all(phase.body.name == "attention_flash_decode" for phase in flash_phases)

    source = compiled_kernel.generated.source
    assert "FlashDecodeSm90(" in source
    assert "tile_n=144" in source
    assert ".prepare(dynamic_addresses)" in source
    assert "flash_values[0]" in source
    assert "phase_descriptors(" in source
    # The integration must not regress to the exact 64K register budget that
    # left ptxas free to drop setmaxnreg from the flash body (a 256-thread
    # launch without the idle producer warpgroup gives every thread 255 regs).
    assert ("setmaxregister_increase(216)" in source) or ("block=[256, 1, 1]" in source)
