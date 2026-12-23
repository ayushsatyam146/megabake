"""Tensor-core prefill attention (attention_common._tensor_core_prefill_body)
against eager PyTorch: SDPA causal with GQA, eager-style softmax with
rounded probabilities, an explicit additive mask, head_dim 80 and 128, FP16,
and a sequence that is not a multiple of the tiles."""

from __future__ import annotations

import pytest
import torch

import megabake

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(autouse=True)
def _no_cudnn_sdp():
    # The eager reference: cuDNN's SDPA sublibraries fail to load on some boxes.
    previous = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(False)
    yield
    torch.backends.cuda.enable_cudnn_sdp(previous)


class _Sdpa(torch.nn.Module):
    def __init__(self, groups: int):
        super().__init__()
        self.groups = groups

    def forward(self, q, k, v):
        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)


class _EagerSoftmax(torch.nn.Module):
    """Hugging Face eager attention: BF16 scores, causal mask, FP32 softmax
    rounded back to BF16 before ``@ value``."""

    def forward(self, q, k, v, mask):
        scores = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5 + mask
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        return probabilities @ v


def _compile(model):
    torch._dynamo.reset()
    backend = megabake.make_backend(compile_kernel=True, cache=False, mode="prefill", scheduler="phase")
    return backend, torch.compile(model, backend=backend, fullgraph=True, dynamic=False)


def _error(actual, expected) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _uses_mma_body(backend) -> bool:
    return "mma_16816(" in backend.megabake_last_compiled.generated.source


@pytest.mark.parametrize(
    ("heads", "kv_heads", "length", "head_dim", "dtype"),
    [
        (8, 2, 128, 64, torch.bfloat16),
        (4, 4, 100, 128, torch.bfloat16),
        (4, 1, 77, 80, torch.float16),
    ],
)
def test_prefill_sdpa_causal_matches_eager(heads, kv_heads, length, head_dim, dtype):
    torch.manual_seed(0)
    q = torch.randn(1, heads, length, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(1, kv_heads, length, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(1, kv_heads, length, head_dim, device="cuda", dtype=dtype)
    model = _Sdpa(heads // kv_heads)
    backend, compiled = _compile(model)
    with torch.no_grad():
        expected = model(q, k, v)
        actual = compiled(q, k, v)
    assert _uses_mma_body(backend)
    assert _error(actual, expected) < 1e-2


def test_prefill_eager_rounded_probabilities_match():
    torch.manual_seed(1)
    length, head_dim = 96, 64
    q = torch.randn(1, 4, length, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 4, length, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 4, length, head_dim, device="cuda", dtype=torch.bfloat16)
    mask = torch.full((length, length), float("-inf"), device="cuda").triu(1).to(torch.bfloat16)[None, None]
    model = _EagerSoftmax()
    backend, compiled = _compile(model)
    with torch.no_grad():
        expected = model(q, k, v, mask)
        actual = compiled(q, k, v, mask)
    assert _uses_mma_body(backend)
    assert _error(actual, expected) < 1e-2
