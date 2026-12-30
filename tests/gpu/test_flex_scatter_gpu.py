"""On an SM90 GPU: flex_attention with arbitrary score/mask mods (prefill and
decode), a 16,384-key prefill in constant scratch, and in-place index_put_ /
index_copy_ / slice_scatter mutations of graph inputs, each against eager."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0),
    reason="requires an SM90 CUDA device",
)


def _compile(model, mode, *inputs):
    from megabake import make_backend

    torch._dynamo.reset()
    backend = make_backend(mode=mode, compile_kernel=True, cache=False)
    with torch.no_grad():
        actual = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)(*inputs)
    return backend, actual


def _rel(actual, expected):
    return ((actual.double() - expected.double()).norm() / expected.double().norm()).item()


def _exact(q, k, v, keep, cap=30.0, slopes=None):
    groups = q.shape[1] // k.shape[1]
    kk, vv = k.double().repeat_interleave(groups, 1), v.double().repeat_interleave(groups, 1)
    s = (q.double() @ kk.transpose(-1, -2)) * q.shape[-1] ** -0.5
    s = cap * torch.tanh(s / cap)
    if slopes is not None:
        qi = torch.arange(q.shape[2], device=q.device)[:, None]
        ki = torch.arange(k.shape[2], device=q.device)[None, :]
        s = s + slopes.double()[None, :, None, None] * (ki - qi)
    return torch.softmax(s.masked_fill(~keep, float("-inf")), -1) @ vv


def test_flex_prefill_mods_match_eager_flex():
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    class Flex(torch.nn.Module):
        def forward(self, q, k, v, slopes, padding):
            def score_mod(score, b, h, q_idx, kv_idx):
                return 30.0 * torch.tanh(score / 30.0) + slopes[h] * (kv_idx - q_idx)

            def mask_mod(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & (kv_idx > q_idx - 16) & padding[b, kv_idx]

            mask = create_block_mask(mask_mod, q.shape[0], 1, q.shape[2], k.shape[2], device=q.device)
            return flex_attention(q, k, v, score_mod=score_mod, block_mask=mask)

    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 40, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    slopes = torch.tensor([0.5, 0.25, 0.125, 0.0625], device="cuda")
    padding = torch.ones(2, 40, dtype=torch.bool, device="cuda")
    padding[1, 30:] = False
    with torch.no_grad():
        expected = Flex()(q, k, v, slopes, padding)
    backend, actual = _compile(Flex(), "prefill", q, k, v, slopes, padding)
    ki, qi = torch.arange(40, device="cuda")[None, :], torch.arange(40, device="cuda")[:, None]
    keep = ((qi >= ki) & (ki > qi - 16))[None, None] & padding[:, None, None, :]
    exact = _exact(q, k, v, keep, slopes=slopes)
    assert _rel(actual, exact) <= _rel(expected, exact) * 1.25 + 1e-3
    assert [p.body.provider for p in backend.megabake_last_compiled.plan.phases] == ["attention"]


def test_flex_decode_bounds_keys_and_tests_the_rest(monkeypatch):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    class Decode(torch.nn.Module):
        def forward(self, q, k, v, position, padding):
            def score_mod(score, b, h, q_idx, kv_idx):
                return 30.0 * torch.tanh(score / 30.0)

            def mask_mod(b, h, q_idx, kv_idx):
                pos = q_idx + position
                return (kv_idx <= pos) & (kv_idx > pos - 24) & padding[b, kv_idx]

            mask = create_block_mask(mask_mod, q.shape[0], 1, 1, k.shape[2], device=q.device)
            return flex_attention(q, k, v, score_mod=score_mod, block_mask=mask, enable_gqa=True)

    torch.manual_seed(0)
    q = torch.randn(2, 8, 1, 64, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(2, 2, 300, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    position = torch.tensor(180, device="cuda")
    padding = torch.ones(2, 300, dtype=torch.bool, device="cuda")
    padding[0, 170:175] = False
    _, actual = _compile(Decode(), "decode", q, k, v, position, padding)
    ki = torch.arange(300, device="cuda")
    keep = ((ki <= 180) & (ki > 156))[None, None, None] & padding[:, None, None, :]
    with torch.no_grad():
        expected = Decode()(q, k, v, position, padding)
    exact = _exact(q, k, v, keep)
    assert _rel(actual, exact) <= _rel(expected, exact) * 1.25 + 1e-3


def test_prefill_at_16384_keys_runs_in_constant_scratch():
    class Attention(torch.nn.Module):
        def forward(self, q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(0)
    q = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(1, 2, 16384, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    backend, actual = _compile(Attention(), "prefill", q, k, v)
    exact = _exact(q, k, v, torch.ones(1, 1, 16, 16384, dtype=torch.bool, device="cuda"), cap=1e9)
    assert _rel(actual, exact) < 0.01
    (selected,) = [s for s in backend.megabake_last_compiled.plan.selection.selections if s.program.family == "attention"]
    # Constant in the keys: the row body's score tiles, or the tensor-core
    # body's staged Q rows and double-buffered 64-key K and V tiles (48 KiB at head_dim 64).
    from megabake.backends.cuda.bodies.attention.prefill import prefill_mma_target_scratch_bytes

    assert selected.body.scratch.size_bytes <= max(
        4 * (128 + 64) * 4,
        prefill_mma_target_scratch_bytes(64, 228 * 1024),
    )


@pytest.mark.parametrize("kind", ["index_put_", "index_copy_", "slice_scatter"])
def test_inplace_scatters_into_inputs(kind):
    class Write(torch.nn.Module):
        def forward(self, base, rows, index):
            if kind == "index_put_":
                base[:, index] = rows
            elif kind == "index_copy_":
                base.index_copy_(1, index, rows)
            else:
                base.copy_(torch.slice_scatter(base, rows, dim=1, start=3, end=5))
            return base.sum(dim=-1)

    torch.manual_seed(0)
    base = torch.randn(4, 16, 64, device="cuda", dtype=torch.bfloat16)
    rows = torch.randn(4, 2, 64, device="cuda", dtype=torch.bfloat16)
    index = torch.tensor([3, 4], device="cuda")
    reference = base.clone()
    with torch.no_grad():
        expected = Write()(reference, rows, index)
    actual_base = base.clone()
    backend, actual = _compile(Write(), "decode", actual_base, rows, index)
    torch.testing.assert_close(actual_base, reference, rtol=0, atol=0)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.1)
    programs = [s.program for s in backend.megabake_last_compiled.plan.selection.selections]
    # Written in place into the input (a scatter program, or the copy_ into a
    # slice view that reinplacing makes of slice_scatter): no owned copy.
    assert any(not p.store.owns_storage for p in programs)
