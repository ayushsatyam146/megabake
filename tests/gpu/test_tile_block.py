"""GPU correctness tests for coalesced outer-axis reductions and dual-mode TileBlock bodies."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

import megabake  # noqa: F401 - registers backend="megabake"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("MEGABAKE_RUN_GPU_TESTS") != "1",
    reason="requires CUDA and MEGABAKE_RUN_GPU_TESTS=1",
)


@pytest.mark.parametrize("v_size", [16, 32, 50, 128])
@pytest.mark.parametrize(
    "op,dtype",
    [
        ("sum", torch.float32),
        ("amax", torch.float32),
        ("sum", torch.bfloat16),
    ],
)
def test_coalesced_outer_axis_reduction_gpu(v_size: int, op: str, dtype: torch.dtype) -> None:
    torch._dynamo.reset()

    class OuterReduce(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.sum(dim=-2) if op == "sum" else x.amax(dim=-2)

    torch.manual_seed(0)
    x = torch.randn(1, 16, 64, v_size, device="cuda", dtype=dtype)
    mod = OuterReduce().cuda().eval()
    compiled = torch.compile(mod, backend="megabake", fullgraph=True, dynamic=False)
    with torch.no_grad():
        expected = mod(x)
        actual = compiled(x)
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    else:
        rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert rel_l2 < 2e-2, f"BF16 outer reduction rel_l2={rel_l2:.4f}"


class _GDNStep(torch.nn.Module):
    def forward(self, q, k, v, g, beta, state):
        q_f = q.float()
        k_f = k.float()
        q_n = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + 1e-6) * (q.shape[-1] ** -0.5)
        k_n = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + 1e-6)
        s = state * torch.exp(g).unsqueeze(-1).unsqueeze(-1)
        kv_mem = (s * k_n.unsqueeze(-1)).sum(dim=-2)
        delta = (v.float() - kv_mem) * beta.float().unsqueeze(-1)
        s_new = s + k_n.unsqueeze(-1) * delta.unsqueeze(-2)
        out = (s_new * q_n.unsqueeze(-1)).sum(dim=-2).to(v.dtype)
        state.copy_(s_new)
        return out


@pytest.mark.parametrize(
    "heads,k_dim,v_dim",
    [
        (16, 128, 128),  # cta_wide (128 tiles <= workers)
        (128, 128, 128),  # warp_autonomous (>workers, 0 CTA barriers)
        (8, 64, 50),  # non-power-of-2 V scalar fallback
    ],
)
def test_tile_block_gdn_multistep_inplace_state_gpu(heads: int, k_dim: int, v_dim: int) -> None:
    torch._dynamo.reset()
    torch.manual_seed(42)
    q = torch.randn(1, heads, k_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, heads, k_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, heads, v_dim, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(1, heads, device="cuda", dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn(1, heads, device="cuda", dtype=torch.bfloat16))
    s_ref = torch.randn(1, heads, k_dim, v_dim, device="cuda", dtype=torch.float32)
    s_mb = s_ref.clone()

    mod = _GDNStep().cuda().eval()
    compiled = torch.compile(
        mod, backend="megabake", fullgraph=True, dynamic=False, options={"cudagraphs": True}
    )
    with torch.no_grad():
        for _ in range(3):
            out_ref = mod(q, k, v, g, beta, s_ref)
            out_mb = compiled(q, k, v, g, beta, s_mb)
            torch.testing.assert_close(out_mb, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(s_mb, s_ref, atol=1e-4, rtol=1e-4)


def test_tile_block_gla_and_downstream_gated_rmsnorm_gpu() -> None:
    torch._dynamo.reset()

    class GLAWithGatedNorm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(128, dtype=torch.bfloat16))

        def forward(self, q, k, v, decay, z, state):
            s = state * decay.unsqueeze(-1) + k.unsqueeze(-1) * v.unsqueeze(-2)
            out = (s * q.unsqueeze(-1)).sum(dim=-2).to(v.dtype)
            state.copy_(s)
            h_f = out.float()
            var = h_f.pow(2).mean(dim=-1, keepdim=True)
            normed = (h_f * torch.rsqrt(var + 1e-6)).to(v.dtype) * self.weight
            return (normed * F.silu(z.float())).to(v.dtype)

    torch.manual_seed(7)
    q = torch.randn(1, 16, 64, device="cuda", dtype=torch.float32)
    k = torch.randn(1, 16, 64, device="cuda", dtype=torch.float32)
    v = torch.randn(1, 16, 128, device="cuda", dtype=torch.bfloat16)
    decay = torch.sigmoid(torch.randn(1, 16, 64, device="cuda", dtype=torch.float32))
    z = torch.randn(1, 16, 128, device="cuda", dtype=torch.bfloat16)
    s_ref = torch.randn(1, 16, 64, 128, device="cuda", dtype=torch.float32)
    s_mb = s_ref.clone()

    mod = GLAWithGatedNorm().cuda().eval()
    compiled = torch.compile(mod, backend="megabake", fullgraph=True, dynamic=False)
    with torch.no_grad():
        out_ref = mod(q, k, v, decay, z, s_ref)
        out_mb = compiled(q, k, v, decay, z, s_mb)
    torch.testing.assert_close(out_mb, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(s_mb, s_ref, atol=1e-4, rtol=1e-4)


def test_thread_1d_conv1d_update_silu_gpu() -> None:
    torch._dynamo.reset()

    class CausalConv1dUpdate(torch.nn.Module):
        def forward(self, conv_state, new_x, weight):
            cat = torch.cat([conv_state, new_x], dim=-1)
            conv_state.copy_(cat[:, :, 1:])
            conv_out = F.conv1d(cat, weight, groups=conv_state.shape[1])
            return F.silu(conv_out[:, :, 1:2])

    torch.manual_seed(11)
    st_ref = torch.randn(1, 6144, 4, device="cuda", dtype=torch.bfloat16)
    st_mb = st_ref.clone()
    new_x = torch.randn(1, 6144, 1, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(6144, 1, 4, device="cuda", dtype=torch.bfloat16) * 0.2

    mod = CausalConv1dUpdate().cuda().eval()
    compiled = torch.compile(mod, backend="megabake", fullgraph=True, dynamic=False)
    with torch.no_grad():
        for _ in range(3):
            out_ref = mod(st_ref, new_x, w)
            out_mb = compiled(st_mb, new_x, w)
            torch.testing.assert_close(out_mb, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(st_mb, st_ref, atol=0.0, rtol=0.0)


def test_partial_rotate_half_rope_gpu() -> None:
    torch._dynamo.reset()

    class PartialRotateHalf(torch.nn.Module):
        def forward(self, x, cos, sin):
            rot_dim = cos.shape[-1]
            half = rot_dim // 2
            x_rot = x[..., :rot_dim]
            x_pass = x[..., rot_dim:]
            rot = x_rot * cos + torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1) * sin
            return torch.cat((rot, x_pass), dim=-1)

    torch.manual_seed(13)
    x = torch.randn(1, 8, 1, 256, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)

    mod = PartialRotateHalf().cuda().eval()
    compiled = torch.compile(mod, backend="megabake", fullgraph=True, dynamic=False)
    with torch.no_grad():
        out_ref = mod(x, cos, sin)
        out_mb = compiled(x, cos, sin)
    torch.testing.assert_close(out_mb, out_ref, atol=1e-2, rtol=1e-2)
