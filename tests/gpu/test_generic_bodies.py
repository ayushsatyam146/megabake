"""Consolidated GPU smoke tests for generic map, reduction, contraction, norm, RoPE, and view bodies."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from megabake.frontend import make_backend

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("MEGABAKE_RUN_GPU_TESTS") != "1",
    reason="requires CUDA and MEGABAKE_RUN_GPU_TESTS=1",
)


def _check(model: torch.nn.Module, *inputs: torch.Tensor, atol: float = 1e-2, rtol: float = 1e-2) -> None:
    model = model.eval().cuda()
    cuda_inputs = tuple(x.cuda() for x in inputs)
    backend = make_backend(mode="prefill", compile_kernel=True, cache=False, scheduler="phase")
    compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        expected = model(*cuda_inputs)
        actual = compiled(*cuda_inputs)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_generic_map_and_view_ops() -> None:
    class Model(torch.nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            z = F.silu(x) * y.transpose(0, 1).contiguous()
            return z + z.reshape(x.shape)

    _check(Model(), torch.randn(16, 32, dtype=torch.bfloat16), torch.randn(32, 16, dtype=torch.bfloat16))


def test_generic_reduction_and_layer_norm() -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = torch.nn.LayerNorm(64, dtype=torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.ln(x)
            return y - y.mean(dim=-1, keepdim=True)

    _check(Model(), torch.randn(8, 64, dtype=torch.bfloat16))


def test_rms_norm_and_rope_rotate_half() -> None:
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16))

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            rstd = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            normed = (x.float() * rstd).to(x.dtype) * self.weight
            return normed * cos + rotate_half(normed) * sin

    x = torch.randn(1, 4, 8, 64, dtype=torch.bfloat16)
    cos = torch.randn(1, 1, 8, 64, dtype=torch.bfloat16)
    sin = torch.randn(1, 1, 8, 64, dtype=torch.bfloat16)
    _check(Model(), x, cos, sin, atol=2e-2, rtol=2e-2)


def test_generic_contraction_fallback_matches_eager() -> None:
    class Model(torch.nn.Module):
        def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return F.linear(x, w)

    # Odd shapes bypass aligned Hopper TMA tiles and exercise generic_contraction.
    _check(Model(), torch.randn(5, 37, dtype=torch.float32), torch.randn(19, 37, dtype=torch.float32), atol=1e-4, rtol=1e-4)
