"""Regime-1 warp-row contractions (bodies/cuda/contraction.py) on the GPU:
decode GEMVs in a table launch against eager PyTorch, in BF16 and FP16, with
a K tail, an epilogue, a paired gate * up, and a counted chain."""

from __future__ import annotations

import pytest
import torch

import megabake

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _compile(model, monkeypatch):
    torch._dynamo.reset()
    backend = megabake.make_backend(compile_kernel=True, cache=False, mode="decode", scheduler="phase")
    return backend, torch.compile(model, backend=backend, fullgraph=True, dynamic=False)


def _bodies(backend) -> list[str]:
    return [phase.body.name for phase in backend.megabake_last_compiled.plan.phases]


class _Projections(torch.nn.Module):
    """Independent projections of one row (q/k/v-like), one with a bias and
    a residual, so the interval holds several warp-row bodies."""

    def __init__(self, k: int, widths: tuple[int, ...], dtype: torch.dtype):
        super().__init__()
        self.weights = torch.nn.ParameterList(
            torch.nn.Parameter(torch.randn(n, k, device="cuda", dtype=dtype) / k**0.5) for n in widths
        )
        self.bias = torch.nn.Parameter(torch.randn(widths[0], device="cuda", dtype=dtype))

    def forward(self, x, residual):
        first = torch.nn.functional.linear(x, self.weights[0], self.bias) + residual
        return (first, *(x @ weight.t() for weight in self.weights[1:]))


@pytest.mark.parametrize(
    ("dtype", "k"),
    [(torch.bfloat16, 2048), (torch.float16, 2048), (torch.bfloat16, 1152), (torch.float16, 2560)],
)
def test_warp_row_projections_match_eager(monkeypatch, dtype, k):
    torch.manual_seed(0)
    widths = (2048, 512, 512)
    model = _Projections(k, widths, dtype)
    x = torch.randn(1, k, device="cuda", dtype=dtype)
    residual = torch.randn(1, widths[0], device="cuda", dtype=dtype)
    backend, compiled = _compile(model, monkeypatch)
    with torch.no_grad():
        expected = model(x, residual)
        for _ in range(2):
            actual = compiled(x, residual)
    names = _bodies(backend)
    assert sum(name.startswith("contraction_r") for name in names) == len(widths), names
    for got, want in zip(actual, expected, strict=True):
        error = (got.float() - want.float()).norm() / want.float().norm()
        assert error < 1e-2, error


class _GatedMlp(torch.nn.Module):
    """Llama's MLP on one row: paired gate * up (SiLU), then down with a
    residual add, which counts on the paired body's tile counters."""

    def __init__(self, hidden: int = 2048, intermediate: int = 8192):
        super().__init__()
        self.gate = torch.nn.Linear(hidden, intermediate, bias=False, device="cuda", dtype=torch.bfloat16)
        self.up = torch.nn.Linear(hidden, intermediate, bias=False, device="cuda", dtype=torch.bfloat16)
        self.down = torch.nn.Linear(intermediate, hidden, bias=False, device="cuda", dtype=torch.bfloat16)

    def forward(self, x):
        return x + self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))


def test_warp_row_paired_mlp_matches_eager(monkeypatch):
    torch.manual_seed(1)
    model = _GatedMlp()
    x = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
    backend, compiled = _compile(model, monkeypatch)
    with torch.no_grad():
        expected = model(x)
        for _ in range(3):
            actual = compiled(x)
    names = _bodies(backend)
    assert any(name.startswith("contraction_r") and "_paired" in name for name in names), names
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error < 1e-2, error
