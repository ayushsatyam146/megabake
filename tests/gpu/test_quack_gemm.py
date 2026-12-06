"""quack's Hopper GEMM as MegaBake's table-GEMM body (MEGABAKE_QUACK_GEMM=1,
``bodies/cuda/sm90/quack_gemm.py``): plain, bias, residual (quack's C
operand), paired SiLU*up and forced split-K linears in the table launch,
against an FP32 reference, at full and partial token tiles."""

from __future__ import annotations

import copy
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("MEGABAKE_RUN_GPU_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0) != (9, 0),
    reason="quack GEMM tests require an SM90 CUDA device",
)

HIDDEN = 1024
FEATURES = 1536


@pytest.fixture
def quack_launch(monkeypatch):
    from megabake import compiler

    monkeypatch.setattr(compiler, "_TABLE_LAUNCH_OPS", 0)
    monkeypatch.setenv("MEGABAKE_QUACK_GEMM", "1")
    # Every projection stays a table GEMM (no CUDA-core GEMV).
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    monkeypatch.setenv("MEGABAKE_GEMV_PAIRED", "0")


class Linears(torch.nn.Module):
    """Two plain linears, a biased one, two residual adds and a SiLU*up MLP."""

    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.second = torch.nn.Linear(HIDDEN, FEATURES, bias=True)
        self.back = torch.nn.Linear(FEATURES, HIDDEN, bias=False)
        self.gate = torch.nn.Linear(HIDDEN, FEATURES, bias=False)
        self.up = torch.nn.Linear(HIDDEN, FEATURES, bias=False)
        self.down = torch.nn.Linear(FEATURES, HIDDEN, bias=False)

    def forward(self, x):
        h = self.first(x)
        h = h + self.back(torch.relu(self.second(h)))
        return h + self.down(torch.nn.functional.silu(self.gate(h)) * self.up(h))


def _run(tokens, tmp_path):
    from megabake import make_backend

    torch.manual_seed(3)
    model = Linears().cuda().to(torch.bfloat16).eval()
    for parameter in model.parameters():
        parameter.data.mul_(0.05)
    exact_model = copy.deepcopy(model).float()
    backend = make_backend(
        mode="decode", compile_kernel=True, cache=False, dump_dir=tmp_path, scheduler="phase"
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        for seed in range(2):
            torch.manual_seed(100 + seed)
            x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
            actual = optimized(x).float()
            expected = model(x).float()
            exact = exact_model(x.float())
            error = (actual - exact).norm() / exact.norm()
            eager_error = (expected - exact).norm() / exact.norm()
            assert error <= 1.25 * eager_error + 1e-3, (error.item(), eager_error.item())
    return backend.megabake_last_compiled


@pytest.mark.parametrize("tokens", [1, 8, 32, 40, 64])
def test_quack_table_gemms_match_fp32(tmp_path, quack_launch, tokens):
    compiled = _run(tokens, tmp_path)
    gemm_phases = [phase for phase in compiled.plan.phases if phase.body.name.startswith(("quack_", "g0_range_"))]
    assert {phase.body.provider for phase in gemm_phases} == {"quack_sm90"}
    names = [phase.body.name for phase in gemm_phases]
    # first, second (bias), back (residual), gate/up (paired), down (residual)
    assert len(names) == 5, names
    assert sum(name.endswith("_paired_epilogue") for name in names) == 1
    source = compiled.generated.source
    assert "QuackGemmSm90(" in source
    # The residual comes in as quack's C operand (TMA), not per element. A
    # one-token residual squeezes to 1-D, indistinguishable from a bias
    # operand, so it stays a per-element load.
    if tokens > 1:
        # A workspace residual is aliased with D and accumulated by the TMA
        # reduce-add atom; a non-aliased residual arrives as quack's C operand.
        assert (
            "add_to_output=True" in source
            or ("c_operand=" in source and "epilogue_c_address=" in source)
        )
    assert ".produce_table(" not in source


def test_quack_runs_forced_split_k(tmp_path, quack_launch, monkeypatch):
    """A forced split-K plan reaches quack's serial split-K path and matches."""
    monkeypatch.setenv("MEGABAKE_SPLIT_K_FORCE", "16,16:2;24,16:2;16,24:3")
    compiled = _run(32, tmp_path)
    source = compiled.generated.source
    assert "QuackGemmSm90(" in source
    assert "split_k=2" in source or "split_k=3" in source
