"""CUDA codegen invariants, active-CTA turnstile gating, and SM80/SM90/SM100 bodies."""

from __future__ import annotations

import ast
import re

import torch
from torch import nn

from megabake import (
    assign_storage,
    canonicalize_graph,
    derive_dependencies,
    emit_kernel,
    form_regions,
    import_fx,
    lower_semantics,
    make_backend,
    make_phase_schedule,
    select_bodies,
)
from megabake.backends import SelectionPolicy, backend_for_architecture
from megabake.backends.cuda.bodies.sm80 import AMPERE_ARCHITECTURES
from megabake.backends.cuda.bodies.sm90 import HOPPER_ARCHITECTURES
from megabake.backends.cuda.bodies.sm100 import (
    BLACKWELL_ARCHITECTURES,
    SM100_TABLE_ADAPTER,
    BlackwellGemmBodyProvider,
)
from megabake.backends.cuda.codegen.writer import CodeWriter
from megabake.backends.cuda.planning.scheduler import plan_cuda_execution
from megabake.plan import KernelPlan


def _plan_for(module: nn.Module, x: torch.Tensor, *, arch: str, mode: str) -> KernelPlan:
    torch._dynamo.reset()
    cap = make_backend(mode=mode, compile_kernel=False, cache=False)
    with torch.no_grad():
        torch.compile(module, backend=cap, fullgraph=True, dynamic=False)(x)
    prepared = cap.megabake_last_prepared
    regions = form_regions(
        canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
    )
    target = backend_for_architecture(arch).target_facts_for(arch)
    selection = select_bodies(regions, target=target, policy=SelectionPolicy(mode=mode))
    schedule = make_phase_schedule(selection, derive_dependencies(selection))
    return plan_cuda_execution(assign_storage(schedule))


def test_code_writer_indentation_and_blocks() -> None:
    w = CodeWriter()
    with w.block("def f(x):"):
        with w.block("if x > 0:"):
            w.line("return x")
        w.line("return 0")
    src = w.render()
    ast.parse(src)
    assert "    if x > 0:\n        return x\n    return 0" in src


def test_cuda_emitter_produces_valid_syntax_and_guards_turnstile_signals(tmp_path) -> None:
    class _NormMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(128))
            self.gate = nn.Linear(128, 256, bias=False)
            self.up = nn.Linear(128, 256, bias=False)
            self.down = nn.Linear(256, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            h = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.w
            return x + self.down(torch.nn.functional.silu(self.gate(h)) * self.up(h))

    torch.manual_seed(3)
    model = _NormMlp().to(torch.bfloat16).eval()
    x = torch.randn(1, 128, dtype=torch.bfloat16)
    plan = _plan_for(model, x, arch="sm90a", mode="decode")

    generated = emit_kernel(plan, tmp_path)
    ast.parse(generated.source)

    # Regression guard: no mutable _HOISTED_LOADS global, and any turnstile
    # signal (`if _ts_sig != 0:`) MUST be nested strictly inside `if _rotated < _units:`.
    assert "_HOISTED_LOADS" not in generated.source
    if "if _ts_sig != 0:" in generated.source:
        rot_match = re.search(r"^( +)if _rotated < _units:", generated.source, re.MULTILINE)
        sig_match = re.search(r"^( +)if _ts_sig != 0:", generated.source, re.MULTILINE)
        assert rot_match is not None and sig_match is not None
        assert len(sig_match.group(1)) > len(rot_match.group(1)), (
            "Turnstile signal must be emitted inside `if _rotated < _units:` so idle CTAs never signal"
        )


def test_architecture_body_registrations_sm80_sm90_sm100(tmp_path) -> None:
    assert "sm80" in AMPERE_ARCHITECTURES
    assert "sm90a" in HOPPER_ARCHITECTURES
    assert "sm100" in BLACKWELL_ARCHITECTURES

    provider = BlackwellGemmBodyProvider()
    assert provider.provider_name == "blackwell_mma"
    assert SM100_TABLE_ADAPTER.provider_name == "sm100_tma"

    class _Linear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(128, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    model = _Linear().to(torch.bfloat16).eval()
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    plan = _plan_for(model, x, arch="sm100", mode="prefill")
    generated = emit_kernel(plan, tmp_path)
    ast.parse(generated.source)
