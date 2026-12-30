"""Core planner, candidate search, plan verification, traffic accounting, cache, doctor, CLI."""

from __future__ import annotations

import torch
from torch import nn

from megabake import (
    PlanCache,
    assign_storage,
    canonicalize_graph,
    derive_dependencies,
    form_regions,
    import_fx,
    lower_semantics,
    make_backend,
    make_phase_schedule,
    make_plan_key,
    select_bodies,
    verify_plan,
)
from megabake.accounting import plan_traffic
from megabake.backends import SelectionPolicy, backend_for_architecture
from megabake.doctor import format_checks, run_checks
from megabake.main import build_parser


class _TwoLayerMlp(nn.Module):
    def __init__(self, d: int = 64, h: int = 128) -> None:
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(torch.nn.functional.silu(self.w1(x)))


def _build_plan(mode: str = "decode"):
    torch.manual_seed(1)
    model = _TwoLayerMlp().to(torch.bfloat16).eval()
    x = torch.randn(1, 64, dtype=torch.bfloat16)
    torch._dynamo.reset()
    cap = make_backend(mode=mode, compile_kernel=False, cache=False)
    with torch.no_grad():
        torch.compile(model, backend=cap, fullgraph=True, dynamic=False)(x)
    prepared = cap.megabake_last_prepared
    regions = form_regions(
        canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
    )
    target = backend_for_architecture("sm90a").target_facts_for("sm90a")
    selection = select_bodies(regions, target=target, policy=SelectionPolicy(mode=mode))
    deps = derive_dependencies(selection)
    schedule = make_phase_schedule(selection, deps)
    plan = assign_storage(schedule)
    return prepared.context, plan


def test_planner_produces_verified_plan_with_accounting() -> None:
    _, plan = _build_plan(mode="decode")
    verify_plan(plan)

    assert len(plan.phases) > 0
    assert plan.launch.worker_count > 0
    assert plan.launch.threads_per_worker > 0

    traffic = plan_traffic(plan)
    assert len(traffic) == len(plan.phases)
    assert sum(t.bytes_read + t.bytes_written for t in traffic) > 0


def test_plan_cache_hit_and_miss_stability() -> None:
    ctx, plan = _build_plan(mode="decode")
    cache = PlanCache()

    key = make_plan_key(plan, ctx, device="h200")
    calls = 0

    def _compile():
        nonlocal calls
        calls += 1
        return plan

    first = cache.get_or_compile(key, _compile)
    assert first.hit is False
    assert calls == 1

    second = cache.get_or_compile(key, _compile)
    assert second.hit is True
    assert second.compiled is plan
    assert calls == 1

    other_key = make_plan_key(plan, ctx, device="b200")
    assert other_key != key


def test_doctor_and_cli_parser() -> None:
    checks = run_checks()
    assert len(checks) > 0
    formatted = format_checks(checks)
    assert "python" in formatted.lower()

    parser = build_parser()
    args = parser.parse_args(["doctor"])
    assert args.command == "doctor"
