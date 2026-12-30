"""CUDA backend hardware tree, cost model, persistent scheduler, and config tests."""

from __future__ import annotations

import torch
from torch import nn

from megabake import (
    assign_storage,
    canonicalize_graph,
    derive_dependencies,
    form_regions,
    import_fx,
    lower_semantics,
    make_backend,
    make_phase_schedule,
    select_bodies,
)
from megabake.backends import SelectionPolicy, backend_for_architecture
from megabake.backends.cuda.config import env_bool, env_int
from megabake.backends.cuda.hardware.device import (
    load_spec,
    spec_for_architecture,
    spec_names,
    tree_for_target,
)
from megabake.backends.cuda.planning.costmodel import (
    plan_bounds,
    plan_intervals,
)
from megabake.backends.cuda.planning.scheduler import plan_cuda_execution


def test_cuda_device_specs_cover_ampere_hopper_blackwell() -> None:
    names = set(spec_names())
    assert {"a100", "h100", "b200"} <= names

    h100 = load_spec("h100")
    assert h100.family == "hopper"
    assert "sm90a" in h100.architectures

    assert spec_for_architecture("sm80").family == "ampere"
    assert spec_for_architecture("sm90a").family == "hopper"
    assert spec_for_architecture("sm100").family == "blackwell"

    target = backend_for_architecture("sm90a").target_facts_for("sm90a")
    assert tree_for_target(target).family == "hopper"


def test_cuda_config_helpers(monkeypatch) -> None:
    monkeypatch.setenv("MEGABAKE_TEST_FLAG", "1")
    monkeypatch.setenv("MEGABAKE_TEST_INT", "42")
    assert env_bool("MEGABAKE_TEST_FLAG", False) is True
    assert env_int("MEGABAKE_TEST_INT", 0) == 42
    monkeypatch.delenv("MEGABAKE_TEST_FLAG")
    assert env_bool("MEGABAKE_TEST_FLAG", False) is False


def test_cuda_scheduler_and_costmodel_on_mlp() -> None:
    class _GatedMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(128, 256, bias=False)
            self.up = nn.Linear(128, 256, bias=False)
            self.down = nn.Linear(256, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))

    torch.manual_seed(2)
    model = _GatedMlp().to(torch.bfloat16).eval()
    x = torch.randn(1, 128, dtype=torch.bfloat16)
    torch._dynamo.reset()
    cap = make_backend(mode="decode", compile_kernel=False, cache=False)
    with torch.no_grad():
        torch.compile(model, backend=cap, fullgraph=True, dynamic=False)(x)
    prepared = cap.megabake_last_prepared
    regions = form_regions(
        canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
    )
    target = backend_for_architecture("sm90a").target_facts_for("sm90a")
    selection = select_bodies(regions, target=target, policy=SelectionPolicy(mode="decode"))
    schedule = make_phase_schedule(selection, derive_dependencies(selection))
    plan = assign_storage(schedule)

    exec_plan = plan_cuda_execution(plan)
    assert len(exec_plan.phases) > 0
    assert exec_plan.launch.worker_count > 0
    assert exec_plan.launch.threads_per_worker > 0

    tree = tree_for_target(target)
    intervals = plan_intervals(exec_plan, tree)
    bounds = plan_bounds([pi.interval for pi in intervals], tree)
    assert len(intervals) > 0
    assert bounds.b0 > 0.0
    assert bounds.b3 >= bounds.b0
