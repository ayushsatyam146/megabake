"""Schedule rules of docs/decode-dataflow-plan.md steps 3 and 4: RMSNorms
folded into the GEMMs around them, and counted GEMM -> GEMM edges at more
than one token row into split-K consumers. Plans of the 2-layer SmolLM
architecture at 32 prefill rows (one 32-row token tile), built on the CPU."""

from __future__ import annotations

import pytest
import torch

from megabake import assign_storage, derive_dependencies, emit_cute, make_phase_schedule
from megabake import select_bodies, verify_plan
from megabake.bodies import SelectionPolicy
from megabake.bodies.catalog import launch_options
from megabake.fx_handler.export import capture_exported_program
from megabake.graph import import_fx
from megabake.lowering import canonicalize_semantics
from megabake.regions import form_regions
from tests.fixtures import SMOLLM_MODEL_NAME, SmolLMArchitecture
from tests.unit.test_task31_full_model import _target

# SmolLM-135M shapes (output tiles, K tiles): q/o (9, 9), k/v (3, 9),
# down (9, 24), vocabulary (768, 9); gate/up (24, 9) stays whole.
SPLITS = "9,9:3;3,9:3;9,24:4;768,9:3"


def _prefill_plan(monkeypatch, tokens: int = 32, **env: str):
    monkeypatch.setenv("MEGABAKE_SPLIT_K_FORCE", SPLITS)
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    torch.manual_seed(7)
    model = SmolLMArchitecture(layers=2, device="cpu", dtype=torch.bfloat16)
    args = (torch.zeros(1, tokens, dtype=torch.int64), torch.ones(1, tokens, dtype=torch.int64))
    capture = capture_exported_program(
        torch.export.export(model, args), args=args, model=model, model_name=SMOLLM_MODEL_NAME
    )
    graph = form_regions(canonicalize_semantics(import_fx(capture.graph, capture.context)))
    policy = SelectionPolicy(
        mode="prefill", table_launch=True, target_options=launch_options(graph, _target(), True)
    )
    selection = select_bodies(graph, _target(), policy)
    plan = assign_storage(make_phase_schedule(selection, derive_dependencies(selection)))
    verify_plan(plan)
    return plan


def _barriers(plan) -> int:
    return sum(phase.barrier is not None for phase in plan.phases)


def _decode_plan(monkeypatch, **env: str):
    """The 2-layer stateful decode plan (one token row), every projection a
    split GEMM."""
    from tests.unit.test_task31_full_model import _table_decode_plan

    monkeypatch.setenv("MEGABAKE_SPLIT_K_FORCE", SPLITS)
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    monkeypatch.setenv("MEGABAKE_NORM_FOLD", "1")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return _table_decode_plan(monkeypatch, "1")


def test_norms_between_gemms_fold_into_them(monkeypatch, tmp_path):
    # Split-K norm folding is implemented on the G0 swapAB body (_spread_tokens).
    plan = _decode_plan(monkeypatch, MEGABAKE_QUACK_GEMM="0")
    by_region = {phase.region_id: phase for phase in plan.phases}
    folded = [phase for phase in plan.phases if phase.folded]
    # Each layer's two norms and the final one; the first follows the
    # embedding gather, not a GEMM, and keeps its phase.
    assert len(folded) == 4
    for phase in folded:
        producer = by_region[phase.folded]
        assert producer.body.name.startswith("g0_range_swapab_")
        assert "_epilogue" in producer.body.name
        # The producer and the norm share an interval; the norm closes it.
        assert plan.phases[phase.index - 1].barrier is None
        assert phase.barrier is not None
        readers = [item for item in plan.phases if phase.region_id in item.dependencies]
        assert readers and all(item.body.name.startswith("g0_range_swapab_") for item in readers)
    baseline = _decode_plan(monkeypatch, MEGABAKE_QUACK_GEMM="0", MEGABAKE_NORM_FOLD="0")
    assert not any(phase.folded for phase in baseline.phases)
    # 4 norms fold, eliminating the producer->norm barriers and the remaining
    # norm->consumer barriers not already replaced by staggered norm counters.
    assert _barriers(baseline) > _barriers(plan)
    assert _barriers(baseline) == _barriers(plan) + 2
    source = emit_cute(plan, tmp_path, table=True).source
    assert "fold=True" in source
    assert "fold_state=lambda" in source


def test_prefill_keeps_its_norms(monkeypatch):
    # The fold changes one rounding of each GEMM input element; prefill
    # stays bit-exact with eager.
    plan = _prefill_plan(monkeypatch, MEGABAKE_NORM_FOLD="1")
    assert not any(phase.folded for phase in plan.phases)


def test_norms_do_not_fold_by_default(monkeypatch):
    monkeypatch.delenv("MEGABAKE_NORM_FOLD", raising=False)
    from tests.unit.test_task31_full_model import _table_decode_plan

    monkeypatch.setenv("MEGABAKE_SPLIT_K_FORCE", SPLITS)
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    assert not any(phase.folded for phase in _table_decode_plan(monkeypatch, "1").phases)


def test_gemm_edges_count_at_32_rows_into_split_consumers(monkeypatch):
    plan = _prefill_plan(monkeypatch, MEGABAKE_NORM_FOLD="0")
    by_region = {phase.region_id: phase for phase in plan.phases}
    counted = [phase for phase in plan.phases if phase.counted]
    gemm_counted = [
        phase
        for phase in counted
        if by_region[phase.counted[0]].body.provider in ("g0_range", "quack_sm90")
    ]
    # Each layer's down projection on its dual-counted paired gate.up.
    assert len(gemm_counted) == 2
    for phase in gemm_counted:
        assert "_paired" in by_region[phase.counted[0]].body.name
        assert plan.phases[phase.index - 1].barrier is None
    baseline = _prefill_plan(monkeypatch, MEGABAKE_NORM_FOLD="0", MEGABAKE_COUNTED_BATCH="0")
    assert not any(phase.counted for phase in baseline.phases)
    assert _barriers(baseline) == _barriers(plan) + len(counted)


@pytest.mark.parametrize("tokens", [40])
def test_a_partial_token_tile_still_counts(monkeypatch, tokens):
    # 40 rows take a 64-row tile, which still holds every row.
    plan = _prefill_plan(monkeypatch, tokens=tokens)
    by_region = {phase.region_id: phase for phase in plan.phases}
    assert (
        sum(
            bool(phase.counted) and by_region[phase.counted[0]].body.provider != "generic"
            for phase in plan.phases
        )
        == 2
    )
