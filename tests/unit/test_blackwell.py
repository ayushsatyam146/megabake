from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from megabake.bodies import SelectionPolicy, validate_body_config
from megabake.bodies.catalog import get_candidates
from megabake.bodies.cuda.sm100.gemm import BlackwellGemmProvider, BlackwellLaunchOptions
from megabake.graph import import_fx
from megabake.ir import Constant
from megabake.lowering import canonicalize_semantics
from megabake.planner import select_bodies
from megabake.regions import form_regions
from tests.fixtures import (
    CachedDecodeAttention,
    _graph_ordered_inputs,
    cached_decode_inputs,
    capture_exported,
)
from tests.unit.test_bodies import _regions, _target


def _decode_graph():
    """A plain-PyTorch decode step: index_copy_ into static caches, then SDPA."""
    model = CachedDecodeAttention()
    inputs = cached_decode_inputs()
    capture = capture_exported(torch.export.export(model, inputs), args=inputs, model=model)
    return form_regions(canonicalize_semantics(import_fx(capture.graph, capture.context)))


class Gemm(torch.nn.Module):
    def forward(self, source, weight):
        return source @ weight.T


def _region():
    return next(
        r
        for r in _regions(
            Gemm(),
            torch.randn(5, 70, dtype=torch.bfloat16),
            torch.randn(33, 70, dtype=torch.bfloat16),
        )
        if r.tensor_programs[0].family == "contraction"
    )


@pytest.mark.parametrize("architecture", ["sm100", "sm103", "sm120", "sm121"])
def test_blackwell_provider_is_tensor_core_without_hopper_resources(architecture):
    target = _target(
        architecture=architecture, supports_wgmma=False, max_shared_memory_per_cta=99_328
    )
    result = get_candidates(_region(), target, SelectionPolicy())
    config = next(c for c in result.configurations if c.provider == "blackwell_mma")
    assert not any(c.provider == "g0_range" for c in result.configurations)
    assert config.tiles.mma_family == "mma.sync"
    assert config.scratch.size_bytes == 0
    assert not config.pipeline.async_operations
    validate_body_config(config, target, SelectionPolicy())


def test_blackwell_provider_rejects_other_targets_policy_and_changed_semantics():
    provider = BlackwellGemmProvider()
    region = _region()
    target = _target(architecture="sm121", supports_wgmma=False)
    assert not provider.get_candidates(region, _target(), SelectionPolicy()).configurations
    assert not provider.get_candidates(
        region, target, SelectionPolicy(allow_tuned=False)
    ).configurations
    program = region.tensor_programs[0]
    for changed in (
        replace(program, init=Constant(1, "torch.float32")),
        replace(program, post=Constant(0, "torch.bfloat16")),
    ):
        result = provider.get_candidates(
            replace(region, tensor_programs=(changed,)), target, SelectionPolicy()
        )
        assert not result.configurations


def test_sm100_cutlass_fork_table_definition(monkeypatch):
    from megabake.bodies.cuda.sm100 import table as sm100_table

    for stages in (1, 2):
        monkeypatch.setenv("MEGABAKE_SM100_PERSISTENT_STAGES", str(stages))
        definition = sm100_table.table_definition({"symbol": "gemm", "splits": 1}, (128, 8), "")
        assert "Sm100CutlassForkGemm" in definition
        assert f"acc_stages={stages}" in definition
    assert "Sm100CutlassForkGemm" in sm100_table.table_import()


@pytest.mark.parametrize("tile", ["64", "128"])
def test_sm100_tcgen_is_default_and_respects_policy(monkeypatch, tile):
    region = next(
        r
        for r in _regions(
            Gemm(),
            torch.randn(4, 128, dtype=torch.bfloat16),
            torch.randn(256, 128, dtype=torch.bfloat16),
        )
        if r.tensor_programs[0].family == "contraction"
    )
    provider = BlackwellGemmProvider()
    target = _target(architecture="sm100", supports_wgmma=False)
    policy = SelectionPolicy(mode="prefill", table_launch=True)
    monkeypatch.delenv("MEGABAKE_SM100_TCGEN", raising=False)
    assert any(
        c.provider == "sm100_tma"
        for c in provider.get_candidates(region, target, policy).configurations
    )
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN", "0")
    assert not any(
        c.provider == "sm100_tma"
        for c in provider.get_candidates(region, target, policy).configurations
    )
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN", "1")
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN_TILE", tile)
    configs = provider.get_candidates(region, target, policy).configurations
    tma = next(c for c in configs if c.provider == "sm100_tma")
    assert tma.tiles.cta_shape == (8, int(tile))
    assert all(layout.alignment_bytes == 16 for layout in tma.layouts.inputs.values())
    validate_body_config(tma, target, policy)
    assert any(
        c.provider == "sm100_tma"
        for c in provider.get_candidates(
            region, target, replace(policy, mode="decode")
        ).configurations
    )
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN_DECODE", "0")
    for blocked in (
        replace(policy, mode="decode"),
        replace(policy, table_launch=False),
        replace(policy, target_options=BlackwellLaunchOptions(tma_gemm=False)),
    ):
        assert not any(
            c.provider == "sm100_tma"
            for c in provider.get_candidates(region, target, blocked).configurations
        )
    assert not any(
        c.provider == "sm100_tma"
        for c in provider.get_candidates(
            region, replace(target, supports_tma=False), policy
        ).configurations
    )
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN_DECODE", "1")
    assert any(
        c.provider == "sm100_tma"
        for c in provider.get_candidates(
            region, target, replace(policy, mode="decode")
        ).configurations
    )


@pytest.mark.parametrize("columns, expected", [(192, 64), (256, 128), (224, None)])
def test_sm100_auto_tile_is_selected_per_shape(monkeypatch, columns, expected):
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN", "1")
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN_TILE", "auto")
    region = next(
        r
        for r in _regions(
            Gemm(),
            torch.randn(1, 128, dtype=torch.bfloat16),
            torch.randn(columns, 128, dtype=torch.bfloat16),
        )
        if r.tensor_programs[0].family == "contraction"
    )
    configs = (
        BlackwellGemmProvider()
        .get_candidates(
            region,
            _target(architecture="sm100", supports_wgmma=False),
            SelectionPolicy(mode="decode", table_launch=True),
        )
        .configurations
    )
    tma = [c for c in configs if c.provider == "sm100_tma"]
    if expected is None:
        assert not tma
    else:
        assert [c.tiles.cta_shape for c in tma] == [(8, expected)]


@pytest.mark.parametrize("columns, expected", [(2048, 2), (8192, 1)])
def test_sm100_split_limit_avoids_second_wave(monkeypatch, columns, expected):
    from megabake.bodies.cuda.sm100.gemm import split_k

    monkeypatch.setenv("MEGABAKE_SM100_TCGEN", "1")
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN_TILE", "128")
    monkeypatch.setenv("MEGABAKE_SM100_SPLIT_K", "8")
    region = next(
        r
        for r in _regions(
            Gemm(),
            torch.randn(1, 2048, dtype=torch.bfloat16),
            torch.randn(columns, 2048, dtype=torch.bfloat16),
        )
        if r.tensor_programs[0].family == "contraction"
    )
    configs = (
        BlackwellGemmProvider()
        .get_candidates(
            region,
            _target(architecture="sm100", supports_wgmma=False),
            SelectionPolicy(mode="decode", table_launch=True),
        )
        .configurations
    )
    assert split_k(next(c for c in configs if c.provider == "sm100_tma")) == expected


def test_sm100_warp_reduction_is_opt_in(monkeypatch):
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN", "0")
    monkeypatch.delenv("MEGABAKE_SM100_MATVEC", raising=False)
    region = next(
        r
        for r in _regions(
            Gemm(),
            torch.randn(1, 128, dtype=torch.bfloat16),
            torch.randn(256, 128, dtype=torch.bfloat16),
        )
        if r.tensor_programs[0].family == "contraction"
    )
    configs = (
        BlackwellGemmProvider()
        .get_candidates(
            region,
            _target(architecture="sm100", supports_wgmma=False),
            SelectionPolicy(mode="decode"),
        )
        .configurations
    )
    assert [c.name for c in configs] == ["blackwell_mma_16x32x16"]


@pytest.mark.parametrize(
    "rows, columns, reduction, dtype",
    [
        (129, 256, 128, torch.bfloat16),
        (4, 129, 128, torch.bfloat16),
        (4, 256, 70, torch.bfloat16),
        (4, 256, 128, torch.float16),
    ],
)
def test_sm100_tcgen_falls_back_for_unsupported_shapes(
    monkeypatch, rows, columns, reduction, dtype
):
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN", "1")
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN_TILE", "128")
    region = next(
        r
        for r in _regions(
            Gemm(),
            torch.randn(rows, reduction, dtype=dtype),
            torch.randn(columns, reduction, dtype=dtype),
        )
        if r.tensor_programs[0].family == "contraction"
    )
    result = BlackwellGemmProvider().get_candidates(
        region,
        _target(architecture="sm100", supports_wgmma=False),
        SelectionPolicy(mode="prefill", table_launch=True),
    )
    assert result.configurations
    assert not any(c.provider == "sm100_tma" for c in result.configurations)


@pytest.mark.parametrize("rows", [5, 8, 9, 17, 32])
def test_sm100_tcgen_prefill_accepts_multiple_token_tiles(monkeypatch, rows):
    monkeypatch.setenv("MEGABAKE_SM100_TCGEN", "1")
    region = next(
        r
        for r in _regions(
            Gemm(),
            torch.randn(rows, 128, dtype=torch.bfloat16),
            torch.randn(256, 128, dtype=torch.bfloat16),
        )
        if r.tensor_programs[0].family == "contraction"
    )
    result = BlackwellGemmProvider().get_candidates(
        region,
        _target(architecture="sm100", supports_wgmma=False),
        SelectionPolicy(mode="prefill", table_launch=True),
    )
    assert any(c.provider == "sm100_tma" for c in result.configurations)


def test_sm100_selects_stateful_attention_without_hopper_wgmma():
    graph = _decode_graph()
    target = _target(architecture="sm100", supports_wgmma=False)
    selection = select_bodies(graph, target, SelectionPolicy(mode="decode", table_launch=True))

    assert selection.selections
    assert selection.report.complete
    attention = next(s for s in selection.selections if s.body.provider == "sm100_attention")
    # The shared split-context body, with the cache scatters absorbed.
    assert attention.body.name == "attention_stateful_decode_rows"
    assert {scatter.source_load_id for scatter in attention.program.absorbed_scatters} == {
        "attention:new_k",
        "attention:new_v",
    }
    assert not attention.body.evidence.measured
    assert not attention.body.evidence.measurements
    assert "active_blocks_per_sm" not in attention.body.evidence.resources


def test_sm103_attention_runs_the_warp_mma_provider():
    # sm103 has no sm100_attention, but the shared warp-MMA bodies run there.
    graph = _decode_graph()
    selection = select_bodies(graph, _target(architecture="sm103", supports_wgmma=False), SelectionPolicy(mode="decode"))
    attention = [s for s in selection.selections if s.program.family == "attention"]
    assert attention and all(s.body.provider == "sm80_attention" for s in attention)


@pytest.mark.parametrize(
    ("architecture", "supports_wgmma", "threads_per_warp"),
    [("sm90a", False, 32), ("sm100", False, 64)],
)
def test_attention_rejects_unvalidated_targets(architecture, supports_wgmma, threads_per_warp):
    graph = _decode_graph()
    target = _target(
        architecture=architecture,
        supports_wgmma=supports_wgmma,
        threads_per_warp=threads_per_warp,
    )
    selection = select_bodies(graph, target, SelectionPolicy(mode="decode"))

    assert not any(s.program.family == "attention" for s in selection.selections)
    expected_provider = "attention" if architecture == "sm90a" else "sm100_attention"
    assert any(rejection.provider == expected_provider for rejection in selection.rejections)


def test_isolated_benchmark_maps_non_self_inverse_input_permutation():
    inputs = tuple(object() for _ in range(4))
    compiled = SimpleNamespace(
        input_order=("l_gate_weight_", "l_up_weight_", "l_source_", "l_down_weight_")
    )
    assert _graph_ordered_inputs(compiled, inputs) == (inputs[1], inputs[2], inputs[0], inputs[3])
