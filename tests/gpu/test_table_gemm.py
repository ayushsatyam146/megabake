"""Tuned TMA GEMM bodies inside the table-driven launch.

Large graphs use the table launch, whose GEMM phases build their TMA
descriptors in the kernel prologue from the device address table. These tests
force that launch on a two-layer model so it compiles in seconds; the task 31
tests cover the full 30-layer model.
"""

from __future__ import annotations

import os

import pytest
import torch

from tests.fixtures import SmolLMArchitecture, StatefulSmolLMArchitecture


def _sm90_available() -> bool:
    if os.environ.get("MEGABAKE_RUN_GPU_TESTS") != "1":
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (9, 0)


pytestmark = pytest.mark.skipif(
    not _sm90_available(),
    reason="table GEMM tests require an SM90 CUDA device",
)

LAYERS = 2
# Q, K, V, O, gate and up as one paired GEMM, and down per layer, plus the
# vocabulary projection.
PROJECTIONS = 6 * LAYERS + 1


@pytest.fixture
def table_launch(monkeypatch):
    from megabake import compiler

    monkeypatch.setattr(compiler, "_TABLE_LAUNCH_OPS", 0)
    # Gate and up stay one tensor-core paired GEMM here (PROJECTIONS): the
    # paired CUDA-core GEMV reduces K in another order than eager's GEMM, so
    # its logits are not bit-exact (as close to fp32, measured on SmolLM-135M).
    monkeypatch.setenv("MEGABAKE_GEMV_PAIRED", "0")
    # Likewise every projection stays a table GEMM: the batch-1 decode GEMV
    # (on by default) reduces K on CUDA cores in another order than eager's
    # GEMM, so stateful decode would no longer be bit-exact, and these tests
    # count table GEMMs.
    monkeypatch.setenv("MEGABAKE_GEMV", "0")


def _assert_tuned_table_projections(backend) -> None:
    compiled = backend.megabake_last_compiled
    launch = compiled.generated.launch
    assert launch.launch_policy == "megabake_cooperative_table"
    gemm_phases = [phase for phase in compiled.plan.phases if phase.body.provider == "g0_range"]
    assert len(gemm_phases) == PROJECTIONS
    assert not any(phase.body.name == "generic_contraction" for phase in compiled.plan.phases)
    assert len(launch.gemm_table) == PROJECTIONS
    # O and down add the residual in their epilogues; gate and up run as one
    # paired GEMM whose epilogue applies SiLU and the product.
    names = [phase.body.name for phase in gemm_phases]
    assert names.count("g0_range_swapab_16x64_epilogue") == 2 * LAYERS
    assert names.count("g0_range_swapab_16x64_paired_epilogue") == LAYERS
    # Equal shapes share one variant whatever their epilogues: Q/O, K/V,
    # gate/up, down, and vocabulary.
    assert len(launch.gemm_template_phases) == 5
    assert compiled.plan.launch.grid_size == compiled.resources.max_cooperative_workers
    assert compiled.resources.local_memory_bytes_per_thread <= 64
    trace = backend.megabake_last_trace[-1]
    assert trace.recurring_gpu_operations == (("workload_kernel", 1),)


def test_table_launch_runs_tuned_gemms_in_prefill(tmp_path, table_launch):
    from megabake import make_backend

    torch.manual_seed(7)
    model = SmolLMArchitecture(layers=LAYERS, device="cuda", dtype=torch.bfloat16)
    backend = make_backend(
        mode="prefill", compile_kernel=True, cache=False, dump_dir=tmp_path, scheduler="phase"
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    calls = (
        (
            torch.tensor([[1, 2, 3, 4]], device="cuda"),
            torch.ones(1, 4, dtype=torch.int64, device="cuda"),
        ),
        (torch.tensor([[9, 8, 7, 6]], device="cuda"), torch.tensor([[1, 1, 1, 0]], device="cuda")),
    )
    with torch.no_grad():
        for input_ids, mask in calls:
            actual = optimized(input_ids, mask).logits
            expected = model(input_ids, mask).logits
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    _assert_tuned_table_projections(backend)


def _run_stateful_decode(tmp_path):
    """Four decode calls of the two-layer model over static caches, close to
    eager (SDPA keeps FP32 softmax; the order of its sums differs)."""
    from megabake import make_backend

    torch.manual_seed(7)
    model = StatefulSmolLMArchitecture(layers=LAYERS, device="cuda", dtype=torch.bfloat16)

    def state():
        return tuple(
            torch.zeros(model.cache_shape(4), device="cuda", dtype=torch.bfloat16)
            for _ in range(2 * LAYERS)
        )

    actual_state, reference_state = state(), state()
    backend = make_backend(
        mode="decode", compile_kernel=True, cache=False, dump_dir=tmp_path, scheduler="phase"
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        for position, token in enumerate((5, 6, 7, 8)):
            token_ids = torch.tensor([[token]], device="cuda")
            position_ids = torch.tensor([[position]], device="cuda")
            actual = optimized(token_ids, position_ids, *actual_state)
            expected = model(token_ids, position_ids, *reference_state)
            torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0.0625)
    for actual_tensor, reference_tensor in zip(actual_state, reference_state, strict=True):
        torch.testing.assert_close(actual_tensor, reference_tensor, rtol=0, atol=0.0625)
    return backend


def test_table_launch_runs_tuned_gemms_in_stateful_decode(tmp_path, table_launch):
    backend = _run_stateful_decode(tmp_path)

    _assert_tuned_table_projections(backend)
    # Attention computes the rotated query and new key itself.
    attention_regions = [
        phase.region_id
        for phase in backend.megabake_last_compiled.plan.phases
        if phase.body.provider == "attention"
    ]
    assert len(attention_regions) == LAYERS
    assert all(region.endswith(":attention_prologue") for region in attention_regions)
    assert not any(
        phase.region_id.endswith(":rope") for phase in backend.megabake_last_compiled.plan.phases
    )










@pytest.mark.parametrize("tokens", [32, 40])
def test_forced_split_k_ring_takes_wide_token_tiles(tmp_path, table_launch, monkeypatch, tokens):
    """Split GEMMs with 32- and 64-row token tiles (40 rows: a partial
    tile) run from the producer ring, as close to fp32 as eager bf16 is."""
    import copy

    from megabake import make_backend

    monkeypatch.setenv("MEGABAKE_SPLIT_K_FORCE", "9,9:3;3,9:3;24,9:3;9,24:4;768,9:3")
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    torch.manual_seed(7)
    model = SmolLMArchitecture(layers=LAYERS, device="cuda", dtype=torch.bfloat16)
    exact_model = copy.deepcopy(model).float()
    backend = make_backend(
        mode="prefill", compile_kernel=True, cache=False, dump_dir=tmp_path, scheduler="phase"
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    input_ids = torch.randint(0, 1000, (1, tokens), device="cuda")
    mask = torch.ones(1, tokens, dtype=torch.int64, device="cuda")
    with torch.no_grad():
        actual = optimized(input_ids, mask).logits.float()
        expected = model(input_ids, mask).logits.float()
        exact = exact_model(input_ids, mask).logits
    error = (actual - exact).norm() / exact.norm()
    assert error <= 1.25 * (expected - exact).norm() / exact.norm() + 1e-3
    compiled = backend.megabake_last_compiled
    names = [phase.body.name for phase in compiled.plan.phases if phase.body.provider == "g0_range"]
    assert len(names) == PROJECTIONS
    rows = 32 if tokens == 32 else 64
    assert all(name.startswith(f"g0_range_swapab_{rows}x64_k") for name in names), names
    assert ".produce_table(" in compiled.generated.source


def test_table_launch_streams_weights_in_stateful_decode(tmp_path, table_launch, monkeypatch):
    from megabake import codegen

    # Streaming is off by default (ROADMAP step 3); it must stay exact.
    monkeypatch.setattr(codegen, "WEIGHT_STREAM_STAGES", 64)
    backend = _run_stateful_decode(tmp_path)

    _assert_tuned_table_projections(backend)
    generated = backend.megabake_last_compiled.generated
    # Every barrier before a GEMM interval streams, and every variant streams
    # somewhere: Q/O, K/V, gate/up, down and the vocabulary projection.
    stream_rows = generated.launch.stream_table[1:]
    # Four per layer and the vocabulary projection's (plain SDPA decode).
    assert len(stream_rows) == 4 * LAYERS + 1
    assert {
        row[3 * cta + 1] for row in stream_rows for cta in range(len(row) // 3) if row[3 * cta]
    } == set(range(len(generated.launch.gemm_template_phases)))
    assert generated.source.count(".preload_table(") == len(generated.launch.gemm_template_phases)


