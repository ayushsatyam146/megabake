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
    """Four decode calls of the two-layer model, bit-exact against eager."""
    from megabake import make_backend

    torch.manual_seed(7)
    model = StatefulSmolLMArchitecture(layers=LAYERS, device="cuda", dtype=torch.bfloat16)

    def state():
        return (
            *(
                torch.zeros(1, 4, 3, 64, device="cuda", dtype=torch.bfloat16)
                for _ in range(2 * LAYERS)
            ),
            *(torch.zeros(1, device="cuda", dtype=torch.int32) for _ in range(LAYERS)),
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
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_tensor, reference_tensor in zip(actual_state, reference_state, strict=True):
        torch.testing.assert_close(actual_tensor, reference_tensor, rtol=0, atol=0)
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


def test_split_context_decode_matches_eager_at_long_contexts(tmp_path, table_launch, monkeypatch):
    """Decode at contexts that use one, several and a full wave of key chunks
    per row, with one query head per row and, at the longest context, the
    whole KV group per row: logits and the appended entries are as close to
    fp32 as eager bf16 is (bit-exact with one chunk), other entries are
    untouched and lengths advance by one."""
    import copy

    from megabake import make_backend
    from megabake.bodies.cuda.sm90 import attention as decode_attention
    from megabake.bodies.cuda.sm90.attention import decode_packed_heads, decode_split_steps

    # The cost model picks the packing threshold per shape and GPU (one head
    # per row throughout for this shape at batch 1 on 132 SMs); pin it so
    # these contexts run both variants: one head below 513 keys, packed above.
    monkeypatch.setattr(decode_attention, "decode_packed_from", lambda *args, **kwargs: 513)

    torch.manual_seed(11)
    model = StatefulSmolLMArchitecture(layers=LAYERS, device="cuda", dtype=torch.bfloat16)
    exact_model = copy.deepcopy(model).float()
    capacity = 1100
    caches = [
        torch.randn(1, capacity, 3, 64, device="cuda", dtype=torch.bfloat16)
        for _ in range(2 * LAYERS)
    ]
    backend = make_backend(
        mode="decode", compile_kernel=True, cache=False, dump_dir=tmp_path, scheduler="phase"
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)

    def relative(actual, expected):
        return (actual.float() - expected.float()).norm().item() / expected.float().norm().item()

    with torch.no_grad():
        for context in (0, 63, 200, 1000):
            lengths = [
                torch.full((1,), context, device="cuda", dtype=torch.int32) for _ in range(LAYERS)
            ]
            actual_state = [tensor.clone() for tensor in (*caches, *lengths)]
            reference_state = [tensor.clone() for tensor in (*caches, *lengths)]
            exact_state = [
                *(cache.float() for cache in caches),
                *(length.clone() for length in lengths),
            ]
            token_ids = torch.tensor([[5]], device="cuda")
            position_ids = torch.tensor([[context]], device="cuda")
            actual = optimized(token_ids, position_ids, *actual_state)
            expected = model(token_ids, position_ids, *reference_state)
            exact = exact_model(token_ids, position_ids, *exact_state)
            if context < 64:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert relative(actual, exact) <= 1.25 * relative(expected, exact) + 1e-3
            for cache, actual_cache, reference_cache, exact_cache in zip(
                caches, actual_state, reference_state, exact_state
            ):
                assert torch.equal(actual_cache[:, :context], cache[:, :context])
                assert torch.equal(actual_cache[:, context + 1 :], cache[:, context + 1 :])
                row = slice(context, context + 1)
                assert relative(actual_cache[:, row], exact_cache[:, row]) <= (
                    1.25 * relative(reference_cache[:, row], exact_cache[:, row]) + 1e-3
                )
            assert all(int(length.item()) == context + 1 for length in actual_state[2 * LAYERS :])
    # The longest context splits each row over several chunks, and the
    # contexts run both the one-head and the packed rows.
    workers = backend.megabake_last_compiled.plan.launch.grid_size
    steps = decode_split_steps(3, workers, 3, 64, capacity)
    assert any(first <= 1001 and count > 1 for first, count in steps)
    assert decode_packed_heads(3, 64) == 3


def test_forced_split_k_decode_matches_fp32_like_eager(tmp_path, table_launch, monkeypatch):
    """Every decode GEMM split over K (paired, residual-epilogue and plain
    variants): logits and KV entries over four calls are as close to fp32 as
    eager bf16 is, and repeat bit-exactly (fixed-owner sums in split order).
    The producer ring loads the split items."""
    import copy

    from megabake import make_backend

    # SmolLM-135M shapes (output tiles, K tiles): q/o (9, 9), k/v (3, 9),
    # gate/up (24, 9), down (9, 24), vocabulary (768, 9).
    monkeypatch.setenv(
        "MEGABAKE_SPLIT_K_FORCE", "9,9:3;3,9:3;24,9:3;9,24:4;768,9:3"
    )
    # Every projection a GEMM: narrow decode projections otherwise run as GEMVs.
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    torch.manual_seed(7)
    model = StatefulSmolLMArchitecture(layers=LAYERS, device="cuda", dtype=torch.bfloat16)
    exact_model = copy.deepcopy(model).float()

    def state(dtype):
        return [
            *(torch.zeros(1, 6, 3, 64, device="cuda", dtype=dtype) for _ in range(2 * LAYERS)),
            *(torch.zeros(1, device="cuda", dtype=torch.int32) for _ in range(LAYERS)),
        ]

    def relative(actual, expected):
        return (actual.float() - expected.float()).norm().item() / expected.float().norm().item()

    backend = make_backend(
        mode="decode", compile_kernel=True, cache=False, dump_dir=tmp_path, scheduler="phase"
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    runs = []
    with torch.no_grad():
        for _ in range(2):
            actual_state, reference_state = state(torch.bfloat16), state(torch.bfloat16)
            exact_state = state(torch.float32)
            outputs = []
            for position, token in enumerate((5, 6, 7, 8)):
                token_ids = torch.tensor([[token]], device="cuda")
                position_ids = torch.tensor([[position]], device="cuda")
                actual = optimized(token_ids, position_ids, *actual_state)
                expected = model(token_ids, position_ids, *reference_state)
                exact = exact_model(token_ids, position_ids, *exact_state)
                assert relative(actual, exact) <= 1.25 * relative(expected, exact) + 1e-3
                outputs.append(actual.clone())
            for actual_cache, exact_cache in zip(actual_state, exact_state, strict=True):
                if actual_cache.dtype != torch.int32:
                    assert relative(actual_cache[:, :4], exact_cache[:, :4]) <= 2e-2
            runs.append(outputs)
    for first, second in zip(*runs, strict=True):
        assert torch.equal(first, second)
    names = [
        phase.body.name
        for phase in backend.megabake_last_compiled.plan.phases
        if phase.body.provider == "g0_range"
    ]
    assert len(names) == PROJECTIONS
    assert all("_k" in name for name in names), names
    assert ".produce_table(" in backend.megabake_last_compiled.generated.source


def test_spread_split_k_matches_fixed_owner(tmp_path, table_launch, monkeypatch):
    """The spread fixup (every split sums a slice of its tile) adds each
    element's partials in the fixed owner's split order, so four decode
    calls' logits and KV entries match the fixed owner's bit for bit. With
    folded norms (on here) both sum each token's squares over a tile in
    feature order too."""
    from megabake import make_backend

    monkeypatch.setenv("MEGABAKE_SPLIT_K_FORCE", "9,9:3;3,9:3;24,9:3;9,24:4;768,9:3")
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    monkeypatch.setenv("MEGABAKE_NORM_FOLD", "1")
    torch.manual_seed(7)
    model = StatefulSmolLMArchitecture(layers=LAYERS, device="cuda", dtype=torch.bfloat16)
    results = {}
    for spread in ("0", "1"):
        monkeypatch.setenv("MEGABAKE_SPLIT_SPREAD", spread)
        torch._dynamo.reset()
        backend = make_backend(
            mode="decode", compile_kernel=True, cache=False, dump_dir=tmp_path / spread,
            scheduler="phase",
        )
        optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
        state = [
            *(torch.zeros(1, 6, 3, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2 * LAYERS)),
            *(torch.zeros(1, device="cuda", dtype=torch.int32) for _ in range(LAYERS)),
        ]
        outputs = []
        with torch.no_grad():
            for position, token in enumerate((5, 6, 7, 8)):
                outputs.append(
                    optimized(
                        torch.tensor([[token]], device="cuda"),
                        torch.tensor([[position]], device="cuda"),
                        *state,
                    ).clone()
                )
        source = backend.megabake_last_compiled.generated.source
        assert ("split_spread=True" in source) == (spread == "1")
        results[spread] = (outputs, [tensor.clone() for tensor in state])
    for first, second in zip(results["0"][0], results["1"][0], strict=True):
        assert torch.equal(first, second)
    for first, second in zip(results["0"][1], results["1"][1], strict=True):
        assert torch.equal(first, second)


def test_folded_norms_decode_as_close_to_fp32_as_eager(tmp_path, table_launch, monkeypatch):
    """RMSNorms folded into the GEMMs around them (schedule._fold_norms):
    decode logits and KV entries over four calls stay as close to fp32 as
    eager bf16 is, and repeat bit for bit (fixed-order sums of squares).
    Every projection is a split GEMM, so each layer's two norms and the
    final one fold."""
    import copy

    from megabake import make_backend

    monkeypatch.setenv("MEGABAKE_SPLIT_K_FORCE", "9,9:3;3,9:3;9,24:4;768,9:3")
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    monkeypatch.setenv("MEGABAKE_NORM_FOLD", "1")
    torch.manual_seed(7)
    model = StatefulSmolLMArchitecture(layers=LAYERS, device="cuda", dtype=torch.bfloat16)
    exact_model = copy.deepcopy(model).float()

    def state(dtype):
        return [
            *(torch.zeros(1, 6, 3, 64, device="cuda", dtype=dtype) for _ in range(2 * LAYERS)),
            *(torch.zeros(1, device="cuda", dtype=torch.int32) for _ in range(LAYERS)),
        ]

    def relative(actual, expected):
        return (actual.float() - expected.float()).norm().item() / expected.float().norm().item()

    backend = make_backend(
        mode="decode", compile_kernel=True, cache=False, dump_dir=tmp_path, scheduler="phase"
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    runs = []
    with torch.no_grad():
        for _ in range(2):
            actual_state, reference_state = state(torch.bfloat16), state(torch.bfloat16)
            exact_state = state(torch.float32)
            outputs = []
            for position, token in enumerate((5, 6, 7, 8)):
                token_ids = torch.tensor([[token]], device="cuda")
                position_ids = torch.tensor([[position]], device="cuda")
                actual = optimized(token_ids, position_ids, *actual_state)
                expected = model(token_ids, position_ids, *reference_state)
                exact = exact_model(token_ids, position_ids, *exact_state)
                assert relative(actual, exact) <= 1.25 * relative(expected, exact) + 1e-3
                outputs.append(actual.clone())
            for actual_cache, exact_cache in zip(actual_state, exact_state, strict=True):
                if actual_cache.dtype != torch.int32:
                    assert relative(actual_cache[:, :4], exact_cache[:, :4]) <= 2e-2
            runs.append(outputs)
    for first, second in zip(*runs, strict=True):
        assert torch.equal(first, second)
    compiled = backend.megabake_last_compiled
    assert sum(bool(phase.folded) for phase in compiled.plan.phases) == 2 * LAYERS
    assert "fold=True" in compiled.generated.source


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
    assert len(stream_rows) == 4 * LAYERS
    assert {
        row[3 * cta + 1] for row in stream_rows for cta in range(len(row) // 3) if row[3 * cta]
    } == set(range(len(generated.launch.gemm_template_phases)))
    assert generated.source.count(".preload_table(") == len(generated.launch.gemm_template_phases)


def test_graphed_stateful_decode_matches_eager(tmp_path, table_launch):
    """Replays of a CUDA-graphed decode step advance the KV state bit-exactly."""
    from megabake import graphed, make_backend

    torch.manual_seed(7)
    model = StatefulSmolLMArchitecture(layers=LAYERS, device="cuda", dtype=torch.bfloat16)

    def state():
        return (
            *(
                torch.zeros(1, 6, 3, 64, device="cuda", dtype=torch.bfloat16)
                for _ in range(2 * LAYERS)
            ),
            *(torch.zeros(1, device="cuda", dtype=torch.int32) for _ in range(LAYERS)),
        )

    actual_state, reference_state = state(), state()
    backend = make_backend(
        mode="decode", compile_kernel=True, cache=False, dump_dir=tmp_path, scheduler="phase"
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        step = graphed(
            optimized,
            torch.tensor([[1]], device="cuda"),
            torch.tensor([[0]], device="cuda"),
            *actual_state,
        )
        # Warm-up calls must leave the state as it was.
        for tensor in actual_state:
            assert not tensor.any()
        for position, token in enumerate((5, 6, 7, 8)):
            token_ids = torch.tensor([[token]], device="cuda")
            position_ids = torch.tensor([[position]], device="cuda")
            actual = step(token_ids, position_ids, *actual_state)
            expected = model(token_ids, position_ids, *reference_state)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Eager calls on the same compiled step still line up with the device counter.
        token_ids = torch.tensor([[9]], device="cuda")
        position_ids = torch.tensor([[4]], device="cuda")
        actual = optimized(token_ids, position_ids, *actual_state)
        expected = model(token_ids, position_ids, *reference_state)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_tensor, reference_tensor in zip(actual_state, reference_state, strict=True):
        torch.testing.assert_close(actual_tensor, reference_tensor, rtol=0, atol=0)
