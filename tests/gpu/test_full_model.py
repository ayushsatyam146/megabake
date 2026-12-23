from __future__ import annotations

import copy
import os

import pytest
import torch
from torch.autograd import DeviceType

from tests.fixtures import SmolLMArchitecture


def _sm90_available() -> bool:
    if os.environ.get("MEGABAKE_RUN_GPU_TESTS") != "1":
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (9, 0)


pytestmark = pytest.mark.skipif(
    not _sm90_available(),
    reason="task 31 requires an SM90 CUDA device",
)


def _assert_tuned_projections(compiled, layers: int = 30, decode_gemvs: int = 0) -> None:
    # Every Q/K/V/O, gate/up/down, and vocabulary projection runs a tuned body
    # inside the table launch, on every cooperative worker: the TMA GEMM, gate
    # and up as one paired GEMM, or in batch-1 decode the CUDA-core GEMV
    # (sm90.gemv, on by default) for each projection whose 64-row tiles would
    # fill at most half the SMs.
    assert compiled.generated.launch.launch_policy == "megabake_cooperative_table"
    from megabake.bodies.cuda.contraction import is_warp_row_body

    providers = [phase.body.provider for phase in compiled.plan.phases]
    warp_rows = sum(is_warp_row_body(phase.body) for phase in compiled.plan.phases)
    assert warp_rows == decode_gemvs
    # MEGABAKE_QUACK_GEMM=1 runs the table GEMMs on quack's Hopper GEMM.
    gemm = "quack_sm90" if os.environ.get("MEGABAKE_QUACK_GEMM") == "1" else "g0_range"
    assert providers.count(gemm) + decode_gemvs == 6 * layers + 1
    assert not any(phase.body.name == "generic_contraction" for phase in compiled.plan.phases)
    assert compiled.plan.launch.grid_size == torch.cuda.get_device_properties(0).multi_processor_count
    assert compiled.plan.launch.grid_size <= compiled.resources.max_cooperative_workers






def _pinned_smollm():
    transformers = pytest.importorskip("transformers")
    from tests.fixtures import SMOLLM_MODEL_NAME, SMOLLM_REVISION

    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            SMOLLM_MODEL_NAME,
            revision=SMOLLM_REVISION,
            attn_implementation="eager",
            dtype=torch.bfloat16,
            local_files_only=True,
        )
    except OSError:
        pytest.skip("pinned SmolLM checkpoint is not in the local Hugging Face cache")
    model.config.use_cache = False
    return model.to("cuda").eval()


def test_task31_compiles_pinned_smollm_checkpoint(tmp_path):
    from megabake import make_backend, verify_plan

    model = _pinned_smollm()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    backend = make_backend(
        mode="prefill",
        compile_kernel=True,
        cache=False,
        dump_dir=tmp_path,
        scheduler="phase",
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    attention_mask = torch.ones(1, 4, dtype=torch.int64, device="cuda")
    with torch.no_grad():
        for input_ids in (
            torch.tensor([[1, 504, 3458, 314]], device="cuda"),
            torch.tensor([[1, 22, 333, 4444]], device="cuda"),
        ):
            actual = optimized(input_ids, attention_mask=attention_mask).logits
            expected = model(input_ids, attention_mask=attention_mask).logits
            error = (actual.float() - expected.float()).norm().item()
            assert error / expected.float().norm().item() < 0.02
            assert torch.equal(actual.argmax(-1), expected.argmax(-1))

    compiled = backend.megabake_last_compiled
    verify_plan(compiled.plan)
    assert backend.megabake_last_trace[-1].workload_kernel_launches == 1
    _assert_tuned_projections(compiled)


def test_task31_compiles_complete_smollm_architecture(tmp_path):
    from megabake import make_backend, verify_plan

    torch.manual_seed(31)
    model = SmolLMArchitecture(layers=4, device="cuda", dtype=torch.bfloat16)
    input_ids = torch.tensor([[1, 2, 3, 4]], device="cuda")
    second_input_ids = torch.tensor([[5, 6, 7, 8]], device="cuda")
    attention_mask = torch.ones(1, 4, dtype=torch.int64, device="cuda")
    second_attention_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.int64, device="cuda")

    backend = make_backend(
        mode="prefill",
        compile_kernel=True,
        cache=False,
        dump_dir=tmp_path,
        scheduler="phase",
    )
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    inputs = (input_ids, attention_mask)
    second_inputs = (second_input_ids, second_attention_mask)

    with torch.no_grad():
        actual = optimized(*inputs)
        expected = model(*inputs)
        second_actual = optimized(*second_inputs)
        second_expected = model(*second_inputs)

    for result, reference in (
        (actual.logits, expected.logits),
        (second_actual.logits, second_expected.logits),
    ):
        error = (result.float() - reference.float()).norm().item()
        scale = reference.float().norm().item()
        assert error / scale < 0.02

    compiled = backend.megabake_last_compiled
    context = backend.megabake_contexts[-1]
    verify_plan(compiled.plan)
    assert context.requirements["execution"] == "megakernel"
    # Dynamo names the positional input_ids and attention_mask arguments.
    assert {"l_args_0_", "l_args_1_"} <= set(context.input_order)
    assert len(compiled.plan.graph.ops) > 400
    assert len(compiled.plan.phases) > 25
    assert compiled.resources.workspace_bytes == compiled.plan.storage.workspace_bytes
    assert compiled.resources.body_variant_count < len(compiled.plan.phases)
    assert compiled.resources.compiled_code_bytes > 0
    assert compiled.generated.source_path.exists()
    _assert_tuned_projections(compiled, layers=4)

    trace = backend.megabake_last_trace[-1]
    assert trace.workload_kernel_launches == 1
    assert trace.recurring_gpu_operations == (("workload_kernel", 1),)

    with (
        torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as profiler,
        torch.no_grad(),
    ):
        optimized(*second_inputs)
        torch.cuda.synchronize()
    assert len([event for event in profiler.events() if event.device_type == DeviceType.CUDA]) == 1


def test_task31_compiles_complete_stateful_smollm_decode(tmp_path):

    from torch.autograd import DeviceType

    from megabake import make_backend, verify_plan
    from tests.fixtures import StatefulSmolLMArchitecture

    torch.manual_seed(31)
    model = StatefulSmolLMArchitecture(layers=4, device="cuda", dtype=torch.bfloat16)
    shape = model.cache_shape(4)
    caches = tuple(torch.zeros(shape, device="cuda", dtype=torch.bfloat16) for _ in range(8))
    reference_caches = tuple(cache.clone() for cache in caches)
    exact_model = copy.deepcopy(model).float()
    exact_caches = tuple(cache.float() for cache in caches)
    backend = make_backend(mode="decode", compile_kernel=True, cache=False, dump_dir=tmp_path, scheduler="phase")
    optimized = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    tokens = [torch.tensor([[token]], device="cuda") for token in (1, 2, 3, 4)]

    def relative(actual, expected):
        return (actual.float() - expected.float()).norm().item() / expected.float().norm().item()

    with torch.no_grad():
        for position, token in enumerate(tokens):
            position_ids = torch.tensor([[position]], device="cuda")
            if position == 3:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                ) as profiler:
                    actual = optimized(token, position_ids, *caches)
                    torch.cuda.synchronize()
            else:
                actual = optimized(token, position_ids, *caches)
            expected = model(token, position_ids, *reference_caches)
            exact = exact_model(token, position_ids, *exact_caches)
            assert relative(actual, exact) <= 1.25 * relative(expected, exact) + 1e-3
    for actual_cache, reference_cache, exact_cache in zip(caches, reference_caches, exact_caches, strict=True):
        assert relative(actual_cache, exact_cache) <= 1.25 * relative(reference_cache, exact_cache) + 1e-3
    compiled = backend.megabake_last_compiled
    verify_plan(compiled.plan)
    assert sum(b.kind == "state" for b in compiled.plan.storage.bindings) == 8
    # Q/K/V/O/down, paired gate.up, and lm_head run as warp-row contractions
    # (bodies/cuda/contraction.py).
    _assert_tuned_projections(compiled, layers=4, decode_gemvs=6 * 4 + 1)
    assert compiled.resources.workspace_bytes == compiled.plan.storage.workspace_bytes
    trace = backend.megabake_last_trace[-1]
    assert trace.workload_kernel_launches == 1
    assert trace.recurring_gpu_operations == (("workload_kernel", 1),)
    assert len([event for event in profiler.events() if event.device_type == DeviceType.CUDA]) == 1
