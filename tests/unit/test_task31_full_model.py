from __future__ import annotations

import ast
import re

import pytest
import torch

from megabake import (
    assign_storage,
    derive_dependencies,
    emit_cute,
    make_phase_schedule,
    select_bodies,
    verify_plan,
)
from megabake.bodies import SelectionPolicy, TargetFacts
from megabake.compiler import _gather_index_is_static
from megabake.fx_handler.export import capture_exported_program
from megabake.graph import import_fx
from megabake.lowering import canonicalize_semantics
from megabake.regions import form_regions
from tests.fixtures import (
    SMOLLM_MODEL_NAME,
    SmolLMArchitecture,
    StatefulSmolLMArchitecture,
)


def _assert_key_accesses_use_loop_variable(source: str) -> None:
    assert not re.search(r"tensor_bindings\[[^\n]*\bk\b", source)


def _target() -> TargetFacts:
    return TargetFacts(
        architecture="sm90a",
        threads_per_warp=32,
        max_threads_per_cta=1024,
        max_shared_memory_per_cta=232_448,
        max_registers_per_thread=255,
        multiprocessor_count=60,
        supports_tma=True,
        supports_wgmma=True,
    )


def test_task31_builds_and_emits_complete_smollm_architecture_plan(tmp_path):
    torch.manual_seed(31)
    model = SmolLMArchitecture(layers=2, device="meta", dtype=torch.float32)
    input_ids = torch.empty(1, 4, dtype=torch.int64, device="meta")
    attention_mask = torch.ones(1, 4, dtype=torch.int64, device="meta")
    exported = torch.export.export(
        model,
        (input_ids,),
        {
            "attention_mask": attention_mask,
            "use_cache": False,
            "return_dict": False,
        },
    )
    capture = capture_exported_program(
        exported,
        args=(input_ids,),
        kwargs={
            "attention_mask": attention_mask,
            "use_cache": False,
            "return_dict": False,
        },
        model=model,
        model_name=SMOLLM_MODEL_NAME,
    )
    assert capture.context.requirements["preserve_output_wrappers"]

    graph = form_regions(canonicalize_semantics(import_fx(capture.graph, capture.context)))
    assert all(operation.tensor_program is not None for operation in graph.ops.values())
    # Both layers are captured; per-layer duplicates (the causal mask, RoPE
    # tables) merge into one copy each.
    assert len(graph.ops) > 220
    assert _gather_index_is_static(graph, "value:unsqueeze_3")
    assert not _gather_index_is_static(graph, graph.inputs[0])

    selection = select_bodies(graph, _target(), SelectionPolicy(mode="prefill", allow_tuned=False))
    assert selection.unsupported_regions == ()
    body_names = {selection.body.name for selection in selection.selections}
    assert {"generic_gather", "generic_reduction"} <= body_names
    # Hugging Face's RMSNorm and rotate_half RoPE each fuse into one region;
    # RoPE absorbs the concat.
    region_kinds = {selected.region_id.rsplit(":", 1)[-1] for selected in selection.selections}
    assert {"rms_norm", "rope"} <= region_kinds

    plan = assign_storage(make_phase_schedule(selection, derive_dependencies(selection)))
    verify_plan(plan)
    # At least one phase per Q/K/V/O, gate/up/down, and vocabulary projection.
    assert len(plan.phases) >= 7 * 2 + 1
    assert plan.storage.workspace_bytes > 0

    generated = emit_cute(plan, tmp_path)
    ast.parse(generated.source)
    _assert_key_accesses_use_loop_variable(generated.source)
    assert generated.source_path.exists()
    assert generated.source_map_path.exists()


def _decode_args(model, layers: int, capacity: int = 4, factory=torch.empty):
    """A decode step's inputs: one token, its position, every layer's K/V caches."""
    shape = model.cache_shape(capacity)
    return (
        factory(1, 1, dtype=torch.int64),
        factory(1, 1, dtype=torch.int64),
        *(factory(*shape, dtype=torch.bfloat16) for _ in range(2 * layers)),
    )


def test_task31_builds_and_emits_stateful_smollm_decode_plan(tmp_path):
    torch.manual_seed(31)
    model = StatefulSmolLMArchitecture(layers=2, device="cpu", dtype=torch.bfloat16)
    args = _decode_args(model, 2)
    exported = torch.export.export(model, args)
    capture = capture_exported_program(
        exported,
        args=args,
        model=model,
        model_name=SMOLLM_MODEL_NAME,
    )

    graph = form_regions(canonicalize_semantics(import_fx(capture.graph, capture.context)))
    # Every op lowers: the caches' index_copy_ scatters and plain SDPA alike.
    assert all(operation.tensor_program is not None for operation in graph.ops.values())

    selection = select_bodies(graph, _target(), SelectionPolicy(mode="decode"))
    assert selection.unsupported_regions == ()
    plan = assign_storage(make_phase_schedule(selection, derive_dependencies(selection)))
    verify_plan(plan)
    # Each layer's two caches are boundary state, written in place; the
    # parameters and the position stay read-only inputs.
    states = [binding for binding in plan.storage.bindings if binding.kind == "state"]
    assert len(states) == 4
    assert all(graph.values[b.value_id].shape == model.cache_shape(4) for b in states)
    # Each attention reads at most the keys its mask shows: a bounded slice
    # of its 4-slot cache.
    attentions = [s.program for s in selection.selections if s.program.family == "attention"]
    assert len(attentions) == 2
    assert all(
        read.capacity == 4 for program in attentions for read in program.bounded_reads
    )

    generated = emit_cute(plan, tmp_path)
    ast.parse(generated.source)
    _assert_key_accesses_use_loop_variable(generated.source)
    assert generated.source_path.exists()


def _sliced_projection_graph():
    class Model(torch.nn.Module):
        def forward(self, source, weight):
            heads = (source * 2).view(1, 4, 9, 64)
            flattened = heads.reshape(4, 576)
            return flattened @ weight.T, heads[..., 32:]

    source = torch.randn(1, 4, 576)
    weight = torch.randn(576, 576)
    exported = torch.export.export(Model(), (source, weight))
    capture = capture_exported_program(exported, args=(source, weight))
    return import_fx(capture.graph, capture.context)


def test_task31_gemm_activation_binds_its_two_dimensional_view():
    from megabake.bodies.cuda.session import _g0_activation_view

    graph = _sliced_projection_graph()
    flattened = next(
        value
        for value in graph.values.values()
        if value.shape == (4, 576) and value.storage_relation.aliases
    )
    root = torch.randn(1, 4, 9, 64)
    view = _g0_activation_view(flattened.id, root, graph)
    assert view.shape == (4, 576)
    torch.testing.assert_close(view, root.reshape(4, 576))


def test_task31_alias_views_keep_source_storage_offsets():
    from megabake.bodies.cuda.session import _alias_storage_offset

    graph = _sliced_projection_graph()
    sliced = next(value for value in graph.values.values() if value.storage_offset == 32)
    base_id = sliced.storage_relation.storage_id
    base = torch.empty(1024)[16:]
    assert _alias_storage_offset(sliced.id, base_id, base, graph) == 48


def test_task31_plan_search_restores_state_between_runs():
    from megabake.compiler import _StateSnapshot

    model = StatefulSmolLMArchitecture(layers=1, device="cpu", dtype=torch.bfloat16)
    args = _decode_args(model, 1, factory=torch.zeros)
    capture = capture_exported_program(torch.export.export(model, args), args=args, model=model)
    graph = canonicalize_semantics(import_fx(capture.graph, capture.context))
    graph_inputs = capture.binding_values(args)
    snapshot = _StateSnapshot.create(graph, graph_inputs)

    # The two caches the step writes in place; the position stays an input.
    assert len(snapshot.pairs) == 2
    for private, _ in snapshot.pairs:
        assert not any(private is value for value in graph_inputs)
        private.add_(1)
    snapshot.reset()
    assert all(torch.equal(private, original) for private, original in snapshot.pairs)
    assert all(int(value.abs().sum()) == 0 for value in args[2:])


def _table_decode_plan(monkeypatch, counted: str):
    """The 2-layer SmolLM-architecture decode plan as a table launch."""
    from megabake.bodies.catalog import launch_options

    monkeypatch.setenv("MEGABAKE_COUNTED_GEMM", counted)
    torch.manual_seed(31)
    model = StatefulSmolLMArchitecture(layers=2, device="cpu", dtype=torch.bfloat16)
    args = _decode_args(model, 2)
    capture = capture_exported_program(
        torch.export.export(model, args), args=args, model=model, model_name=SMOLLM_MODEL_NAME
    )
    graph = form_regions(canonicalize_semantics(import_fx(capture.graph, capture.context)))
    policy = SelectionPolicy(
        mode="decode",
        table_launch=True,
        target_options=launch_options(graph, _target(), True),
    )
    selection = select_bodies(graph, _target(), policy)
    plan = assign_storage(make_phase_schedule(selection, derive_dependencies(selection)))
    verify_plan(plan)
    return plan


def test_task31_down_projection_counts_on_its_gate_up(monkeypatch):
    # Counted GEMMs join two WGMMA bodies; a GEMV down projection has none.
    monkeypatch.setenv("MEGABAKE_GEMV", "0")
    plan = _table_decode_plan(monkeypatch, "1")
    counted = [phase for phase in plan.phases if phase.counted]
    by_region = {phase.region_id: phase for phase in plan.phases}
    gemm_counted = [
        phase
        for phase in counted
        if by_region[phase.counted[0]].body.provider in ("g0_range", "quack_sm90")
    ]
    # One down projection per layer, each counting on its paired gate.up GEMM.
    assert len(gemm_counted) == 2
    for phase in gemm_counted:
        (producer,) = phase.counted
        assert by_region[producer].body.name.startswith(("g0_range_swapab_", "quack_swapab_"))
        assert "_paired" in by_region[producer].body.name
        # No barrier between the producer's interval and the consumer.
        assert plan.phases[phase.index - 1].barrier is None
    baseline = _table_decode_plan(monkeypatch, "0")
    assert not any(phase.counted for phase in baseline.phases)
    barriers = lambda p: sum(phase.barrier is not None for phase in p.phases)  # noqa: E731
    assert barriers(baseline) >= barriers(plan) + len(gemm_counted)


@pytest.mark.parametrize(
    ("paired", "gate_up"),
    [("1", "contraction"), ("0", "quack_sm90")],
)
def test_task31_gemv_projections_count_on_attention_and_gate_up(monkeypatch, paired, gate_up):
    # With warp-row bodies, each layer's o projection waits on its attention's
    # head counters and its projections wait on staggered RMSNorm/gate.up counters
    # (when gate_up is paired warp-row without dual-count, gate_up itself counts
    # on RMSNorm so down syncs at a barrier; when gate_up is dual-counted quack,
    # down also counts on gate_up).
    from megabake.bodies.cuda.contraction import is_warp_row_body

    monkeypatch.delenv("MEGABAKE_GEMV", raising=False)
    monkeypatch.setenv("MEGABAKE_GEMV_PAIRED", paired)
    monkeypatch.setenv("MEGABAKE_COUNTED_GEMV", "1")
    plan = _table_decode_plan(monkeypatch, "1")
    by_region = {phase.region_id: phase for phase in plan.phases}
    counted = [phase for phase in plan.phases if phase.counted and is_warp_row_body(phase.body)]
    producers = sorted(by_region[phase.counted[0]].body.provider for phase in counted)
    expected_non_norm = ["attention", "attention"] + (
        ["quack_sm90", "quack_sm90"] if gate_up == "quack_sm90" else []
    )
    assert [p for p in producers if p != "generic"] == sorted(expected_non_norm)
    assert "generic" in producers
    for phase in counted:
        assert plan.phases[phase.index - 1].barrier is None
    monkeypatch.setenv("MEGABAKE_COUNTED_GEMV", "0")
    baseline = _table_decode_plan(monkeypatch, "1")
    assert not any(phase.counted and is_warp_row_body(phase.body) for phase in baseline.phases)
    barriers = lambda p: sum(phase.barrier is not None for phase in p.phases)  # noqa: E731
    assert barriers(baseline) > barriers(plan)


def test_task31_norm_loads_its_weight_before_the_reduction(monkeypatch, tmp_path):
    # The RMS norm's output loop reads x and the norm weight, which the
    # reduction does not feed: they are issued before it, one memory round.
    from megabake.codegen import emit_cute

    plan = _table_decode_plan(monkeypatch, "1")
    source = emit_cute(plan, tmp_path, table=True).source
    body = source[source.index("One CTA tile per reduced row"):]
    body = body[: body.index("cute.arch.sync_threads()", body.index("warp_partial"))]
    # Contiguous rows use the 128-bit vector body (the weight vector is
    # loaded before the reduction); the scalar fallback names it post_load.
    early = (
        body.index("post_load_1_0 =")
        if "post_load_1_0 =" in body
        else body.index("_g1_vec_0 =")
    )
    later = (
        body.index("for reduction_index in")
        if "for reduction_index in" in body
        else body.index("for _v in")
    )
    assert early < later


def test_task31_partial_vector_norm_reads_register_fragments(monkeypatch, tmp_path):
    # SmolLM's hidden size (576) is 72 vectors of 8 for 256 threads: a partial
    # step, whose reduction and output loops each sit in their own guarded
    # branch. Both read the loaded vectors; an element taken from a TensorSSA
    # is cached on it, so the output branch would reuse a value created in the
    # reduction branch and CuTe's IR verifier rejects the kernel ("does not
    # dominate this use"). The vectors live in register fragments instead.
    import re

    from megabake.codegen import emit_cute

    plan = _table_decode_plan(monkeypatch, "1")
    source = emit_cute(plan, tmp_path, table=True).source
    assert "if _vec_idx_0 < 72:" in source
    indexed = set(re.findall(r"(_g\d+_vec_0)\[_v\]", source))
    assert indexed
    for name in indexed:
        assert f"{name} = cute.make_rmem_tensor(" in source
        assert re.search(rf"{name} = cute\.make_tensor\(.*\)\.load\(\)", source) is None
