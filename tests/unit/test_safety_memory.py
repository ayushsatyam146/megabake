"""Unit tests for core ``safety.py`` physical workspace WAR/RAW/WAW barrier
elision verification and ``memory.py`` multi-space allocation."""

from __future__ import annotations

import pytest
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
    verify_plan,
)
from megabake.backends import (
    BaseTargetBackend,
    BodyConfig,
    BodyPlan,
    CandidateSet,
    LayoutContract,
    MemoryContract,
    MemorySpace,
    ParticipantContract,
    PipelineContract,
    ResourceEvidence,
    ScratchContract,
    SelectionPolicy,
    SemanticContract,
    TargetDescriptor,
    TensorLayout,
    TileContract,
    register_backend,
    unregister_backend,
)
from megabake.safety import (
    BarrierElisionSpec,
    InvalidBarrierElision,
    SyncEdge,
    barrier_intervals,
    verify_barrier_elisions,
)


class _ThreeStepChain(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x + 1.0
        b = a * 2.0
        return b - 3.0


class _SimpleProvider:
    provider_name = "simple_cpu_mock"

    def get_candidates(self, region, target, policy):
        if not region.tensor_programs:
            return CandidateSet((), ())
        prog = region.tensor_programs[0]
        in_l = {
            ld.value_id: TensorLayout(ld.dtype, ld.axes, ld.strides, 128, ld.source_shape, "hbm")
            for ld in prog.loads
        }
        out_axes = tuple(d.axis for d in prog.iteration_domains if d.axis not in prog.reduction_axes) or ("o0",)
        out_l = {
            prog.store.value_id: TensorLayout(
                prog.store.dtype,
                out_axes[: len(prog.store.shape)],
                prog.store.strides,
                128,
                prog.store.shape,
                "hbm",
            )
        }
        cfg = BodyConfig(
            provider=self.provider_name,
            name="simple_op",
            semantic=SemanticContract(prog.family, region.source_op_ids, policy.numerical_policy, region.semantics),
            layouts=LayoutContract(in_l, out_l),
            tiles=TileContract(tuple(min(d, 16) for d in prog.store.shape) or (1,), (1,), "tile", None, (16,)),
            participants=ParticipantContract(1, 1, ("worker",), 0),
            pipeline=PipelineContract(1, ("bar",)),
            scratch=ScratchContract("core", 0, 128, memory_space="on_chip"),
            evidence=ResourceEvidence(False, "mock", "1", {}, {}),
            memory=MemoryContract(False, "hbm"),
        )
        return CandidateSet((cfg,), ())

    def plan_body(self, program, config, *, workers=None, **options):
        return BodyPlan(tile_count=1, threads_per_worker=1, scratch_bytes=0)

    def emit(self, program, config, *, workers=None, **options):
        raise NotImplementedError

    def widen(self, program, config, threads):
        return config


class _SimpleBackend(BaseTargetBackend):
    name = "simple_mock"
    architectures = frozenset({"simple_v1"})
    device_types = frozenset({"meta"})

    def providers(self, target):
        return (_SimpleProvider(),)

    def provider_by_name(self, name):
        return _SimpleProvider() if name == _SimpleProvider.provider_name else None


def test_verify_barrier_elisions_rejects_unsafe_raw_and_non_monotonic_edges() -> None:
    backend = _SimpleBackend()
    register_backend(backend)
    try:
        cap = make_backend(compile_kernel=False, cache=False)
        torch._dynamo.reset()
        with torch.no_grad():
            torch.compile(_ThreeStepChain().eval(), backend=cap, fullgraph=True, dynamic=False)(
                torch.randn(16, 16)
            )
        prepared = cap.megabake_last_prepared
        graph = form_regions(canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context))))
        target = TargetDescriptor(
            backend="simple_mock",
            architecture="simple_v1",
            parallel_units=4,
            memory_spaces={"hbm": MemorySpace("hbm", None, True, ("row_major",), 128)},
        )
        sel = select_bodies(graph, target, SelectionPolicy(mode="prefill", allow_tuned=False))
        # Use single-op regions by selecting from raw lowered ops via a 2-phase schedule if fused
        deps = derive_dependencies(sel)
        sched = make_phase_schedule(sel, deps, worker_count=4)
        plan = assign_storage(sched)
        verify_plan(plan)

        intervals = barrier_intervals(plan.phases)
        assert len(intervals) >= 1

        # Non-monotonic sync edge ordinal must raise InvalidBarrierElision.
        bad_ord = BarrierElisionSpec(
            sync_edges=(SyncEdge(ordinal=2, signal_pos=0, waiter_phases=()),)
        )
        with pytest.raises(InvalidBarrierElision):
            verify_barrier_elisions(plan, bad_ord)

        # Waiter phase without a covering SyncEdge must raise InvalidBarrierElision.
        bad_waiter = BarrierElisionSpec(
            waiter_phases=frozenset({plan.phases[-1].index}),
        )
        with pytest.raises(InvalidBarrierElision):
            verify_barrier_elisions(plan, bad_waiter)
    finally:
        unregister_backend("simple_mock")


def test_safety_catches_non_owning_state_write_war_and_planner_max_active_workers() -> None:
    from dataclasses import replace

    from megabake.ir import TensorProgram
    from megabake.planner import _resource_requirements
    from megabake.safety import PhysicalWorkspaceAnalyzer

    class _TwoStepState(nn.Module):
        def forward(self, state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            y = state + x
            state.copy_(x)
            return y

    backend = _SimpleBackend()
    register_backend(backend)
    try:
        cap = make_backend(compile_kernel=False, cache=False)
        torch._dynamo.reset()
        with torch.no_grad():
            torch.compile(_TwoStepState().eval(), backend=cap, fullgraph=True, dynamic=False)(
                torch.randn(16), torch.randn(16)
            )
        prepared = cap.megabake_last_prepared
        graph = form_regions(
            canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
        )
        target = TargetDescriptor(
            backend="simple_mock",
            architecture="simple_v1",
            parallel_units=4,
            memory_spaces={"hbm": MemorySpace("hbm", None, True, ("row_major",), 128)},
        )
        sel = select_bodies(graph, target, SelectionPolicy(mode="prefill", allow_tuned=False))
        deps = derive_dependencies(sel)
        sched = make_phase_schedule(sel, deps, worker_count=4)
        plan = assign_storage(sched)
        selected_map = {s.region_id: s for s in sel.selections}
        # Find the phase whose program writes a non-owning store (state.copy_).
        write_phases = [
            p.index
            for p in plan.phases
            if isinstance(selected_map[p.region_id].program, TensorProgram)
            and not selected_map[p.region_id].program.store.owns_storage
        ]
        read_phases = [p.index for p in plan.phases if p.index not in write_phases]
        assert write_phases and read_phases
        analyzer = PhysicalWorkspaceAnalyzer(plan, selected_map)
        assert analyzer.has_physical_war_hazard(read_phases[0], set(write_phases)) is True

        # _resource_requirements must honor max_active_workers_per_unit.
        sample_cfg = replace(
            sel.selections[0].body,
            evidence=replace(
                sel.selections[0].body.evidence,
                resources={"max_active_workers_per_unit": 2},
            ),
        )
        assert _resource_requirements(sample_cfg).maximum_active_workers == 2
    finally:
        unregister_backend("simple_mock")


def test_verify_barrier_elisions_covers_current_iv_and_direct_iv_waiters() -> None:
    """Verify two turnstile soundness invariants:
    1. When next_iv has two full-grid waiters (first waiting on iv, second waiting
       on an intra-interval signal in next_iv), open_cleared_bounds is cleared.
    2. A phase in next_iv counted on a non-full-grid direct_iv_waiter may mutate
       a storage read in iv, while an uncounted phase mutating it is rejected.
    """
    from dataclasses import replace

    from megabake.ir import TensorProgram

    class _ThreeIntervalState(nn.Module):
        def forward(self, state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            y = state + x
            z = y * 2.0
            state.copy_(x)
            return z

    backend = _SimpleBackend()
    register_backend(backend)
    try:
        cap = make_backend(compile_kernel=False, cache=False)
        torch._dynamo.reset()
        with torch.no_grad():
            torch.compile(_ThreeIntervalState().eval(), backend=cap, fullgraph=True, dynamic=False)(
                torch.randn(16), torch.randn(16)
            )
        prepared = cap.megabake_last_prepared
        graph = form_regions(
            canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
        )
        target = TargetDescriptor(
            backend="simple_mock",
            architecture="simple_v1",
            parallel_units=4,
            memory_spaces={"hbm": MemorySpace("hbm", None, True, ("row_major",), 128)},
        )
        sel = select_bodies(graph, target, SelectionPolicy(mode="prefill", allow_tuned=False))
        deps = derive_dependencies(sel)
        sched = make_phase_schedule(sel, deps, worker_count=4)
        plan = assign_storage(sched)
        selected_map = {s.region_id: s for s in sel.selections}

        # Build a clean 3-phase plan: p0 (reads state), p1 (normal op), p2 (mutates state).
        read_p = next(
            p
            for p in plan.phases
            if not (
                isinstance(selected_map[p.region_id].program, TensorProgram)
                and not selected_map[p.region_id].program.store.owns_storage
            )
        )
        mut_p = next(
            p
            for p in plan.phases
            if isinstance(selected_map[p.region_id].program, TensorProgram)
            and not selected_map[p.region_id].program.store.owns_storage
        )

        # Case 1: covers_current_iv with 2 full-grid waiters in next_iv
        # iv0 = [p0] (cleared), iv1 = [p1a (waits on p0), p1b (waits on p1a)] (cleared),
        # iv2 = [p2 (mutates state)]. Because p1a is a full-grid waiter on iv0,
        # iv0 must be cleared from open_cleared_bounds and iv2 must NOT trigger a WAR on iv0.
        p0 = replace(read_p, index=0, barrier="b0", counted=(), work_item_count=4)
        p1a = replace(read_p, index=1, region_id=read_p.region_id, barrier=None, counted=(), work_item_count=4)
        p1b = replace(
            read_p,
            index=2,
            region_id=read_p.region_id,
            barrier="b1",
            counted=(p1a.region_id,),
            work_item_count=4,
        )
        p2 = replace(mut_p, index=3, barrier=None, counted=(), work_item_count=1)
        plan_chain = replace(plan, phases=(p0, p1a, p1b, p2))
        spec_chain = BarrierElisionSpec(
            cleared_barriers=frozenset({0, 2}),
            sync_edges=(
                SyncEdge(ordinal=1, signal_pos=0, waiter_phases=(1,)),
                SyncEdge(ordinal=2, signal_pos=1, waiter_phases=(2,)),
            ),
            waiter_phases=frozenset({1, 2}),
            active_units={0: 4, 1: 4, 2: 4, 3: 1},
            selected=selected_map,
        )
        # Note: p1a/p1b reuse read_p which also reads state, so iv1 itself would WAR with p2.
        # Verify with a distinct non-state-reading region for p1a/p1b if present; otherwise
        # check the direct_iv_waiters contract below directly on p0 -> (p1_small, p2).
        other_read = next(
            (
                p
                for p in plan.phases
                if p.region_id != read_p.region_id and p.region_id != mut_p.region_id
            ),
            None,
        )
        if other_read is not None:
            p1a = replace(other_read, index=1, barrier=None, counted=(), work_item_count=4)
            p1b = replace(
                other_read,
                index=2,
                barrier="b1",
                counted=(p1a.region_id,),
                work_item_count=4,
            )
            plan_chain = replace(plan, phases=(p0, p1a, p1b, p2))
            verify_barrier_elisions(plan_chain, spec_chain)

        # Case 2: direct_iv_waiters — p1_small has u=1 (< workers=4) and waits on p0.
        # When p2 (mutates state) is counted on p1_small, iv0 WAR check MUST pass.
        p1_small = replace(
            other_read if other_read is not None else read_p,
            index=1,
            barrier=None,
            counted=(),
            work_item_count=1,
        )
        p2_counted = replace(mut_p, index=2, barrier=None, counted=(p1_small.region_id,), work_item_count=1)
        plan_ok = replace(plan, phases=(p0, p1_small, p2_counted))
        spec_ok = BarrierElisionSpec(
            cleared_barriers=frozenset({0}),
            sync_edges=(SyncEdge(ordinal=1, signal_pos=0, waiter_phases=(1,)),),
            waiter_phases=frozenset({1}),
            active_units={0: 4, 1: 1, 2: 1},
            selected=selected_map,
        )
        verify_barrier_elisions(plan_ok, spec_ok)

        # Same plan WITHOUT counted dependency on p1_small MUST raise InvalidBarrierElision.
        p2_uncounted = replace(mut_p, index=2, barrier=None, counted=(), work_item_count=1)
        plan_bad = replace(plan, phases=(p0, p1_small, p2_uncounted))
        with pytest.raises(InvalidBarrierElision):
            verify_barrier_elisions(plan_bad, spec_ok)
    finally:
        unregister_backend("simple_mock")
