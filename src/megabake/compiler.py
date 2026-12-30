"""Top-level post-grad compilation driver: lowering, canonicalization, region
formation, plan search, codegen, resource admission, and callable binding."""

from __future__ import annotations

import collections
import copy
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

import torch
from torch.utils import _pytree as pytree

from .backends.base import UnsupportedTarget
from .backends.interface import DeviceProfile, SelectionPolicy, TargetSpec
from .backends.registry import (
    backend_for_architecture,
    backend_for_device,
    backend_for_inputs,
    backend_for_target,
)
from .binding import (
    BoundMegakernel,
    CallableTrace,
    CompiledKernel,
    CompiledResources,
    InputBinder,
    _current_parameter_tensors,
    _gather_index_is_static,
    _graph_ordered_inputs,
    _input_tensors,
    bind_callable,
    is_capturable_table_launch,
)
from .cache import PlanCache, make_plan_key
from .canonicalize import canonicalize_graph
from .codegen import GeneratedKernelModule, emit_kernel
from .diagnostics import CompilerDiagnostic, CompilerError
from .graph import ComputeGraph, import_fx
from .lowering import lower_semantics
from .memory import assign_storage, verify_plan
from .plan import (
    BodySelectionPlan,
    KernelPlan,
    PlanMeasurement,
    PlanSearchResult,
    SearchBudget,
    search_plans,
)
from .planner import enumerate_body_selections
from .regions import form_regions
from .runtime import admit_runtime
from .schedule import derive_dependencies, make_phase_schedule
from .verification import (
    _output_relative_l2,
    _region_failure,
    _StateSnapshot,
    _TeacherForcedCheck,
)

if TYPE_CHECKING:
    from .frontend import CaptureContext, PreparedFX

__all__ = [
    "BoundMegakernel",
    "CallableTrace",
    "CompiledKernel",
    "CompiledResources",
    "UnsupportedCompiler",
    "_StateSnapshot",
    "_TeacherForcedCheck",
    "_current_parameter_tensors",
    "_gather_index_is_static",
    "_graph_ordered_inputs",
    "_input_tensors",
    "_region_failure",
    "bind_callable",
    "compile_inductor_fallback",
    "compile_plan",
    "compile_post_grad",
    "is_capturable_table_launch",
    "target_facts_for",
]

_PLAN_RELATIVE_L2_LIMIT = 0.01
_TABLE_PLAN_RELATIVE_L2_LIMIT = 0.02


class UnsupportedCompiler(RuntimeError):
    pass


def _plan_relative_l2_limit(plan: KernelPlan) -> float:
    return _TABLE_PLAN_RELATIVE_L2_LIMIT if plan.graph is not None else _PLAN_RELATIVE_L2_LIMIT


def _source_location(operation: Any) -> str:
    location = (operation.source_location or "").strip()
    lines = location.splitlines()
    return next(
        (line.strip() for line in reversed(lines) if line.lstrip().startswith("File ")),
        lines[-1] if lines else "unknown source location",
    )


def _semantic_diagnostic(graph: ComputeGraph) -> CompilerDiagnostic | None:
    unresolved = tuple(
        operation for operation in graph.ops.values() if operation.tensor_program is None
    )
    if not unresolved:
        return None
    messages = [
        (
            f"{operation.id} ({operation.attributes.get('target')}) "
            f"at {_source_location(operation)}: "
            f"{operation.lowering.reason or 'missing lowering rule'}"
        )
        for operation in unresolved
    ]
    return CompilerDiagnostic(
        "semantic-lowering",
        "; ".join(messages),
        tuple(operation.id for operation in unresolved),
        tuple(region.id for region in graph.regions),
        "complete MegaBake semantic coverage",
    )


def _preflight_complete_plan(
    graph: ComputeGraph,
    target: TargetSpec,
    policy: SelectionPolicy | None,
) -> None:
    result = search_plans(graph, target, policy, SearchBudget(evaluator=None, max_plans=1))
    if any(
        candidate.plan is not None and candidate.status == "unmeasured"
        for candidate in result.candidates
    ):
        return
    semantic = _semantic_diagnostic(graph)
    if semantic is not None:
        raise CompilerError(semantic, safe_for_fallback=True)
    reasons = [
        f"{candidate.description}: {candidate.reason or candidate.status}"
        for candidate in result.candidates
        if candidate.status != "measured"
    ] + [
        f"{rejection.region_id}/{rejection.provider}: {rejection.reason}"
        for rejection in result.rejections
    ]
    raise CompilerError(
        CompilerDiagnostic(
            "plan-search",
            "; ".join(dict.fromkeys(reasons)) or "no complete plan was produced",
            tuple(graph.ops),
            tuple(region.id for region in graph.regions),
            "one structurally complete plan",
        ),
        safe_for_fallback=True,
    )


def _attention_kv_capacity(program: Any, loads: dict[str, Any]) -> int | None:
    bounded_k = next(
        (br for br in getattr(program, "bounded_reads", ()) if br.load_id == "attention:k"),
        None,
    )
    if bounded_k is not None and bounded_k.capacity > 0:
        return int(bounded_k.capacity)
    k_load = loads.get("attention:k")
    if k_load is not None and k_load.source_shape:
        k_axis = (
            k_load.axes.index("k")
            if "k" in k_load.axes
            else (2 if len(k_load.source_shape) >= 3 else -1)
        )
        if 0 <= k_axis < len(k_load.source_shape):
            return int(k_load.source_shape[k_axis])
    return None


def _find_valid_length_tensor(
    graph: ComputeGraph,
    start_value_id: str,
    input_positions: dict[str, int],
    example_inputs: Sequence[Any],
    has_non_cpu: bool,
) -> torch.Tensor | None:
    queue = collections.deque([start_value_id])
    seen: set[str] = set()
    while queue and len(seen) < 12:
        val_id = queue.popleft()
        if val_id in seen:
            continue
        seen.add(val_id)
        idx = input_positions.get(val_id)
        if idx is not None and idx < len(example_inputs):
            tensor = example_inputs[idx]
            if (
                isinstance(tensor, torch.Tensor)
                and not tensor.is_meta
                and tensor.numel() >= 1
                and not tensor.is_floating_point()
                and not (tensor.device.type == "cpu" and has_non_cpu)
            ):
                return tensor
        val = graph.values.get(val_id)
        if val is None or val.producer is None or val.producer not in graph.ops:
            continue
        for operand in graph.ops[val.producer].operands:
            if isinstance(operand, str) and operand in graph.values and operand not in seen:
                op_val = graph.values[operand]
                if op_val.dtype is None or "float" not in op_val.dtype:
                    queue.append(operand)
    return None


def _infer_kv_valid_length(
    graph: ComputeGraph, example_inputs: Sequence[Any], backend: Any = None
) -> int | None:
    """Power-of-two active KV length bucket from live decode example inputs."""
    if backend is None:
        backend = backend_for_inputs(example_inputs)
    if backend is None:
        return None
    input_positions = {name: idx for idx, name in enumerate(graph.inputs)}
    has_non_cpu = any(
        isinstance(x, torch.Tensor) and not x.is_meta and x.device.type != "cpu"
        for x in example_inputs
    )
    bucket: int | None = None
    for region in graph.regions:
        sources: list[tuple[Any, Any]] = []
        if region.semantics is not None and region.tensor_programs:
            sources.append((region.semantics, region.tensor_programs[0]))
        for cand in region.fusion_candidates:
            if cand.executable and cand.semantics is not None and cand.tensor_program is not None:
                sources.append((cand.semantics, cand.tensor_program))
        for semantics, program in sources:
            if getattr(semantics, "cache", None) is None or semantics.cache.policy != "stateful":
                continue
            loads = {load.id: load for load in program.loads}
            valid_load = loads.get("attention:valid_length")
            if valid_load is None:
                continue
            found_tensor = _find_valid_length_tensor(
                graph, valid_load.value_id, input_positions, example_inputs, has_non_cpu
            )
            if found_tensor is None:
                continue
            try:
                raw = int(found_tensor.detach().cpu().reshape(-1)[0].item())
            except Exception:  # noqa: BLE001, S112
                continue
            capacity = _attention_kv_capacity(program, loads)
            offset = int(getattr(getattr(semantics, "mask", None), "valid_length_offset", 0) or 0)
            valid = max(1, raw + offset)
            cand_bucket = 1 << max(4, round(math.log2(valid)))
            cand_bucket = backend.planning_kv_length(capacity, cand_bucket)
            if cand_bucket is not None:
                bucket = cand_bucket if bucket is None else max(bucket, cand_bucket)
    return bucket


def _build_selection_policy(
    graph: ComputeGraph,
    target: TargetSpec,
    backend: Any,
    prepared: PreparedFX,
    policy: SelectionPolicy | None,
    *,
    allow_generic: bool,
    allow_tuned: bool,
    table_launch: bool,
    require_measured: bool,
) -> SelectionPolicy:
    if policy is not None:
        if policy.mode != prepared.context.mode:
            raise ValueError(
                f"selection mode {policy.mode!r} does not match backend mode {prepared.context.mode!r}"
            )
        return policy
    kv_bucket = _infer_kv_valid_length(graph, prepared.example_inputs, backend)
    profile = backend.device_profile(target)
    return SelectionPolicy(
        mode=prepared.context.mode,
        allow_generic=allow_generic,
        allow_tuned=allow_tuned,
        table_launch=table_launch,
        require_measured=require_measured,
        target_options=backend.launch_options(
            graph, target, table_launch, profile, kv_valid_length=kv_bucket
        ),
        device=profile,
        kv_valid_length=kv_bucket,
    )


def _resolve_search_budget(
    search_budget: SearchBudget | int | None, policy: SelectionPolicy
) -> SearchBudget:
    if isinstance(search_budget, int):
        if search_budget < 1:
            raise ValueError("search budget must be positive")
        return SearchBudget(max_plans=search_budget)
    if search_budget is None:
        return SearchBudget(
            max_plans=3 if policy.device is not None else 1,
            max_compilations=1,
        )
    return search_budget


def _build_plan_cache_key(
    graph: ComputeGraph,
    target: TargetSpec,
    policy: SelectionPolicy,
    context: CaptureContext,
    budget: SearchBudget,
    should_autotune_flag: bool,
) -> tuple[str, bool]:
    selections = enumerate_body_selections(graph, target, policy, max_plans=1)
    key_selection = (
        selections[0]
        if selections
        else BodySelectionPlan((), (), (), graph, target, policy.target_options)
    )
    body_revisions = tuple(
        dict.fromkeys(
            (
                selected.body.provider,
                selected.body.evidence.revision,
                selected.body.semantic.numerical_policy,
            )
            for selection in selections
            for selected in selection.selections
        )
    )
    plan_key = make_plan_key(
        key_selection,
        context,
        body_revisions=body_revisions,
        device=policy.device.digest if isinstance(policy.device, DeviceProfile) else None,
        kv_valid_length=policy.kv_valid_length,
        autotune=should_autotune_flag,
        search_budget=(budget.max_plans, budget.max_compilations),
        policy=policy,
    )
    return plan_key, bool(selections)


def _prune_search_result(result: PlanSearchResult, winner: CompiledKernel) -> PlanSearchResult:
    """Release compiled handles and sys.modules entries for non-winning candidates."""
    winner_module = winner.generated.module_name
    pruned_candidates = []
    for candidate in result.candidates:
        meas = candidate.measurement
        if meas is not None and meas.compiled is not None and meas.compiled is not winner:
            mod_name = getattr(getattr(meas.compiled, "generated", None), "module_name", None)
            if mod_name and mod_name != winner_module:
                sys.modules.pop(mod_name, None)
            candidate = replace(candidate, measurement=replace(meas, compiled=None))
        pruned_candidates.append(candidate)
    return replace(result, selected=winner.plan, candidates=tuple(pruned_candidates))


def compile_post_grad(
    prepared: PreparedFX,
    *,
    target: TargetSpec | None = None,
    policy: SelectionPolicy | None = None,
    output_dir: Path | str | None = None,
    search_budget: SearchBudget | int | None = None,
    cache: PlanCache | None = None,
    autotune: bool | str = "auto",
    verify: bool = True,
    allow_generic: bool = True,
    allow_tuned: bool = True,
    table_launch: bool = True,
    require_measured: bool = False,
) -> Callable[..., Any]:
    compile_started = time.perf_counter()
    if autotune not in {True, False, "auto"}:
        raise ValueError("autotune must be True, False, or 'auto'")
    graph, selected_target = _post_grad_graph(prepared, target)
    backend = backend_for_target(selected_target)
    selected_policy = _build_selection_policy(
        graph,
        selected_target,
        backend,
        prepared,
        policy,
        allow_generic=allow_generic,
        allow_tuned=allow_tuned,
        table_launch=table_launch,
        require_measured=require_measured,
    )
    should_autotune_flag = backend.should_autotune(
        graph,
        selected_target,
        selected_policy,
        requested=None if autotune == "auto" else bool(autotune),
    )
    budget = _resolve_search_budget(search_budget, selected_policy)

    plan_key: str | None = None
    preflight_verified = False
    if cache is not None:
        plan_key, preflight_verified = _build_plan_cache_key(
            graph,
            selected_target,
            selected_policy,
            prepared.context,
            budget,
            should_autotune_flag,
        )

    def compile_selected() -> CompiledKernel:
        effective_policy = selected_policy
        effective_budget = budget
        if should_autotune_flag:
            if not preflight_verified:
                _preflight_complete_plan(graph, selected_target, selected_policy)
            ranked_options = tuple(
                backend.autotune_options(
                    graph, selected_target, effective_policy, prepared.example_inputs
                )
            )
            if ranked_options:
                effective_policy = replace(
                    effective_policy,
                    target_options=ranked_options[0],
                    autotuned_variants=tuple(ranked_options[1:]),
                )
                if search_budget is None:
                    k_compiles = len(ranked_options)
                    effective_budget = SearchBudget(
                        max_plans=max(3, k_compiles),
                        max_compilations=k_compiles,
                        timing_samples=5,
                    )

        state_snapshot = _StateSnapshot.create(graph, prepared.example_inputs)
        evaluation = replace(prepared, example_inputs=state_snapshot.inputs)
        reference = None
        reference_states: tuple[torch.Tensor, ...] = ()
        teacher_check: _TeacherForcedCheck | None = None
        if verify:
            with torch.no_grad():
                state_snapshot.reset()
                reference = pytree.tree_map_only(
                    torch.Tensor,
                    torch.clone,
                    prepared.forward(*evaluation.example_inputs),
                )
                reference_states = tuple(
                    private.detach().clone() for private, _ in state_snapshot.pairs
                )
            teacher_check = _TeacherForcedCheck(prepared, state_snapshot)

        result = _search_candidates(
            graph,
            selected_target,
            effective_policy,
            effective_budget,
            evaluation,
            reference,
            output_dir,
            state_snapshot.reset,
            teacher_check,
            verify=verify,
            reference_states=reference_states,
            live_states=tuple(private for private, _ in state_snapshot.pairs),
        )
        if result.selected is None or result.selected_compiled is None:
            reasons = "; ".join(
                f"{candidate.description}: {candidate.reason or candidate.status}"
                for candidate in result.candidates
                if candidate.status != "measured"
            )
            raise CompilerError(
                CompilerDiagnostic(
                    "plan-search",
                    reasons or "no measured complete plan was produced",
                    tuple(graph.ops),
                    tuple(region.id for region in graph.regions),
                    "one correct measured complete plan",
                )
            )
        winner = result.selected_compiled
        return replace(winner, search=_prune_search_result(result, winner))

    cache_hit = False
    if cache is not None:
        assert plan_key is not None
        cache_result = cache.get_or_compile(plan_key, compile_selected)
        compiled = cache_result.compiled
        cache_hit = cache_result.hit
    else:
        compiled = compile_selected()

    total_phases = len(compiled.plan.phases)
    generic_phases = sum(1 for phase in compiled.plan.phases if phase.body.provider == "generic")
    prepared.context.generic_coverage = (
        generic_phases / total_phases if total_phases else 0.0
    )
    parameter_tensors = _current_parameter_tensors(
        compiled, prepared.context, prepared.example_inputs
    )
    forward = bind_callable(compiled, prepared.context, parameter_tensors=parameter_tensors)
    forward.megabake_compile_us = (time.perf_counter() - compile_started) * 1_000_000
    forward.megabake_cache_hit = cache_hit
    return forward


def compile_inductor_fallback(prepared: PreparedFX, reason: str) -> Callable[..., Any]:
    from torch._inductor.compile_fx import compile_fx

    graph = copy.deepcopy(prepared.graph)
    compiled = compile_fx(graph, prepared.example_inputs)
    context = prepared.context
    current_parameters = {
        name: prepared.example_inputs[index]
        for index, name in enumerate(context.input_order)
        if name in context.parameter_names and index < len(prepared.example_inputs)
    }
    binder = InputBinder(
        context.input_order,
        frozenset(context.parameter_names),
        current_parameters,
        stage="fallback-binding",
    )
    launch_count = 0

    def forward(*args: Any, **kwargs: Any) -> Any:
        nonlocal launch_count
        full_inputs = binder.resolve(args, kwargs)
        output = compiled(*full_inputs)
        launch_count += 1
        forward.megabake_launch_count = launch_count
        return pytree.tree_unflatten(
            output,
            context.runtime_output_tree_spec or context.output_tree_spec,
        )

    context.execution = "inductor_fallback"
    context.fallback_reason = reason
    forward.megabake_execution = "inductor_fallback"
    forward.megabake_fallback_reason = reason
    forward.megabake_launch_count = launch_count
    forward.megabake_context = context
    return forward


def compile_plan(
    plan: KernelPlan,
    example_inputs: Sequence[Any],
    *,
    output_dir: Path | str | None = None,
) -> CompiledKernel:
    _reject_invalid_plan(plan)
    if plan.graph is None:
        raise CompilerError(
            CompilerDiagnostic(
                "plan-validation",
                "kernel plan is missing its source graph",
                requirement="source graph",
            )
        )
    device = _common_input_device(example_inputs)
    if plan.target is None:
        raise CompilerError(
            CompilerDiagnostic(
                "plan-validation",
                "kernel plan is missing target facts",
                requirement="target facts",
            )
        )
    with backend_for_device(device).device_context(device):
        input_tensors = _input_tensors(plan.graph, example_inputs)
        current_plan = plan
        seen_workers = {current_plan.launch.worker_count}
        for _ in range(4):
            generated = emit_kernel(current_plan, output_dir)
            module = _load_generated_module(generated)
            backend = backend_for_target(current_plan.target)
            if (
                current_plan.target.leaf_capacity_bytes
                and generated.launch.scratch_bytes > current_plan.target.leaf_capacity_bytes
            ):
                raise CompilerError(
                    CompilerDiagnostic(
                        "resource-admission",
                        (
                            f"emitted scratch memory {generated.launch.scratch_bytes} bytes "
                            f"exceeds target capacity {current_plan.target.leaf_capacity_bytes}"
                        ),
                        _source_op_ids(current_plan),
                        _region_ids(current_plan),
                        "scratch memory within target capacity",
                    )
                )
            state = backend.create_session(current_plan, generated, input_tensors)
            compiled = backend.compile_module(module, generated, state)
            resources = _query_resources(
                compiled,
                current_plan,
                generated,
                generated.launch.threads_per_worker,
                generated.launch.scratch_bytes,
                device,
            )
            legal_workers = min(
                current_plan.launch.worker_count, resources.max_cooperative_workers
            )
            if legal_workers < 1:
                raise CompilerError(
                    CompilerDiagnostic(
                        "resource-admission",
                        "compiled kernel cannot sustain a cooperative worker",
                        _source_op_ids(current_plan),
                        _region_ids(current_plan),
                        "at least one co-resident cooperative worker",
                    )
                )
            if legal_workers != current_plan.launch.worker_count:
                if legal_workers in seen_workers:
                    raise CompilerError(
                        CompilerDiagnostic(
                            "resource-admission",
                            "worker admission did not converge",
                            _source_op_ids(current_plan),
                            _region_ids(current_plan),
                            "stable legal worker count",
                        )
                    )
                seen_workers.add(legal_workers)
                sys.modules.pop(generated.module_name, None)
                current_plan = _reschedule_for_workers(
                    current_plan, legal_workers, resources.active_blocks_per_unit
                )
                continue

            current_plan = replace(
                current_plan,
                launch=replace(
                    current_plan.launch,
                    threads_per_worker=generated.launch.threads_per_worker,
                    private_state_per_thread=resources.private_state_per_thread,
                    max_active_workers_per_unit=resources.active_blocks_per_unit,
                    required_active_workers=legal_workers,
                ),
            )
            try:
                admission = admit_runtime(current_plan)
            except Exception as error:
                raise CompilerError(
                    CompilerDiagnostic(
                        "resource-admission",
                        str(error),
                        _source_op_ids(current_plan),
                        _region_ids(current_plan),
                        "legal cooperative launch",
                    )
                ) from error
            input_order = tuple(
                current_plan.graph.values[value_id].binding_name or value_id
                for value_id in current_plan.graph.inputs
            )
            parameter_names = frozenset(
                name
                for name, value in zip(input_order, example_inputs, strict=True)
                if isinstance(value, torch.nn.Parameter)
            )
            backend.synchronize(device)
            return CompiledKernel(
                current_plan,
                generated,
                compiled,
                resources,
                admission,
                input_order,
                parameter_names,
            )

    raise CompilerError(
        CompilerDiagnostic(
            "resource-admission",
            "worker admission exceeded its retry budget",
            _source_op_ids(plan),
            _region_ids(plan),
            "stable legal worker count",
        )
    )


def _post_grad_graph(
    prepared: PreparedFX, target: TargetSpec | None
) -> tuple[ComputeGraph, TargetSpec]:
    try:
        graph = form_regions(
            canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
        )
        semantic = _semantic_diagnostic(graph)
        if semantic is not None:
            raise CompilerError(semantic, safe_for_fallback=True)
        selected_target = target or _target_facts(_common_input_device(prepared.example_inputs))
        return graph, selected_target
    except CompilerError:
        raise
    except Exception as error:
        raise CompilerError(
            CompilerDiagnostic(
                "planning",
                str(error),
                requirement="valid complete KernelPlan",
            )
        ) from error


def _make_plan_evaluator(
    prepared: PreparedFX,
    reference: Any,
    output_dir: Path | str | None,
    reset_state: Callable[[], None] | None = None,
    teacher_check: _TeacherForcedCheck | None = None,
    *,
    verify: bool = True,
    reference_states: tuple[torch.Tensor, ...] = (),
    live_states: tuple[torch.Tensor, ...] = (),
) -> Callable[[KernelPlan, SearchBudget], PlanMeasurement]:
    def evaluate(plan: KernelPlan, budget: SearchBudget) -> PlanMeasurement:
        try:
            compiled = compile_plan(plan, prepared.example_inputs, output_dir=output_dir)
            bound = bind_callable(
                compiled,
                prepared.context,
                parameter_tensors=_current_parameter_tensors(
                    compiled, prepared.context, prepared.example_inputs
                ),
            )

            def executable(*arguments: Any) -> Any:
                if reset_state is not None:
                    reset_state()
                return bound(*arguments)

            if verify:
                with torch.no_grad():
                    actual = executable(*prepared.example_inputs)
                relative_error = _output_relative_l2(reference, actual)
                state_error = (
                    _output_relative_l2(reference_states, live_states)
                    if reference_states
                    else 0.0
                )
                if not math.isfinite(relative_error) or not math.isfinite(state_error):
                    return PlanMeasurement(
                        compiled=compiled,
                        resources=compiled.resources,
                        correct=False,
                        error=(
                            f"non-finite output/state error "
                            f"(output={relative_error:.6g}, state={state_error:.6g})"
                        ),
                    )
                limit = _plan_relative_l2_limit(plan)
                if relative_error >= limit or state_error >= limit:
                    failure = (
                        teacher_check.failure(
                            compiled,
                            actual,
                            state_failed=(state_error >= limit),
                            live_states=live_states,
                        )
                        if teacher_check is not None
                        else "no teacher-forced check"
                    )
                    if failure is not None:
                        return PlanMeasurement(
                            compiled=compiled,
                            resources=compiled.resources,
                            correct=False,
                            error=(
                                f"relative L2 error output={relative_error:.6g} "
                                f"state={state_error:.6g}; "
                                f"teacher-forced verification: {failure}"
                            ),
                        )

            timer = backend_for_target(compiled.plan.target)
            samples_count = 1 if budget.max_compilations == 1 else budget.timing_samples
            complete_samples, device_samples = timer.time_call_samples(
                executable,
                prepared.example_inputs,
                samples_count,
            )
            isolated_samples = (
                device_samples
                if budget.max_compilations == 1
                else _isolated_kernel_samples(
                    compiled,
                    prepared.context,
                    prepared.example_inputs,
                    budget.timing_samples,
                    reset_state,
                )
            )
            return PlanMeasurement(
                compiled=compiled,
                resources=compiled.resources,
                correct=True,
                complete_call_samples_us=complete_samples,
                median_complete_call_us=median(complete_samples),
                median_device_event_span_us=median(device_samples),
                median_isolated_launch_us=median(isolated_samples),
                verification_complete_call_us=complete_samples[0],
            )
        except Exception as error:  # noqa: BLE001  # Convert measurement failures to results.
            return PlanMeasurement(error=f"{type(error).__name__}: {error}")

    return evaluate


def _search_candidates(
    graph: ComputeGraph,
    target: TargetSpec,
    policy: Any | None,
    budget: SearchBudget,
    prepared: PreparedFX,
    reference: Any,
    output_dir: Path | str | None,
    reset_state: Callable[[], None] | None = None,
    teacher_check: _TeacherForcedCheck | None = None,
    *,
    verify: bool = True,
    reference_states: tuple[torch.Tensor, ...] = (),
    live_states: tuple[torch.Tensor, ...] = (),
) -> PlanSearchResult:
    evaluator = (
        budget.evaluator
        if budget.evaluator is not None
        else _make_plan_evaluator(
            prepared,
            reference,
            output_dir,
            reset_state,
            teacher_check,
            verify=verify,
            reference_states=reference_states,
            live_states=live_states,
        )
    )
    return search_plans(graph, target, policy, replace(budget, evaluator=evaluator))


def _isolated_kernel_samples(
    compiled_kernel: CompiledKernel,
    context: CaptureContext,
    example_inputs: Sequence[Any],
    count: int,
    reset_state: Callable[[], None] | None = None,
) -> tuple[float, ...]:
    graph_inputs = _graph_ordered_inputs(compiled_kernel, context, example_inputs)
    if compiled_kernel.plan.graph is None:
        raise CompilerError(
            CompilerDiagnostic(
                "runtime-binding",
                "compiled plan is missing its source graph",
                requirement="source graph",
            )
        )
    return backend_for_target(compiled_kernel.plan.target).time_isolated_samples(
        compiled_kernel,
        graph_inputs,
        count,
        reset_state,
    )


def _reject_invalid_plan(plan: KernelPlan) -> None:
    try:
        verify_plan(plan)
    except Exception as error:
        raise CompilerError(
            CompilerDiagnostic(
                "plan-validation",
                str(error),
                _source_op_ids(plan),
                _region_ids(plan),
                "valid complete KernelPlan",
            )
        ) from error


def _target_facts(device: torch.device) -> TargetSpec:
    try:
        return backend_for_device(device).probe_target(device)
    except UnsupportedTarget as error:
        raise UnsupportedCompiler(str(error)) from error


def target_facts_for(architecture: str, **facts: Any) -> TargetSpec:
    try:
        return backend_for_architecture(architecture).target_facts_for(architecture, **facts)
    except UnsupportedTarget as error:
        raise UnsupportedCompiler(str(error)) from error


def _common_input_device(example_inputs: Sequence[Any]) -> torch.device:
    backend = backend_for_inputs(example_inputs)
    if backend is None:
        raise UnsupportedCompiler("no target backend registered for input device")
    try:
        return backend.input_device(example_inputs)
    except UnsupportedTarget as error:
        raise UnsupportedCompiler(str(error)) from error


def _load_generated_module(generated: GeneratedKernelModule) -> Any:
    spec = spec_from_file_location(generated.module_name, generated.source_path)
    if spec is None or spec.loader is None:
        raise CompilerError(
            CompilerDiagnostic(
                "codegen",
                f"cannot load generated module {generated.source_path}",
                requirement="loadable generated module",
            )
        )
    module = module_from_spec(spec)
    sys.modules[generated.module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(generated.module_name, None)
        raise
    return module


def _query_resources(
    compiled: Any,
    plan: KernelPlan,
    generated: GeneratedKernelModule,
    threads: int,
    dynamic_scratch_bytes: int,
    device: Any = None,
) -> CompiledResources:
    kernel = backend_for_target(plan.target).query_resources(
        compiled, threads, dynamic_scratch_bytes, device
    )
    return CompiledResources(
        kernel_name=kernel.kernel_name,
        private_state_per_thread=kernel.private_state_per_thread,
        static_scratch_bytes=kernel.static_scratch_bytes,
        dynamic_scratch_bytes=dynamic_scratch_bytes,
        local_memory_bytes_per_thread=kernel.local_memory_bytes,
        active_blocks_per_unit=kernel.active_blocks_per_unit,
        max_cooperative_workers=kernel.max_cooperative_workers,
        workspace_bytes=plan.storage.workspace_bytes,
        peak_live_workspace_bytes=plan.storage.peak_live_workspace_bytes,
        body_variant_count=generated.launch.body_variant_count,
        phase_runner_count=generated.launch.phase_runner_count,
        code_bytes=kernel.code_bytes,
        generated_code_bytes=generated.launch.source_bytes,
    )


def _reschedule_for_workers(
    plan: KernelPlan, worker_count: int, active_blocks_per_unit: int
) -> KernelPlan:
    """Re-run scheduling, storage assignment, and target execution planning for
    ``worker_count`` when kernel admission reduces the cooperative worker count."""
    fold_small = any(phase.recompute for phase in plan.phases)
    device_profile = plan.mapping.profile if plan.mapping is not None else None
    kv_valid_length = plan.mapping.kv_valid_length if plan.mapping is not None else None
    dependencies = (
        plan.dependencies if plan.dependencies is not None else derive_dependencies(plan.selection)
    )
    schedule = make_phase_schedule(
        plan.selection,
        dependencies,
        worker_count=worker_count,
        fold_small_intervals=fold_small,
        device=device_profile,
    )
    rescheduled = assign_storage(schedule)
    rescheduled = replace(
        rescheduled,
        launch=replace(
            rescheduled.launch,
            worker_count=worker_count,
            max_active_workers_per_unit=active_blocks_per_unit,
            required_active_workers=worker_count,
        ),
    )
    if rescheduled.target is not None:
        backend = backend_for_target(rescheduled.target)
        rescheduled = backend.plan_target_execution(rescheduled, device_profile, kv_valid_length)
    verify_plan(rescheduled)
    return rescheduled


def _source_op_ids(plan: KernelPlan) -> tuple[str, ...]:
    return () if plan.graph is None else tuple(plan.graph.ops)


def _region_ids(plan: KernelPlan) -> tuple[str, ...]:
    return () if plan.graph is None else tuple(region.id for region in plan.graph.regions)
