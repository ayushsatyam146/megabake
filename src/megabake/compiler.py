from __future__ import annotations

import collections
import copy
import functools
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median
from typing import Any

import torch
from torch.utils import _pytree as pytree

from .bodies import SelectionPolicy, TargetFacts
from .bodies.backend import UnsupportedTarget
from .bodies.catalog import backend_for_target, default_backend, launch_options
from .cache import PlanCache, make_plan_key
from .codegen import GeneratedCuTeModule, emit_cute
from .device import device_tree
from .diagnostics import CompilerDiagnostic, CompilerError
from .frontend import CaptureContext, PreparedFX
from .graph import ComputeGraph, import_fx
from .ir import DataIndex
from .lowering import canonicalize_semantics, semantic_coverage
from .memory import distinct_workspace, verify_plan
from .plan import (
    BodySelectionPlan,
    KernelPlan,
    PlanMeasurement,
    PlanSearchResult,
    SearchBudget,
    search_plans,
)
from .planner import enumerate_body_selections, with_emitted_staging
from .regions import form_regions
from .runtime import (
    DYNAMIC_ADDRESS_RING,
    EventRuntimeAdmission,
    RuntimeAdmission,
    admit_event_runtime,
    admit_runtime,
    execute_event_plan,
    execute_phase_plan,
    plan_with_tree,
    recording_graph_launches,
)
from .schedule import (
    EventSchedule,
    _recompute_assignments,
    _worker_assignments,
    make_region_event_schedule,
)


class UnsupportedCompiler(RuntimeError):
    pass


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
            f"{operation.numerical_rules.get('reason', 'missing lowering rule')}"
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
    target: TargetFacts,
    policy: SelectionPolicy | None,
) -> None:
    # One structurally complete plan proves existence; the measured search
    # that follows builds its own candidates.
    result = search_plans(graph, target, policy, SearchBudget(evaluator=None, max_plans=1))
    if any(
        candidate.plan is not None and candidate.status == "unmeasured"
        for candidate in result.candidates
    ):
        return
    semantic = _semantic_diagnostic(graph)
    if semantic is not None:
        raise CompilerError(semantic, safe_for_fallback=True)
    result = search_plans(graph, target, policy, SearchBudget(evaluator=None))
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
            _source_op_ids_from_graph(graph),
            tuple(region.id for region in graph.regions),
            "one structurally complete plan",
        ),
        safe_for_fallback=True,
    )


@dataclass(frozen=True)
class CompiledResources:
    kernel_name: str
    registers_per_thread: int
    static_shared_memory_bytes: int
    local_memory_bytes_per_thread: int
    dynamic_shared_memory_bytes: int
    active_blocks_per_sm: int
    max_cooperative_workers: int
    workspace_bytes: int
    peak_live_workspace_bytes: int
    body_variant_count: int
    phase_runner_count: int
    compiled_code_bytes: int
    generated_code_bytes: int


@dataclass(frozen=True)
class CompiledKernel:
    plan: KernelPlan
    generated: GeneratedCuTeModule
    compiled: Any
    resources: CompiledResources
    admission: RuntimeAdmission | EventRuntimeAdmission
    event_schedule: EventSchedule | None
    input_order: tuple[str, ...]
    parameter_names: frozenset[str]
    work_iterators: Mapping[str, torch.Tensor]
    max_active_clusters: Any | None = None
    search: Any | None = None


@dataclass(frozen=True)
class CallableTrace:
    workload_kernel_launches: int
    recurring_gpu_operations: tuple[tuple[str, int], ...]


# Above this size, per-phase kernel parameters exceed CUDA's limit, so plans
# use the table-driven launch: tensors come from a device address table and
# TMA GEMM descriptors are written per phase in the kernel prologue.
_TABLE_LAUNCH_OPS = 1_000


# CUDA kernel parameters are limited to 32 KiB; launches passing one CuTe
# tensor per value switch to the table launch well before that.
_TABLE_LAUNCH_PARAMETER_BYTES = 24_000


def _uses_table_launch(graph: ComputeGraph) -> bool:
    """Large graphs, and graphs whose tensors would overflow the kernel
    parameter space even with few ops (wide models with few layers), use
    the table-driven launch. The estimate counts every shaped value as a
    pointer plus a dynamic shape and stride per axis."""
    if len(graph.ops) > _TABLE_LAUNCH_OPS:
        return True
    parameter_bytes = sum(
        8 + 16 * len(value.shape) for value in graph.values.values() if value.shape is not None
    )
    return parameter_bytes > _TABLE_LAUNCH_PARAMETER_BYTES


# A measured candidate must match the captured reference within this
# relative L2 error before it can be selected. Deep table-launched graphs
# accumulate bf16 rounding differences: on the 30-layer pinned SmolLM the
# generic bodies differ from eager bf16 by 1.6% while both sit equally far
# from an fp32 reference, so those graphs use the 2% model-level tolerance.
_PLAN_RELATIVE_L2_LIMIT = 0.01
_TABLE_PLAN_RELATIVE_L2_LIMIT = 0.02
# Absorbing an RMSNorm into its consumer weights re-rounds each weight once
# in BF16. That is within the teacher-forced decode check's tolerance (its
# logits limit is 8%), but above the generic plan model's 1-2%.
_ABSORBED_PLAN_RELATIVE_L2_LIMIT = 0.08
# A candidate outside these limits can still be exact: deep models amplify
# bf16 rounding-order differences. On SmolLM-1.7B's first decode call every
# region matches PyTorch on its own inputs (GEMMs to 3e-4, everything else
# bit for bit), yet the logits end 4.2% from eager. Such a candidate passes
# teacher-forced verification: each region must reproduce PyTorch evaluated
# on the inputs the candidate itself produced.
_REGION_RELATIVE_L2_LIMIT = 0.01


@dataclass
class _TeacherForcedCheck:
    """Verify a candidate region by region, on inputs it computed itself."""

    prepared: PreparedFX
    snapshot: _StateSnapshot

    def failure(self, compiled: CompiledKernel, actual: Any) -> str | None:
        """None when the candidate is verified, otherwise the reason it is not."""
        plan = compiled.plan
        if plan.graph is None or not _uses_table_launch(plan.graph):
            # Only table launches read workspace addresses from device memory,
            # so only they can rerun the same kernel without reuse.
            return "needs a table launch"
        distinct = replace(compiled, plan=distinct_workspace(plan))
        bound = bind_callable(
            distinct,
            self.prepared.context,
            parameter_tensors=_current_parameter_tensors(
                distinct, self.prepared.context, self.snapshot.inputs
            ),
        )
        self.snapshot.reset()
        with torch.no_grad():
            rerun = bound(*self.snapshot.inputs)
        torch.cuda.synchronize()
        # Same code and arithmetic order; only workspace addresses differ.
        if not _outputs_identical(actual, rerun):
            return "outputs change when workspace is not reused"
        values = bound.megabake_runtime_state.values
        # A folded norm (schedule._fold_norms) writes nothing of its own: its
        # output's storage holds BF16(h * w), which its consumer GEMMs scale.
        # Those consumers are checked against PyTorch's norm recomputed from
        # the materialized h.
        folded = {phase.region_id for phase in plan.phases if phase.folded}
        hidden = {
            value_id
            for selected in plan.selection.selections
            if selected.region_id in folded
            for value_id in selected.outputs
        }
        graph_values = plan.graph.values if plan.graph is not None else {}

        def storage_of(value_id: str) -> str | None:
            value = graph_values.get(value_id)
            relation = getattr(value, "storage_relation", None)
            return getattr(relation, "storage_id", None) or value_id

        # A residual workspace aliased with a later GEMM output is
        # deliberately overwritten in place (memory._residual_alias_pairs);
        # its old intermediate value no longer exists to compare.
        aliased_values = {
            binding.value_id
            for binding in plan.storage.bindings
            if binding.storage_id != binding.value_id
        }
        aliased_storage = {
            binding.storage_id
            for binding in plan.storage.bindings
            if binding.storage_id != binding.value_id
        }
        hidden |= aliased_values
        nodes = list(self.prepared.graph.graph.nodes)
        by_name = {node.name: node for node in nodes}
        # An absorbed RMSNorm's GEMM writes the unscaled ``h @ (W * gamma)``;
        # its consumer multiplies by rstd (the reference has the norm applied
        # before the GEMM, so this intermediate is deliberately different).
        unscaled_absorbed = {
            node.name
            for node in nodes
            if node.meta.get("megabake_unscaled_absorbed")
        }
        hidden |= {f"value:{name}" for name in unscaled_absorbed}
        # Views of the folded output (a consumer's reshaped activation) too.
        hidden_storage = {storage_of(value_id) for value_id in hidden} | aliased_storage
        values = {
            key: value
            for key, value in values.items()
            if key not in hidden and storage_of(key) not in hidden_storage
        }
        originals = {id(private): original for private, original in self.snapshot.pairs}
        placeholders = [node.name for node in nodes if node.op == "placeholder"]
        inputs = {
            name: originals.get(id(value), value)
            for name, value in zip(placeholders, self.snapshot.inputs, strict=True)
        }
        state = {
            name for name, value in inputs.items() if any(value is o for o in originals.values())
        }
        def all_outputs_hidden(selected) -> bool:
            return bool(selected.outputs) and all(
                value_id in hidden or storage_of(value_id) in hidden_storage
                for value_id in selected.outputs
            )

        order = {node.name: index for index, node in enumerate(nodes)}
        for selected in plan.selection.selections:
            if selected.region_id in folded or all_outputs_hidden(selected):
                continue
            if (
                len(selected.source_op_ids) == 1
                and selected.source_op_ids[0].removeprefix("op:") in unscaled_absorbed
            ):
                continue
            reason = _region_failure(
                selected, values, inputs, state, by_name, order, self.prepared.graph
            )
            if reason is not None:
                return reason
        return None


def _region_failure(selected, values, inputs, state, by_name, order, module=None) -> str | None:
    members = sorted(
        (op_id.removeprefix("op:") for op_id in selected.source_op_ids), key=order.__getitem__
    )
    env: dict[str, Any] = {}

    def fetch(argument: Any) -> Any:
        if not isinstance(argument, torch.fx.Node):
            return argument
        name = argument.name
        if name in env:
            return env[name]
        if name in inputs:
            # Mutating sources (KV writes) must not touch the captured state.
            return inputs[name].clone() if name in state else inputs[name]
        value = values.get(f"value:{name}")
        if value is not None:
            return value
        parts = []
        while (part := values.get(f"value:{name}.{len(parts)}")) is not None:
            parts.append(part)
        if parts:
            return tuple(parts)
        # Not materialized (a view of a materialized value, say): recompute it
        # with PyTorch from what the candidate did materialize.
        if (
            argument.op == "placeholder"
            or getattr(argument.target, "_schema", None) is not None
            and argument.target._schema.is_mutable
        ):
            raise KeyError(f"{name} is not materialized")
        env[name] = evaluate(argument)
        return env[name]

    def evaluate(node: torch.fx.Node) -> Any:
        args = torch.fx.node.map_aggregate(node.args, fetch)
        kwargs = torch.fx.node.map_aggregate(node.kwargs, fetch)
        if node.op == "get_attr":
            return functools.reduce(getattr, node.target.split("."), module)
        if node.op == "call_method":
            return getattr(args[0], node.target)(*args[1:], **kwargs)
        return node.target(*args, **kwargs)

    try:
        for name in members:
            env[name] = evaluate(by_name[name])
    except Exception as error:  # noqa: BLE001 - report candidate evaluation failures.
        return f"cannot evaluate {selected.region_id}: {type(error).__name__}: {error}"
    compared = 0
    for value_id in selected.outputs:
        actual = values.get(value_id)
        name, _, index = value_id.removeprefix("value:").partition(".")
        expected = env.get(name)
        if index and isinstance(expected, (tuple, list)):
            expected = expected[int(index)]
        if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
            continue
        compared += 1
        if actual.shape != expected.shape:
            return f"{value_id} has shape {tuple(actual.shape)}, PyTorch {tuple(expected.shape)}"
        if not expected.is_floating_point():
            if not torch.equal(actual, expected):
                return f"{value_id} differs from PyTorch on its own inputs"
            continue
        finite = torch.isfinite(expected)
        if not torch.equal(finite, torch.isfinite(actual)):
            return f"{value_id} is non-finite where PyTorch is finite, or the reverse"
        difference = (actual.float() - expected.float())[finite].norm()
        scale = expected.float()[finite].norm()
        error = (difference / scale).item() if scale > 0 else difference.item()
        if error > _REGION_RELATIVE_L2_LIMIT:
            return f"{value_id} is {error:.3g} from PyTorch on its own inputs"
    if compared == 0:
        return f"{selected.region_id} has no output to verify"
    return None


def _outputs_identical(expected: Any, actual: Any) -> bool:
    expected_values, _ = pytree.tree_flatten(expected)
    actual_values, _ = pytree.tree_flatten(actual)
    return len(expected_values) == len(actual_values) and all(
        torch.equal(left, right)
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
        else left == right
        for left, right in zip(expected_values, actual_values, strict=True)
    )


def _plan_relative_l2_limit(plan: KernelPlan) -> float:
    if plan.graph is not None:
        if any(
            node.meta.get("megabake_unscaled_absorbed")
            for node in plan.graph.source_nodes.values()
        ):
            return _ABSORBED_PLAN_RELATIVE_L2_LIMIT
        if _uses_table_launch(plan.graph):
            return _TABLE_PLAN_RELATIVE_L2_LIMIT
    return _PLAN_RELATIVE_L2_LIMIT


def compile_post_grad(
    prepared: PreparedFX,
    *,
    target: TargetFacts | None = None,
    policy: SelectionPolicy | None = None,
    output_dir: Path | str | None = None,
    search_budget: SearchBudget | int | None = None,
    scheduler: str = "phase",
    cache: PlanCache | None = None,
) -> Callable[..., Any]:
    compile_started = time.perf_counter()
    if scheduler not in {"phase", "region-events", "auto"}:
        raise ValueError("scheduler must be 'phase', 'region-events', or 'auto'")
    graph, selected_target = _post_grad_graph(prepared, target)
    if policy is not None and policy.mode != prepared.context.mode:
        raise ValueError(
            f"selection mode {policy.mode!r} does not match backend mode {prepared.context.mode!r}"
        )
    if policy is None:
        table_launch = _uses_table_launch(graph)
        # The device tree the launch is planned with: measured on this GPU if
        # tools/calibrate.py has run, else the spec tree of its family.
        tree = device_tree(selected_target) if plan_with_tree() else None
        policy = SelectionPolicy(
            mode=prepared.context.mode,
            table_launch=table_launch,
            target_options=launch_options(graph, selected_target, table_launch, tree),
            device=tree,
        )
    if isinstance(search_budget, int):
        if search_budget < 1:
            raise ValueError("search budget must be positive")
        budget = SearchBudget(max_plans=search_budget)
    else:
        budget = search_budget or SearchBudget()
        if search_budget is None and _uses_table_launch(graph):
            # A full model compiles for minutes, so one plan is compiled.
            # With a device tree the cost model picks it among the legal
            # plans; without one it is the greedy seed.
            budget = SearchBudget(
                max_plans=3 if policy.device is not None else 1, max_compilations=1
            )

    plan_key: str | None = None
    if cache is not None:
        selections = enumerate_body_selections(graph, selected_target, policy, max_plans=1)
        key_selection = (
            selections[0]
            if selections
            else BodySelectionPlan((), (), (), (), graph, selected_target)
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
            prepared.context,
            scheduler=scheduler,
            body_revisions=body_revisions,
            device=None if policy.device is None else policy.device.digest,
        )

    def compile_selected() -> CompiledKernel:
        _preflight_complete_plan(graph, selected_target, policy)
        state_snapshot = _StateSnapshot.create(graph, prepared.example_inputs)
        evaluation = replace(prepared, example_inputs=state_snapshot.inputs)
        with torch.no_grad():
            state_snapshot.reset()
            reference = pytree.tree_map_only(
                torch.Tensor,
                torch.clone,
                prepared.forward(*evaluation.example_inputs),
            )
        teacher_check = _TeacherForcedCheck(prepared, state_snapshot)
        if scheduler == "auto":
            phase_result = _search_scheduler(
                graph,
                selected_target,
                policy,
                budget,
                evaluation,
                reference,
                output_dir,
                "phase",
                state_snapshot.reset,
                teacher_check,
            )
            event_result = _search_scheduler(
                graph,
                selected_target,
                policy,
                budget,
                evaluation,
                reference,
                output_dir,
                "region-events",
                state_snapshot.reset,
                teacher_check,
            )
            choices = (phase_result, event_result)
            chosen = min(
                (result for result in choices if result.selected is not None),
                key=_selected_median,
                default=phase_result,
            )
            result = PlanSearchResult(
                chosen.selected,
                chosen.selected_compiled,
                tuple(candidate for labeled in choices for candidate in labeled.candidates),
                tuple(rejection for labeled in choices for rejection in labeled.rejections),
                any(labeled.budget_exhausted for labeled in choices),
                chosen.selected_description,
            )
        else:
            result = _search_scheduler(
                graph,
                selected_target,
                policy,
                budget,
                evaluation,
                reference,
                output_dir,
                scheduler,
                state_snapshot.reset,
                teacher_check,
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
                    _source_op_ids_from_graph(graph),
                    tuple(region.id for region in graph.regions),
                    "one correct measured complete plan",
                )
            )
        result = replace(result, selected=result.selected_compiled.plan)
        return replace(result.selected_compiled, search=result)

    cache_hit = False
    if cache is not None:
        assert plan_key is not None
        cache_result = cache.get_or_compile(plan_key, compile_selected)
        compiled = cache_result.compiled
        cache_hit = cache_result.hit
    else:
        compiled = compile_selected()
    measurement = next(
        (
            candidate.measurement
            for candidate in compiled.search.candidates
            if candidate.description == compiled.search.selected_description
            and candidate.measurement is not None
        ),
        None,
    )
    prepared.context.requirements["generic_coverage"] = {
        "semantic_support": semantic_coverage(graph),
        "body_names": tuple(
            dict.fromkeys(
                f"{phase.body.provider}/{phase.body.name}"
                for phase in compiled.plan.phases
                if phase.body.provider == "generic"
            )
        ),
        "workspace_bytes": compiled.plan.storage.workspace_bytes,
        "performance": {
            name: None if measurement is None else getattr(measurement, name)
            for name in (
                "median_isolated_launch_us",
                "median_device_event_span_us",
                "median_complete_call_us",
            )
        },
    }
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
    parameter_positions = {
        index for index, name in enumerate(context.input_order) if name in context.parameter_names
    }
    runtime_positions = [
        index for index in range(len(context.input_order)) if index not in parameter_positions
    ]
    current_parameters = {
        context.input_order[index]: prepared.example_inputs[index]
        for index in parameter_positions
        if index < len(prepared.example_inputs)
    }
    launch_count = 0

    def forward(*args: Any, **kwargs: Any) -> Any:
        nonlocal launch_count
        if kwargs:
            raise CompilerError(
                CompilerDiagnostic(
                    "fallback-binding",
                    "keyword arguments are not supported by the fallback callable",
                    requirement="positional runtime arguments",
                )
            )
        runtime_values = pytree.tree_flatten(args)[0]
        if len(runtime_values) == len(context.input_order):
            full_inputs = list(runtime_values)
        elif len(runtime_values) == len(runtime_positions):
            full_inputs = [None] * len(context.input_order)
            for position, value in zip(runtime_positions, runtime_values, strict=True):
                full_inputs[position] = value
            for position in parameter_positions:
                name = context.input_order[position]
                value = current_parameters.get(name)
                if value is None:
                    raise CompilerError(
                        CompilerDiagnostic(
                            "fallback-binding",
                            f"missing current parameter {name}",
                            requirement="current parameter binding",
                        )
                    )
                full_inputs[position] = value
        else:
            raise CompilerError(
                CompilerDiagnostic(
                    "fallback-binding",
                    (
                        f"expected {len(runtime_positions)} runtime arguments "
                        f"or {len(context.input_order)} graph arguments, "
                        f"got {len(runtime_values)}"
                    ),
                    requirement="runtime argument count",
                )
            )

        output = compiled(*full_inputs)
        launch_count += 1
        forward.megabake_launch_count = launch_count
        context.requirements["fallback_launch_count"] = launch_count
        return pytree.tree_unflatten(
            output,
            context.runtime_output_tree_spec or context.output_tree_spec,
        )

    context.requirements["execution"] = "inductor_fallback"
    context.requirements["fallback_reason"] = reason
    context.requirements["fallback_launch_count"] = launch_count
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
    scheduler: str = "phase",
) -> CompiledKernel:
    if scheduler not in {"phase", "region-events"}:
        raise ValueError("compile_plan scheduler must be 'phase' or 'region-events'")
    _reject_invalid_plan(plan)
    if plan.graph is None:
        raise CompilerError(
            CompilerDiagnostic(
                "plan-validation",
                "kernel plan is missing its source graph",
                requirement="source graph",
            )
        )
    device = _common_cuda_device(example_inputs)
    selected_target = plan.target
    if selected_target is None:
        raise CompilerError(
            CompilerDiagnostic(
                "plan-validation",
                "kernel plan is missing target facts",
                requirement="target facts",
            )
        )
    with torch.cuda.device(device):
        artifact_dir = Path(output_dir) if output_dir is not None else Path("artifacts/generated")
        input_tensors = _input_tensors(plan.graph, example_inputs)
        event_schedule = (
            make_region_event_schedule(
                plan.selection,
                plan.dependencies,
                worker_count=plan.launch.grid_size,
            )
            if scheduler == "region-events"
            else None
        )
        current_plan = plan
        seen_workers = {current_plan.launch.grid_size}
        for _ in range(4):
            if (
                event_schedule is not None
                and event_schedule.worker_count != current_plan.launch.grid_size
            ):
                event_schedule = make_region_event_schedule(
                    current_plan.selection,
                    current_plan.dependencies,
                    worker_count=current_plan.launch.grid_size,
                )
            generated = emit_cute(
                current_plan,
                artifact_dir,
                event_schedule=event_schedule,
                table=_uses_table_launch(current_plan.graph),
            )
            module = _load_generated_module(generated)
            backend = backend_for_target(current_plan.target)
            max_active_clusters = backend.max_active_clusters(generated)
            state = backend.create_session(
                current_plan,
                generated,
                input_tensors,
                max_active_clusters=max_active_clusters,
                ready=(
                    torch.zeros(
                        len(event_schedule.events),
                        dtype=torch.int32,
                        device=device,
                    )
                    if event_schedule is not None
                    else None
                ),
            )
            compiled = backend.compile_module(module, generated, state)
            resources = _query_resources(
                compiled,
                current_plan,
                generated,
                generated.launch.launch_threads,
                generated.launch.shared_memory_bytes,
            )
            max_workers = (
                resources.active_blocks_per_sm
                * torch.cuda.get_device_properties(device).multi_processor_count
            )
            legal_workers = min(current_plan.launch.grid_size, max_workers)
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
            if legal_workers != current_plan.launch.grid_size:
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
                current_plan = _with_worker_count(
                    current_plan, legal_workers, resources.active_blocks_per_sm
                )
                continue

            current_plan = replace(
                current_plan,
                launch=replace(
                    current_plan.launch,
                    registers_per_thread=resources.registers_per_thread,
                    max_active_blocks_per_sm=resources.active_blocks_per_sm,
                    required_active_blocks=legal_workers,
                ),
            )
            if current_plan.mapping is not None:
                # The mapping as emitted: codegen fits the producer's ring to
                # the shared memory it has, and may drop the producer.
                # (A quack launch keeps an idle producer warpgroup: no ring.)
                current_plan = with_emitted_staging(
                    current_plan,
                    generated.launch.producer_warp and generated.launch.ring_pages > 0,
                    generated.launch.ring_pages,
                )
            try:
                admission = (
                    admit_event_runtime(event_schedule)
                    if event_schedule is not None
                    else admit_runtime(current_plan)
                )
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
            torch.cuda.synchronize(device)
            return CompiledKernel(
                current_plan,
                generated,
                compiled,
                resources,
                admission,
                event_schedule,
                input_order,
                parameter_names,
                state.work_iterators,
                max_active_clusters,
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


def _current_parameter_tensors(
    compiled_kernel: CompiledKernel,
    context: CaptureContext,
    example_inputs: Sequence[Any],
) -> dict[str, torch.Tensor]:
    positions = {spec.name: position for position, spec in enumerate(context.input_specs)}
    values: dict[str, torch.Tensor] = {}
    for graph_name in compiled_kernel.input_order:
        if graph_name not in compiled_kernel.parameter_names:
            continue
        candidates = (graph_name, graph_name.removeprefix("l_").removesuffix("_"))
        position = next((positions[name] for name in candidates if name in positions), None)
        if position is None:
            raise CompilerError(
                CompilerDiagnostic(
                    "callable-binding",
                    f"cannot map parameter {graph_name!r} to a captured input",
                    requirement="current parameter binding",
                )
            )
        values[graph_name] = example_inputs[position]
    return values


def _initial_ready(compiled_kernel: CompiledKernel, device: torch.device) -> torch.Tensor | None:
    if compiled_kernel.event_schedule is None:
        return None
    return torch.zeros(
        len(compiled_kernel.event_schedule.events),
        dtype=torch.int32,
        device=device,
    )


def is_capturable_table_launch(compiled_kernel: CompiledKernel | None) -> bool:
    return (
        compiled_kernel is not None
        and compiled_kernel.event_schedule is None
        and compiled_kernel.generated.launch.launch_policy == "megabake_cooperative_table"
    )


def bind_callable(
    compiled_kernel: CompiledKernel,
    context: CaptureContext,
    *,
    parameter_tensors: Mapping[str, torch.Tensor] | None = None,
) -> Callable[..., Any]:
    if not context.input_order:
        raise CompilerError(
            CompilerDiagnostic(
                "callable-binding",
                "capture context has no input order",
                requirement="runtime argument order",
            )
        )
    graph = compiled_kernel.plan.graph
    if graph is None:
        raise CompilerError(
            CompilerDiagnostic(
                "callable-binding",
                "compiled plan is missing its source graph",
                requirement="source graph",
            )
        )
    parameter_positions = {
        index
        for index, name in enumerate(context.input_order)
        if name in compiled_kernel.parameter_names
    }
    runtime_positions = [
        index for index in range(len(context.input_order)) if index not in parameter_positions
    ]
    current_parameters = dict(parameter_tensors or {})
    # The most recent calls only; a decode loop would otherwise grow it forever.
    trace: collections.deque[CallableTrace] = collections.deque(maxlen=_TRACE_LENGTH)
    runtime_lock = threading.Lock()
    backend = backend_for_target(compiled_kernel.plan.target)
    state: Any = None  # the backend's RuntimeSession, made on the first call
    next_epoch = 0
    epoch_stride = _epoch_stride(compiled_kernel)
    # Inputs of the previous call: tensors passed again as the same objects
    # (parameters, KV state) keep their validation.
    previous_inputs: list[Any] = []

    def full_graph_inputs(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> list[Any]:
        if kwargs:
            raise CompilerError(
                CompilerDiagnostic(
                    "callable-binding",
                    "keyword arguments are not supported by generated callables",
                    requirement="positional runtime arguments",
                )
            )
        # Dynamo passes flat tensors; only nested arguments need flattening.
        runtime_values = (
            args
            if all(isinstance(value, torch.Tensor) for value in args)
            else pytree.tree_flatten(args)[0]
        )
        if len(runtime_values) == len(context.input_order):
            return list(runtime_values)
        if len(runtime_values) == len(runtime_positions):
            full_inputs: list[Any] = [None] * len(context.input_order)
            for position, value in zip(runtime_positions, runtime_values, strict=True):
                full_inputs[position] = value
            for position in parameter_positions:
                name = context.input_order[position]
                value = current_parameters.get(name)
                if value is None:
                    raise CompilerError(
                        CompilerDiagnostic(
                            "callable-binding",
                            f"missing current parameter {name}",
                            requirement="current parameter binding",
                        )
                    )
                full_inputs[position] = value
            return full_inputs
        raise CompilerError(
            CompilerDiagnostic(
                "callable-binding",
                "expected "
                f"{len(runtime_positions)} runtime arguments "
                f"or {len(context.input_order)} graph arguments, "
                f"got {len(runtime_values)}",
                requirement="runtime argument count",
            )
        )

    def bind_state(full_inputs: list[Any]) -> tuple[Mapping[str, torch.Tensor], Any, bool]:
        """Bind this call's inputs, creating the runtime state on the first call.

        Must hold ``runtime_lock``. Returns the input tensors, the active stream
        and whether that stream is capturing a CUDA graph."""
        nonlocal state, previous_inputs
        input_tensors = _input_tensors(graph, full_inputs, previous_inputs)
        previous_inputs = full_inputs
        if state is None:
            # Structural: every graph input is bound on every call.
            _validate_data_indices(compiled_kernel.plan, input_tensors)
        active_stream = torch.cuda.current_stream(next(iter(input_tensors.values())).device)
        capturing = backend.is_stream_capturing(active_stream)
        if capturing and not is_capturable_table_launch(compiled_kernel):
            raise CompilerError(
                CompilerDiagnostic(
                    "callable-binding",
                    "CUDA graph capture requires a phase-scheduled table launch",
                    requirement="table launch",
                )
            )
        if state is None:
            if capturing:
                # Creating the state allocates device memory, which a capture forbids.
                raise CompilerError(
                    CompilerDiagnostic(
                        "callable-binding",
                        "CUDA graph capture needs the runtime state from an earlier "
                        "uncaptured call (or megabake_prepare_runtime)",
                        requirement="runtime state before capture",
                    )
                )
            ready = _initial_ready(compiled_kernel, active_stream.device)
            state = backend.create_session(
                compiled_kernel.plan,
                compiled_kernel.generated,
                input_tensors,
                max_active_clusters=compiled_kernel.max_active_clusters,
                ready=ready,
                work_iterators=compiled_kernel.work_iterators,
            )
            forward.megabake_runtime_state = state
        else:
            state.rebind(input_tensors, full_inputs)
            if capturing and state.static_upload_needed():
                # Uploading the static tables allocates and copies from pageable
                # host memory, neither of which a capture allows.
                raise CompilerError(
                    CompilerDiagnostic(
                        "callable-binding",
                        "the static device tables changed since the last uncaptured "
                        "call; run one uncaptured call (or megabake_prepare_runtime) "
                        "with these inputs before capturing",
                        requirement="static tables before capture",
                    )
                )
        return input_tensors, active_stream, capturing

    def prepare_runtime(*args: Any, **kwargs: Any) -> None:
        """Bind ``args`` and allocate and upload everything a launch needs,
        without launching: afterwards a CUDA graph can capture a call with
        these inputs, and nothing is allocated during an external runner's
        warm-up (cudagraph_trees routes warm-up allocations to its pool)."""
        full_inputs = full_graph_inputs(args, kwargs)
        with runtime_lock:
            _, active_stream, capturing = bind_state(full_inputs)
            if not capturing:
                state.ensure_static_tables(backend.native_stream(active_stream))
                state.snapshot_bindings()

    def release_call_tensors() -> None:
        """Drop references to the tensors of the last call (see
        ``_RuntimeState.snapshot_bindings``)."""
        nonlocal previous_inputs
        with runtime_lock:
            previous_inputs = []
            if state is not None:
                state.restore_bindings()

    def forward(*args: Any, **kwargs: Any) -> Any:
        nonlocal next_epoch
        full_inputs = full_graph_inputs(args, kwargs)
        with runtime_lock:
            input_tensors, active_stream, capturing = bind_state(full_inputs)

            launches = 0
            uploads_before = state.address_table_uploads

            def kernel(ready: torch.Tensor, epoch: int, stream: torch.cuda.Stream) -> None:
                nonlocal launches
                state.launch(compiled_kernel.compiled, epoch, stream)
                launches += 1

            if compiled_kernel.event_schedule is None:
                execute_phase_plan(
                    compiled_kernel.plan,
                    kernel,
                    active_stream,
                    admission=compiled_kernel.admission,
                    ready=state.ready,
                    epoch=next_epoch,
                    synchronize=False,
                    capturable=capturing,
                )
            else:
                execute_event_plan(
                    compiled_kernel.event_schedule,
                    kernel,
                    active_stream,
                    admission=compiled_kernel.admission,
                    events=state.ready,
                    epoch=next_epoch,
                    validate_counters=False,
                    synchronize=False,
                )
            outputs = tuple(state.tensor_for_value(value_id) for value_id in graph.outputs)
            trace.append(
                CallableTrace(
                    workload_kernel_launches=launches,
                    recurring_gpu_operations=_recurring_operations(
                        launches, state.address_table_uploads - uploads_before
                    ),
                )
            )
            next_epoch += epoch_stride
            if next_epoch > 2**31 - 1 - epoch_stride:
                if compiled_kernel.event_schedule is None:
                    state.reset_ready()
                else:
                    state.ready.zero_()
                next_epoch = 0
            return pytree.tree_unflatten(
                outputs,
                context.runtime_output_tree_spec or context.output_tree_spec,
            )

    forward.megabake_compiled = compiled_kernel
    forward.megabake_prepare_runtime = prepare_runtime
    forward.megabake_release_call_tensors = release_call_tensors
    forward.megabake_trace = trace
    forward.megabake_context = context
    forward.megabake_runtime_state = state
    return forward


class GraphedCall:
    """One MegaBake call captured in a CUDA graph; made by ``graphed``."""

    def __init__(self, function: Callable[..., Any], args: tuple[Any, ...], warmup: int):
        # The graph retains kernel handles, so their compiled owner must stay alive.
        self._function = function
        self._inputs, self._spec = pytree.tree_flatten(args)
        saved = [leaf.clone() if isinstance(leaf, torch.Tensor) else None for leaf in self._inputs]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                function(*args)
            # Warm-up calls advance stateful arguments (KV caches); undo them.
            for leaf, original in zip(self._inputs, saved, strict=True):
                if original is not None:
                    leaf.copy_(original)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        del saved
        self._graph = torch.cuda.CUDAGraph()
        with recording_graph_launches() as launched:
            with torch.cuda.graph(self._graph):
                self.output = function(*args)
            self._states = tuple(dict.fromkeys(launched))
        if not self._states:
            raise CompilerError(
                CompilerDiagnostic(
                    "callable-binding",
                    "the captured call launched no MegaBake kernel",
                    requirement="a MegaBake-compiled function",
                )
            )

    def __call__(self, *args: Any) -> Any:
        leaves, spec = pytree.tree_flatten(args)
        if spec != self._spec:
            raise ValueError("a graphed call takes the argument structure it was captured with")
        for given, captured in zip(leaves, self._inputs, strict=True):
            if given is captured:
                continue
            if not isinstance(captured, torch.Tensor):
                if given != captured:
                    raise ValueError(f"graphed call captured {captured!r}, got {given!r}")
            elif given.shape != captured.shape or given.dtype != captured.dtype:
                raise ValueError(
                    f"graphed call captured a {captured.dtype} {tuple(captured.shape)} tensor, "
                    f"got {given.dtype} {tuple(given.shape)}"
                )
            else:
                captured.copy_(given)
        for state in self._states:
            state.graph_replayed()
        self._graph.replay()
        return self.output


def graphed(function: Callable[..., Any], *args: Any, warmup: int = 2) -> GraphedCall:
    """Capture one call of a MegaBake-compiled ``function`` in a CUDA graph.

    Each later call copies tensor arguments passed as new objects into the
    captured ones (pass the captured tensors, updated in place, to skip even
    that), then replays the graph: no guards, binding or launch work on the
    host. It returns the captured outputs, which the next call overwrites.
    ``warmup`` calls run first; tensor arguments are restored afterwards.
    """
    return GraphedCall(function, args, max(warmup, 2))


def _post_grad_graph(
    prepared: PreparedFX, target: TargetFacts | None
) -> tuple[ComputeGraph, TargetFacts]:
    try:
        graph = import_fx(prepared.graph, prepared.context)
        graph = form_regions(canonicalize_semantics(graph))
        semantic = _semantic_diagnostic(graph)
        if semantic is not None:
            raise CompilerError(semantic, safe_for_fallback=True)
        selected_target = target or _target_facts(_common_cuda_device(prepared.example_inputs))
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


@dataclass(frozen=True)
class _StateSnapshot:
    """Private copies of mutable state inputs used while searching plans."""

    inputs: tuple[Any, ...]
    pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...]

    @classmethod
    def create(cls, graph: ComputeGraph, example_inputs: Sequence[Any]) -> _StateSnapshot:
        # Every input the graph writes in place: in-place scatters into a KV
        # cache, copy_ of a counter or of recurrent state alike.
        state_ids = {
            value_id
            for operation in graph.ops.values()
            if operation.effects.get("mutates_inputs")
            for value_id in operation.effects.get("mutated_operands", operation.operands[:1])
            if value_id in graph.inputs
        }
        inputs = list(example_inputs)
        pairs = []
        for position, value_id in enumerate(graph.inputs):
            if value_id in state_ids and isinstance(inputs[position], torch.Tensor):
                original = inputs[position].detach().clone()
                inputs[position] = original.clone()
                pairs.append((inputs[position], original))
        return cls(tuple(inputs), tuple(pairs))

    def reset(self) -> None:
        for private, original in self.pairs:
            private.copy_(original)


def _make_plan_evaluator(
    prepared: PreparedFX,
    reference: Any,
    output_dir: Path | str | None,
    scheduler: str = "phase",
    reset_state: Callable[[], None] | None = None,
    teacher_check: _TeacherForcedCheck | None = None,
):
    def evaluate(plan: KernelPlan, budget: SearchBudget) -> PlanMeasurement:
        try:
            compiled = compile_plan(
                plan,
                prepared.example_inputs,
                output_dir=output_dir,
                scheduler=scheduler,
            )
            bound = bind_callable(
                compiled,
                prepared.context,
                parameter_tensors=_current_parameter_tensors(
                    compiled, prepared.context, prepared.example_inputs
                ),
            )

            def executable(*arguments: Any) -> Any:
                # Stateful candidates start every call from the captured state.
                if reset_state is not None:
                    reset_state()
                return bound(*arguments)

            with torch.no_grad():
                actual = executable(*prepared.example_inputs)
            relative_error = _output_relative_l2(reference, actual)
            if relative_error >= _plan_relative_l2_limit(plan):
                failure = (
                    teacher_check.failure(compiled, actual)
                    if teacher_check is not None
                    else "no teacher-forced check"
                )
                if failure is not None:
                    return PlanMeasurement(
                        compiled=compiled,
                        resources=compiled.resources,
                        correct=False,
                        error=(
                            f"relative L2 error {relative_error:.6g}; "
                            f"teacher-forced verification: {failure}"
                        ),
                    )
            complete_samples, device_samples = _complete_call_samples(
                executable,
                prepared.example_inputs,
                budget.timing_samples,
            )
            verification_samples, _ = _complete_call_samples(executable, prepared.example_inputs, 1)
            isolated_samples = _isolated_kernel_samples(
                compiled,
                prepared.context,
                prepared.example_inputs,
                budget.timing_samples,
                reset_state,
            )
            return PlanMeasurement(
                compiled=compiled,
                resources=compiled.resources,
                correct=True,
                complete_call_samples_us=complete_samples,
                device_event_span_samples_us=device_samples,
                median_complete_call_us=median(complete_samples),
                median_device_event_span_us=median(device_samples),
                isolated_launch_samples_us=isolated_samples,
                median_isolated_launch_us=median(isolated_samples),
                verification_complete_call_us=verification_samples[0],
            )
        except Exception as error:  # noqa: BLE001 - convert measurement failures to results.
            return PlanMeasurement(error=f"{type(error).__name__}: {error}")

    return evaluate


def _search_scheduler(
    graph: ComputeGraph,
    target: TargetFacts,
    policy: Any | None,
    budget: SearchBudget,
    prepared: PreparedFX,
    reference: Any,
    output_dir: Path | str | None,
    scheduler: str,
    reset_state: Callable[[], None] | None = None,
    teacher_check: _TeacherForcedCheck | None = None,
):
    if policy is not None:
        policy = replace(policy, event_schedule=scheduler == "region-events")
    evaluator = (
        budget.evaluator
        if scheduler == "phase" and budget.evaluator is not None
        else _make_plan_evaluator(
            prepared, reference, output_dir, scheduler, reset_state, teacher_check
        )
    )
    scheduler_budget = replace(
        budget,
        evaluator=evaluator,
    )
    result = search_plans(graph, target, policy, scheduler_budget)
    prefix = f"scheduler={scheduler}; "
    return replace(
        result,
        candidates=tuple(
            replace(candidate, description=prefix + candidate.description)
            for candidate in result.candidates
        ),
        selected_description=(
            None if result.selected_description is None else prefix + result.selected_description
        ),
    )


def _selected_median(result: Any) -> float:
    for candidate in result.candidates:
        if candidate.plan is result.selected and candidate.measurement is not None:
            median_value = (
                candidate.measurement.median_isolated_launch_us
                if candidate.measurement.median_isolated_launch_us is not None
                else candidate.measurement.median_device_event_span_us
                if candidate.measurement.median_device_event_span_us is not None
                else candidate.measurement.median_complete_call_us
            )
            if median_value is not None:
                return median_value
    return float("inf")


def _isolated_kernel_samples(
    compiled_kernel: CompiledKernel,
    context: CaptureContext,
    example_inputs: Sequence[Any],
    count: int,
    reset_state: Callable[[], None] | None = None,
) -> tuple[float, ...]:
    graph_inputs = _graph_ordered_inputs(compiled_kernel, context, example_inputs)
    graph = compiled_kernel.plan.graph
    if graph is None:
        raise CompilerError(
            CompilerDiagnostic(
                "runtime-binding",
                "compiled plan is missing its source graph",
                requirement="source graph",
            )
        )
    backend = backend_for_target(compiled_kernel.plan.target)
    state = backend.create_session(
        compiled_kernel.plan,
        compiled_kernel.generated,
        _input_tensors(graph, graph_inputs),
        max_active_clusters=compiled_kernel.max_active_clusters,
        ready=_initial_ready(compiled_kernel, torch.cuda.current_stream().device),
        work_iterators=compiled_kernel.work_iterators,
    )
    if compiled_kernel.event_schedule is not None:
        state.ready.zero_()
    else:
        state.reset_ready()
    epoch_stride = _epoch_stride(compiled_kernel)
    torch_stream = torch.cuda.current_stream()
    stream = backend.native_stream(torch_stream)
    table_launch = compiled_kernel.generated.launch.launch_policy == "megabake_cooperative_table"
    fast_path = hasattr(compiled_kernel.compiled, "generate_execution_args") and hasattr(
        compiled_kernel.compiled, "run_compiled_program"
    )
    epoch = 0

    def prepare() -> tuple[Any, ...]:
        nonlocal epoch
        if table_launch:
            return state.prepare_launch(compiled_kernel.compiled, epoch, torch_stream)
        arguments = state.arguments(epoch, stream)
        epoch += epoch_stride
        if not fast_path:
            return arguments, arguments, arguments
        packed = compiled_kernel.compiled.generate_execution_args(*arguments)
        execution = packed[0] if isinstance(packed, tuple) and len(packed) == 2 else packed
        return execution, packed, arguments

    def launch(token: tuple[Any, ...]) -> None:
        if table_launch:
            state.run_launch(compiled_kernel.compiled, token, torch_stream)
        elif fast_path:
            compiled_kernel.compiled.run_compiled_program(token[0])
        else:
            compiled_kernel.compiled(*token[0])

    samples: list[float] = []
    # A stateful launch advances its state, so time one launch per reset.
    launches_per_sample = 1 if reset_state is not None else min(count, DYNAMIC_ADDRESS_RING)
    for _ in range(count):
        if reset_state is not None:
            reset_state()
        tokens = [prepare() for _ in range(launches_per_sample)]
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for token in tokens:
            launch(token)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1_000 / launches_per_sample)
    return tuple(samples)


def _graph_ordered_inputs(
    compiled_kernel: CompiledKernel,
    context: CaptureContext,
    example_inputs: Sequence[Any],
) -> tuple[Any, ...]:
    positions = {spec.name: position for position, spec in enumerate(context.input_specs)}
    ordered: list[Any] = [None] * len(example_inputs)
    for graph_name in compiled_kernel.input_order:
        candidates = (graph_name, graph_name.removeprefix("l_").removesuffix("_"))
        position = next((positions[name] for name in candidates if name in positions), None)
        if position is None:
            raise CompilerError(
                CompilerDiagnostic(
                    "runtime-binding",
                    f"cannot map graph input {graph_name!r} to a captured input",
                    requirement="complete runtime binding",
                )
            )
        ordered[position] = example_inputs[position]
    if any(value is None for value in ordered):
        raise CompilerError(
            CompilerDiagnostic(
                "runtime-binding",
                "could not map every captured input to the compiled graph",
                requirement="complete runtime binding",
            )
        )
    return tuple(ordered)


def _complete_call_samples(
    function: Callable[..., Any], arguments: Sequence[Any], count: int
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    host_samples: list[float] = []
    device_samples: list[float] = []
    with torch.no_grad():
        for _ in range(count):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_host = time.perf_counter()
            start_event.record()
            function(*arguments)
            end_event.record()
            end_event.synchronize()
            host_samples.append((time.perf_counter() - start_host) * 1_000_000)
            device_samples.append(start_event.elapsed_time(end_event) * 1_000)
    return tuple(host_samples), tuple(device_samples)


def _output_relative_l2(expected: Any, actual: Any) -> float:
    expected_values, _ = pytree.tree_flatten(expected)
    actual_values, _ = pytree.tree_flatten(actual)
    if len(expected_values) != len(actual_values):
        return float("inf")
    numerator = 0.0
    denominator = 0.0
    for expected_value, actual_value in zip(expected_values, actual_values, strict=True):
        if type(expected_value) is not type(actual_value):
            return float("inf")
        if not isinstance(expected_value, torch.Tensor):
            if expected_value != actual_value:
                return float("inf")
            continue
        if (
            not isinstance(actual_value, torch.Tensor)
            or expected_value.shape != actual_value.shape
            or expected_value.dtype != actual_value.dtype
        ):
            return float("inf")
        difference = (expected_value.float() - actual_value.float()).square().sum()
        denominator_value = expected_value.float().square().sum()
        numerator += float(difference.item())
        denominator += float(denominator_value.item())
    if denominator == 0:
        return numerator**0.5
    return (numerator / denominator) ** 0.5


def _source_op_ids_from_graph(graph: ComputeGraph) -> tuple[str, ...]:
    return tuple(graph.ops)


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


def _target_facts(device: torch.device) -> TargetFacts:
    """The ``TargetFacts`` of ``device``, probed by its backend."""
    try:
        return default_backend().probe_target(device)
    except UnsupportedTarget as error:
        raise UnsupportedCompiler(str(error)) from error


def target_facts_for(architecture: str, **facts: Any) -> TargetFacts:
    """The ``TargetFacts`` of a named target architecture."""
    try:
        return default_backend().target_facts_for(architecture, **facts)
    except UnsupportedTarget as error:
        raise UnsupportedCompiler(str(error)) from error


def _common_cuda_device(example_inputs: Sequence[Any]) -> torch.device:
    """The one device every captured tensor input is on."""
    try:
        return default_backend().input_device(example_inputs)
    except UnsupportedTarget as error:
        raise UnsupportedCompiler(str(error)) from error


def _input_tensors(
    graph: ComputeGraph,
    example_inputs: Sequence[Any],
    previous: Sequence[Any] = (),
) -> dict[str, torch.Tensor]:
    """Bind graph inputs by value id, checking each against its guarded metadata.

    A tensor that is the same object as ``previous`` at its position was
    checked on an earlier call and is not checked again.
    """
    if len(example_inputs) != len(graph.inputs):
        raise CompilerError(
            CompilerDiagnostic(
                "input-binding",
                f"expected {len(graph.inputs)} graph inputs, got {len(example_inputs)}",
                requirement="graph argument count",
            )
        )
    result = dict(zip(graph.inputs, example_inputs))
    if len(previous) != len(example_inputs):
        previous = (None,) * len(example_inputs)
    for value_id, value, earlier in zip(graph.inputs, example_inputs, previous):
        if value is earlier:
            continue
        if not isinstance(value, torch.Tensor):
            raise CompilerError(
                CompilerDiagnostic(
                    "input-binding",
                    f"graph input {value_id} is not a tensor",
                    (value_id,),
                    requirement="tensor input",
                )
            )
        if value.device.type != "cuda":
            raise CompilerError(
                CompilerDiagnostic(
                    "input-binding",
                    f"graph input {value_id} is not on CUDA",
                    (value_id,),
                    requirement="CUDA input",
                )
            )
        _validate_input_metadata(value_id, graph.values[value_id], value)
    return result


def _validate_input_metadata(value_id: str, value: Any, tensor: torch.Tensor) -> None:
    expected = (value.shape, str(value.dtype), value.strides)
    actual = (tensor.shape, str(tensor.dtype), tuple(tensor.stride()))
    if actual != expected:
        raise CompilerError(
            CompilerDiagnostic(
                "input-binding",
                f"input {value_id} metadata changed: expected {expected}, got {actual}",
                (value_id,),
                requirement="guarded input shape, dtype, and strides",
            )
        )


def _gather_index_is_static(graph: ComputeGraph, value_id: str) -> bool:
    pending = [value_id]
    visited: set[str] = set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        if current in graph.inputs:
            return False
        value = graph.values.get(current)
        operation = graph.ops.get(value.producer) if value is not None else None
        if operation is None:
            return False
        target = operation.attributes.get("target")
        if target == "aten.add.Tensor":
            arguments = operation.attributes.get("fx_args", ())
            if len(arguments) != 2 or not isinstance(arguments[1], int):
                return False
        elif target not in {
            "prims.iota.default",
            "aten.unsqueeze.default",
            "aten.reshape.default",
            "aten.permute.default",
        }:
            return False
        pending.extend(operation.operands)
    return True


def _recurring_operations(launches: int, address_uploads: int) -> tuple[tuple[str, int], ...]:
    operations = [("workload_kernel", launches)]
    if address_uploads:
        operations.append(("address_table_upload", address_uploads))
    return tuple(operations)


def _epoch_stride(compiled_kernel: CompiledKernel) -> int:
    if compiled_kernel.event_schedule is not None:
        return 1
    if compiled_kernel.generated.launch.barrier_epochs:
        return compiled_kernel.generated.launch.barrier_epochs
    return max(
        max(
            (phase.index for phase in compiled_kernel.plan.phases if phase.barrier is not None),
            default=-1,
        )
        + 1,
        1,
    )


def _validate_data_indices(plan: KernelPlan, inputs: Mapping[str, torch.Tensor]) -> None:
    """Check gather-index bindings; index ranges trap inside the generated body."""
    for selected in plan.selection.selections:
        for load in selected.program.loads:
            for axis in load.axes:
                if not isinstance(axis, DataIndex):
                    continue
                index_load = next(
                    candidate
                    for candidate in selected.program.loads
                    if candidate.id == axis.load_id
                )
                index_tensor = inputs.get(index_load.value_id)
                if index_tensor is None:
                    if _gather_index_is_static(plan.graph, index_load.value_id):
                        continue
                    raise CompilerError(
                        CompilerDiagnostic(
                            "runtime-binding",
                            f"gather index {index_load.value_id} is not a runtime input",
                            selected.source_op_ids,
                            requirement="runtime gather index",
                        )
                    )


def _load_generated_module(generated: GeneratedCuTeModule) -> Any:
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
    spec.loader.exec_module(module)
    return module


def _query_resources(
    compiled: Any,
    plan: KernelPlan,
    generated: GeneratedCuTeModule,
    threads: int,
    dynamic_shared_bytes: int,
) -> CompiledResources:
    kernel = backend_for_target(plan.target).query_resources(
        compiled, threads, dynamic_shared_bytes
    )
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    return CompiledResources(
        kernel.kernel_name,
        kernel.registers_per_thread,
        kernel.static_shared_memory_bytes,
        kernel.local_memory_bytes,
        dynamic_shared_bytes,
        kernel.active_blocks_per_worker,
        kernel.active_blocks_per_worker * properties.multi_processor_count,
        plan.storage.workspace_bytes,
        plan.storage.peak_live_workspace_bytes,
        generated.launch.body_variant_count,
        generated.launch.phase_runner_count,
        kernel.code_bytes,
        generated.launch.source_bytes,
    )


def _with_worker_count(
    plan: KernelPlan, worker_count: int, active_blocks_per_sm: int
) -> KernelPlan:
    phases = tuple(
        replace(
            phase,
            workers=(
                _recompute_assignments(phase.region_id, phase.work_items, worker_count)
                if phase.recompute
                else _worker_assignments(phase.region_id, phase.work_items, worker_count)
            ),
            barrier=None
            if phase.barrier is None
            else replace(phase.barrier, participating_workers=tuple(range(worker_count))),
        )
        for phase in plan.phases
    )
    prototype = plan.storage.worker_scratch[0]
    worker_scratch = tuple(
        replace(prototype, worker_id=worker_id) for worker_id in range(worker_count)
    )
    storage = replace(plan.storage, worker_scratch=worker_scratch)
    launch = replace(
        plan.launch,
        grid_size=worker_count,
        max_active_blocks_per_sm=active_blocks_per_sm,
        required_active_blocks=worker_count,
    )
    return replace(plan, phases=phases, storage=storage, launch=launch)


# Calls kept in a generated callable's ``megabake_trace``.
_TRACE_LENGTH = 64



def _source_op_ids(plan: KernelPlan) -> tuple[str, ...]:
    if plan.graph is None:
        return ()
    return tuple(plan.graph.ops)


def _region_ids(plan: KernelPlan) -> tuple[str, ...]:
    if plan.graph is None:
        return ()
    return tuple(region.id for region in plan.graph.regions)
