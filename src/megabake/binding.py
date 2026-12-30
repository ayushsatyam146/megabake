"""Runtime input binding and typed callable wrapper for compiled megakernels."""

from __future__ import annotations

import collections
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.utils import _pytree as pytree

from .backends.registry import backend_for_inputs, backend_for_target
from .codegen import GeneratedKernelModule
from .diagnostics import CompilerDiagnostic, CompilerError
from .graph import ComputeGraph
from .ir import DataIndex
from .plan import KernelPlan
from .runtime import RuntimeAdmission, execute_phase_plan

if TYPE_CHECKING:
    from .frontend import CaptureContext

_TRACE_LENGTH = 64


@dataclass(frozen=True)
class CompiledResources:
    kernel_name: str
    private_state_per_thread: int
    static_scratch_bytes: int
    dynamic_scratch_bytes: int
    local_memory_bytes_per_thread: int
    active_blocks_per_unit: int
    max_cooperative_workers: int
    workspace_bytes: int
    peak_live_workspace_bytes: int
    body_variant_count: int
    phase_runner_count: int
    code_bytes: int
    generated_code_bytes: int


@dataclass(frozen=True)
class CompiledKernel:
    plan: KernelPlan
    generated: GeneratedKernelModule
    compiled: Any
    resources: CompiledResources
    admission: RuntimeAdmission
    input_order: tuple[str, ...]
    parameter_names: frozenset[str]
    search: Any | None = None


@dataclass(frozen=True)
class CallableTrace:
    workload_kernel_launches: int
    recurring_device_operations: tuple[tuple[str, int], ...]


class InputBinder:
    """Resolves either full-graph or runtime-only positional args into graph order."""

    def __init__(
        self,
        input_order: Sequence[str],
        parameter_names: frozenset[str],
        parameter_tensors: Mapping[str, torch.Tensor],
        *,
        stage: str = "callable-binding",
    ) -> None:
        self._input_order = tuple(input_order)
        self._stage = stage
        self._parameter_positions = {
            index for index, name in enumerate(self._input_order) if name in parameter_names
        }
        self._runtime_positions = [
            index
            for index in range(len(self._input_order))
            if index not in self._parameter_positions
        ]
        self._parameters = dict(parameter_tensors)

    def resolve(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> list[Any]:
        if kwargs:
            raise CompilerError(
                CompilerDiagnostic(
                    self._stage,
                    "keyword arguments are not supported by generated callables",
                    requirement="positional runtime arguments",
                )
            )
        runtime_values = (
            args
            if all(isinstance(value, torch.Tensor) for value in args)
            else pytree.tree_flatten(args)[0]
        )
        if len(runtime_values) == len(self._input_order):
            return list(runtime_values)
        if len(runtime_values) == len(self._runtime_positions):
            full_inputs: list[Any] = [None] * len(self._input_order)
            for position, value in zip(self._runtime_positions, runtime_values, strict=True):
                full_inputs[position] = value
            for position in self._parameter_positions:
                name = self._input_order[position]
                value = self._parameters.get(name)
                if value is None:
                    raise CompilerError(
                        CompilerDiagnostic(
                            self._stage,
                            f"missing current parameter {name}",
                            requirement="current parameter binding",
                        )
                    )
                full_inputs[position] = value
            return full_inputs
        raise CompilerError(
            CompilerDiagnostic(
                self._stage,
                f"expected {len(self._runtime_positions)} runtime arguments "
                f"or {len(self._input_order)} graph arguments, "
                f"got {len(runtime_values)}",
                requirement="runtime argument count",
            )
        )


def is_capturable_table_launch(compiled_kernel: CompiledKernel | None) -> bool:
    return (
        compiled_kernel is not None
        and compiled_kernel.generated.launch.launch_policy == "megabake_cooperative_table"
    )


def _map_input_position(
    graph_name: str,
    positions: Mapping[str, int],
    *,
    stage: str,
    label: str,
    requirement: str,
) -> int:
    candidates = (graph_name, graph_name.removeprefix("l_").removesuffix("_"))
    position = next((positions[name] for name in candidates if name in positions), None)
    if position is None:
        raise CompilerError(
            CompilerDiagnostic(
                stage,
                f"cannot map {label} {graph_name!r} to a captured input",
                requirement=requirement,
            )
        )
    return position


def _current_parameter_tensors(
    compiled_kernel: CompiledKernel,
    context: CaptureContext,
    example_inputs: Sequence[Any],
) -> dict[str, torch.Tensor]:
    positions = {spec.name: position for position, spec in enumerate(context.input_specs)}
    return {
        graph_name: example_inputs[
            _map_input_position(
                graph_name,
                positions,
                stage="callable-binding",
                label="parameter",
                requirement="current parameter binding",
            )
        ]
        for graph_name in compiled_kernel.input_order
        if graph_name in compiled_kernel.parameter_names
    }


def _graph_ordered_inputs(
    compiled_kernel: CompiledKernel,
    context: CaptureContext,
    example_inputs: Sequence[Any],
) -> tuple[Any, ...]:
    positions = {spec.name: position for position, spec in enumerate(context.input_specs)}
    return tuple(
        example_inputs[
            _map_input_position(
                graph_name,
                positions,
                stage="runtime-binding",
                label="graph input",
                requirement="complete runtime binding",
            )
        ]
        for graph_name in compiled_kernel.input_order
    )


def _tensor_fingerprint(value: Any) -> tuple[Any, ...] | None:
    if not isinstance(value, torch.Tensor):
        return None
    return (value.data_ptr(), value.shape, value.dtype, tuple(value.stride()), value.device)


def _input_tensors_with_fingerprints(
    graph: ComputeGraph,
    example_inputs: Sequence[Any],
    previous_fingerprints: Sequence[tuple[Any, ...] | None] = (),
    *,
    expected_device_types: frozenset[str] | None = None,
    expected_device: torch.device | None = None,
) -> tuple[dict[str, torch.Tensor], list[tuple[Any, ...] | None]]:
    """Bind graph inputs by value ID, checking each against its guarded metadata."""
    if len(example_inputs) != len(graph.inputs):
        raise CompilerError(
            CompilerDiagnostic(
                "input-binding",
                f"expected {len(graph.inputs)} graph inputs, got {len(example_inputs)}",
                requirement="graph argument count",
            )
        )
    result = dict(zip(graph.inputs, example_inputs))
    if len(previous_fingerprints) != len(example_inputs):
        previous_fingerprints = (None,) * len(example_inputs)
    next_fingerprints: list[tuple[Any, ...] | None] = []
    device_types: frozenset[str] | None = expected_device_types
    common_device: torch.device | None = expected_device
    for value_id, value, earlier_fp in zip(graph.inputs, example_inputs, previous_fingerprints):
        fp = _tensor_fingerprint(value)
        next_fingerprints.append(fp)
        if fp is not None and fp == earlier_fp:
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
        if device_types is None:
            backend = backend_for_inputs(example_inputs)
            if backend is None:
                raise CompilerError(
                    CompilerDiagnostic(
                        "input-binding",
                        f"no target backend registered for input device {value.device.type}",
                        (value_id,),
                        requirement="target-device input",
                    )
                )
            device_types = backend.device_types
        if value.device.type not in device_types:
            raise CompilerError(
                CompilerDiagnostic(
                    "input-binding",
                    f"graph input {value_id} is not on a target-backend device "
                    f"({value.device.type})",
                    (value_id,),
                    requirement="target-device input",
                )
            )
        if common_device is None:
            common_device = value.device
        elif value.device != common_device:
            raise CompilerError(
                CompilerDiagnostic(
                    "input-binding",
                    f"graph input {value_id} is on {value.device}, expected {common_device}",
                    (value_id,),
                    requirement="single-device inputs",
                )
            )
        _validate_input_metadata(value_id, graph.values[value_id], value)
    return result, next_fingerprints


def _input_tensors(
    graph: ComputeGraph,
    example_inputs: Sequence[Any],
    previous: Sequence[Any] = (),
) -> dict[str, torch.Tensor]:
    previous_fps = [_tensor_fingerprint(v) for v in previous] if previous else ()
    result, _ = _input_tensors_with_fingerprints(graph, example_inputs, previous_fps)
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
        operation = graph.ops.get(value.producer) if value is not None and value.producer else None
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


def _validate_data_indices(plan: KernelPlan, inputs: Mapping[str, torch.Tensor]) -> None:
    """Check gather-index bindings; index ranges trap inside the generated body."""
    graph = plan.graph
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
                if inputs.get(index_load.value_id) is None:
                    if graph is not None and _gather_index_is_static(graph, index_load.value_id):
                        continue
                    raise CompilerError(
                        CompilerDiagnostic(
                            "runtime-binding",
                            f"gather index {index_load.value_id} is not a runtime input",
                            selected.source_op_ids,
                            requirement="runtime gather index",
                        )
                    )


def _recurring_operations(launches: int, address_uploads: int) -> tuple[tuple[str, int], ...]:
    operations = [("workload_kernel", launches)]
    if address_uploads:
        operations.append(("address_table_upload", address_uploads))
    return tuple(operations)


class BoundMegakernel:
    """Typed callable binding a ``CompiledKernel`` to its runtime session."""

    def __init__(
        self,
        compiled_kernel: CompiledKernel,
        context: CaptureContext,
        *,
        parameter_tensors: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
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
        self.megabake_compiled = compiled_kernel
        self.megabake_context = context
        self.megabake_trace: collections.deque[CallableTrace] = collections.deque(
            maxlen=_TRACE_LENGTH
        )
        self.megabake_runtime_state: Any = None
        self.megabake_compile_us: float = 0.0
        self.megabake_cache_hit: bool = False
        self._graph = graph
        self._binder = InputBinder(
            context.input_order,
            compiled_kernel.parameter_names,
            parameter_tensors or {},
            stage="callable-binding",
        )
        self._lock = threading.Lock()
        self._backend = backend_for_target(compiled_kernel.plan.target)
        self._previous_fingerprints: list[tuple[Any, ...] | None] = []
        self._bound_device: torch.device | None = None

    def _bind_state(self, full_inputs: list[Any]) -> tuple[Mapping[str, torch.Tensor], Any, bool]:
        input_tensors, self._previous_fingerprints = _input_tensors_with_fingerprints(
            self._graph,
            full_inputs,
            self._previous_fingerprints,
            expected_device_types=self._backend.device_types,
            expected_device=self._bound_device,
        )
        if self.megabake_runtime_state is None:
            _validate_data_indices(self.megabake_compiled.plan, input_tensors)
        if input_tensors:
            device = next(iter(input_tensors.values())).device
            if self._bound_device is None:
                self._bound_device = device
        else:
            device = torch.device(next(iter(self._backend.device_types)))
        active_stream = self._backend.current_stream(device)
        capturing = self._backend.is_stream_capturing(active_stream)
        if capturing and not is_capturable_table_launch(self.megabake_compiled):
            raise CompilerError(
                CompilerDiagnostic(
                    "callable-binding",
                    "Graph capture requires a phase-scheduled table launch",
                    requirement="table launch",
                )
            )
        if self.megabake_runtime_state is None:
            if capturing:
                raise CompilerError(
                    CompilerDiagnostic(
                        "callable-binding",
                        "Graph capture needs the runtime state from an earlier "
                        "uncaptured call (or megabake_prepare_runtime)",
                        requirement="runtime state before capture",
                    )
                )
            self.megabake_runtime_state = self._backend.create_session(
                self.megabake_compiled.plan,
                self.megabake_compiled.generated,
                input_tensors,
            )
        else:
            self.megabake_runtime_state.rebind(input_tensors, full_inputs)
            if capturing and self.megabake_runtime_state.static_upload_needed():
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

    def megabake_prepare_runtime(self, *args: Any, **kwargs: Any) -> None:
        full_inputs = self._binder.resolve(args, kwargs)
        with self._lock:
            _, active_stream, capturing = self._bind_state(full_inputs)
            if not capturing:
                self.megabake_runtime_state.ensure_static_tables(
                    self._backend.native_stream(active_stream)
                )

    def megabake_release_call_tensors(self) -> None:
        with self._lock:
            self._previous_fingerprints = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        full_inputs = self._binder.resolve(args, kwargs)
        with self._lock:
            _, active_stream, capturing = self._bind_state(full_inputs)
            state = self.megabake_runtime_state
            launches = 0
            uploads_before = state.address_table_uploads

            def kernel(stream: Any) -> None:
                nonlocal launches
                state.launch(self.megabake_compiled.compiled, stream)
                launches += 1

            execute_phase_plan(
                self.megabake_compiled.plan,
                kernel,
                active_stream,
                admission=self.megabake_compiled.admission,
                synchronize=False,
                capturable=capturing,
            )
            outputs = tuple(state.tensor_for_value(value_id) for value_id in self._graph.outputs)
            self.megabake_trace.append(
                CallableTrace(
                    workload_kernel_launches=launches,
                    recurring_device_operations=_recurring_operations(
                        launches, state.address_table_uploads - uploads_before
                    ),
                )
            )
            return pytree.tree_unflatten(
                outputs,
                self.megabake_context.runtime_output_tree_spec
                or self.megabake_context.output_tree_spec,
            )


def bind_callable(
    compiled_kernel: CompiledKernel,
    context: CaptureContext,
    *,
    parameter_tensors: Mapping[str, torch.Tensor] | None = None,
) -> Callable[..., Any]:
    return BoundMegakernel(compiled_kernel, context, parameter_tensors=parameter_tensors)
