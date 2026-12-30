"""Target backend protocol separating core compilation from accelerator backends.

Everything hardware-specific—device probing, hardware profiles, cost models,
autotuning, target-specific execution scheduling, code generation, and device
runtimes—lives behind ``TargetBackend`` under ``backends/<target>/``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .interface import BodyConfig, BodyProvider, DeviceProfile, SelectionPolicy, TargetSpec


class UnsupportedTarget(RuntimeError):
    """A device or architecture no registered backend targets."""


@dataclass(frozen=True)
class KernelResources:
    """Compiled kernel resource usage reported by the target toolchain."""

    kernel_name: str
    private_state_per_thread: int
    static_scratch_bytes: int
    local_memory_bytes: int
    active_blocks_per_unit: int
    max_cooperative_workers: int
    code_bytes: int


class RuntimeSession(Protocol):
    """Bound execution state of one compiled kernel, rebound per call."""

    address_table_uploads: int
    values: Mapping[str, Any]

    def rebind(
        self, input_tensors: Mapping[str, Any], ordered: Sequence[Any] | None = None
    ) -> None: ...
    def reset_sync_state(self) -> None: ...
    def static_upload_needed(self) -> bool: ...
    def ensure_static_tables(self, stream: Any) -> None: ...
    def tensor_for_value(self, value_id: str) -> Any: ...
    def launch(self, compiled: Any, stream: Any) -> None: ...


@runtime_checkable
class TargetDiscovery(Protocol):
    name: str
    architectures: frozenset[str]
    device_types: frozenset[str]

    def can_auto_compile(self, example_inputs: Sequence[Any]) -> bool: ...
    def input_device(self, example_inputs: Sequence[Any]) -> Any: ...
    def default_device_name(self) -> str | None: ...
    def probe_target(self, device: Any) -> TargetSpec: ...
    def target_facts_for(self, architecture: str, **facts: Any) -> TargetSpec: ...
    def cache_key_data(self, target: TargetSpec | None = None) -> Mapping[str, Any]: ...
    def doctor_checks(self, required: str) -> list[Any]: ...


@runtime_checkable
class FrontendHooks(Protocol):
    def fx_device_context(self, graph: Any) -> AbstractContextManager[Any]: ...
    def prepare_fx_graph(self, graph_module: Any, example_inputs: Sequence[Any]) -> None: ...
    def parse_compile_options(self, options: Mapping[str, Any] | None) -> Mapping[str, Any]: ...


@runtime_checkable
class PlanningBackend(Protocol):
    def providers(self, target: TargetSpec) -> tuple[BodyProvider, ...]: ...
    def provider_by_name(self, name: str) -> BodyProvider | None: ...
    def rank_body_config(
        self,
        program: Any,
        config: BodyConfig,
        target: TargetSpec,
        policy: SelectionPolicy,
    ) -> tuple[Any, ...]: ...
    def launch_options(
        self,
        graph: Any,
        target: TargetSpec,
        table_launch: bool,
        device_profile: DeviceProfile | None = None,
        *,
        kv_valid_length: int | None = None,
    ) -> Any: ...
    def autotune_options(
        self,
        graph: Any,
        target: TargetSpec,
        policy: SelectionPolicy,
        example_inputs: Sequence[Any] = (),
    ) -> tuple[Any, ...]: ...
    def planning_kv_length(
        self, capacity: int | None, observed_valid: int | None
    ) -> int | None: ...
    def device_profile(self, target: TargetSpec) -> DeviceProfile | None: ...
    def should_autotune(
        self,
        graph: Any,
        target: TargetSpec,
        policy: SelectionPolicy,
        *,
        requested: bool | None = None,
    ) -> bool: ...
    def plan_target_execution(
        self,
        plan: Any,
        device_profile: DeviceProfile | None = None,
        kv_valid_length: int | None = None,
    ) -> Any: ...
    def projected_leaf_memory_bytes(self, plan_or_selection: Any) -> int: ...
    def estimate_margin(self) -> float: ...


@runtime_checkable
class ExecutionBackend(Protocol):
    def emit(self, plan: Any, output_dir: Path | str | None) -> Any: ...
    def create_session(
        self,
        plan: Any,
        generated: Any,
        input_tensors: Mapping[str, Any],
        *,
        sync_state: Any = None,
    ) -> RuntimeSession: ...
    def compile_module(self, module: Any, generated: Any, session: RuntimeSession) -> Any: ...
    def query_resources(
        self, compiled: Any, threads: int, dynamic_scratch_bytes: int, device: Any = None
    ) -> KernelResources: ...
    def make_sync_state(self, workers: int, device: Any) -> Any: ...
    def verify_runtime_device(self, plan: Any) -> int: ...
    def is_stream_capturing(self, stream: Any) -> bool: ...
    def native_stream(self, stream: Any) -> Any: ...
    def device_context(self, device: Any) -> AbstractContextManager[Any]: ...
    def current_stream(self, device: Any = None) -> Any: ...
    def stream_context(self, stream: Any) -> AbstractContextManager[Any]: ...
    def synchronize(self, device_or_stream: Any = None) -> None: ...
    def time_call_samples(
        self, function: Callable[..., Any], arguments: Sequence[Any], count: int
    ) -> tuple[tuple[float, ...], tuple[float, ...]]: ...
    def time_isolated_samples(
        self,
        compiled_kernel: Any,
        graph_inputs: Sequence[Any],
        count: int,
        reset_state: Callable[[], None] | None,
    ) -> tuple[float, ...]: ...
    def wrap_execution(
        self,
        forward: Callable[..., Any],
        inner_compiled: Callable[..., Any],
        dynamo_graph: Any,
        original_context: Any,
        original_inputs: Sequence[Any],
        compiled_kernel: Any,
    ) -> Callable[..., Any]: ...


@runtime_checkable
class TargetBackend(TargetDiscovery, FrontendHooks, PlanningBackend, ExecutionBackend, Protocol):
    """Complete target-backend contract."""


class BaseTargetBackend:
    """Target-neutral defaults so new accelerators implement only their own
    discovery, body providers, scheduling, codegen, and runtime hooks."""

    name: str = ""
    architectures: frozenset[str] = frozenset()
    device_types: frozenset[str] = frozenset()

    def can_auto_compile(self, example_inputs: Sequence[Any]) -> bool:
        return False

    def default_device_name(self) -> str | None:
        return None

    def cache_key_data(self, target: TargetSpec | None = None) -> Mapping[str, Any]:
        return {"backend": self.name}

    def doctor_checks(self, required: str) -> list[Any]:
        return []

    def fx_device_context(self, graph: Any) -> AbstractContextManager[Any]:
        return nullcontext()

    def prepare_fx_graph(self, graph_module: Any, example_inputs: Sequence[Any]) -> None:
        return None

    def parse_compile_options(self, options: Mapping[str, Any] | None) -> Mapping[str, Any]:
        return dict(options) if options else {}

    def rank_body_config(
        self,
        program: Any,
        config: BodyConfig,
        target: TargetSpec,
        policy: SelectionPolicy,
    ) -> tuple[Any, ...]:
        del program, target, policy
        return (
            config.selection_priority,
            config.selection_preference,
            0 if config.evidence.measured else 1,
            config.scratch.size_bytes,
            config.name,
        )

    def launch_options(
        self,
        graph: Any,
        target: TargetSpec,
        table_launch: bool,
        device_profile: DeviceProfile | None = None,
        *,
        kv_valid_length: int | None = None,
    ) -> Any:
        return None

    def autotune_options(
        self,
        graph: Any,
        target: TargetSpec,
        policy: SelectionPolicy,
        example_inputs: Sequence[Any] = (),
    ) -> tuple[Any, ...]:
        return ()

    def planning_kv_length(
        self, capacity: int | None, observed_valid: int | None
    ) -> int | None:
        return observed_valid if observed_valid is not None else capacity

    def device_profile(self, target: TargetSpec) -> DeviceProfile | None:
        return None

    def should_autotune(
        self,
        graph: Any,
        target: TargetSpec,
        policy: SelectionPolicy,
        *,
        requested: bool | None = None,
    ) -> bool:
        return False

    def plan_target_execution(
        self,
        plan: Any,
        device_profile: DeviceProfile | None = None,
        kv_valid_length: int | None = None,
    ) -> Any:
        del device_profile, kv_valid_length
        return plan

    def projected_leaf_memory_bytes(self, plan_or_selection: Any) -> int:
        return 0

    def estimate_margin(self) -> float:
        return 0.0

    def make_sync_state(self, workers: int, device: Any) -> Any:
        return None

    def is_stream_capturing(self, stream: Any) -> bool:
        return False

    def native_stream(self, stream: Any) -> Any:
        return stream

    def device_context(self, device: Any) -> AbstractContextManager[Any]:
        return nullcontext()

    def current_stream(self, device: Any = None) -> Any:
        return None

    def stream_context(self, stream: Any) -> AbstractContextManager[Any]:
        return nullcontext()

    def synchronize(self, device_or_stream: Any = None) -> None:
        return None

    def wrap_execution(
        self,
        forward: Callable[..., Any],
        inner_compiled: Callable[..., Any],
        dynamo_graph: Any,
        original_context: Any,
        original_inputs: Sequence[Any],
        compiled_kernel: Any,
    ) -> Callable[..., Any]:
        return forward


__all__ = [
    "BaseTargetBackend",
    "ExecutionBackend",
    "FrontendHooks",
    "KernelResources",
    "PlanningBackend",
    "RuntimeSession",
    "TargetBackend",
    "TargetDiscovery",
    "UnsupportedTarget",
]
