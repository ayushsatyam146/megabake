"""The contract between the hardware-neutral compiler and a target backend.

Everything that depends on a device family's architecture, hardware profile,
cost model, autotuner, driver, compiler toolchain, code generator, or device
runtime sits behind ``TargetBackend`` under ``bodies/<target>/``.

Adding a new accelerator (e.g., ``bodies/tpu/``) requires implementing
``TargetBackend`` and registering it via ``bodies.catalog.register_backend``—
with zero changes to the core compiler outside ``bodies/``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .interface import BodyConfig, BodyProvider, SelectionPolicy, TargetSpec


class UnsupportedTarget(RuntimeError):
    """A device or architecture no backend generates kernels for."""


@dataclass(frozen=True)
class KernelResources:
    """What a compiled kernel needs per parallel unit, as reported by the
    target backend's toolchain."""

    kernel_name: str
    registers_per_thread: int
    static_shared_memory_bytes: int
    local_memory_bytes: int
    active_blocks_per_worker: int
    max_cooperative_workers: int
    code_bytes: int


class RuntimeSession(Protocol):
    """The bound execution state of one compiled kernel, rebound per call."""

    ready: Any

    def rebind(self, input_tensors: Mapping[str, Any], ordered: Sequence[Any] | None = None) -> None: ...
    def reset_ready(self) -> None: ...
    def static_upload_needed(self) -> bool: ...
    def ensure_static_tables(self, stream: Any) -> None: ...
    def snapshot_bindings(self) -> None: ...
    def restore_bindings(self) -> None: ...
    def tensor_for_value(self, value_id: str) -> Any: ...
    def launch(self, compiled: Any, epoch: int, stream: Any) -> None: ...
    def prepare_launch(self, compiled: Any, epoch: int, stream: Any) -> Any: ...
    def run_launch(self, compiled: Any, token: Any, stream: Any) -> None: ...


class TargetBackend(Protocol):
    """Everything device-family specific the compiler needs."""

    name: str
    architectures: frozenset[str]
    device_types: frozenset[str]

    # -- discovery & environment --------------------------------------------
    def can_auto_compile(self, example_inputs: Sequence[Any]) -> bool: ...
    def input_device(self, example_inputs: Sequence[Any]) -> Any: ...
    def default_device_name(self) -> str | None: ...
    def probe_target(self, device: Any) -> TargetSpec: ...
    def target_facts_for(self, architecture: str, **facts: Any) -> TargetSpec: ...
    def cache_key_data(self, target: TargetSpec | None = None) -> Mapping[str, Any]: ...
    def doctor_checks(self, required: str) -> list[Any]: ...

    # -- frontend FX hooks --------------------------------------------------
    def fx_device_context(self, graph: Any) -> AbstractContextManager[Any]: ...
    def prepare_fx_graph(self, graph_module: Any, example_inputs: Sequence[Any]) -> None: ...

    # -- providers, costing & autotuning ------------------------------------
    def providers(self, target: TargetSpec) -> tuple[BodyProvider, ...]: ...
    def launch_options(
        self,
        graph: Any,
        target: TargetSpec,
        table_launch: bool,
        device_profile: Any = None,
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
    def option_variants(
        self, target: TargetSpec, options: Any, graph: Any, workers: int
    ) -> tuple[Any, ...]: ...
    def describe_work(self, program: Any, config: BodyConfig, ctx: Any) -> Any: ...
    def device_profile(self, target: TargetSpec) -> Any: ...
    def should_autotune(
        self, graph: Any, target: TargetSpec, policy: SelectionPolicy, *, requested: bool | None = None
    ) -> bool: ...
    def map_plan(
        self, plan: Any, device_profile: Any, kv_valid_length: int | None = None
    ) -> Any: ...
    def update_emitted_plan(self, plan: Any, generated: Any) -> Any: ...
    def projected_leaf_memory_bytes(self, plan: Any) -> int: ...
    def projected_selection_memory_bytes(self, selection: Any) -> int: ...
    def estimate_margin(self) -> float: ...

    # -- code generation and compilation -----------------------------------
    def emit(
        self,
        plan: Any,
        output_dir: Path | str | None,
        *,
        table: bool = True,
    ) -> Any: ...
    def max_active_clusters(self, generated: Any) -> Any | None: ...
    def create_session(
        self,
        plan: Any,
        generated: Any,
        input_tensors: Mapping[str, Any],
        *,
        max_active_clusters: Any = None,
        ready: Any = None,
    ) -> RuntimeSession: ...
    def compile_module(self, module: Any, generated: Any, session: RuntimeSession) -> Any: ...
    def query_resources(
        self, compiled: Any, threads: int, dynamic_shared_bytes: int, device: Any = None
    ) -> KernelResources: ...

    # -- execution ----------------------------------------------------------
    def make_ready(self, workers: int, device: Any) -> Any: ...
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
        epoch_stride: int,
        reset_state: Callable[[], None] | None,
    ) -> tuple[float, ...]: ...

    # -- graph replay / device capture --------------------------------------
    def wrap_execution(
        self,
        forward: Callable[..., Any],
        inner_compiled: Callable[..., Any],
        dynamo_graph: Any,
        original_context: Any,
        original_inputs: Sequence[Any],
        compiled_kernel: Any,
    ) -> Callable[..., Any]: ...

    # -- calibration --------------------------------------------------------
    def device_fingerprint(self, device: Any = None) -> Any: ...
    def calibrate(self, fingerprint: Any, *, repeats: int = 3) -> Any: ...
