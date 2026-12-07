"""The contract between the hardware-neutral compiler and a target backend.

Everything that depends on a device family's driver, compiler toolchain or
code generator sits behind ``TargetBackend``: probing a device into
``TargetFacts``, emitting and compiling a kernel module, querying what it
compiled to, binding a call's tensors (``RuntimeSession``), and the cache,
doctor and calibration hooks. ``bodies.catalog`` picks the backend of a
target or device; the CUDA backend is ``bodies/cuda/backend.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .interface import TargetFacts


class UnsupportedTarget(RuntimeError):
    """A device or architecture no backend generates kernels for."""


@dataclass(frozen=True)
class KernelResources:
    """What a compiled kernel needs per worker, as the backend's toolchain
    reports it."""

    kernel_name: str
    registers_per_thread: int
    static_shared_memory_bytes: int
    local_memory_bytes: int
    active_blocks_per_worker: int
    # Co-resident workers across the device: what a cooperative launch admits.
    max_cooperative_workers: int
    code_bytes: int


class RuntimeSession(Protocol):
    """The bound execution state of one compiled kernel: its tensors, device
    tables and ready buffer, rebound on every call."""

    ready: Any
    work_iterators: Mapping[str, Any]

    def rebind(self, input_tensors: Mapping[str, Any], ordered: Sequence[Any] | None = None) -> None: ...
    def reset_ready(self) -> None: ...
    def static_upload_needed(self) -> bool: ...
    def ensure_static_tables(self, stream: Any) -> None: ...
    def snapshot_bindings(self) -> None: ...
    def restore_bindings(self) -> None: ...
    def graph_replayed(self) -> None: ...
    def tensor_for_value(self, value_id: str) -> Any: ...
    def launch(self, compiled: Any, epoch: int, stream: Any) -> None: ...
    def prepare_launch(self, compiled: Any, epoch: int, stream: Any) -> Any: ...
    def run_launch(self, compiled: Any, token: Any, stream: Any) -> None: ...


@runtime_checkable
class GraphedCall(Protocol):
    """One compiled call captured in a device graph (``TargetBackend.graphed``):
    calling it copies new tensor arguments into the captured ones and replays."""

    output: Any

    def __call__(self, *args: Any) -> Any: ...


class TargetBackend(Protocol):
    """Everything device-family specific the compiler needs."""

    name: str
    # Target architectures (``TargetFacts.architecture``) it generates for.
    architectures: frozenset[str]
    # ``torch.device.type`` values of the devices it runs on.
    device_types: frozenset[str]

    # -- discovery ----------------------------------------------------------
    def can_auto_compile(self, example_inputs: Sequence[Any]) -> bool:
        """Whether every tensor input is on a device this backend supports."""

    def input_device(self, example_inputs: Sequence[Any]) -> Any:
        """The one device every tensor input is on; UnsupportedTarget if not."""

    def probe_target(self, device: Any) -> TargetFacts:
        """The ``TargetFacts`` of ``device``; UnsupportedTarget if unsupported."""

    def target_facts_for(self, architecture: str, **facts: Any) -> TargetFacts:
        """The ``TargetFacts`` of a named architecture with the given counts."""

    def supports_norm_absorption(self, target: TargetFacts | None = None) -> bool: ...

    def cache_key_data(self, target: TargetFacts | None = None) -> Mapping[str, Any]:
        """Everything outside the plan that changes the generated kernel."""

    def doctor_checks(self, required: str) -> list[Any]:
        """``doctor.Check``s of the backend's driver, device and toolchain."""

    # -- code generation and compilation -----------------------------------
    def emit(
        self,
        plan: Any,
        output_dir: Path | str | None,
        *,
        event_schedule: Any | None = None,
        table: bool = False,
    ) -> Any:
        """A ``codegen.GeneratedCuTeModule`` for ``plan``."""

    def max_active_clusters(self, generated: Any) -> Any | None: ...
    def create_session(
        self,
        plan: Any,
        generated: Any,
        input_tensors: Mapping[str, Any],
        *,
        max_active_clusters: Any = None,
        ready: Any = None,
        work_iterators: Mapping[str, Any] | None = None,
    ) -> RuntimeSession: ...
    def compile_module(self, module: Any, generated: Any, session: RuntimeSession) -> Any:
        """Compile the loaded generated ``module`` for ``session``'s arguments."""

    def query_resources(
        self, compiled: Any, threads: int, dynamic_shared_bytes: int, device: Any = None
    ) -> KernelResources:
        """What ``compiled`` needs per worker launched with ``threads`` threads
        and ``dynamic_shared_bytes`` of dynamic shared memory, and how many
        workers ``device`` (default: the current one) keeps co-resident."""

    # -- execution ----------------------------------------------------------
    def verify_runtime_device(self, plan: Any) -> int:
        """Check the current device runs ``plan``; the most co-resident workers."""

    def is_stream_capturing(self, stream: Any) -> bool: ...
    def native_stream(self, stream: Any) -> Any:
        """The driver's handle of a ``torch`` stream."""

    def device_context(self, device: Any) -> AbstractContextManager[Any]:
        """Make ``device`` current while the block runs."""

    def current_stream(self, device: Any = None) -> Any:
        """The current ``torch`` stream of ``device`` (default: current device)."""

    def stream_context(self, stream: Any) -> AbstractContextManager[Any]:
        """Make ``stream`` current while the block runs."""

    def synchronize(self, device_or_stream: Any = None) -> None:
        """Wait for a stream, or for every stream of a device (default: current)."""

    def time_call_samples(
        self, function: Callable[..., Any], arguments: Sequence[Any], count: int
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """``count`` calls of ``function(*arguments)``: host wall time and
        device event span of each, in microseconds."""

    def time_isolated_samples(
        self,
        compiled_kernel: Any,
        graph_inputs: Sequence[Any],
        count: int,
        epoch_stride: int,
        reset_state: Callable[[], None] | None,
    ) -> tuple[float, ...]:
        """``count`` device-timed launches of ``compiled_kernel`` alone on
        ``graph_inputs`` (in graph input order), in microseconds per launch;
        ``reset_state`` restores stateful inputs before each sample."""

    # -- device graphs --------------------------------------------------------
    def wrap_cudagraphs(
        self,
        forward: Callable[..., Any],
        inner_compiled: Callable[..., Any],
        dynamo_graph: Any,
        original_context: Any,
        original_inputs: Sequence[Any],
        compiled_kernel: Any,
    ) -> Callable[..., Any]:
        """``forward`` replayed through PyTorch's graph trees, Inductor's
        replay path; ``forward`` itself when the plan cannot be captured."""

    def graphed(self, function: Callable[..., Any], *args: Any, warmup: int = 2) -> GraphedCall:
        """Capture one call of a compiled ``function`` in a device graph."""

    # -- calibration ----------------------------------------------------------
    def device_fingerprint(self, device: Any = None) -> Any:
        """A ``machine.DeviceFingerprint`` of the current device."""

    def calibrate(self, fingerprint: Any, *, repeats: int = 3) -> Any:
        """A measured ``machine.MachineModel`` of the current device."""
