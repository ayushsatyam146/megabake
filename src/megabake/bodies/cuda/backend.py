"""The CUDA target backend (``bodies.backend.TargetBackend``): NVIDIA GPUs
from Ampere to Blackwell through the CUDA driver API and the CUTLASS CuTe
DSL. Codegen is ``codegen.py``, the per-call state ``session.py``, device
primitives ``runtime_ops.py`` and calibration ``calibration.py``."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ...diagnostics import CompilerDiagnostic, CompilerError
from ..backend import KernelResources, UnsupportedTarget
from ..interface import TargetFacts

# Compute capabilities with generated CuTe kernels, and the target
# architecture each compiles for (sm90 takes Hopper's arch-specific features).
SUPPORTED_ARCHITECTURES = {
    "sm80": "sm80",
    "sm86": "sm86",
    "sm89": "sm89",
    "sm90": "sm90a",
    "sm90a": "sm90a",
    "sm100": "sm100",
    "sm103": "sm103",
    "sm120": "sm120",
    "sm121": "sm121",
}


def target_architecture_override() -> str | None:
    """MEGABAKE_TARGET_ARCH=sm80 (or sm86, sm89, ...): plan and generate for
    that architecture's mechanisms on a newer device, whose CUDA cores run its
    instructions too (a test hook: Ampere plans on an H200). The device's SM
    count and shared memory still apply."""
    value = os.environ.get("MEGABAKE_TARGET_ARCH")
    return value or None


def target_facts_for(
    architecture: str,
    *,
    threads_per_warp: int = 32,
    max_threads_per_cta: int = 1024,
    max_shared_memory_per_cta: int = 232448,
    multiprocessor_count: int = 132,
) -> TargetFacts:
    """The ``TargetFacts`` of a compute capability (``sm<major><minor>``):
    its CuTe target architecture and the mechanisms its bodies may use."""
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise UnsupportedTarget(
            "generated CuTe kernels require Ampere SM80/86, Ada SM89, Hopper SM90 or "
            f"Blackwell SM100/103/120/121; found {architecture}"
        )
    target = SUPPORTED_ARCHITECTURES[architecture]
    number = int(target.removeprefix("sm").removesuffix("a"))
    return TargetFacts(
        architecture=target,
        threads_per_warp=threads_per_warp,
        max_threads_per_cta=max_threads_per_cta,
        max_shared_memory_per_cta=max_shared_memory_per_cta,
        max_registers_per_thread=255,
        multiprocessor_count=multiprocessor_count,
        supports_tma=number >= 90,
        supports_wgmma=target == "sm90a",
        supports_cp_async=number >= 80,
        supports_warp_mma=number >= 80,
        supports_tcgen05=target in {"sm100", "sm103"},
    )


class CudaTargetBackend:
    name = "cuda"
    device_types = frozenset({"cuda"})
    architectures = frozenset(SUPPORTED_ARCHITECTURES.values())

    # -- discovery ------------------------------------------------------------

    def can_auto_compile(self, example_inputs: Sequence[Any]) -> bool:
        from .doctor import SUPPORTED_CAPABILITIES

        tensors = [value for value in example_inputs if isinstance(value, torch.Tensor)]
        if not tensors or any(tensor.device.type != "cuda" for tensor in tensors):
            return False
        try:
            capability = torch.cuda.get_device_capability(tensors[0].device)
        except Exception:  # noqa: BLE001  # Preserve the diagnostic/fallback boundary for arbitrary backend failures.
            return False
        return capability in SUPPORTED_CAPABILITIES

    def input_device(self, example_inputs: Sequence[Any]) -> torch.device:
        devices = {value.device for value in example_inputs if isinstance(value, torch.Tensor)}
        if not devices or any(device.type != "cuda" for device in devices):
            raise UnsupportedTarget("all captured tensor inputs must be CUDA tensors")
        if len(devices) != 1:
            raise UnsupportedTarget(f"captured inputs span multiple devices: {devices}")
        return next(iter(devices))

    def probe_target(self, device: torch.device) -> TargetFacts:
        if device.type != "cuda":
            raise UnsupportedTarget("MegaBake generated kernels require CUDA")
        properties = torch.cuda.get_device_properties(device)
        architecture = f"sm{properties.major}{properties.minor}"
        override = target_architecture_override()
        if override is not None:
            architecture = override
        if architecture not in SUPPORTED_ARCHITECTURES:
            return target_facts_for(architecture)  # raises UnsupportedTarget
        return target_facts_for(
            architecture,
            threads_per_warp=properties.warp_size,
            max_threads_per_cta=properties.max_threads_per_block,
            max_shared_memory_per_cta=properties.shared_memory_per_block_optin,
            multiprocessor_count=properties.multi_processor_count,
        )

    def target_facts_for(self, architecture: str, **facts: Any) -> TargetFacts:
        return target_facts_for(architecture, **facts)

    def supports_norm_absorption(self, target: TargetFacts | None = None) -> bool:
        from ..catalog import supports_norm_absorption

        return supports_norm_absorption(target)

    def inplace_residual_accumulation(self, target: TargetFacts | None = None) -> bool:
        """Whether every contraction body accumulates a pure residual add into
        the residual's storage (``MEGABAKE_ADD_RESIDUAL``, on with
        ``MEGABAKE_QUACK_GEMM``)."""
        from .sm90.gemm import add_residual_enabled

        return add_residual_enabled()

    def cache_key_data(self, target: TargetFacts | None = None) -> Mapping[str, Any]:
        """Generation-time knobs of the CUDA bodies and codegen, and the
        CUTLASS version, that change a kernel beyond its plan."""
        from .platform import cutlass
        from .runtime_ops import WEIGHT_STREAM_STAGES, producer_ring_pages, producer_warp_enabled

        environ = os.environ
        quack = environ.get("MEGABAKE_QUACK_GEMM", "0")
        return {
            "cutlass": str(getattr(cutlass, "__version__", "unknown")),
            "weight_stream_stages": WEIGHT_STREAM_STAGES,
            "producer_warp": producer_warp_enabled(),
            # quack GEMM bodies (sm90/quack_gemm.py) and their shell knobs.
            "quack_gemm": (
                quack,
                environ.get("MEGABAKE_QUACK_SHARED_BYTES"),
                environ.get("MEGABAKE_QUACK_PRODUCER", "1"),
                environ.get("MEGABAKE_QUACK_PREFETCH", "1"),
                environ.get("MEGABAKE_QUACK_PREFETCH_ROW_BYTES", "512"),
                environ.get("MEGABAKE_QUACK_SPLIT_K", "1"),
                environ.get("MEGABAKE_STRIDED_PHASES", "1" if quack == "1" else "0"),
                environ.get("MEGABAKE_ADD_RESIDUAL", "1" if quack == "1" else "0"),
            ),
            # The ring with split-K and wide token tiles changes splits and the producer.
            "ring_split": environ.get("MEGABAKE_RING_SPLIT", "1"),
            # The spread split-K fixup changes every split GEMM's kernel.
            "split_spread": environ.get("MEGABAKE_SPLIT_SPREAD", "1"),
            # Sibling GEMMs (q, k, v) split jointly to share one wave.
            "sibling_splits": environ.get("MEGABAKE_SIBLING_SPLITS", "auto"),
            # Decode attention's load parallelism knobs change its body.
            "attention_loads": (
                environ.get("MEGABAKE_FLASH_STAGES"),
                environ.get("MEGABAKE_FLASH_TILE_N"),
                environ.get("MEGABAKE_ATTENTION_SCORE_UNROLL"),
                environ.get("MEGABAKE_ATTENTION_VALUE_VECTOR"),
                environ.get("MEGABAKE_ATTENTION_VALUE_UNROLL"),
                environ.get("MEGABAKE_ATTENTION_STAGED"),
                environ.get("MEGABAKE_ATTENTION_STAGES"),
                environ.get("MEGABAKE_ATTENTION_MAX_CHUNKS"),
                environ.get("MEGABAKE_ATTENTION_FORCE_CHUNKS"),
            ),
            "ring_pages": producer_ring_pages(),
            "stall_inject_ring": environ.get("MEGABAKE_STALL_INJECT_RING"),
            # Folded norms change the schedule and every GEMM epilogue.
            "norm_fold": environ.get("MEGABAKE_NORM_FOLD", "0"),
            # Interval-wide GEMV rows change the q, k and v bodies.
            "gemv_interval_rows": environ.get("MEGABAKE_GEMV_INTERVAL_ROWS", "1"),
            # Forced split-K changes the selected GEMM bodies.
            "split_k_force": environ.get("MEGABAKE_SPLIT_K_FORCE"),
            # CTA balancing changes every phase's rotation.
            "balance_ctas": environ.get("MEGABAKE_BALANCE_CTAS", "0"),
            # GEMV bodies change the selected bodies of narrow decode GEMMs.
            "gemv": (
                environ.get("MEGABAKE_GEMV", "1"),
                environ.get("MEGABAKE_GEMV_MIN_ROWS"),
                environ.get("MEGABAKE_GEMV_MAX_ROWS"),
            ),
        }

    def doctor_checks(self, required: str) -> list[Any]:
        from .doctor import run_checks

        return run_checks(required)

    # -- code generation and compilation -------------------------------------

    def emit(
        self,
        plan: Any,
        output_dir: Path | str | None,
        *,
        event_schedule: Any | None = None,
        table: bool = False,
    ) -> Any:
        from .codegen import emit_cute

        return emit_cute(plan, output_dir, event_schedule=event_schedule, table=table)

    def max_active_clusters(self, generated: Any) -> Any | None:
        from .session import _max_active_clusters

        return _max_active_clusters(generated)

    def create_session(
        self,
        plan: Any,
        generated: Any,
        input_tensors: Mapping[str, Any],
        *,
        max_active_clusters: Any = None,
        ready: Any = None,
        work_iterators: Mapping[str, Any] | None = None,
    ) -> Any:
        from .session import CudaRuntimeSession

        return CudaRuntimeSession.create(
            plan,
            generated,
            input_tensors,
            max_active_clusters=max_active_clusters,
            ready=ready,
            work_iterators=work_iterators,
        )

    def compile_module(self, module: Any, generated: Any, session: Any) -> Any:
        """``cute.compile`` the generated ``launch``; with a producer warp
        every CTA-wide barrier spans the body threads only."""
        from .platform import cute
        from .runtime_ops import consumer_cta_sync

        with (
            consumer_cta_sync(generated.launch.threads_per_block)
            if generated.launch.producer_warp
            else contextlib.nullcontext()
        ):
            return cute.compile(module.launch, *session.compile_arguments)

    def query_resources(self, compiled: Any, threads: int, dynamic_shared_bytes: int) -> KernelResources:
        from .platform import cuda

        kernel_names = tuple(compiled.kernel_info)
        if len(kernel_names) != 1:
            raise CompilerError(
                CompilerDiagnostic(
                    "resource-query",
                    f"expected one complete kernel, found {len(kernel_names)}",
                    requirement="one enclosing workload kernel",
                )
            )
        kernel_name = kernel_names[0]
        status, kernel = cuda.cuLibraryGetKernel(
            cuda.CUlibrary(int(compiled.library)), kernel_name.encode()
        )
        if int(status) != 0:
            raise CompilerError(
                CompilerDiagnostic(
                    "resource-query",
                    f"failed to open compiled kernel {kernel_name}: {status}",
                    requirement="compiled CUDA kernel",
                )
            )
        attributes = {
            "registers": cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS,
            "static_shared": cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
            "local": cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        }
        values = {}
        for label, attribute in attributes.items():
            status, value = cuda.cuKernelGetAttribute(attribute, kernel, 0)
            if int(status) != 0:
                raise CompilerError(
                    CompilerDiagnostic(
                        "resource-query",
                        f"failed to query {label}: {status}",
                        requirement="compiled resource attributes",
                    )
                )
            values[label] = int(value)
        status, function = cuda.cuKernelGetFunction(kernel)
        if int(status) != 0:
            raise CompilerError(
                CompilerDiagnostic(
                    "resource-query",
                    f"failed to get kernel function: {status}",
                    requirement="CUDA function handle",
                )
            )
        status, active_blocks = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            function, threads, dynamic_shared_bytes
        )
        if int(status) != 0:
            raise CompilerError(
                CompilerDiagnostic(
                    "resource-query",
                    f"failed to query occupancy: {status}",
                    requirement="compiled active-block limit",
                )
            )
        return KernelResources(
            kernel_name=kernel_name,
            registers_per_thread=values["registers"],
            static_shared_memory_bytes=values["static_shared"],
            local_memory_bytes=values["local"],
            active_blocks_per_worker=int(active_blocks),
            code_bytes=_compiled_code_bytes(compiled),
        )

    # -- execution ------------------------------------------------------------

    def verify_runtime_device(self, plan: Any) -> int:
        from ...runtime import InvalidRuntime
        from .runtime_ops import architecture_number, cooperative_launch_supported

        target = plan.target
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        planned = architecture_number(plan.launch.architecture)
        current = architecture_number(f"sm{properties.major}{properties.minor}")
        # MEGABAKE_TARGET_ARCH plans for an older target on a newer device.
        older_target = bool(os.environ.get("MEGABAKE_TARGET_ARCH")) and int(planned) <= int(current)
        if planned != current and not older_target:
            raise InvalidRuntime(
                f"plan architecture {plan.launch.architecture} does not match the current device"
            )
        if properties.multi_processor_count != target.multiprocessor_count:
            raise InvalidRuntime("plan multiprocessor count does not match the current device")
        if not cooperative_launch_supported():
            raise InvalidRuntime("the current device does not support cooperative launch")
        if plan.launch.max_active_blocks_per_sm is None:
            raise InvalidRuntime("plan has no compiled active-block capacity")
        return plan.launch.max_active_blocks_per_sm * properties.multi_processor_count

    def is_stream_capturing(self, stream: Any) -> bool:
        from .runtime_ops import stream_is_capturing

        return stream_is_capturing(stream)

    def native_stream(self, stream: Any) -> Any:
        from .platform import cuda

        return cuda.CUstream(stream.cuda_stream)

    # -- calibration ------------------------------------------------------------

    def device_fingerprint(self, device: Any = None) -> Any:
        from .calibration import device_fingerprint

        return device_fingerprint(device)

    def calibrate(self, fingerprint: Any, *, repeats: int = 3) -> Any:
        from .calibration import calibrate

        return calibrate(fingerprint, repeats=repeats)


def _compiled_code_bytes(compiled: Any) -> int:
    dump_to_object = getattr(compiled, "dump_to_object", None)
    if callable(dump_to_object):
        return len(dump_to_object("megabake_kernel"))
    cubin = getattr(compiled, "__cubin__", None)
    if isinstance(cubin, bytes):
        return len(cubin)
    if cubin is None:
        return 0
    cubin_path = Path(str(cubin))
    if cubin_path.is_file():
        return cubin_path.stat().st_size
    return len(str(cubin).encode("utf-8"))


BACKEND = CudaTargetBackend()
