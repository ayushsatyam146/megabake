"""The CUDA target backend (``backends.base.TargetBackend``): NVIDIA GPUs
from Ampere to Blackwell through the CUDA driver API and the CUTLASS CuTe DSL.

All CUDA-specific hardware knowledge—compute capability probing, DeviceTree /
MachineModel calibration, cost modeling, Hopper autotuning, CUDA body ranking,
Flex BlockMask pruning, CuTe codegen, persistent runtime sessions, and direct-
ring CUDAGraph replay—is isolated behind ``CudaTargetBackend``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ...diagnostics import CompilerDiagnostic, CompilerError
from ..base import BaseTargetBackend, KernelResources, UnsupportedTarget
from ..interface import (
    BodyConfig,
    BodyProvider,
    SelectionPolicy,
)
from .bodies import sm80, sm90, sm100
from .bodies.generic import GenericBodyProvider
from .bodies.tile_block import TileBlockBodyProvider
from .config import (
    autotune_override,
    cuda_cache_key_data,
    plan_with_tree,
    target_architecture_override,
)
from .interface import (
    BodyCodegenHooks,
    FlashDecodeAdapter,
    Generation,
    TableGemmAdapter,
    TargetFacts,
)

SUPPORTED_ARCHITECTURES: dict[str, str] = {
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

GENERIC: tuple[BodyProvider, ...] = (GenericBodyProvider(), TileBlockBodyProvider())
GENERATIONS: tuple[Generation, ...] = (sm80.GENERATION, sm90.GENERATION, sm100.GENERATION)

# CUDA kernel parameters are capped at 32 KiB; graphs whose parameters exceed
# this threshold are full-model table launches eligible for Hopper autotuning.
_TABLE_LAUNCH_PARAMETER_BYTES = 24_000

# Leading rank of a contraction body without an explicit selection preference;
# negative ``BodyConfig.selection_preference`` moves preferred decode bodies ahead.
_DEFAULT_CONTRACTION_PREFERENCE_RANK = 2


def target_facts_for(
    architecture: str,
    *,
    threads_per_warp: int = 32,
    max_threads_per_cta: int = 1024,
    max_shared_memory_per_cta: int | None = None,
    multiprocessor_count: int | None = None,
) -> TargetFacts:
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise UnsupportedTarget(
            "generated CuTe kernels require Ampere SM80/86, Ada SM89, Hopper SM90 or "
            f"Blackwell SM100/103/120/121; found {architecture}"
        )
    target = SUPPORTED_ARCHITECTURES[architecture]
    if max_shared_memory_per_cta is None or multiprocessor_count is None:
        from .hardware.device import spec_for_architecture

        spec = spec_for_architecture(target)
        if multiprocessor_count is None:
            multiprocessor_count = spec.workers
        if max_shared_memory_per_cta is None:
            max_shared_memory_per_cta = int(spec.leaf.capacity_bytes)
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


def _body_cost(config: BodyConfig) -> tuple[int, int]:
    base_cost = (
        config.participants.participating_threads * config.participants.private_state_per_thread
        + config.scratch.size_bytes
    )
    saved_bytes = config.evidence.measurements.get("fusion_saved_bytes", 0)
    return (
        max(0, base_cost - saved_bytes) if isinstance(saved_bytes, int) else base_cost,
        -len(config.evidence.measurements),
    )


def _attention_axis_len(load: Any, axis_name: str, fallback_index: int) -> int:
    if load is None or load.source_shape is None:
        return 0
    for idx, axis in enumerate(load.axes):
        if axis == axis_name and idx < len(load.source_shape):
            return int(load.source_shape[idx])
    return int(load.source_shape[fallback_index]) if fallback_index < len(load.source_shape) else 0


def prune_unread_flex_block_mask(graph_module: Any) -> None:
    """Detach sparse Triton BlockMask indices from ``flex_attention`` calls on CUDA.

    CUDA's flex decode/prefill bodies evaluate ``mask_mod`` directly via scalar
    bounds rather than Triton block-sparse index tables, so detaching the unused
    ``create_block_mask`` subgraph avoids unlowered ``aten.sort``/``index_put_``
    ops. Targets such as TPU SplashAttention keep BlockMask intact.
    """
    flex = getattr(getattr(torch.ops, "higher_order", None), "flex_attention", None)
    if flex is None:
        return
    graph = graph_module.graph
    detached: list[torch.fx.Node] = []
    for node in graph.nodes:
        if node.op != "call_function" or node.target is not flex or len(node.args) < 5:
            continue
        block_mask = node.args[4]
        if not isinstance(block_mask, (tuple, list)) or len(block_mask) < 6:
            continue
        sparse = range(2, len(block_mask) - 3)
        detached.extend(block_mask[i] for i in sparse if isinstance(block_mask[i], torch.fx.Node))
        node.args = (
            *node.args[:4],
            tuple(None if i in sparse else entry for i, entry in enumerate(block_mask)),
            *node.args[5:],
        )
    if not detached:
        return

    def _mutated_arguments(node: torch.fx.Node) -> list[torch.fx.Node]:
        schema = getattr(node.target, "_schema", None)
        if node.op != "call_function" or schema is None or not schema.is_mutable:
            return []
        mutated = []
        for index, arg in enumerate(schema.arguments):
            if arg.alias_info is None or not arg.alias_info.is_write:
                continue
            value = node.args[index] if index < len(node.args) else node.kwargs.get(arg.name)
            if isinstance(value, torch.fx.Node):
                mutated.append(value)
        return mutated

    candidates: set[torch.fx.Node] = set()
    pending = list(detached)
    while pending:
        node = pending.pop()
        if node in candidates or node.op in {"placeholder", "output"}:
            continue
        candidates.add(node)
        pending.extend(node.all_input_nodes)
        pending.extend(user for user in node.users if node in _mutated_arguments(user))
    live: set[torch.fx.Node] = set()
    changed = True
    while changed:
        changed = False
        for node in candidates - live:
            outside_reader = any(user not in candidates or user in live for user in node.users)
            mutated = _mutated_arguments(node)
            needed_mutation = any(arg not in candidates or arg in live for arg in mutated)
            if outside_reader or needed_mutation:
                live.add(node)
                changed = True
    order = {node: index for index, node in enumerate(graph.nodes)}
    for node in sorted(candidates - live, key=order.__getitem__, reverse=True):
        graph.erase_node(node)
    graph.lint()


class CudaTargetBackend(BaseTargetBackend):
    name = "cuda"
    device_types = frozenset({"cuda"})
    architectures = frozenset(SUPPORTED_ARCHITECTURES.values())

    # -- discovery & environment ---------------------------------------------

    def can_auto_compile(self, example_inputs: Sequence[Any]) -> bool:
        from .doctor import SUPPORTED_CAPABILITIES

        tensors = [value for value in example_inputs if isinstance(value, torch.Tensor)]
        if not tensors or any(tensor.device.type != "cuda" for tensor in tensors):
            return False
        try:
            capability = torch.cuda.get_device_capability(tensors[0].device)
        except Exception:  # noqa: BLE001
            return False
        return capability in SUPPORTED_CAPABILITIES

    def input_device(self, example_inputs: Sequence[Any]) -> torch.device:
        devices = {value.device for value in example_inputs if isinstance(value, torch.Tensor)}
        if not devices or any(device.type != "cuda" for device in devices):
            raise UnsupportedTarget("all captured tensor inputs must be CUDA tensors")
        if len(devices) != 1:
            raise UnsupportedTarget(f"captured inputs span multiple devices: {devices}")
        return next(iter(devices))

    def default_device_name(self) -> str | None:
        return "cuda" if torch.cuda.is_available() else None

    def probe_target(self, device: torch.device) -> TargetFacts:
        if device.type != "cuda":
            raise UnsupportedTarget("MegaBake CUDA kernels require CUDA")
        properties = torch.cuda.get_device_properties(device)
        architecture = f"sm{properties.major}{properties.minor}"
        override = target_architecture_override()
        if override is not None:
            architecture = override
        if architecture not in SUPPORTED_ARCHITECTURES:
            return target_facts_for(architecture)
        return target_facts_for(
            architecture,
            threads_per_warp=properties.warp_size,
            max_threads_per_cta=properties.max_threads_per_block,
            max_shared_memory_per_cta=properties.shared_memory_per_block_optin,
            multiprocessor_count=properties.multi_processor_count,
        )

    def target_facts_for(self, architecture: str, **facts: Any) -> TargetFacts:
        return target_facts_for(architecture, **facts)

    def cache_key_data(self, target: TargetFacts | None = None) -> Mapping[str, Any]:
        return cuda_cache_key_data(target)

    def doctor_checks(self, required: str) -> list[Any]:
        from .doctor import run_checks

        return run_checks(required)

    # -- frontend FX hooks ---------------------------------------------------

    def fx_device_context(self, graph: Any) -> Any:
        from torch._inductor.compile_fx import get_cuda_device_context

        return get_cuda_device_context(graph)

    def prepare_fx_graph(self, graph_module: Any, example_inputs: Sequence[Any]) -> None:
        del example_inputs
        prune_unread_flex_block_mask(graph_module)

    def parse_compile_options(self, options: Mapping[str, Any] | None) -> Mapping[str, Any]:
        """Translate CUDA/Inductor compile presets (``mode='max-autotune'``,
        ``triton.cudagraphs``, ``max_autotune``) into target-neutral options."""
        if not options:
            return {}
        parsed = dict(options)
        raw_mode = parsed.get("mode")
        if raw_mode == "max-autotune":
            parsed.pop("mode", None)
            parsed.setdefault("capture_graph", True)
            parsed.setdefault("autotune", True)
        elif raw_mode == "max-autotune-no-cudagraphs":
            parsed.pop("mode", None)
            parsed.setdefault("autotune", True)
        elif raw_mode == "reduce-overhead":
            parsed.pop("mode", None)
            parsed.setdefault("capture_graph", True)

        if parsed.pop("triton.cudagraphs", False) or parsed.pop("cudagraphs", False):
            parsed.setdefault("capture_graph", True)
        if parsed.pop("max_autotune", False) or parsed.pop("coordinate_descent_tuning", False):
            parsed.setdefault("autotune", True)
        return parsed

    # -- providers, adapters, ranking & autotuning ---------------------------

    def _generation(self, target: TargetFacts) -> Generation | None:
        return next(
            (candidate for candidate in GENERATIONS if target.architecture in candidate.architectures),
            None,
        )

    def providers(self, target: TargetFacts) -> tuple[BodyProvider, ...]:
        found = self._generation(target)
        return GENERIC + (found.providers if found is not None else ())

    def provider_by_name(self, name: str) -> BodyProvider | None:
        for candidate in GENERIC + tuple(
            item for found in GENERATIONS for item in found.providers
        ):
            if candidate.provider_name == name:
                return candidate
        return None

    def table_gemm_adapter(self, provider_name: str) -> TableGemmAdapter | None:
        for generation in GENERATIONS:
            adapter = generation.table_gemm_adapter(provider_name)
            if adapter is not None:
                return adapter
        return None

    def is_table_gemm(self, provider_name: str) -> bool:
        return self.table_gemm_adapter(provider_name) is not None

    def flash_adapter(self, provider_name: str) -> FlashDecodeAdapter | None:
        for generation in GENERATIONS:
            adapter = generation.flash_adapter(provider_name)
            if adapter is not None:
                return adapter
        return None

    def rank_body_config(
        self,
        program: Any,
        config: BodyConfig,
        target: Any,
        policy: SelectionPolicy,
    ) -> tuple[Any, ...]:
        """CUDA-specific body tie-breaking for attention and contractions/GEMMs."""
        del target
        family = getattr(program, "family", None)
        if family == "attention" and config.semantic.semantics is not None:
            semantics = config.semantic.semantics
            grouping = getattr(semantics, "grouping", None)
            if grouping is not None:
                loads = {load.id: load for load in program.loads}
                query_length = _attention_axis_len(semantics.q, "s", 1)
                kv_length = _attention_axis_len(loads.get("attention:k"), "k", 1)
                parallelism = grouping.batch * grouping.query_heads * query_length
                decode_work = query_length == 1 and kv_length > 0 and parallelism > 0
                mode_priority = 0 if (policy.mode == "decode") == decode_work else 1
                return (
                    config.selection_priority,
                    config.selection_preference,
                    mode_priority,
                    *_body_cost(config),
                    config.name,
                )

        store = getattr(program, "store", None)
        if family == "contraction" and store is not None and store.shape:
            if config.selection_priority:
                return (config.selection_priority, 0, 0, 0, 0, *_body_cost(config), config.name)
            small_m = store.shape[0] <= 16
            mode_priority = 0 if (policy.mode == "decode") == small_m else 1
            small_tile = config.tiles.worker_tile_shape[-1] <= 64
            return (
                _DEFAULT_CONTRACTION_PREFERENCE_RANK + config.selection_preference,
                0 if config.evidence.measured else 1,
                0 if config.tiles.accelerator_op_family else 1,
                0 if small_tile == small_m else 1,
                mode_priority,
                *_body_cost(config),
                config.name,
            )

        return (0 if config.evidence.measured else 1, *_body_cost(config), config.name)

    def launch_options(
        self,
        graph: Any,
        target: TargetFacts,
        table_launch: bool,
        device_profile: Any = None,
        *,
        kv_valid_length: int | None = None,
    ) -> Any:
        del kv_valid_length
        found = self._generation(target)
        if found is None or found.launch_options is None:
            return None
        return found.launch_options(graph, table_launch, device_profile)

    def autotune_options(
        self,
        graph: Any,
        target: TargetFacts,
        policy: SelectionPolicy,
        example_inputs: Sequence[Any] = (),
    ) -> tuple[Any, ...]:
        found = self._generation(target)
        if found is None or found.autotune_options is None:
            return ()
        return tuple(found.autotune_options(graph, target, policy, example_inputs))

    def describe_work(self, program: Any, config: BodyConfig, ctx: Any) -> Any:
        from .planning.costmodel import generic_work

        found = self.provider_by_name(config.provider)
        if found is not None and isinstance(found, BodyCodegenHooks):
            return found.describe_work(program, config, ctx)
        describe = getattr(found, "describe_work", None) if found is not None else None
        if callable(describe):
            return describe(program, config, ctx)
        return generic_work(
            ctx.region_id,
            ctx.tree,
            items=ctx.items,
            rounds=ctx.items,
            item_bytes=ctx.bytes_moved / ctx.items,
            every_worker=ctx.every_worker,
        )

    def device_profile(self, target: TargetFacts) -> Any:
        from .hardware.device import device_tree

        if not plan_with_tree():
            return None
        return device_tree(target)

    def should_autotune(
        self,
        graph: Any,
        target: TargetFacts,
        policy: SelectionPolicy,
        *,
        requested: bool | None = None,
    ) -> bool:
        del target
        has_measured_tree = policy.device is not None and getattr(policy.device, "measured", False)
        if requested is False:
            return False
        if requested is True:
            return bool(policy.table_launch and has_measured_tree)
        env_auto = autotune_override()
        if env_auto == "0":
            return False
        if env_auto == "1":
            return bool(policy.table_launch and has_measured_tree)
        is_full_model = policy.table_launch and (
            len(graph.ops) > 200
            or sum(
                24 + 16 * len(value.shape)
                for value in graph.values.values()
                if value.shape is not None
            )
            > _TABLE_LAUNCH_PARAMETER_BYTES
        )
        return bool(is_full_model and has_measured_tree)

    def planning_kv_length(
        self, capacity: int | None, observed_valid: int | None
    ) -> int | None:
        from .bodies.attention.common import planning_kv_length

        return planning_kv_length(capacity, observed_valid)

    def plan_target_execution(
        self,
        plan: Any,
        device_profile: Any = None,
        kv_valid_length: int | None = None,
    ) -> Any:
        from .planning.scheduler import plan_cuda_execution

        if device_profile is None:
            return plan_cuda_execution(plan)

        from .planning.costmodel import estimate, plan_intervals
        from .planning.mapping import KernelMapping

        mapping = KernelMapping(
            device=device_profile.name,
            kv_valid_length=kv_valid_length,
            profile=device_profile,
        )
        mapped = plan_cuda_execution(replace(plan, mapping=mapping), device_profile=device_profile)
        intervals = [
            planned.interval
            for planned in plan_intervals(mapped, device_profile, kv_valid_length)
        ]
        return replace(
            mapped,
            mapping=replace(mapping, estimate=estimate(intervals, device_profile)),
        )

    def projected_leaf_memory_bytes(self, plan_or_selection: Any) -> int:
        from .codegen.smem import projected_leaf_memory_bytes

        return projected_leaf_memory_bytes(plan_or_selection)

    def estimate_margin(self) -> float:
        from ...search import MARGIN

        return MARGIN

    # -- code generation, compilation & resources ----------------------------

    def emit(self, plan: Any, output_dir: Path | str | None) -> Any:
        from .codegen import emit_cute

        return emit_cute(plan, output_dir)

    def create_session(
        self,
        plan: Any,
        generated: Any,
        input_tensors: Mapping[str, Any],
        *,
        sync_state: Any = None,
    ) -> Any:
        from .runtime.session import CudaRuntimeSession

        return CudaRuntimeSession.create(
            plan,
            generated,
            input_tensors,
            sync_state=sync_state,
        )

    def compile_module(self, module: Any, generated: Any, session: Any) -> Any:
        del generated
        from .platform import cute

        return cute.compile(module.launch, *session.compile_arguments)

    def query_resources(
        self, compiled: Any, threads: int, dynamic_scratch_bytes: int, device: Any = None
    ) -> KernelResources:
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
        values: dict[str, int] = {}
        dev_idx = (
            device.index
            if isinstance(device, torch.device) and device.index is not None
            else (int(device) if isinstance(device, int) else torch.cuda.current_device())
        )
        for label, attribute in attributes.items():
            status, value = cuda.cuKernelGetAttribute(attribute, kernel, dev_idx)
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
            function, threads, dynamic_scratch_bytes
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
            private_state_per_thread=values["registers"],
            static_scratch_bytes=values["static_shared"],
            local_memory_bytes=values["local"],
            active_blocks_per_unit=int(active_blocks),
            max_cooperative_workers=int(active_blocks)
            * torch.cuda.get_device_properties(
                torch.cuda.current_device() if device is None else device
            ).multi_processor_count,
            code_bytes=_compiled_code_bytes(compiled),
        )

    # -- execution & timing --------------------------------------------------

    def make_sync_state(self, workers: int, device: Any) -> torch.Tensor:
        from .runtime.state import make_ready

        return make_ready(workers, device)

    def verify_runtime_device(self, plan: Any) -> int:
        from ...runtime import InvalidRuntime
        from .runtime.primitives import architecture_number, cooperative_launch_supported

        target = plan.target
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        planned = architecture_number(plan.launch.architecture)
        current = architecture_number(f"sm{properties.major}{properties.minor}")
        older_target = bool(target_architecture_override()) and int(planned) <= int(current)
        if planned != current and not older_target:
            raise InvalidRuntime(
                f"plan architecture {plan.launch.architecture} does not match the current device"
            )
        if properties.multi_processor_count != target.multiprocessor_count:
            raise InvalidRuntime("plan multiprocessor count does not match the current device")
        if not cooperative_launch_supported():
            raise InvalidRuntime("the current device does not support cooperative launch")
        if plan.launch.max_active_workers_per_unit is None:
            raise InvalidRuntime("plan has no compiled active-block capacity")
        return plan.launch.max_active_workers_per_unit * properties.multi_processor_count

    def is_stream_capturing(self, stream: Any) -> bool:
        from .runtime.primitives import stream_is_capturing

        return stream_is_capturing(stream)

    def native_stream(self, stream: Any) -> Any:
        from .platform import cuda

        return cuda.CUstream(stream.cuda_stream)

    def device_context(self, device: Any) -> Any:
        return torch.cuda.device(device)

    def current_stream(self, device: Any = None) -> torch.cuda.Stream:
        return torch.cuda.current_stream(device)

    def stream_context(self, stream: Any) -> Any:
        return torch.cuda.stream(stream)

    def synchronize(self, device_or_stream: Any = None) -> None:
        if hasattr(device_or_stream, "synchronize"):
            device_or_stream.synchronize()
        else:
            torch.cuda.synchronize(device_or_stream)

    def time_call_samples(
        self, function: Callable[..., Any], arguments: Sequence[Any], count: int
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

    def time_isolated_samples(
        self,
        compiled_kernel: Any,
        graph_inputs: Sequence[Any],
        count: int,
        reset_state: Callable[[], None] | None,
    ) -> tuple[float, ...]:
        from ...binding import _input_tensors
        from .runtime.state import DYNAMIC_ADDRESS_RING

        state = self.create_session(
            compiled_kernel.plan,
            compiled_kernel.generated,
            _input_tensors(compiled_kernel.plan.graph, graph_inputs),
            sync_state=None,
        )
        state.reset_sync_state()
        torch_stream = torch.cuda.current_stream()
        compiled = compiled_kernel.compiled

        def prepare() -> tuple[Any, ...]:
            return state.prepare_launch(compiled, torch_stream)

        def launch(token: tuple[Any, ...]) -> None:
            state.run_launch(compiled, token, torch_stream)

        samples: list[float] = []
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

    # -- graph replay / device capture ---------------------------------------

    def wrap_execution(
        self,
        forward: Callable[..., Any],
        inner_compiled: Callable[..., Any],
        dynamo_graph: Any,
        original_context: Any,
        original_inputs: Sequence[Any],
        compiled_kernel: Any,
    ) -> Callable[..., Any]:
        from .runtime.cudagraphs import wrap_direct_cudagraph

        return wrap_direct_cudagraph(
            forward, inner_compiled, dynamo_graph, original_context, original_inputs, compiled_kernel
        )

    # -- calibration ---------------------------------------------------------

    def device_fingerprint(self, device: Any = None) -> Any:
        from .hardware.calibration import device_fingerprint

        return device_fingerprint(device)

    def calibrate(self, fingerprint: Any, *, repeats: int = 3) -> Any:
        from .hardware.calibration import calibrate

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


def table_gemm_adapter(provider_name: str) -> TableGemmAdapter | None:
    return BACKEND.table_gemm_adapter(provider_name)


def is_table_gemm(provider_name: str) -> bool:
    return BACKEND.is_table_gemm(provider_name)


def flash_adapter(provider_name: str) -> FlashDecodeAdapter | None:
    return BACKEND.flash_adapter(provider_name)


__all__ = [
    "BACKEND",
    "GENERATIONS",
    "GENERIC",
    "SUPPORTED_ARCHITECTURES",
    "CudaTargetBackend",
    "flash_adapter",
    "is_table_gemm",
    "prune_unread_flex_block_mask",
    "table_gemm_adapter",
    "target_facts_for",
]
