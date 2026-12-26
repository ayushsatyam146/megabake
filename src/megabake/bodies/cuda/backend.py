"""The CUDA target backend (``bodies.backend.TargetBackend``): NVIDIA GPUs
from Ampere to Blackwell through the CUDA driver API and the CUTLASS CuTe DSL.

All CUDA-specific hardware knowledge—compute capability probing, DeviceTree /
MachineModel calibration, cost modeling, Hopper autotuning, G0/Quack/FlashDecode
body providers, Flex BlockMask pruning, CuTe codegen, persistent runtime
sessions, and CUDAGraph replay—is isolated behind ``CudaTargetBackend``.
"""

from __future__ import annotations

import contextlib
import inspect
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ...diagnostics import CompilerDiagnostic, CompilerError
from ..backend import KernelResources, UnsupportedTarget
from ..interface import (
    BodyConfig,
    BodyProvider,
    Generation,
    ScratchContract,
    SelectionPolicy,
    StagingContract,
    TargetFacts,
)
from . import sm80, sm90, sm100
from .generic import GenericBodyProvider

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

GENERIC: tuple[BodyProvider, ...] = (GenericBodyProvider(),)
GENERATIONS: tuple[Generation, ...] = (sm80.GENERATION, sm90.GENERATION, sm100.GENERATION)

# CUDA kernel parameters are capped at 32 KiB; graphs whose parameters exceed
# this threshold are full-model table launches eligible for Hopper autotuning.
_TABLE_LAUNCH_PARAMETER_BYTES = 24_000


def target_architecture_override() -> str | None:
    """MEGABAKE_TARGET_ARCH=sm80 (...): plan/emit for an older SM on a newer GPU."""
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


def kernel_staging_contract(plan: Any) -> StagingContract | None:
    """The staging contract of the plan's G0 producer ring, or None."""
    threads = plan.launch.threads_per_block
    contracts = [phase.body.staging for phase in plan.phases]
    if any(contract.blocks_producer_ring for contract in contracts):
        return None
    ring = [contract for contract in contracts if contract.supports_producer_ring]
    if not ring or len({contract.ring_group for contract in ring}) != 1:
        return None
    contract = ring[0]
    if threads % contract.body_thread_multiple or threads > contract.max_body_threads:
        return None
    return contract


def producer_possible(plan: Any) -> bool:
    return kernel_staging_contract(plan) is not None


def _pooled_bytes(bodies: Sequence[BodyConfig]) -> int | None:
    pools: dict[str, dict[tuple[Any, ...], ScratchContract]] = {}
    for body in bodies:
        scratch = body.scratch
        if not scratch.pool:
            continue
        variant = (
            body.provider,
            body.tiles.cta_shape[:2],
            body.tiles.cluster_shape[:2],
            scratch.size_bytes,
        )
        pools.setdefault(scratch.pool, {})[variant] = scratch
    if not pools:
        return None
    total = 0
    for variants in pools.values():
        sizes = [scratch.size_bytes for scratch in variants.values()]
        if all(scratch.pool_mode == "max" for scratch in variants.values()):
            total += max(sizes)
        else:
            total += sum(sizes)
    return total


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


class CudaTargetBackend:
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
        """All CUDA-specific toolchain versions and generation knobs that alter
        the emitted kernel beyond its plan."""
        from .platform import cutlass
        from .runtime import PHASE_TIMER_SLOTS, stall_inject_phase, stall_timeout_ns
        from .runtime_ops import producer_ring_pages, producer_warp_enabled
        from .sm90.quack_gemm import quack_gemm_enabled

        environ = os.environ
        quack_decode = quack_gemm_enabled("decode")
        quack_flag = environ.get("MEGABAKE_QUACK_GEMM", "1" if quack_decode else "0")
        return {
            "cutlass": str(getattr(cutlass, "__version__", "unknown")),
            "phase_timer_slots": PHASE_TIMER_SLOTS,
            "stall_timeout_ns": stall_timeout_ns(),
            "stall_inject": stall_inject_phase(),
            "producer_warp": producer_warp_enabled(),
            "quack_gemm": (
                quack_flag,
                environ.get("MEGABAKE_QUACK_SHARED_BYTES"),
                environ.get("MEGABAKE_QUACK_PRODUCER", "0"),
                environ.get("MEGABAKE_QUACK_PREFETCH", "auto"),
                environ.get("MEGABAKE_QUACK_PREFETCH_ROW_BYTES", "512"),
                environ.get("MEGABAKE_QUACK_SPLIT_K", "1"),
                environ.get("MEGABAKE_QUACK_STREAM_K", "1"),
                environ.get("MEGABAKE_QUACK_HYBRID_TAIL", "1"),
                environ.get("MEGABAKE_QUACK_GROUPED", "1"),
                environ.get("MEGABAKE_QUACK_PERSISTENT_MBAR", "1"),
                environ.get("MEGABAKE_STRIDED_PHASES", "1" if quack_flag == "1" else "0"),
                environ.get("MEGABAKE_ADD_RESIDUAL", "1" if quack_flag == "1" else "0"),
            ),
            "turnstiles": (
                environ.get("MEGABAKE_WR_TURNSTILE", "1"),
                environ.get("MEGABAKE_WR_TURNSTILE_MLP", "1"),
                environ.get("MEGABAKE_NORM_TURNSTILE"),
                environ.get("MEGABAKE_DISJOINT_NORM_TURNSTILE", "1"),
                environ.get("MEGABAKE_DISJOINT_NORM_MAX_ROWS", "1"),
                environ.get("MEGABAKE_BATCH_U1_PHASES", "1"),
                environ.get("MEGABAKE_COUNTED_BATCH", "1"),
                environ.get("MEGABAKE_COUNTED_GEMM", "1"),
                environ.get("MEGABAKE_COUNTED_GEMV", "1"),
            ),
            "ring_split": environ.get("MEGABAKE_RING_SPLIT", "1"),
            "split_spread": environ.get("MEGABAKE_SPLIT_SPREAD", "1"),
            "sibling_splits": environ.get("MEGABAKE_SIBLING_SPLITS", "auto"),
            "attention": (
                environ.get("MEGABAKE_FLASH_DECODE", "1"),
                environ.get("MEGABAKE_FLASH_SWAP_QK", "1"),
                environ.get("MEGABAKE_FLASH_PERSISTENT_MBAR", "1"),
                environ.get("MEGABAKE_FLASH_CACHE_DESC", "1"),
                environ.get("MEGABAKE_ATTN_FAST_SHORT", "1"),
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
            "warp_row": (
                environ.get("MEGABAKE_GEMV", "1"),
                environ.get("MEGABAKE_GEMV_PAIRED", "1"),
                environ.get("MEGABAKE_WARP_ROW_X_CHUNK"),
                environ.get("MEGABAKE_WARP_ROW_DIRECT_LDG", "1"),
                environ.get("MEGABAKE_WARP_ROW_MAX_SHARED_BYTES"),
                environ.get("MEGABAKE_WARP_ROW_MAX_ROWS"),
            ),
            "ring_pages": producer_ring_pages(),
            "stall_inject_ring": environ.get("MEGABAKE_STALL_INJECT_RING"),
            "split_k_force": environ.get("MEGABAKE_SPLIT_K_FORCE"),
        }

    def doctor_checks(self, required: str) -> list[Any]:
        from .doctor import run_checks

        return run_checks(required)

    # -- frontend FX hooks ---------------------------------------------------

    def fx_device_context(self, graph: Any) -> Any:
        from torch._inductor.compile_fx import get_cuda_device_context

        return get_cuda_device_context(graph)

    def prepare_fx_graph(self, graph_module: Any, example_inputs: Sequence[Any]) -> None:
        prune_unread_flex_block_mask(graph_module)

    # -- providers, costing & autotuning -------------------------------------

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

    def table_gemm(self, name: str):
        if name == sm100.table.PROVIDER_NAME:
            return sm100.table
        if name == sm90.quack_table.PROVIDER_NAME:
            return sm90.quack_table
        return None

    def is_table_gemm(self, name: str) -> bool:
        return name == sm90.G0RangeBodyProvider.provider_name or self.table_gemm(name) is not None

    def tuner_for_device(self):
        if not torch.cuda.is_available():
            raise RuntimeError("tuning requires a CUDA device")
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) == (9, 0):
            return sm90.autotune
        raise RuntimeError(f"no tuning provider for sm{major}{minor}")

    def launch_options(
        self,
        graph: Any,
        target: TargetFacts,
        table_launch: bool,
        device_profile: Any = None,
        *,
        kv_valid_length: int | None = None,
    ) -> Any:
        found = self._generation(target)
        if found is None or found.launch_options is None:
            return None
        if kv_valid_length is not None:
            sig = inspect.signature(found.launch_options)
            if "kv_valid_length" in sig.parameters:
                return found.launch_options(
                    graph, table_launch, device_profile, kv_valid_length=kv_valid_length
                )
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

    def option_variants(
        self, target: TargetFacts, options: Any, graph: Any, workers: int
    ) -> tuple[Any, ...]:
        found = self._generation(target)
        if found is None or found.option_variants is None:
            return ()
        return tuple(found.option_variants(options, graph, workers))

    def describe_work(self, program: Any, config: BodyConfig, ctx: Any) -> Any:
        from .costmodel import generic_work

        found = self.provider_by_name(config.provider)
        describe = getattr(found, "describe_work", None) if found is not None else None
        if describe is not None:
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
        from .device import device_tree
        from .runtime import plan_with_tree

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
        has_measured_tree = policy.device is not None and getattr(policy.device, "measured", False)
        if requested is False:
            return False
        if requested is True:
            return bool(policy.table_launch and has_measured_tree)
        env_auto = os.environ.get("MEGABAKE_AUTOTUNE")
        if env_auto == "0":
            return False
        if env_auto == "1":
            return bool(policy.table_launch and has_measured_tree)
        # Auto: trigger Hopper interval autotuning for full-model table launches.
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

    def map_plan(
        self, plan: Any, device_profile: Any, kv_valid_length: int | None = None
    ) -> Any:
        from .costmodel import estimate, plan_intervals
        from .mapping import KernelMapping, StagePlan
        from .staging import plan_staging

        staging = StagePlan(reason="the plan's GEMMs take no producer pages")
        ring = kernel_staging_contract(plan)
        if ring is not None:
            staged = [
                planned.interval
                for planned in plan_intervals(plan, device_profile, kv_valid_length, staged=True)
            ]
            staging = plan_staging(
                staged,
                device_profile,
                free_bytes=device_profile.leaf.capacity_bytes,
                page_bytes=ring.page_bytes,
                staged_bytes_per_page=ring.staged_bytes_per_page,
            )
        mapping = KernelMapping(
            staging=staging,
            device=device_profile.name,
            kv_valid_length=kv_valid_length,
            tree=device_profile,
        )
        mapped = replace(plan, mapping=mapping)
        intervals = [
            planned.interval for planned in plan_intervals(mapped, device_profile, kv_valid_length)
        ]
        return replace(mapped, mapping=replace(mapping, estimate=estimate(intervals, device_profile)))

    def update_emitted_plan(self, plan: Any, generated: Any) -> Any:
        from .costmodel import estimate, plan_intervals

        if plan.mapping is None:
            return plan
        producer = generated.launch.producer_warp
        ring_pages = generated.launch.ring_pages
        mapping = plan.mapping
        ring = kernel_staging_contract(plan) if producer else None
        staging = replace(
            mapping.staging,
            producer=producer,
            ring_pages=ring_pages,
            page_bytes=ring.page_bytes if ring is not None else 0,
        )
        mapped = replace(plan, mapping=replace(mapping, staging=staging))
        intervals = [
            planned.interval
            for planned in plan_intervals(mapped, mapping.tree, mapping.kv_valid_length)
        ]
        return replace(
            mapped,
            mapping=replace(mapped.mapping, estimate=estimate(intervals, mapping.tree)),
        )

    def projected_leaf_memory_bytes(self, plan: Any) -> int:
        pooled = _pooled_bytes([phase.body for phase in plan.phases])
        if pooled is None:
            return plan.launch.dynamic_shared_memory_bytes
        phase_sizes = {
            phase_layout.region_id: phase_layout.size_bytes
            for phase_layout in plan.storage.worker_scratch[0].phases
        }
        union_bytes = max(
            (
                phase_sizes.get(phase.region_id, 0)
                for phase in plan.phases
                if not phase.body.scratch.pool
            ),
            default=0,
        )
        if union_bytes > 40 * 1024 and all(
            b.scratch.pool_mode == "max" for b in (p.body for p in plan.phases) if b.scratch.pool
        ):
            # quack_sm90 unions _gemm_scratch with _WorkerScratch when intervals are disjoint.
            return max(pooled, union_bytes)
        return pooled + union_bytes

    def projected_selection_memory_bytes(self, selection: Any) -> int:
        pooled = _pooled_bytes([selected.body for selected in selection.selections])
        if pooled is None:
            return 0
        union_bytes = max(
            (
                selected.resources.shared_memory_bytes
                for selected in selection.selections
                if not selected.body.scratch.pool
            ),
            default=0,
        )
        if union_bytes > 40 * 1024 and all(
            b.scratch.pool_mode == "max"
            for b in (s.body for s in selection.selections)
            if b.scratch.pool
        ):
            return max(pooled, union_bytes)
        return pooled + union_bytes

    def estimate_margin(self) -> float:
        from .search import MARGIN

        return MARGIN

    # -- code generation and compilation -------------------------------------

    def emit(
        self,
        plan: Any,
        output_dir: Path | str | None,
        *,
        table: bool = True,
    ) -> Any:
        from .codegen import emit_cute

        return emit_cute(plan, output_dir, table=table)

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
    ) -> Any:
        from .session import CudaRuntimeSession

        return CudaRuntimeSession.create(
            plan,
            generated,
            input_tensors,
            max_active_clusters=max_active_clusters,
            ready=ready,
        )

    def compile_module(self, module: Any, generated: Any, session: Any) -> Any:
        from .platform import cute
        from .runtime_ops import consumer_cta_sync

        with (
            consumer_cta_sync(generated.launch.threads_per_block)
            if generated.launch.producer_warp
            else contextlib.nullcontext()
        ):
            return cute.compile(module.launch, *session.compile_arguments)

    def query_resources(
        self, compiled: Any, threads: int, dynamic_shared_bytes: int, device: Any = None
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
            max_cooperative_workers=int(active_blocks)
            * torch.cuda.get_device_properties(
                torch.cuda.current_device() if device is None else device
            ).multi_processor_count,
            code_bytes=_compiled_code_bytes(compiled),
        )

    # -- execution -----------------------------------------------------------

    def make_ready(self, workers: int, device: Any) -> torch.Tensor:
        from .runtime import make_ready

        return make_ready(workers, device)

    def verify_runtime_device(self, plan: Any) -> int:
        from ...runtime import InvalidRuntime
        from .runtime_ops import architecture_number, cooperative_launch_supported

        target = plan.target
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        planned = architecture_number(plan.launch.architecture)
        current = architecture_number(f"sm{properties.major}{properties.minor}")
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
        epoch_stride: int,
        reset_state: Callable[[], None] | None,
    ) -> tuple[float, ...]:
        from ...compiler import _input_tensors
        from .runtime import DYNAMIC_ADDRESS_RING

        state = self.create_session(
            compiled_kernel.plan,
            compiled_kernel.generated,
            _input_tensors(compiled_kernel.plan.graph, graph_inputs),
            max_active_clusters=compiled_kernel.max_active_clusters,
            ready=None,
        )
        state.reset_ready()
        torch_stream = torch.cuda.current_stream()
        compiled = compiled_kernel.compiled
        epoch = 0

        def prepare() -> tuple[Any, ...]:
            return state.prepare_launch(compiled, epoch, torch_stream)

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
        from .cudagraphs import wrap_cudagraph_trees

        return wrap_cudagraph_trees(
            forward, inner_compiled, dynamo_graph, original_context, original_inputs, compiled_kernel
        )

    wrap_cudagraphs = wrap_execution

    # -- calibration ---------------------------------------------------------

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
