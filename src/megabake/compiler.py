"""MegaBake v2 (TD-VM) compiler orchestration: FX Graph -> TPDG -> PSVM -> VMProgram -> Binary."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .bodies.catalog import backend_for_inputs
from .cache import VMProgramCache, make_vm_cache_key
from .device import DeviceTree, device_tree
from .diagnostics import CompilerDiagnostic, CompilerError
from .frontend import PreparedFX
from .graph import ComputeGraph, import_fx
from .lowering import canonicalize_semantics, semantic_coverage
from .packet_graph import TilePacketGraph, build_packet_graph
from .psvm import PSVMPlan, plan_psvm
from .regions import form_regions
from .vm_program import VMProgram, build_vm_program


@dataclass(frozen=True)
class CallableTrace:
    call_index: int
    kernel_us: float


@dataclass(frozen=True)
class CompiledVMKernel:
    vm_program: VMProgram
    emitted: Any
    device_name: str
    compile_us: float


def is_capturable_table_launch(compiled_kernel: Any) -> bool:
    """Whether ``compiled_kernel`` exposes a v1 CUDAGraph table-launch binding."""
    return False


def compile_vm_program(
    graph: ComputeGraph,
    tree: DeviceTree,
) -> VMProgram:
    """Pure, hardware-agnostic frontend-to-VMProgram compilation (works on CPU for any DeviceTree)."""
    cov = semantic_coverage(graph)
    if cov.get("unresolved", 0) > 0:
        unresolved_ops = [
            op for op in graph.ops.values() if op.tensor_program is None
        ]
        first = unresolved_ops[0] if unresolved_ops else None
        reason = first.attributes.get("lowering_error", "missing lowering rule") if first else "missing lowering rule"
        loc = first.source_location or "" if first else ""
        op_ids = tuple(op.id for op in unresolved_ops[:4])
        raise CompilerError(
            CompilerDiagnostic(
                "lowering",
                f"{reason} ({loc})".strip(),
                source_op_ids=op_ids,
            )
        )
    tpdg: TilePacketGraph = build_packet_graph(graph, tree)
    psvm: PSVMPlan = plan_psvm(tpdg, tree)
    return build_vm_program(tpdg, psvm, tree)


def compile_post_grad(
    prepared: PreparedFX,
    *,
    output_dir: Path | None = None,
    scheduler: str = "td_vm",
    cache: VMProgramCache | None = None,
) -> Callable[..., Any]:
    """Compile a ``PreparedFX`` graph into a single persistent TD-VM megakernel callable."""
    t0 = time.perf_counter()
    graph = form_regions(canonicalize_semantics(import_fx(prepared.graph, prepared.context)))

    backend = backend_for_inputs(prepared.example_inputs)
    device = backend.input_device(prepared.example_inputs)
    target = backend.probe_target(device)
    tree = device_tree(target)

    cache_key = make_vm_cache_key(
        prepared.context.prepared_graph_hash,
        tree.name,
        tree.workers,
        backend.cache_key_data(target),
    )
    if cache is not None:
        hit = cache.get(cache_key)
        if hit is not None:
            return hit

    vm = compile_vm_program(graph, tree)
    emitted, session = backend.compile_vm(vm, device=device, output_dir=output_dir)
    compile_us = (time.perf_counter() - t0) * 1e6

    compiled_record = CompiledVMKernel(
        vm_program=vm,
        emitted=emitted,
        device_name=tree.name,
        compile_us=compile_us,
    )
    traces: list[CallableTrace] = []
    input_ids = tuple(graph.inputs)
    output_ids = tuple(graph.outputs)

    # Precompute output specs and fast-path positional indices for zero-overhead dispatch.
    output_specs = []
    for vid in output_ids:
        val = graph.values[vid]
        dtype = getattr(torch, val.dtype.removeprefix("torch."), torch.bfloat16)
        output_specs.append((vid, tuple(int(d) for d in val.shape), dtype))

    # Double-buffered static output tensors avoid allocating 8 MB+ logits every call
    # while staying safe when callers hold the previous call's output tensor.
    static_out_ring = [
        tuple(torch.empty(shape, dtype=dtype, device=device) for _, shape, dtype in output_specs)
        for _ in range(2)
    ]
    call_idx = [0]
    has_fast_run = hasattr(session, "run_fast")

    def forward(*args: Any) -> Any:
        out_tuple = static_out_ring[call_idx[0] & 1]
        call_idx[0] += 1
        if has_fast_run:
            session.run_fast(args, out_tuple)
        else:
            input_map = {
                vid: arg for vid, arg in zip(input_ids, args, strict=False) if isinstance(arg, torch.Tensor)
            }
            out_map = {vid: t for (vid, _, _), t in zip(output_specs, out_tuple, strict=True)}
            session.run(input_map, out_map)
        traces.append(CallableTrace(len(traces), 0.0))
        return out_tuple

    forward.megabake_compiled = compiled_record
    forward.megabake_compile_us = compile_us
    forward.megabake_trace = traces

    if cache is not None:
        cache.put(cache_key, forward)
    return forward


def compile_inductor_fallback(prepared: PreparedFX, reason: str) -> Callable[..., Any]:
    """Delegate an unsupported graph cleanly to TorchInductor."""
    from torch._inductor.compile_fx import compile_fx

    inductor_fn = compile_fx(prepared.graph, list(prepared.example_inputs))
    launches = [0]

    def fallback_forward(*args: Any) -> Any:
        launches[0] += 1
        fallback_forward.megabake_launch_count = launches[0]
        prepared.context.requirements["fallback_launch_count"] = launches[0]
        return inductor_fn(*args)

    fallback_forward.megabake_execution = "inductor_fallback"
    fallback_forward.megabake_fallback_reason = reason
    fallback_forward.megabake_launch_count = 0
    prepared.context.requirements["execution"] = "inductor_fallback"
    prepared.context.requirements["fallback_launch_count"] = 0
    return fallback_forward
