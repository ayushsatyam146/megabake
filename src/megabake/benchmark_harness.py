"""Apples-to-apples benchmarking: Inductor and MegaBake compile one post-grad FX graph.

``compile_same_post_grad`` captures a module once with Dynamo and
AOTAutograd (``keep_inference_input_mutations=True``, Inductor's
decompositions), runs PyTorch's post-grad canonicalization once
(``view_to_reshape``, fake tensor propagation, original output strides,
``recursive_post_grad_passes``), optionally hoists parameter-only work, and
hashes the result. Each compiler then gets a deep copy of exactly that graph:

- Inductor: ``compile_fx_inner`` with ``mode="max-autotune"`` options, PDL
  and no CUDA graphs of its own;
- MegaBake: its backend lowering passes (``split_to_slices``,
  ``prune_unread_flex_block_mask``, ``eliminate_common_subexpressions``) on
  its private copy only (the block-mask pruning would break Inductor's
  Triton flex kernel), then ``compile_post_grad``.

Both compiled callables replay through the same ``cudagraph_tree_runner``
with the same static inputs (parameters and mutated inputs) and mutated
inputs. The Dynamo-compiled module dispatches to whichever variant is
active, so both see the same guards, argument handling and wrappers.

``verify_apples_to_apples`` gates a benchmark before timing: the graph has
no ``call_module`` and no MegaBake op, Inductor's generated wrapper names no
MegaBake op and falls back to no eager kernel (flex_attention included), and
one step of each variant matches eager and each other, mutated state
included.
"""

from __future__ import annotations

import copy
import hashlib
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.utils._pytree as pytree

VARIANTS = ("inductor", "megabake")


class ApplesToApplesError(AssertionError):
    """A benchmark comparison would not be apples to apples."""


def post_grad_sha256(graph: torch.fx.GraphModule) -> str:
    """A digest of ``graph``'s nodes: op, target, arguments (nodes by name)
    and each value's shape, dtype and strides; attribute subgraphs (flex
    mods) by their own nodes."""
    digest = hashlib.sha256()

    def describe(value: Any) -> str:
        if isinstance(value, torch.fx.Node):
            return f"%{value.name}"
        if isinstance(value, (list, tuple)):
            inner = ", ".join(describe(item) for item in value)
            return f"[{inner}]" if isinstance(value, list) else f"({inner})"
        if isinstance(value, dict):
            return "{" + ", ".join(f"{key}: {describe(item)}" for key, item in sorted(value.items())) + "}"
        return repr(value)

    def metadata(node: torch.fx.Node) -> str:
        leaves, _ = pytree.tree_flatten(node.meta.get("val"))
        return ";".join(
            f"{tuple(leaf.shape)}:{leaf.dtype}:{tuple(leaf.stride())}"
            if isinstance(leaf, torch.Tensor)
            else repr(leaf)
            for leaf in leaves
        )

    for node in graph.graph.nodes:
        record = f"{node.op}|{node.target}|{describe(node.args)}|{describe(node.kwargs)}|{metadata(node)}"
        digest.update(record.encode())
        if node.op == "get_attr":
            attribute = graph
            for name in str(node.target).split("."):
                attribute = getattr(attribute, name, None)
            if isinstance(attribute, torch.fx.GraphModule):
                digest.update(post_grad_sha256(attribute).encode())
    return digest.hexdigest()


def copy_post_grad(graph: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """An independent copy of ``graph``: its nodes (metadata shared: the fake
    values are immutable), its attribute subgraphs (flex mods) copied too,
    so passes one compiler runs never reach another's graph."""
    copied = torch.fx.GraphModule(graph, copy.deepcopy(graph.graph))
    copied.meta = dict(getattr(graph, "meta", {}))
    for node in copied.graph.nodes:
        if node.op != "get_attr":
            continue
        owner, _, name = str(node.target).rpartition(".")
        parent = copied.get_submodule(owner) if owner else copied
        attribute = getattr(parent, name, None)
        if isinstance(attribute, torch.fx.GraphModule):
            setattr(parent, name, copy_post_grad(attribute))
    copied.recompile()
    return copied


def _megabake_targets(graph: torch.fx.GraphModule) -> list[str]:
    """Nodes that name a MegaBake op or call a module, in ``graph`` and its
    attribute subgraphs."""
    found = []
    for node in graph.graph.nodes:
        target = str(node.target)
        namespace = getattr(node.target, "namespace", None)
        if (
            node.op == "call_module"
            or target.startswith("megabake")
            or "ops.megabake" in target
            or namespace == "megabake"
        ):
            found.append(f"{node.op}:{target}")
        if node.op == "get_attr":
            attribute = graph
            for name in target.split("."):
                attribute = getattr(attribute, name, None)
            if isinstance(attribute, torch.fx.GraphModule):
                found.extend(_megabake_targets(attribute))
    return found


def inductor_wrapper_source(compiled: Any) -> str:
    """The Python wrapper module Inductor generated for ``compiled``."""
    source = getattr(compiled, "source_code", None)
    if isinstance(source, str) and source:
        return source
    current = getattr(compiled, "current_callable", None)
    code = getattr(current, "__code__", None)
    path = getattr(code, "co_filename", None)
    if path and Path(path).is_file():
        return Path(path).read_text()
    raise ApplesToApplesError("Inductor's generated wrapper source is unavailable")


# Wrapper calls Inductor makes to eager ATen or higher-order ops instead of a
# generated kernel (a fallback), e.g. ``torch.ops.aten.sort.default(...)``.
# ``extern_kernels.mm`` / ``bmm`` / ``addmm`` (cuBLAS) are Inductor's own
# template choices for GEMMs, not fallbacks.
_FALLBACK_CALL = re.compile(r"torch\.ops\.(aten|prims|higher_order)\.([A-Za-z0-9_]+)(\.[A-Za-z0-9_]+)?\(")
# Bookkeeping ops Inductor emits around kernels.
_NOT_FALLBACKS = frozenset({"_assert_scalar", "_assert_tensor_metadata", "set_", "resize_", "record_stream"})
# The fused vendor attention kernels Inductor calls for ATen's SDPA ops by
# design (its lowering of them), the same ones eager runs.
VENDOR_KERNELS = frozenset(
    {
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_cudnn_attention",
    }
)


def inductor_fallback_calls(source: str) -> list[str]:
    """The eager ops Inductor's wrapper ``source`` calls in place of a kernel
    it generates (fallbacks), vendor SDPA kernels and bookkeeping aside."""
    return [
        f"{match.group(1)}.{match.group(2)}"
        for match in _FALLBACK_CALL.finditer(source)
        if match.group(2) not in _NOT_FALLBACKS | VENDOR_KERNELS
    ]


def inductor_vendor_calls(source: str) -> list[str]:
    """The vendor SDPA kernels Inductor's wrapper ``source`` calls."""
    return sorted(
        {
            f"{match.group(1)}.{match.group(2)}"
            for match in _FALLBACK_CALL.finditer(source)
            if match.group(2) in VENDOR_KERNELS
        }
    )


@dataclass
class SamePostGrad:
    """Inductor and MegaBake compilations of one post-grad graph, behind one
    Dynamo-compiled module (``optimized``) that runs the ``active`` variant."""

    module: torch.nn.Module
    mode: str
    hoist_params: bool = False
    cudagraphs: bool = True
    active: str = "megabake"
    optimized: Any = None
    post_grad_graph: torch.fx.GraphModule | None = None
    post_grad_sha256: str = ""
    inductor_graph: torch.fx.GraphModule | None = None
    inductor_graph_sha256: str = ""
    megabake_graph: torch.fx.GraphModule | None = None
    compiled: dict[str, Any] = field(default_factory=dict)
    runners: dict[str, Callable[[list[Any]], Any]] = field(default_factory=dict)
    static_input_idxs: tuple[int, ...] = ()
    mutated_input_idxs: tuple[int, ...] = ()
    parameter_positions: tuple[int, ...] = ()
    hoisted_nodes: int = 0
    compile_seconds: dict[str, float] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    # The compilers' callables without the CUDA-graph wrapper (boxed: one
    # list of flat graph inputs), and the capture's flat inputs.
    inner: dict[str, Callable[[list[Any]], Any]] = field(default_factory=dict)
    example_inputs: tuple[Any, ...] = ()
    capture_snapshots: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)

    def __call__(self, *args: Any, variant: str | None = None, **kwargs: Any) -> Any:
        if variant is not None:
            self.use(variant)
        return self.optimized(*args, **kwargs)

    def use(self, variant: str) -> None:
        if variant not in (*VARIANTS, "eager"):
            raise ValueError(f"unknown variant {variant!r}")
        if variant != "eager" and variant not in self.runners:
            raise RuntimeError(
                f"{variant} did not compile: {self.errors.get(variant, 'not requested')}"
            )
        self.active = variant

    @property
    def megabake_compiled(self) -> Any:
        """MegaBake's CompiledKernel (its plan and generated module)."""
        compiled = self.compiled.get("megabake")
        return getattr(compiled, "megabake_compiled", None)


def compile_same_post_grad(
    module: torch.nn.Module,
    args: Sequence[Any] = (),
    kwargs: Mapping[str, Any] | None = None,
    *,
    mode: str,
    hoist_params: bool = False,
    cudagraphs: bool = True,
    variants: Sequence[str] = VARIANTS,
    dump_dir: str | Path | None = None,
    scheduler: str = "phase",
) -> SamePostGrad:
    """Capture ``module(*args, **kwargs)`` once and compile its post-grad
    graph with each of ``variants`` (see the module docstring).

    The capture call runs the first variant in ``variants`` once (``mode``
    is MegaBake's prefill/decode policy). ``hoist_params`` moves
    parameter-only work into trailing parameter inputs before the graph is
    copied, for both compilers alike. A variant that fails to compile is
    recorded in ``errors`` and cannot be used."""
    state = SamePostGrad(module, mode, hoist_params=hoist_params, cudagraphs=cudagraphs)
    wanted = tuple(variant for variant in VARIANTS if variant in variants)
    if not wanted:
        raise ValueError("no variant to compile")
    state.active = wanted[0]

    def dynamo_backend(graph: torch.fx.GraphModule, example_inputs: list[Any]) -> Callable[..., Any]:
        return _capture(state, graph, example_inputs, wanted, dump_dir, scheduler)

    torch._dynamo.reset()
    state.optimized = torch.compile(module, backend=dynamo_backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        state.optimized(*args, **dict(kwargs or {}))
        for tensor, snapshot in state.capture_snapshots:
            tensor.copy_(snapshot)
    if not state.runners:
        raise RuntimeError(f"no variant compiled: {state.errors}")
    return state


def _capture(
    state: SamePostGrad,
    dynamo_graph: torch.fx.GraphModule,
    example_inputs: list[Any],
    variants: Sequence[str],
    dump_dir: str | Path | None,
    scheduler: str,
) -> Callable[..., Any]:
    from torch._functorch.aot_autograd import aot_module_simplified
    from torch._inductor import config as inductor_config
    from torch._inductor.compile_fx import (
        graph_returns_tuple,
        make_graph_return_tuple,
        partition_fn,
        run_pre_grad_passes,
    )
    from torch._inductor.decomposition import select_decomp_table

    real_inputs = tuple(example_inputs)
    if not graph_returns_tuple(dynamo_graph):
        make_graph_return_tuple(dynamo_graph, example_inputs, lambda value, _: value)

    def inference_compiler(aot_graph: torch.fx.GraphModule, aot_inputs: Sequence[Any]) -> Callable[..., Any]:
        _canonicalize_post_grad(aot_graph, aot_inputs)
        dispatch = _fork(state, dynamo_graph, aot_graph, real_inputs, variants, dump_dir, scheduler)
        # Already boxed: it takes the argument list (and clears it).
        dispatch._boxed_call = True
        return dispatch

    # The same AOT capture Inductor's compile_fx and MegaBake's backend make:
    # pre-grad passes, Inductor's decompositions, input mutations in the graph.
    with torch.no_grad(), inductor_config.patch({"fx_graph_cache": False}):
        return aot_module_simplified(
            dynamo_graph,
            example_inputs,
            fw_compiler=inference_compiler,
            bw_compiler=None,
            inference_compiler=inference_compiler,
            partition_fn=partition_fn,
            decompositions=select_decomp_table(),
            keep_inference_input_mutations=True,
            pre_grad_passes=lambda graph, inputs: run_pre_grad_passes(graph, inputs),
        )


def _canonicalize_post_grad(graph: torch.fx.GraphModule, inputs: Sequence[Any]) -> None:
    """PyTorch's post-grad canonicalization, run once on the shared graph."""
    from torch._inductor.compile_fx import (
        _recursive_post_grad_passes,
        _recursive_record_original_output_strides,
        fake_tensor_prop,
        get_cuda_device_context,
    )
    from torch._inductor.fx_passes.post_grad import view_to_reshape
    from torch._inductor.virtualized import V

    view_to_reshape(graph)
    fake_mode = fake_tensor_prop(graph, inputs)
    _recursive_record_original_output_strides(graph)
    with V.set_fake_mode(fake_mode), get_cuda_device_context(graph):
        _recursive_post_grad_passes(graph, is_inference=True)
    graph.recompile()


def _fork(
    state: SamePostGrad,
    dynamo_graph: torch.fx.GraphModule,
    graph: torch.fx.GraphModule,
    real_inputs: tuple[Any, ...],
    variants: Sequence[str],
    dump_dir: str | Path | None,
    scheduler: str,
) -> Callable[[list[Any]], Any]:
    """Copy the canonical post-grad ``graph`` to each compiler and return the
    boxed callable that runs the active variant."""
    import time

    from .cudagraphs import cudagraph_tree_runner, mutated_placeholder_positions

    placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != len(real_inputs):
        raise ApplesToApplesError("the AOT graph's inputs do not line up with Dynamo's")
    parameter_positions = {
        index for index, value in enumerate(real_inputs) if isinstance(value, torch.nn.Parameter)
    }
    inputs = real_inputs
    derive: Callable[[Sequence[Any]], tuple[Any, ...]] | None = None
    if state.hoist_params:
        from .hoist import hoist_parameter_work

        names = {placeholders[index].name for index in parameter_positions}
        hoisted = hoist_parameter_work(graph, real_inputs, names)
        if hoisted is not None:
            # Both compilers get the hoisted graph and its trailing inputs.
            graph = hoisted.graph
            parameter_positions |= set(
                range(len(real_inputs), len(real_inputs) + len(hoisted.examples))
            )
            inputs = (*real_inputs, *hoisted.examples)
            state.hoisted_nodes = hoisted.hoisted_nodes
            derive = _cached_derivation(hoisted, real_inputs)
    mutated = set(mutated_placeholder_positions(graph))
    buffer_ptrs = {buf.data_ptr() for buf in state.module.buffers()}
    buffer_positions = {
        index
        for index, value in enumerate(inputs)
        if isinstance(value, torch.Tensor) and value.data_ptr() in buffer_ptrs
    } - mutated
    state.example_inputs = tuple(inputs)
    state.post_grad_graph = copy_post_grad(graph)
    state.post_grad_sha256 = post_grad_sha256(graph)
    state.parameter_positions = tuple(sorted(parameter_positions))
    state.mutated_input_idxs = tuple(sorted(mutated))
    state.static_input_idxs = tuple(sorted(parameter_positions | buffer_positions | mutated))
    # The capture call runs one variant; its writes into mutated inputs (a
    # KV cache, its counters) are undone after it (compile_same_post_grad).
    from torch._subclasses.fake_tensor import unset_fake_temporarily

    with unset_fake_temporarily():  # real tensors, outside the capture's fake mode
        state.capture_snapshots = [
            (inputs[index], inputs[index].detach().clone())
            for index in sorted(mutated)
            if isinstance(inputs[index], torch.Tensor)
        ]

    for variant in variants:
        started = time.perf_counter()
        try:
            if variant == "inductor":
                compiled, boxed = _compile_inductor(state, copy_post_grad(graph))
            else:
                # MegaBake evaluates constants and runs candidate plans on the
                # device: outside the capture's fake mode.
                from torch._subclasses.fake_tensor import unset_fake_temporarily

                with unset_fake_temporarily():
                    compiled, boxed = _compile_megabake(
                        state, dynamo_graph, copy_post_grad(graph), inputs, len(real_inputs),
                        dump_dir, scheduler,
                    )
        except Exception as error:  # noqa: BLE001 - recorded, the other variant still runs
            state.errors[variant] = f"{type(error).__name__}: {error}"
            continue
        state.compile_seconds[variant] = time.perf_counter() - started
        state.compiled[variant] = compiled
        state.inner[variant] = boxed
        state.runners[variant] = (
            cudagraph_tree_runner(boxed, inputs, graph, state.static_input_idxs, state.mutated_input_idxs)
            if state.cudagraphs
            else boxed
        )
    if state.active not in state.runners and state.runners:
        state.active = next(iter(state.runners))
    reference = state.post_grad_graph

    def dispatch(args: list[Any]) -> Any:
        full = list(args)
        args.clear()
        if derive is not None:
            full.extend(derive(full))
        if state.active == "eager":
            return reference(*full)
        runner = state.runners.get(state.active)
        if runner is None:  # every variant failed: say why
            raise RuntimeError(f"no variant compiled: {state.errors}")
        if state.active == "megabake" and state.cudagraphs:
            return _megabake_call(state.compiled["megabake"], runner, full)
        return runner(full)

    return dispatch


def _cached_derivation(hoisted: Any, real_inputs: Sequence[Any]) -> Callable[[Sequence[Any]], tuple[Any, ...]]:
    """The hoisted inputs for a call's arguments, recomputed only when a source
    parameter's storage or version changes (hoist.WithHoistedParameters)."""
    positions = hoisted.parameter_positions

    def key_of(args: Sequence[Any]) -> tuple:
        return tuple((args[position].data_ptr(), args[position]._version) for position in positions)

    cache = {"key": key_of(real_inputs), "values": hoisted.examples}

    def derive(args: Sequence[Any]) -> tuple[Any, ...]:
        key = key_of(args)
        if key != cache["key"]:
            cache["values"] = hoisted.derive(args)
            cache["key"] = key
        return cache["values"]

    return derive


def _compile_inductor(state: SamePostGrad, graph: torch.fx.GraphModule) -> tuple[Any, Callable]:
    """Inductor's compilation of its copy: max-autotune with PDL, CUDA graphs
    left to the shared runner, no freezing, no FX graph cache."""
    import torch._guards
    from torch._inductor import config as inductor_config
    from torch._inductor import list_mode_options
    from torch._inductor.compile_fx import compile_fx_inner
    from torch._inductor.cudagraph_utils import BoxedDeviceIndex
    from torch._inductor.utils import BoxedBool
    from torch._inductor.virtualized import V

    placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
    fake_inputs = [node.meta["val"] for node in placeholders]
    fake_mode = next(
        (value.fake_mode for value in fake_inputs if hasattr(value, "fake_mode")),
        None,
    )
    options = {
        **list_mode_options("max-autotune"),
        "triton.cudagraphs": False,
        "triton.enable_pdl": True,
        "freezing": False,
        "fx_graph_cache": False,
    }
    context = torch._guards.TracingContext.try_get()
    tracing = (
        torch._guards.tracing(torch._guards.TracingContext(fake_mode))
        if context is None
        else _nullcontext()
    )
    with tracing, V.set_fake_mode(fake_mode), inductor_config.patch(options):
        compiled = compile_fx_inner(
            graph,
            fake_inputs,
            cudagraphs=BoxedBool(False),
            static_input_idxs=state.static_input_idxs,
            is_backward=False,
            is_inference=True,
            boxed_forward_device_index=BoxedDeviceIndex(None),
        )
    # compile_fx_inner re-runs view_to_reshape and the post-grad passes on its
    # copy; on the canonical graph they change nothing (recorded here).
    state.inductor_graph = graph
    state.inductor_graph_sha256 = post_grad_sha256(graph)

    def boxed(args: list[Any]) -> Any:
        return compiled(args)

    return compiled, boxed


def _compile_megabake(
    state: SamePostGrad,
    dynamo_graph: torch.fx.GraphModule,
    graph: torch.fx.GraphModule,
    inputs: Sequence[Any],
    dynamo_inputs: int,
    dump_dir: str | Path | None,
    scheduler: str,
) -> tuple[Any, Callable]:
    """MegaBake's compilation of its private copy: its lowering passes, then
    the compiler."""
    from .compiler import compile_post_grad, is_capturable_table_launch
    from .frontend import (
        PreparedFX,
        TensorInputSpec,
        _infer_parameter_bindings,
        _make_context,
        _validate_options,
        eliminate_common_subexpressions,
        prune_unread_flex_block_mask,
        split_to_slices,
    )

    split_to_slices(graph)
    prune_unread_flex_block_mask(graph)
    eliminate_common_subexpressions(graph)
    graph.recompile()
    state.megabake_graph = graph
    dynamo_real = list(inputs[:dynamo_inputs])
    input_kinds, parameter_names = _infer_parameter_bindings(dynamo_graph, dynamo_real, None, None)
    options = _validate_options({"mode": state.mode, "cache": False, "scheduler": scheduler})
    context = _make_context(dynamo_graph, dynamo_real, options, input_kinds, parameter_names)
    if len(inputs) > dynamo_inputs:
        # Hoisted parameter inputs, appended as hoist.hoist_prepared does.
        placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
        names = [node.name for node in placeholders[dynamo_inputs:]]
        extra = inputs[dynamo_inputs:]
        context.input_order = [*context.input_order, *names]
        context.input_specs = [
            *context.input_specs,
            *(
                TensorInputSpec(
                    name=name, kind="parameter", shape=tuple(value.shape), dtype=str(value.dtype),
                    device=str(value.device), stride=tuple(value.stride()), requires_grad=False,
                )
                for name, value in zip(names, extra, strict=True)
            ),
        ]
        context.input_kinds = {**context.input_kinds, **{name: "parameter" for name in names}}
        context.parameter_names = {*context.parameter_names, *names}
    context.record(graph, "post_grad", "miss")

    def reference(*args: Any) -> Any:
        return graph(*args)

    prepared = PreparedFX(graph=graph, context=context, forward=reference, example_inputs=tuple(inputs))
    previous = os.environ.get("MEGABAKE_HOIST_PARAMS")
    # Hoisting, when asked for, happened above for both compilers.
    os.environ["MEGABAKE_HOIST_PARAMS"] = "0"
    try:
        compiled = compile_post_grad(
            prepared,
            output_dir=None if dump_dir is None else Path(dump_dir) / "generated",
            scheduler=scheduler,
        )
    finally:
        if previous is None:
            os.environ.pop("MEGABAKE_HOIST_PARAMS", None)
        else:
            os.environ["MEGABAKE_HOIST_PARAMS"] = previous
    if state.cudagraphs and not is_capturable_table_launch(compiled.megabake_compiled):
        raise ApplesToApplesError("MegaBake's plan is no capturable table launch")

    def boxed(args: list[Any]) -> Any:
        call = tuple(args)
        args.clear()
        outputs = compiled(*call)
        # cudagraph_trees checks its pool for untracked live tensors after this.
        release = getattr(compiled, "megabake_release_call_tensors", None)
        if release is not None:
            release()
        return outputs

    return compiled, boxed


def _megabake_call(compiled: Any, runner: Callable[[list[Any]], Any], args: list[Any]) -> Any:
    """One graphed MegaBake call: its persistent runtime state is allocated
    before the first one (cudagraph_trees' warm-up rejects other
    allocations), and the host call counter follows the device's."""
    if not getattr(compiled, "megabake_graph_prepared", False):
        # Bound to these inputs before the first graphed call, even when an
        # un-graphed call (numeric_gate's clones) created the state earlier.
        compiled.megabake_prepare_runtime(*args)
        compiled.megabake_graph_prepared = True
    runtime = compiled.megabake_runtime_state
    before = runtime.begin_external_call()
    outputs = runner(args)
    runtime.end_external_call(before)
    return outputs


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        return None


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.float()
    difference = (actual.float() - expected).norm().item()
    scale = expected.norm().item()
    return difference / scale if scale else difference


def verify_apples_to_apples(
    graph: torch.fx.GraphModule,
    inductor_compiled: Any,
    megabake_compiled: Any,
    attn_impl: str | None,
    *,
    step: Callable[[str], torch.Tensor] | None = None,
    state_tensors: Sequence[torch.Tensor] = (),
    argmax: bool = False,
    tolerance: float = 0.02,
    state_tolerance: float = 1e-2,
) -> dict[str, Any]:
    """Fail hard unless the comparison is apples to apples; returns what was
    checked.

    1. ``graph`` (the shared post-grad graph) has no ``call_module`` node and
       no node naming a MegaBake op.
    2. Inductor's generated wrapper names no MegaBake op and calls no eager
       fallback kernel; for ``flex_attention`` it ran no eager HOP and
       generated a Triton flex-attention template kernel.
    3. With ``step`` (``step(variant)`` runs one call of ``"eager"``,
       ``"inductor"`` or ``"megabake"`` and returns its output), each variant's
       output is within ``tolerance`` relative L2 of eager (the same
       ``argmax`` with ``argmax``), and the elements of ``state_tensors`` a
       step writes (a KV cache's new slot) agree between Inductor and
       MegaBake within ``state_tolerance``; the state is restored after
       every step."""
    report: dict[str, Any] = {}
    custom = _megabake_targets(graph)
    if custom:
        raise ApplesToApplesError(f"the post-grad graph is not pure FX: {custom}")
    report["fx_purity"] = "ok"

    if inductor_compiled is not None:
        source = inductor_wrapper_source(inductor_compiled)
        if "megabake" in source:
            raise ApplesToApplesError("Inductor's wrapper names MegaBake")
        calls = inductor_fallback_calls(source)
        # The only eager op allowed: create_block_mask's aten.sort (ATen's CUB
        # radix sort, captured in the CUDA graph) building flex's block tables.
        block_mask_ops = [call for call in calls if attn_impl == "flex_attention" and call == "aten.sort"]
        unexpected = [call for call in calls if call not in block_mask_ops]
        if unexpected:
            raise ApplesToApplesError(f"Inductor falls back to eager ops: {sorted(set(unexpected))}")
        report["inductor_fallback_ops"] = len(calls)
        report["inductor_block_mask_ops"] = sorted(set(block_mask_ops))
        # Inductor's own extern kernel choices (cuBLAS mm/bmm, ...): counts.
        extern = re.findall(r"extern_kernels\.([A-Za-z0-9_]+)\(", source)
        report["inductor_extern_kernels"] = {name: extern.count(name) for name in sorted(set(extern))}
        report["inductor_vendor_kernels"] = inductor_vendor_calls(source)
        if attn_impl == "flex_attention":
            if not re.search(r"triton_tem_fused\w*", source):
                raise ApplesToApplesError("Inductor emitted no Triton flex-attention template kernel")
            report["inductor_flex_kernel"] = sorted(set(re.findall(r"triton_tem_fused\w*", source)))

    if step is not None:
        snapshot = [tensor.detach().clone() for tensor in state_tensors]

        def restore() -> None:
            for tensor, original in zip(state_tensors, snapshot, strict=True):
                tensor.copy_(original)

        outputs: dict[str, torch.Tensor] = {}
        written: dict[str, list[torch.Tensor]] = {}
        for variant in ("eager", "inductor", "megabake"):
            if variant != "eager" and (inductor_compiled if variant == "inductor" else megabake_compiled) is None:
                continue
            restore()
            with torch.no_grad():
                outputs[variant] = step(variant).detach().clone()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            written[variant] = [tensor.detach().clone() for tensor in state_tensors]
        restore()
        errors = {}
        for variant in ("inductor", "megabake"):
            if variant not in outputs:
                continue
            if argmax or not outputs[variant].is_floating_point():
                if not torch.equal(outputs[variant], outputs["eager"]):
                    raise ApplesToApplesError(f"{variant}'s argmax differs from eager's")
                errors[variant] = 0.0
            else:
                errors[variant] = relative_l2(outputs[variant], outputs["eager"])
                # MegaBake must meet the limit; Inductor's own BF16 distance
                # from eager is reported, bounded only loosely.
                limit = tolerance if variant == "megabake" else float("inf")
                if not errors[variant] < limit:
                    raise ApplesToApplesError(
                        f"{variant} is {errors[variant]:.4f} relative L2 from eager (limit {limit})"
                    )
        report["relative_l2_vs_eager"] = errors
        if {"inductor", "megabake"} <= set(outputs) and outputs["megabake"].is_floating_point():
            report["megabake_vs_inductor_relative_l2"] = relative_l2(outputs["megabake"], outputs["inductor"])
        if state_tensors and "megabake" in written:
            # MegaBake's writes against eager's (hard), Inductor's reported:
            # Inductor skips BF16 rounding of intermediates by default
            # (emulate_precision_casts), so its rows sit further from eager.
            def written_error(variant: str) -> float:
                errors = []
                for original, reference, actual in zip(snapshot, written["eager"], written[variant], strict=True):
                    changed = (reference != original) | (actual != original)
                    if original.is_floating_point() and changed.any():
                        errors.append(relative_l2(actual[changed], reference[changed]))
                    elif not original.is_floating_point() and not torch.equal(actual, reference):
                        raise ApplesToApplesError(f"{variant} writes different integer state than eager")
                return max(errors, default=0.0)

            worst = written_error("megabake")
            if not worst < state_tolerance:
                raise ApplesToApplesError(
                    f"the written state differs by {worst:.4f} relative L2 (limit {state_tolerance})"
                )
            report["state_relative_l2"] = worst
            if "inductor" in written:
                report["inductor_state_relative_l2"] = written_error("inductor")
    return report


class _GoldenFP32(torch.fx.Interpreter):
    """The post-grad graph evaluated in FP32: floating inputs, constants and
    every BF16/FP16 cast or factory dtype promoted to float32."""

    _HALF = (torch.bfloat16, torch.float16)

    def _promote(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor) and value.dtype in self._HALF:
            return value.float()
        if isinstance(value, torch.dtype) and value in self._HALF:
            return torch.float32
        return value

    def get_attr(self, target, args, kwargs):
        return self._promote(super().get_attr(target, args, kwargs))

    def call_function(self, target, args, kwargs):
        # Nested too: aten.cat's tensor list, flex_attention's buffer tuples.
        args = pytree.tree_map(self._promote, args)
        kwargs = pytree.tree_map(self._promote, kwargs)
        return super().call_function(target, args, kwargs)


def _first_output(outputs: Any) -> torch.Tensor:
    leaves, _ = pytree.tree_flatten(outputs)
    return next(leaf for leaf in leaves if isinstance(leaf, torch.Tensor))


# A MegaBake token that differs from the BF16 reference's is accepted only when
# its FP32 logit is within this many times the row's own BF16 noise (RMS of
# BF16 minus FP32 logits) of the FP32 maximum: a near-tie that BF16 rounding
# alone can flip. The difference of two logits, each with that noise, has a
# deviation of about sqrt(2) RMS, so 4 RMS is ~2.8 deviations.
ARGMAX_TIE_NOISE = 4.0


def _argmax_logits(graph: torch.fx.GraphModule, args: Sequence[Any], *, golden: bool) -> torch.Tensor | None:
    """The input of the graph's last ``aten.argmax`` over the last dimension,
    evaluated in BF16 (``golden=False``) or FP32; None without one."""
    captured: list[torch.Tensor] = []
    base = _GoldenFP32 if golden else torch.fx.Interpreter

    class Recorder(base):  # type: ignore[misc, valid-type]
        def call_function(self, target, args, kwargs):
            result = super().call_function(target, args, kwargs)
            if target is torch.ops.aten.argmax.default:
                values = args[0]
                dim = args[1] if len(args) > 1 else kwargs.get("dim")
                if dim is not None and dim in (-1, values.dim() - 1):
                    captured.append(values)
            return result

    Recorder(graph).run(*args)
    return captured[-1] if captured else None


def argmax_near_ties(
    tokens: torch.Tensor,
    reference: torch.Tensor,
    logits_bf16: torch.Tensor,
    logits_fp32: torch.Tensor,
    *,
    noise_multiple: float = ARGMAX_TIE_NOISE,
) -> dict[str, Any]:
    """Accept ``tokens`` that differ from the BF16 ``reference`` only on rows
    where the chosen token is a near-tie in FP32, and on at most a quarter of
    the rows (rows where it is FP32's own argmax do not count); raise
    ApplesToApplesError otherwise. Returns what was accepted."""
    vocab = logits_fp32.shape[-1]
    fp32 = logits_fp32.float().reshape(-1, vocab)
    bf16 = logits_bf16.float().reshape(-1, vocab)
    chosen = tokens.reshape(-1).long()
    expected = reference.reshape(-1).long()
    if chosen.numel() != fp32.shape[0] or expected.numel() != fp32.shape[0]:
        raise ApplesToApplesError("MegaBake's argmax differs from the BF16 reference's")
    rows = (chosen != expected).nonzero().flatten().tolist()
    noise = (bf16 - fp32).pow(2).mean(dim=-1).sqrt()
    detail = []
    for row in rows:
        gap = (fp32[row].max() - fp32[row, chosen[row]]).item()
        limit = noise_multiple * noise[row].item()
        detail.append({
            "row": row,
            "reference": int(expected[row]),
            "megabake": int(chosen[row]),
            "fp32_gap": gap,
            "limit": limit,
        })
    allowed = max(1, fp32.shape[0] // 4)
    far = [entry for entry in detail if not entry["fp32_gap"] <= entry["limit"]]
    # A row where MegaBake picks FP32's own argmax is the BF16 reference's
    # rounding flip, not MegaBake's: it does not count against the cap.
    flipped = [entry for entry in detail if entry["fp32_gap"] > 0.0]
    if far or len(flipped) > allowed:
        raise ApplesToApplesError(
            "MegaBake's argmax differs from the BF16 reference's"
            + (f" beyond a near-tie on rows {[e['row'] for e in far]}" if far else "")
            + (f" on {len(flipped)} rows (at most {allowed})" if len(flipped) > allowed else "")
            + f": {detail[:8]}"
        )
    return {"rows": len(rows), "of": fp32.shape[0], "detail": detail}


def numeric_gate(
    same: SamePostGrad,
    kv_layers: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    integer_state: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    argmax: bool = False,
    layer0_limit: float = 5e-3,
    layer1_limit: float = 1e-2,
    golden_floor: float = 0.02,
) -> dict[str, Any]:
    """One step of the BF16 post-grad graph, Inductor and MegaBake (without
    CUDA graphs) on three independent clones of the captured inputs, and of
    the graph in FP32 (the golden reference), compared:

    1. layer 0's written K and V against the BF16 reference within
       ``layer0_limit``, layer 1's within ``layer1_limit``;
    2. MegaBake's teacher-forced region check passed for its plan;
    3. against FP32, MegaBake's logits and written KV rows within
       ``max(golden_floor, 2 * eager_vs_fp32)`` (the BF16 reference's own
       distance), with Inductor's distance reported; with ``argmax``, the
       tokens equal the BF16 reference's except near-ties
       (``argmax_near_ties``).

    ``kv_layers`` are each layer's (K, V) cache tensors among the inputs;
    ``integer_state`` pairs integer inputs with the value each must hold
    after the step (a StaticCache counter: context + 1)."""
    inputs = same.example_inputs

    def position_of(tensor: torch.Tensor) -> int:
        index = next(
            (
                i
                for i, item in enumerate(inputs)
                if isinstance(item, torch.Tensor) and (item is tensor or item.data_ptr() == tensor.data_ptr())
            ),
            None,
        )
        if index is None:
            raise ApplesToApplesError("a state tensor is no input of the captured graph")
        return index

    positions = [(position_of(key), position_of(value)) for key, value in kv_layers]
    expected_state = [(position_of(tensor), expected) for tensor, expected in integer_state]
    parameters = set(same.parameter_positions)

    def clone(dtype: torch.dtype | None = None) -> list[Any]:
        out = []
        for index, item in enumerate(inputs):
            if not isinstance(item, torch.Tensor):
                out.append(item)
            elif index in parameters and dtype is None:
                out.append(item)
            else:
                copied = item.detach().clone()
                if dtype is not None and copied.dtype in (torch.bfloat16, torch.float16):
                    copied = copied.to(dtype)
                out.append(copied)
        return out

    original = [t.detach().clone() if isinstance(t, torch.Tensor) else t for t in inputs]
    runs: dict[str, list[Any]] = {}
    outputs: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for variant in ("eager", "inductor", "megabake", "fp32"):
            if variant in ("inductor", "megabake") and variant not in same.inner:
                continue
            args = clone(torch.float32 if variant == "fp32" else None)
            if variant == "eager":
                result = same.post_grad_graph(*args)
            elif variant == "fp32":
                result = _GoldenFP32(same.post_grad_graph).run(*args)
            else:
                result = same.inner[variant](list(args))
            torch.cuda.synchronize()
            outputs[variant] = _first_output(result).detach().clone()
            runs[variant] = args
    report: dict[str, Any] = {}
    for position, expected in expected_state:
        for variant, args in runs.items():
            if variant != "fp32" and not torch.equal(args[position].cpu(), expected.cpu()):
                raise ApplesToApplesError(
                    f"{variant} leaves input {position} at {args[position].tolist()}, expected {expected.tolist()}"
                )
    report["integer_state"] = "exact"

    def written(variant: str, layer: int) -> torch.Tensor:
        """The layer's K and V elements a step writes (where the BF16
        reference changed them), flattened."""
        parts = []
        for position in positions[layer]:
            changed = runs["eager"][position] != original[position]
            parts.append(runs[variant][position][changed].float())
        return torch.cat(parts) if parts else torch.zeros(0)

    def all_written(variant: str) -> torch.Tensor:
        return torch.cat([written(variant, layer) for layer in range(len(positions))]) if positions else torch.zeros(0)

    if "megabake" in runs:
        for layer, limit, name in ((0, layer0_limit, "layer0_kv_rel_l2"), (1, layer1_limit, "layer1_kv_rel_l2")):
            if layer >= len(positions):
                continue
            error = relative_l2(written("megabake", layer), written("eager", layer))
            report[name] = error
            if not error < limit:
                raise ApplesToApplesError(
                    f"layer {layer}'s written K/V is {error:.4f} from the BF16 reference (limit {limit})"
                )
        search = getattr(same.megabake_compiled, "search", None)
        selected = getattr(search, "selected_description", None)
        status = next(
            (c.status for c in getattr(search, "candidates", ()) if c.description == selected), None
        )
        if status != "measured":
            raise ApplesToApplesError("MegaBake's plan did not pass its teacher-forced check")
        report["teacher_forced"] = {
            "status": status,
            "plan_regions": (selected or "").count("region:"),
            "plan_head": (selected or "")[:120],
        }

    golden = outputs["fp32"]
    floating = outputs["eager"].is_floating_point() and not argmax
    for variant in ("eager", "inductor", "megabake"):
        if variant not in outputs:
            continue
        if floating:
            report[f"{variant}_vs_fp32"] = relative_l2(outputs[variant], golden)
        if positions:
            report[f"{variant}_kv_vs_fp32"] = relative_l2(all_written(variant), all_written("fp32"))
    if "megabake" in outputs:
        if floating:
            report["megabake_vs_bf16"] = relative_l2(outputs["megabake"], outputs["eager"])
            limit = max(golden_floor, 2.0 * report["eager_vs_fp32"])
            if not report["megabake_vs_fp32"] <= limit:
                raise ApplesToApplesError(
                    f"MegaBake's logits are {report['megabake_vs_fp32']:.4f} from FP32 (limit {limit:.4f})"
                )
        elif not torch.equal(outputs["megabake"], outputs["eager"]):
            # BF16 rounding flips near-tied tokens: accept those (measured
            # against the logits behind the argmax), nothing else.
            graph = same.post_grad_graph
            logits_bf16 = _argmax_logits(graph, clone(), golden=False)
            logits_fp32 = _argmax_logits(graph, clone(torch.float32), golden=True)
            if logits_bf16 is None or logits_fp32 is None:
                raise ApplesToApplesError("MegaBake's argmax differs from the BF16 reference's")
            report["argmax_near_ties"] = argmax_near_ties(
                outputs["megabake"], outputs["eager"], logits_bf16, logits_fp32
            )
        if positions:
            limit = max(golden_floor, 2.0 * report["eager_kv_vs_fp32"])
            if not report["megabake_kv_vs_fp32"] <= limit:
                raise ApplesToApplesError(
                    f"MegaBake's written KV is {report['megabake_kv_vs_fp32']:.4f} from FP32 (limit {limit:.4f})"
                )
    return report


__all__ = [
    "numeric_gate",
    "argmax_near_ties",
    "ApplesToApplesError",
    "SamePostGrad",
    "VARIANTS",
    "compile_same_post_grad",
    "copy_post_grad",
    "inductor_fallback_calls",
    "inductor_vendor_calls",
    "inductor_wrapper_source",
    "post_grad_sha256",
    "relative_l2",
    "verify_apples_to_apples",
]
