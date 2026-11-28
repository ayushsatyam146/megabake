from __future__ import annotations

import hashlib
import operator
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import torch
from torch.utils import _pytree as pytree

from .diagnostics import CompilerError
from .fx_handler.utils import dump_graph

PINNED_TORCH = (2, 14)
SUPPORTED_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3), (12, 0), (12, 1)})


@dataclass
class TensorInputSpec:
    name: str
    kind: str
    shape: tuple[int, ...] | None
    dtype: str | None
    device: str | None
    stride: tuple[int, ...] | None
    requires_grad: bool | None


@dataclass
class CaptureRecord:
    phase: str
    cache_state: str
    graph_hash: str


@dataclass
class CaptureContext:
    mode: str
    fallback: str
    input_order: list[str]
    input_specs: list[TensorInputSpec]
    input_kinds: dict[str, str]
    parameter_names: set[str]
    output_structure: str
    output_count: int
    num_model_outputs: int
    prepared_graph_hash: str
    output_tree_spec: Any = None
    runtime_output_tree_spec: Any = None
    requirements: dict[str, Any] = field(default_factory=dict)
    phase: str = "prepared"
    cache_state: str = "miss"
    graph_hash: str = ""
    graph: Any = None
    captures: list[CaptureRecord] = field(default_factory=list)

    def record(self, graph: Any, phase: str, cache_state: str) -> None:
        graph_hash = _graph_hash(graph)
        self.graph = graph
        self.phase = phase
        self.cache_state = cache_state
        self.graph_hash = graph_hash
        self.captures.append(CaptureRecord(phase, cache_state, graph_hash))


@dataclass
class CaptureCacheEntry:
    prepared_graph_hash: str
    post_grad_graph: Any
    fx_forward: Callable[..., Any]


@dataclass
class CaptureCache:
    entries: dict[str, CaptureCacheEntry] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get(self, key: str) -> CaptureCacheEntry | None:
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
        else:
            self.hits += 1
        return entry

    def put(self, key: str, entry: CaptureCacheEntry) -> None:
        self.entries[key] = entry


@dataclass
class PreparedFX:
    graph: Any
    context: CaptureContext
    forward: Callable[..., Any]
    example_inputs: tuple[Any, ...] = ()


_SPLITS = frozenset({torch.ops.aten.split.Tensor, torch.ops.aten.split_with_sizes.default})


def split_to_slices(graph_module: Any) -> None:
    """Rewrite ``split(x)[i]`` as ``slice(x, dim, start, end)``.

    A split returns a tuple of views, which one tensor program cannot store;
    each projection is a plain slice view. Inductor lowers splits the same way.
    """
    graph = graph_module.graph
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in _SPLITS:
            continue
        source, sizes = node.args[0], node.args[1]
        dim = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim", 0)
        length = source.meta["val"].shape[dim]
        if node.target is torch.ops.aten.split.Tensor:
            sizes = [min(sizes, length - start) for start in range(0, length, sizes)]
        starts = [sum(sizes[:index]) for index in range(len(sizes))]
        users = list(node.users)
        if not all(user.target is operator.getitem for user in users):
            continue
        for user in users:
            index = user.args[1]
            with graph.inserting_before(user):
                piece = graph.call_function(
                    torch.ops.aten.slice.Tensor,
                    (source, dim, starts[index], starts[index] + sizes[index]),
                )
            piece.meta = dict(user.meta)
            user.replace_all_uses_with(piece)
            graph.erase_node(user)
        graph.erase_node(node)
    graph.lint()


def eliminate_common_subexpressions(graph_module: Any) -> None:
    """Merge pure ATen nodes that apply one op to the same arguments.

    Models often recompute one value per layer (RoPE cosines and sines from
    the positions, say); each copy would cost a kernel phase. Random ops,
    mutating ops, and nodes whose result a mutating op writes are left alone;
    views merge too, so that the computations reading them can.
    """
    graph = graph_module.graph
    written = {
        argument
        for node in graph.nodes
        if node.op == "call_function" and _is_mutating(node.target)
        for argument in node.all_input_nodes
    }
    seen: dict[Any, Any] = {}
    for node in list(graph.nodes):
        target = node.target
        if (
            node.op != "call_function"
            or not isinstance(target, torch._ops.OpOverload)
            or _is_mutating(target)
            or torch.Tag.nondeterministic_seeded in target.tags
            or node in written
        ):
            continue
        key = _cse_key(target, node.args, node.kwargs)
        if key is None:
            continue
        original = seen.setdefault(key, node)
        if original is not node:
            node.replace_all_uses_with(original)
            graph.erase_node(node)
    graph.lint()


def prune_unread_flex_block_mask(graph_module: Any) -> None:
    """Detach the sparse block indices from each ``flex_attention`` call's
    block mask and erase what computed only them: ``create_block_mask``'s
    ``aten.sort``, ``index_put_`` and friends, which have no lowering.

    MegaBake's lowering (lowering._flex_attention_canonical_program) reads
    only ``(Q_LEN, KV_LEN, ..., Q_BLOCK_SIZE, KV_BLOCK_SIZE, mask_mod)`` of
    ``BlockMask.as_tuple()``, and so does flex_attention's math path, which
    teacher-forced verification evaluates (mask_mod over every key): the
    block counts and indices (slots 2 to len - 4) serve only the Triton
    kernel, which never runs. Their construction would otherwise run on
    every call, and its multi-axis block sums have no generic body."""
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
    # Only what the detached indices were computed from can have died, with
    # the in-place writes into those tensors (their readers name the tensor,
    # not the write, so a write is no argument of what it feeds).
    candidates: set[torch.fx.Node] = set()
    pending = list(detached)
    while pending:
        node = pending.pop()
        if node in candidates or node.op in {"placeholder", "output"}:
            continue
        candidates.add(node)
        pending.extend(node.all_input_nodes)
        pending.extend(user for user in node.users if node in _mutated_arguments(user))
    # Live: read by a node outside the candidates, or a mutation of a live
    # tensor or of one the candidates did not create (so not private to them).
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


def _mutated_arguments(node: torch.fx.Node) -> list[torch.fx.Node]:
    """The node arguments an in-place op's schema says it writes."""
    schema = getattr(node.target, "_schema", None)
    if node.op != "call_function" or schema is None or not schema.is_mutable:
        return []
    return [
        argument
        for argument, declared in zip(node.args, schema.arguments)
        if isinstance(argument, torch.fx.Node)
        and declared.alias_info is not None
        and declared.alias_info.is_write
    ]


def _is_mutating(target: Any) -> bool:
    schema = getattr(target, "_schema", None)
    return schema is not None and schema.is_mutable


def _cse_key(target: Any, args: Any, kwargs: Any) -> Any:
    """A hashable key for ``target(*args, **kwargs)``, or None."""

    def freeze(value: Any) -> Any:
        if isinstance(value, torch.fx.Node):
            return ("node", value)
        if isinstance(value, (list, tuple)):
            return (type(value).__name__, *(freeze(item) for item in value))
        if isinstance(value, dict):
            return ("dict", *sorted((key, freeze(item)) for key, item in value.items()))
        if value is None or isinstance(
            value,
            (bool, int, float, str, torch.dtype, torch.device, torch.layout, torch.memory_format),
        ):
            # Distinguish 1 from 1.0 and True.
            return (type(value).__name__, value)
        raise TypeError

    try:
        key = (target, freeze(args), freeze(kwargs))
        hash(key)
    except TypeError:
        return None
    return key


def torch_version() -> tuple[int, int]:
    match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if match is None:
        raise RuntimeError(f"Cannot parse PyTorch version {torch.__version__!r}")
    return int(match.group(1)), int(match.group(2))


def _check_torch_version() -> None:
    if torch_version() != PINNED_TORCH:
        raise RuntimeError(
            f"MegaBake supports PyTorch {PINNED_TORCH[0]}.{PINNED_TORCH[1]}; "
            f"found {torch.__version__}"
        )


def _torch_internals() -> SimpleNamespace:
    from torch._functorch.aot_autograd import aot_module_simplified, make_boxed_func
    from torch._inductor import config as inductor_config
    from torch._inductor.compile_fx import (
        _recursive_post_grad_passes,
        _recursive_record_original_output_strides,
        fake_tensor_prop,
        get_cuda_device_context,
        graph_returns_tuple,
        make_graph_return_tuple,
        partition_fn,
        run_pre_grad_passes,
    )
    from torch._inductor.decomposition import select_decomp_table
    from torch._inductor.fx_passes.post_grad import view_to_reshape
    from torch._inductor.virtualized import V

    return SimpleNamespace(
        aot_module_simplified=aot_module_simplified,
        make_boxed_func=make_boxed_func,
        recursive_post_grad_passes=_recursive_post_grad_passes,
        record_original_output_strides=_recursive_record_original_output_strides,
        fake_tensor_prop=fake_tensor_prop,
        cuda_device_context=get_cuda_device_context,
        graph_returns_tuple=graph_returns_tuple,
        make_graph_return_tuple=make_graph_return_tuple,
        partition_fn=partition_fn,
        run_pre_grad_passes=run_pre_grad_passes,
        inductor_config=inductor_config,
        select_decomp_table=select_decomp_table,
        view_to_reshape=view_to_reshape,
        V=V,
    )


def _input_fingerprint(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return (
            f"tensor:{tuple(value.shape)}:{value.dtype}:{value.device}:"
            f"{tuple(value.stride())}:{value.requires_grad}"
        )
    return f"{type(value).__name__}:{value!r}"


def _graph_hash(graph: Any) -> str:
    graph_text = getattr(graph, "code", None)
    if graph_text is None:
        graph_text = str(graph)
    return hashlib.sha256(str(graph_text).encode("utf-8")).hexdigest()


def _capture_key(graph: Any, example_inputs: Sequence[Any]) -> str:
    input_text = "|".join(_input_fingerprint(value) for value in example_inputs)
    return hashlib.sha256((_graph_hash(graph) + "\0" + input_text).encode("utf-8")).hexdigest()


def _placeholder_specs(
    graph: Any,
    example_inputs: Sequence[Any],
    input_kinds: Mapping[str, str] | None,
) -> tuple[list[str], list[TensorInputSpec], dict[str, str], set[str]]:
    kinds = dict(input_kinds or {})
    names: list[str] = []
    specs: list[TensorInputSpec] = []
    parameter_names: set[str] = set()
    input_index = 0
    for node in graph.graph.nodes:
        if node.op != "placeholder":
            continue
        names.append(node.name)
        kind = kinds.get(node.name, "runtime")
        value = example_inputs[input_index] if input_index < len(example_inputs) else None
        if isinstance(value, torch.Tensor):
            spec = TensorInputSpec(
                name=node.name,
                kind=kind,
                shape=tuple(value.shape),
                dtype=str(value.dtype),
                device=str(value.device),
                stride=tuple(value.stride()),
                requires_grad=value.requires_grad,
            )
        else:
            spec = TensorInputSpec(
                name=node.name,
                kind=kind,
                shape=None,
                dtype=None,
                device=None,
                stride=None,
                requires_grad=None,
            )
        specs.append(spec)
        if kind == "parameter":
            parameter_names.add(node.name)
        input_index += 1
    return names, specs, kinds, parameter_names


def _output_structure(graph: Any) -> tuple[str, int, Any]:
    output_node = next(node for node in graph.graph.nodes if node.op == "output")
    output_values, output_spec = pytree.tree_flatten(output_node.args[0])
    return str(output_spec), len(output_values), output_spec


def _make_context(
    graph: Any,
    example_inputs: Sequence[Any],
    options: Mapping[str, Any],
    input_kinds: Mapping[str, str] | None,
    parameter_names: set[str] | None = None,
) -> CaptureContext:
    names, specs, kinds, inferred_parameters = _placeholder_specs(
        graph, example_inputs, input_kinds
    )
    output_structure, output_count, output_tree_spec = _output_structure(graph)
    return CaptureContext(
        mode=options["mode"],
        fallback=options["fallback"],
        input_order=names,
        input_specs=specs,
        input_kinds=kinds,
        parameter_names=(inferred_parameters if parameter_names is None else parameter_names),
        output_structure=output_structure,
        output_count=output_count,
        output_tree_spec=output_tree_spec,
        num_model_outputs=output_count,
        prepared_graph_hash=_graph_hash(graph),
        requirements={
            "inference_only": True,
            "preserve_argument_wrappers": True,
            "preserve_output_wrappers": True,
            "preserve_mutation_and_alias_semantics": True,
            "execution": "reference",
        },
    )


def _validate_options(options: Mapping[str, Any]) -> dict[str, Any]:
    mode = options.get("mode", "prefill")
    fallback = options.get("fallback", "error")
    if mode not in {"prefill", "decode"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'prefill' or 'decode'")
    if fallback not in {"error", "inductor"}:
        raise ValueError(f"Unsupported fallback {fallback!r}; expected 'error' or 'inductor'")
    if not isinstance(options.get("cache", True), bool):
        raise TypeError("cache must be a boolean")
    model_name = options.get("model_name", "model")
    if not isinstance(model_name, str) or not model_name:
        raise TypeError("model_name must be a non-empty string")
    dump_dir = options.get("dump_dir")
    if dump_dir is not None and not isinstance(dump_dir, (str, Path)):
        raise TypeError("dump_dir must be a path or None")
    compile_kernel = options.get("compile_kernel", None)
    if compile_kernel not in {None, True, False}:
        raise TypeError("compile_kernel must be True, False, or None for automatic")
    scheduler = options.get("scheduler", "auto")
    if scheduler not in {"phase", "region-events", "auto"}:
        raise ValueError("scheduler must be 'phase', 'region-events', or 'auto'")
    cudagraphs = options.get("cudagraphs", False)
    if not isinstance(cudagraphs, bool):
        raise TypeError("cudagraphs must be a boolean")
    return {
        "mode": mode,
        "fallback": fallback,
        "cache": options.get("cache", True),
        "model_name": model_name,
        "dump_dir": dump_dir,
        "compile_kernel": compile_kernel,
        "scheduler": scheduler,
        "cudagraphs": cudagraphs,
    }


def _safe_model_name(model_name: str) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "__", model_name).strip("._")
    return safe_name or "model"


def _infer_parameter_bindings(
    graph: Any,
    example_inputs: Sequence[Any],
    input_kinds: Mapping[str, str] | None,
    parameter_names: set[str] | None,
) -> tuple[Mapping[str, str] | None, set[str] | None]:
    placeholder_names = [node.name for node in graph.graph.nodes if node.op == "placeholder"]
    inferred_kinds = dict(input_kinds or {})
    inferred_parameters = set(parameter_names or ())
    if parameter_names is None:
        for name, value in zip(placeholder_names, example_inputs, strict=False):
            if isinstance(value, torch.nn.Parameter):
                inferred_parameters.add(name)
    if input_kinds is None:
        for name in placeholder_names:
            inferred_kinds[name] = "parameter" if name in inferred_parameters else "runtime"
    return inferred_kinds, inferred_parameters


def _reject_symbolic_shapes(graph: Any) -> None:
    for node in graph.graph.nodes:
        leaves, _ = pytree.tree_flatten(node.meta.get("val"))
        for leaf in leaves:
            if isinstance(leaf, torch.Tensor) and any(
                not isinstance(dimension, int) for dimension in leaf.shape
            ):
                raise ValueError("Symbolic tensor shape is unsupported")


def _infer_graph_mode(
    graph: Any, example_inputs: Sequence[Any], explicit_mode: str | None
) -> str:
    """Infer ``'decode'`` vs. ``'prefill'`` when ``mode`` was not explicitly set.

    Enables ``torch.compile(model, backend='megabake')`` without callers having
    to construct separate prefill and decode backend instances.
    """
    if explicit_mode in {"prefill", "decode"}:
        return explicit_mode
    env_mode = os.environ.get("MEGABAKE_MODE")
    if env_mode in {"prefill", "decode"}:
        return env_mode
    for node in graph.graph.nodes:
        if node.op != "call_function":
            continue
        target = str(node.target)
        if "kv_attention" in target or "linear_attention" in target:
            return "decode"
        if "index_put" in target or target.endswith("copy_.default"):
            return "decode"
    shapes = [tuple(v.shape) for v in example_inputs if isinstance(v, torch.Tensor)]
    has_single_token = any(len(s) == 2 and s[1] == 1 for s in shapes)
    has_4d_cache = sum(1 for s in shapes if len(s) == 4 and max(s[1], s[2]) > 1) >= 2
    if has_single_token and has_4d_cache:
        return "decode"
    return "prefill"


def _wrap_cudagraph_trees(
    forward: Callable[..., Any],
    inner_compiled: Callable[..., Any],
    dynamo_graph: Any,
    original_context: CaptureContext,
    original_inputs: Sequence[Any],
    compiled_kernel: Any,
) -> Callable[..., Any]:
    """Wrap a MegaBake callable in PyTorch's ``cudagraphify_impl``
    (``cudagraph_trees``), matching Inductor's CUDA-graph replay path.

    ``forward`` is the outer callable (``WithHoistedParameters`` when parameter
    hoisting is active) and takes every placeholder of the Dynamo graph,
    parameters included, so its arguments line up with ``original_inputs``.
    Parameters and in-place state (KV caches) are static inputs: their
    addresses are baked into the captured table launch. ``forward`` is
    returned unchanged when the plan has no capturable table launch.
    """
    from .compiler import is_capturable_table_launch

    if not is_capturable_table_launch(compiled_kernel):
        return forward
    from torch._inductor.cudagraph_trees import cudagraphify_impl
    from torch._inductor.cudagraph_utils import get_placeholder_info
    from torch._inductor.utils import BoxedBool

    input_count = len(original_context.input_order)
    parameter_positions = {
        index
        for index, name in enumerate(original_context.input_order)
        if name in original_context.parameter_names
    }
    bindings = compiled_kernel.plan.storage.bindings
    state_value_ids = {binding.value_id for binding in bindings if binding.kind == "state"}
    plan_graph = compiled_kernel.plan.graph
    graph_inputs = plan_graph.inputs if plan_graph is not None else ()
    # Hoisting only appends derived inputs, so the leading graph inputs are the
    # Dynamo placeholders in order.
    state_positions = {
        index
        for index, value_id in enumerate(graph_inputs[:input_count])
        if value_id in state_value_ids
    }
    static_input_idxs = sorted(parameter_positions | state_positions)
    placeholders = tuple(get_placeholder_info(dynamo_graph.graph))
    # One stack trace per output, as Inductor records them; cudagraph_trees
    # uses them in its diagnostics and requires them for every node.
    output_node = next(node for node in dynamo_graph.graph.nodes if node.op == "output")
    stack_traces = output_node.meta.get("output_stack_traces") or [
        arg.stack_trace if isinstance(arg, torch.fx.Node) else None
        for arg in pytree.tree_flatten(output_node.args[0])[0]
    ]
    if len(placeholders) != input_count or len(original_inputs) != input_count:
        return forward
    device_index = next(
        (
            value.device.index or 0
            for value in original_inputs
            if isinstance(value, torch.Tensor) and value.device.type == "cuda"
        ),
        0,
    )

    def boxed_forward(inputs: list[Any]) -> Any:
        # cudagraph_trees calls this only to run the model (warm-up, recording
        # or an eager fallback), never to replay.
        args = tuple(inputs)
        inputs.clear()
        outputs = forward(*args)
        # The arguments and outputs live in cudagraph_trees' private pool, which
        # it checks for untracked live tensors right after this returns.
        inner_compiled.megabake_release_call_tensors()
        return outputs

    cg_runner = cudagraphify_impl(
        boxed_forward,
        list(original_inputs),
        static_input_idxs,
        device_index=device_index,
        stack_traces=list(stack_traces),
        is_backward=False,
        is_inference=True,
        constants=(),
        placeholders=placeholders,
        mutated_input_idxs=tuple(sorted(state_positions)),
    )
    do_cudagraphs = BoxedBool(True)

    def wrapped(*args: Any) -> Any:
        if not do_cudagraphs or len(args) != input_count:
            return forward(*args)
        state = getattr(inner_compiled, "megabake_runtime_state", None)
        if state is None:
            # cudagraph_trees routes every allocation of its eager warm-up to its
            # private pool and rejects any that is not an output, so the
            # persistent runtime state is allocated here, before the first call.
            forward.megabake_prepare_runtime(*args)
            state = inner_compiled.megabake_runtime_state
        # Keeps the host call counter in step with the device's (end_external_call).
        calls_before = state.begin_external_call()
        outputs = cg_runner(list(args))
        state.end_external_call(calls_before)
        return outputs

    wrapped.megabake_cudagraphs = True
    wrapped.megabake_disable_cudagraphs = do_cudagraphs
    wrapped.megabake_eager_callable = forward
    for attr in (
        "megabake_compiled",
        "megabake_trace",
        "megabake_context",
        "megabake_compile_us",
        "megabake_cache_hit",
        "megabake_hoisted",
    ):
        if hasattr(forward, attr):
            setattr(wrapped, attr, getattr(forward, attr))
    return wrapped


def _prepare_fx_graph(
    graph: Any,
    example_inputs: Sequence[Any],
    options: dict[str, Any],
    cache: CaptureCache,
    contexts: list[CaptureContext] | None = None,
    input_kinds: Mapping[str, str] | None = None,
    parameter_names: set[str] | None = None,
    output_tree_spec: Any = None,
    model_name: str | None = None,
) -> PreparedFX:
    internals = _torch_internals()
    _reject_symbolic_shapes(graph)
    dump_directory = (
        Path(options["dump_dir"]) / _safe_model_name(model_name or options["model_name"])
        if options["dump_dir"] is not None
        else None
    )
    dump_graph("input", graph, dump_directory, "Initial FX graph received by MegaBake.")
    if not internals.graph_returns_tuple(graph):
        internals.make_graph_return_tuple(graph, example_inputs, lambda value, _: value)
    dump_graph("normalized", graph, dump_directory, "Normalized FX graph return.")
    context = _make_context(graph, example_inputs, options, input_kinds, parameter_names)
    if contexts is not None:
        contexts.append(context)
    if output_tree_spec is not None:
        context.runtime_output_tree_spec = output_tree_spec
    final_graphs: list[Any] = []

    def pre_grad_callback(pre_grad_graph: Any, inputs: Sequence[Any]) -> Any:
        transformed = internals.run_pre_grad_passes(pre_grad_graph, inputs)
        dump_graph("pre_grad", transformed, dump_directory)
        context.captures.append(CaptureRecord("pre_grad", "miss", _graph_hash(transformed)))
        return transformed

    def prepare_aot_graph(prepared_graph: Any, inputs: Sequence[Any]) -> Callable[..., Any]:
        dump_graph(
            "aot",
            prepared_graph,
            dump_directory,
            "AOTAutograd inference FX graph after decomposition.",
        )
        key = _capture_key(prepared_graph, inputs)
        cache_state = "disabled"
        if options["cache"]:
            entry = cache.get(key)
            cache_state = "hit" if entry is not None else "miss"
            dump_graph(
                "cache",
                prepared_graph,
                dump_directory,
                f"cache_state={cache_state}\nkey={key}",
            )
            if entry is not None:
                dump_graph("prepared", prepared_graph, dump_directory)
                final_graphs.append(entry.post_grad_graph)
                dump_graph(
                    "post_grad",
                    entry.post_grad_graph,
                    dump_directory,
                    "Cache hit; reusing the transformed post-grad FX graph.",
                )
                context.record(entry.post_grad_graph, "post_grad", "hit")
                return entry.fx_forward
        else:
            cache.misses += 1
            dump_graph(
                "cache",
                prepared_graph,
                dump_directory,
                "cache_state=disabled",
            )

        dump_graph("prepared", prepared_graph, dump_directory)
        context.record(prepared_graph, "prepared", "miss")
        internals.view_to_reshape(prepared_graph)
        fake_mode = internals.fake_tensor_prop(prepared_graph, inputs)
        internals.record_original_output_strides(prepared_graph)
        with internals.V.set_fake_mode(fake_mode), internals.cuda_device_context(prepared_graph):
            internals.recursive_post_grad_passes(prepared_graph, is_inference=True)
        split_to_slices(prepared_graph)
        prune_unread_flex_block_mask(prepared_graph)
        eliminate_common_subexpressions(prepared_graph)
        prepared_graph.recompile()
        final_graphs.append(prepared_graph)
        dump_graph("post_grad", prepared_graph, dump_directory)
        context.record(prepared_graph, "post_grad", "miss")
        fx_forward = internals.make_boxed_func(prepared_graph.forward)
        if options["cache"]:
            cache.put(
                key,
                CaptureCacheEntry(
                    prepared_graph_hash=context.prepared_graph_hash,
                    post_grad_graph=prepared_graph,
                    fx_forward=fx_forward,
                ),
            )
        return fx_forward

    with torch.no_grad(), internals.inductor_config.patch({"fx_graph_cache": False}):
        aot_forward = internals.aot_module_simplified(
            graph,
            example_inputs,
            fw_compiler=prepare_aot_graph,
            bw_compiler=None,
            inference_compiler=prepare_aot_graph,
            partition_fn=internals.partition_fn,
            decompositions=internals.select_decomp_table(),
            keep_inference_input_mutations=True,
            pre_grad_passes=pre_grad_callback,
            compile_region_name="megabake",
        )
    if not final_graphs:
        raise RuntimeError("AOT did not produce an FX graph")

    def fx_forward(*args: Any, **kwargs: Any) -> Any:
        output = aot_forward(*args, **kwargs)
        output_spec = context.runtime_output_tree_spec or context.output_tree_spec
        return pytree.tree_unflatten(output, output_spec)

    return PreparedFX(
        graph=final_graphs[-1],
        context=context,
        forward=fx_forward,
        example_inputs=tuple(example_inputs),
    )


def make_backend(**options: Any) -> Callable[..., Any]:
    _check_torch_version()
    explicit_mode = options.get("mode")
    validated_options = _validate_options(options)
    cache = CaptureCache()
    plan_cache = None
    if validated_options["cache"]:
        from .cache import PlanCache

        plan_cache = PlanCache()
    contexts: list[CaptureContext] = []

    def prepare(
        graph: Any,
        example_inputs: Sequence[Any],
        *,
        input_kinds: Mapping[str, str] | None = None,
        parameter_names: set[str] | None = None,
        output_tree_spec: Any = None,
        model_name: str | None = None,
        options_override: Mapping[str, Any] | None = None,
    ) -> PreparedFX:
        effective_options = validated_options if options_override is None else options_override
        return _prepare_fx_graph(
            graph,
            example_inputs,
            effective_options,
            cache,
            contexts,
            input_kinds=input_kinds,
            parameter_names=parameter_names,
            output_tree_spec=output_tree_spec,
            model_name=model_name,
        )

    def backend(
        graph: Any,
        example_inputs: Sequence[Any],
        *,
        input_kinds: Mapping[str, str] | None = None,
        parameter_names: set[str] | None = None,
        **dynamo_kwargs: Any,
    ) -> Callable[..., Any]:
        call_options = dynamo_kwargs.pop("options", None) or {}
        if dynamo_kwargs:
            unexpected = ", ".join(sorted(dynamo_kwargs))
            raise TypeError(f"Unsupported Dynamo backend options: {unexpected}")
        merged_options = (
            _validate_options({**validated_options, **call_options})
            if call_options
            else validated_options
        )
        if torch.is_grad_enabled() and any(
            isinstance(value, torch.Tensor) and value.requires_grad for value in example_inputs
        ):
            raise RuntimeError("MegaBake supports inference only")
        input_kinds, parameter_names = _infer_parameter_bindings(
            graph, example_inputs, input_kinds, parameter_names
        )
        inferred_mode = _infer_graph_mode(
            graph,
            example_inputs,
            call_options.get("mode") if "mode" in call_options else explicit_mode,
        )
        prepared = prepare(
            graph,
            example_inputs,
            input_kinds=input_kinds,
            parameter_names=parameter_names,
            options_override={**merged_options, "mode": inferred_mode},
        )
        original_context = prepared.context
        hoisted = None
        if parameter_names:
            from .hoist import hoist_prepared, hoisting_enabled

            if hoisting_enabled():
                # Parameter-only work becomes extra parameter inputs (hoist.py).
                prepared, hoisted = hoist_prepared(prepared)
        original_inputs = tuple(example_inputs)

        def wrap(forward: Callable[..., Any]) -> Callable[..., Any]:
            if hoisted is None:
                return forward
            from .hoist import WithHoistedParameters

            return WithHoistedParameters(forward, hoisted, original_inputs)

        backend.megabake_last_prepared = prepared
        compile_kernel = merged_options["compile_kernel"]
        should_compile = compile_kernel is True or (
            compile_kernel is None and _can_auto_compile(example_inputs)
        )
        compiled = None
        if should_compile:
            from .compiler import compile_inductor_fallback, compile_post_grad

            backend.megabake_last_compiled = None
            backend.megabake_last_compile_us = None
            backend.megabake_last_trace = None
            backend.megabake_last_callable = None
            try:
                compiled = compile_post_grad(
                    prepared,
                    output_dir=(
                        Path(merged_options["dump_dir"]) / "generated"
                        if merged_options["dump_dir"] is not None
                        else None
                    ),
                    scheduler=merged_options["scheduler"],
                    cache=plan_cache,
                )
            except CompilerError as error:
                if merged_options["fallback"] != "inductor" or not error.safe_for_fallback:
                    raise
                forward = wrap(compile_inductor_fallback(prepared, str(error)))
                backend.megabake_last_fallback = forward
                forward.megabake_contexts = contexts
                forward.megabake_cache = cache
                forward.megabake_plan_cache = plan_cache
                return forward
            forward = compiled
            prepared.context.requirements["execution"] = "megakernel"
            backend.megabake_last_fallback = None
        else:
            forward = prepared.forward
            backend.megabake_last_fallback = None
        forward = wrap(forward)
        use_cudagraphs = (
            merged_options["cudagraphs"] or os.environ.get("MEGABAKE_CUDAGRAPHS") == "1"
        )
        if compiled is not None and use_cudagraphs:
            forward = _wrap_cudagraph_trees(
                forward,
                compiled,
                graph,
                original_context,
                original_inputs,
                compiled.megabake_compiled,
            )
        forward.megabake_contexts = contexts
        forward.megabake_cache = cache
        forward.megabake_plan_cache = plan_cache
        if compiled is not None:
            backend.megabake_last_compiled = compiled.megabake_compiled
            backend.megabake_last_compile_us = compiled.megabake_compile_us
            backend.megabake_last_trace = compiled.megabake_trace
            backend.megabake_last_callable = forward
        return forward

    backend.megabake_cache = cache
    backend.megabake_plan_cache = plan_cache
    backend.megabake_contexts = contexts
    backend.megabake_options = MappingProxyType(validated_options)
    backend.megabake_prepare = prepare
    backend.__name__ = "megabake_backend"
    return backend


_DEFAULT_BACKEND: Callable[..., Any] | None = None
_DYNAMO_REGISTERED = False
_ALLOWED_BACKEND_OPTIONS = frozenset(
    {
        "mode",
        "fallback",
        "cache",
        "model_name",
        "dump_dir",
        "compile_kernel",
        "scheduler",
        "cudagraphs",
    }
)


def default_backend(
    graph: Any,
    example_inputs: Sequence[Any],
    *,
    options: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Callable[..., Any]:
    """Named Dynamo backend entry point for ``torch.compile(..., backend='megabake')``.

    Shares one persistent ``CaptureCache`` and ``PlanCache`` across compilations,
    auto-infers ``prefill`` vs. ``decode`` when ``options['mode']`` is omitted, and
    translates ``torch.compile(..., mode='max-autotune' | 'reduce-overhead')``
    CUDA-graph flags into ``cudagraph_trees`` wrapping while ignoring Inductor-only
    tuning keys so callers can swap ``backend='inductor'`` and ``backend='megabake'``
    without changing compile arguments.
    """
    global _DEFAULT_BACKEND
    if _DEFAULT_BACKEND is None:
        _DEFAULT_BACKEND = make_backend(scheduler="phase")
    raw_options = dict(options or {})
    # torch.compile(..., mode=...) reaches a custom backend as a ``mode`` kwarg.
    # It names an Inductor preset, not MegaBake's prefill/decode mode.
    compile_mode = kwargs.pop("mode", None)
    if compile_mode is not None:
        from torch._inductor import list_mode_options

        for key, value in list_mode_options(compile_mode).items():
            raw_options.setdefault(key, value)
    if raw_options.pop("triton.cudagraphs", False):
        raw_options.setdefault("cudagraphs", True)
    filtered = {k: v for k, v in raw_options.items() if k in _ALLOWED_BACKEND_OPTIONS}
    return _DEFAULT_BACKEND(graph, example_inputs, options=filtered, **kwargs)


def register_dynamo_backend(name: str = "megabake") -> None:
    """Idempotently register ``name`` with ``torch._dynamo``."""
    global _DYNAMO_REGISTERED
    if _DYNAMO_REGISTERED and name == "megabake":
        return
    if name not in torch._dynamo.list_backends(exclude_tags=()):
        torch._dynamo.register_backend(name=name, compiler_fn=default_backend)
    if name == "megabake":
        _DYNAMO_REGISTERED = True


def _can_auto_compile(example_inputs: Sequence[Any]) -> bool:
    tensors = [value for value in example_inputs if isinstance(value, torch.Tensor)]
    if not tensors or any(tensor.device.type != "cuda" for tensor in tensors):
        return False
    try:
        capability = torch.cuda.get_device_capability(tensors[0].device)
    except Exception:  # noqa: BLE001  # Preserve the diagnostic/fallback boundary for arbitrary backend failures.
        return False
    return capability in SUPPORTED_CAPABILITIES


def prepare_fx_graph(
    graph: Any,
    example_inputs: Sequence[Any],
    *,
    backend: Callable[..., Any] | None = None,
    input_kinds: Mapping[str, str] | None = None,
    parameter_names: set[str] | None = None,
    output_tree_spec: Any = None,
    model_name: str | None = None,
    **options: Any,
) -> PreparedFX:
    if backend is not None and options:
        raise TypeError("Pass either backend or backend options, not both")
    if backend is None:
        backend = make_backend(**options)
    prepare = getattr(backend, "megabake_prepare", None)
    if prepare is None:
        raise TypeError("backend must be created by megabake.make_backend")
    return prepare(
        graph,
        example_inputs,
        input_kinds=input_kinds,
        parameter_names=parameter_names,
        output_tree_spec=output_tree_spec,
        model_name=model_name,
    )
