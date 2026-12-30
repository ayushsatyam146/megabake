"""Target-agnostic Dynamo / AOTAutograd / post-grad FX capture frontend.

Captures unmodified ``torch.nn.Module`` instances via ``torch.compile`` using
AOTAutograd and Inductor's post-grad passes (``online_softmax=False``,
``keep_inference_input_mutations=True``), normalizes splits to slices, runs
versioned O(N) common subexpression elimination across mutated buffers, and
delegates device-specific FX hooks, compile option translation, and execution
wrapping to the active ``TargetBackend`` from ``backends.registry``.
"""

from __future__ import annotations

import hashlib
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import torch
from torch.utils import _pytree as pytree

from .diagnostics import CompilerDiagnostic, CompilerError
from .fx_aliases import alias_input_nodes as _alias_input_nodes
from .fx_aliases import mutated_alias_roots as _mutated_alias_roots

PINNED_TORCH = (2, 14)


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
    prepared_graph_hash: str
    output_tree_spec: Any = None
    runtime_output_tree_spec: Any = None
    hoisted_inputs: tuple[str, ...] = ()
    execution: str = "reference"
    generic_coverage: float | None = None
    fallback_reason: str | None = None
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
_NON_CSE_ALLOC_PACKETS = frozenset(
    {"empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided"}
)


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
    """Merge pure ATen nodes that apply one op to the same arguments under the
    same memory versions in O(N) time.

    Models often recompute one value per layer (RoPE cosines and sines from
    the positions, say); each copy would cost a kernel phase. Only arguments
    actually mutated by an in-place op (per ATen schema ``alias_info.is_write``)
    and their aliased view ancestors carry a monotonic mutation version so
    read-only operands like ``cache_position`` still share CSE across layers."""
    graph = graph_module.graph
    written: set[Any] = set()
    mutated_roots_of_op: dict[Any, frozenset[Any]] = {}
    for node in graph.nodes:
        if node.op != "call_function" or not _is_mutating(node.target):
            continue
        roots = _mutated_alias_roots(node)
        if not roots and node.args and isinstance(node.args[0], torch.fx.Node):
            fallback_roots: set[Any] = set()
            stack = [node.args[0]]
            while stack:
                cur = stack.pop()
                if cur in fallback_roots:
                    continue
                fallback_roots.add(cur)
                stack.extend(_alias_input_nodes(cur))
            roots = frozenset(fallback_roots)
        mutated_roots_of_op[node] = roots
        written.update(roots)

    output_nodes: set[Any] = set()
    for node in graph.nodes:
        if node.op == "output":
            output_nodes.update(node.all_input_nodes)

    version: dict[Any, int] = {w: 0 for w in written}
    mutated_deps: dict[Any, frozenset[Any]] = {}
    seen: dict[Any, Any] = {}
    for node in list(graph.nodes):
        deps: set[Any] = set()
        if node in written:
            deps.add(node)
        for inp in node.all_input_nodes:
            inp_deps = mutated_deps.get(inp)
            if inp_deps:
                deps.update(inp_deps)
        node_deps = frozenset(deps)
        mutated_deps[node] = node_deps

        target = node.target
        if node.op == "call_function" and _is_mutating(target):
            for root in mutated_roots_of_op.get(node, ()):
                version[root] = version.get(root, 0) + 1
            continue
        if (
            node.op != "call_function"
            or not isinstance(target, torch._ops.OpOverload)
            or torch.Tag.nondeterministic_seeded in target.tags
            or getattr(target.overloadpacket, "__name__", "") in _NON_CSE_ALLOC_PACKETS
            or node in written
        ):
            continue
        base_key = _cse_key(target, node.args, node.kwargs)
        if base_key is None:
            continue
        key = (
            (base_key, frozenset((w, version[w]) for w in node_deps))
            if node_deps
            else base_key
        )
        original = seen.setdefault(key, node)
        if original is not node:
            # Never merge two distinct returned outputs into one aliased tensor.
            if node in output_nodes and original in output_nodes:
                continue
            node.replace_all_uses_with(original)
            graph.erase_node(node)
    graph.lint()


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
    resolved_parameters = inferred_parameters if parameter_names is None else set(parameter_names)
    output_structure, output_count, output_tree_spec = _output_structure(graph)
    return CaptureContext(
        mode=options["mode"],
        fallback=options["fallback"],
        input_order=names,
        input_specs=specs,
        input_kinds=kinds,
        parameter_names=resolved_parameters,
        output_structure=output_structure,
        output_count=output_count,
        output_tree_spec=output_tree_spec,
        prepared_graph_hash=_graph_hash(graph),
        execution="reference",
    )


_ALLOWED_BACKEND_OPTIONS = frozenset(
    {
        "mode",
        "fallback",
        "cache",
        "model_name",
        "dump_dir",
        "compile_kernel",
        "capture_graph",
        "autotune",
        "hoist_params",
        "target",
        "search_budget",
        "verify",
        "allow_generic",
        "allow_tuned",
        "table_launch",
        "require_measured",
    }
)


def _validate_options(options: Mapping[str, Any]) -> dict[str, Any]:
    unknown = set(options) - _ALLOWED_BACKEND_OPTIONS
    if unknown:
        unexpected = ", ".join(sorted(unknown))
        raise TypeError(f"Unsupported backend options: {unexpected}")
    raw_mode = options.get("mode")
    mode = "prefill" if raw_mode is None else raw_mode
    if mode not in {"prefill", "decode"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'prefill' or 'decode'")
    raw_fallback = options.get("fallback", "error")
    if isinstance(raw_fallback, bool):
        fallback = "inductor" if raw_fallback else "error"
    elif raw_fallback in {"error", "inductor"}:
        fallback = raw_fallback
    else:
        raise ValueError(f"Unsupported fallback {raw_fallback!r}; expected 'error' or 'inductor'")
    cache = options.get("cache", True)
    if not isinstance(cache, bool):
        raise TypeError("cache must be a boolean")
    model_name = options.get("model_name", "model")
    if not isinstance(model_name, str) or not model_name:
        raise TypeError("model_name must be a non-empty string")
    dump_dir = options.get("dump_dir")
    if dump_dir is not None and not isinstance(dump_dir, (str, Path)):
        raise TypeError("dump_dir must be a path or None")
    compile_kernel = options.get("compile_kernel")
    if compile_kernel is not None and not isinstance(compile_kernel, bool):
        raise TypeError("compile_kernel must be True, False, or None for automatic")
    capture_graph = options.get("capture_graph")
    if capture_graph is not None and not isinstance(capture_graph, bool):
        raise TypeError("capture_graph must be a boolean or None")
    raw_autotune = options.get("autotune")
    autotune = "auto" if raw_autotune is None else raw_autotune
    if not (isinstance(autotune, bool) or autotune == "auto"):
        raise ValueError("autotune must be True, False, 'auto', or None")
    hoist_params = options.get("hoist_params", True)
    if not isinstance(hoist_params, bool):
        raise TypeError("hoist_params must be a boolean")
    for flag_name, default in (
        ("verify", True),
        ("allow_generic", True),
        ("allow_tuned", True),
        ("table_launch", True),
        ("require_measured", False),
    ):
        flag_val = options.get(flag_name, default)
        if not isinstance(flag_val, bool):
            raise TypeError(f"{flag_name} must be a boolean")
    return {
        "mode": mode,
        "fallback": fallback,
        "cache": cache,
        "model_name": model_name,
        "dump_dir": dump_dir,
        "compile_kernel": compile_kernel,
        "capture_graph": capture_graph,
        "autotune": autotune,
        "hoist_params": hoist_params,
        "target": options.get("target"),
        "search_budget": options.get("search_budget"),
        "verify": options.get("verify", True),
        "allow_generic": options.get("allow_generic", True),
        "allow_tuned": options.get("allow_tuned", True),
        "table_launch": options.get("table_launch", True),
        "require_measured": options.get("require_measured", False),
    }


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
                raise CompilerError(
                    CompilerDiagnostic(
                        "capture",
                        "Symbolic tensor shape is unsupported",
                        requirement="static tensor shapes",
                    ),
                    safe_for_fallback=True,
                )


def _infer_graph_mode(
    graph: Any, example_inputs: Sequence[Any], explicit_mode: str | None
) -> str:
    """Infer ``'decode'`` vs. ``'prefill'`` when ``mode`` was not explicitly set.

    Enables ``torch.compile(model, backend='megabake')`` without callers
    having to construct separate prefill and decode backend instances.
    """
    if explicit_mode in {"prefill", "decode"}:
        return explicit_mode
    int_2d_seq_lens = [
        int(v.shape[1])
        for v in example_inputs
        if isinstance(v, torch.Tensor) and v.ndim == 2 and not v.is_floating_point()
    ]
    is_multitoken_prefill = bool(int_2d_seq_lens) and all(s > 1 for s in int_2d_seq_lens)
    for node in graph.graph.nodes:
        if node.op == "call_method" and str(node.target) in {
            "copy_",
            "index_copy_",
            "index_put_",
            "scatter_",
        }:
            return "prefill" if is_multitoken_prefill else "decode"
        if node.op != "call_function":
            continue
        target = str(node.target)
        # In-place writes into inputs: a decode step updating its cache.
        if any(name in target for name in ("index_put", "index_copy", "scatter")) or target.endswith(
            "copy_.default"
        ):
            return "prefill" if is_multitoken_prefill else "decode"
    shapes = [tuple(v.shape) for v in example_inputs if isinstance(v, torch.Tensor)]
    has_single_token = any(len(s) == 2 and s[1] == 1 for s in shapes)
    has_4d_cache = sum(1 for s in shapes if len(s) == 4 and max(s[1], s[2]) > 1) >= 2
    if has_single_token and has_4d_cache:
        return "decode"
    return "prefill"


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
    del model_name
    internals = _torch_internals()
    _reject_symbolic_shapes(graph)
    if not internals.graph_returns_tuple(graph):
        internals.make_graph_return_tuple(graph, example_inputs, lambda value, _: value)
    context = _make_context(graph, example_inputs, options, input_kinds, parameter_names)
    if contexts is not None:
        contexts.append(context)
    if output_tree_spec is not None:
        context.runtime_output_tree_spec = output_tree_spec
    final_graphs: list[Any] = []

    def pre_grad_callback(pre_grad_graph: Any, inputs: Sequence[Any]) -> Any:
        transformed = internals.run_pre_grad_passes(pre_grad_graph, inputs)
        context.captures.append(CaptureRecord("pre_grad", "miss", _graph_hash(transformed)))
        return transformed

    def prepare_aot_graph(prepared_graph: Any, inputs: Sequence[Any]) -> Callable[..., Any]:
        key = _capture_key(prepared_graph, inputs)
        if options["cache"]:
            entry = cache.get(key)
            if entry is not None:
                final_graphs.append(entry.post_grad_graph)
                context.record(entry.post_grad_graph, "post_grad", "hit")
                return entry.fx_forward
        else:
            cache.misses += 1

        from .backends.registry import backend_for_inputs

        target_backend = backend_for_inputs(example_inputs) if example_inputs else None
        device_ctx = (
            target_backend.fx_device_context(prepared_graph)
            if target_backend is not None
            else nullcontext()
        )
        context.record(prepared_graph, "prepared", "miss")
        internals.view_to_reshape(prepared_graph)
        fake_mode = internals.fake_tensor_prop(prepared_graph, inputs)
        internals.record_original_output_strides(prepared_graph)
        with internals.V.set_fake_mode(fake_mode), device_ctx:
            internals.recursive_post_grad_passes(prepared_graph, is_inference=True)
        from .graph import _decompose_var_mean

        split_to_slices(prepared_graph)
        _decompose_var_mean(prepared_graph)
        if target_backend is not None:
            target_backend.prepare_fx_graph(prepared_graph, example_inputs)
        eliminate_common_subexpressions(prepared_graph)
        prepared_graph.recompile()
        final_graphs.append(prepared_graph)
        context.record(prepared_graph, "post_grad", "miss")
        fx_forward = internals.make_boxed_func(prepared_graph.forward)
        if options["cache"]:
            cache.put(
                key,
                CaptureCacheEntry(
                    post_grad_graph=prepared_graph,
                    fx_forward=fx_forward,
                ),
            )
        return fx_forward

    with torch.no_grad(), internals.inductor_config.patch(
        {"fx_graph_cache": False, "online_softmax": False}
    ):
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


def make_backend(
    mode: str | None = None,
    *,
    compile_kernel: bool | None = None,
    fallback: str | bool = "error",
    cache: bool = True,
    autotune: bool | str | None = None,
    capture_graph: bool | None = None,
    hoist_params: bool = True,
    model_name: str = "model",
    target: Any = None,
    options: Mapping[str, Any] | None = None,
    search_budget: Any = None,
    dump_dir: str | Path | None = None,
    verify: bool = True,
    allow_generic: bool = True,
    allow_tuned: bool = True,
    table_launch: bool = True,
    require_measured: bool = False,
) -> Callable[..., Any]:
    _check_torch_version()
    raw_options: dict[str, Any] = {
        "mode": mode,
        "compile_kernel": compile_kernel,
        "fallback": fallback,
        "cache": cache,
        "autotune": autotune,
        "capture_graph": capture_graph,
        "hoist_params": hoist_params,
        "model_name": model_name,
        "target": target,
        "search_budget": search_budget,
        "dump_dir": dump_dir,
        "verify": verify,
        "allow_generic": allow_generic,
        "allow_tuned": allow_tuned,
        "table_launch": table_launch,
        "require_measured": require_measured,
    }
    if options:
        raw_options.update(options)
    explicit_mode = raw_options.get("mode")
    validated_options = _validate_options(raw_options)
    capture_cache = CaptureCache()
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
        effective_options = validated_options if options_override is None else dict(options_override)
        return _prepare_fx_graph(
            graph,
            example_inputs,
            effective_options,
            capture_cache,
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
        original_inputs = tuple(example_inputs)
        hoisted = None
        if parameter_names and merged_options["hoist_params"]:
            from .hoist import hoist_prepared

            # Parameter-only work becomes extra parameter inputs (hoist.py).
            prepared, hoisted = hoist_prepared(prepared)

        def wrap(forward: Callable[..., Any]) -> Callable[..., Any]:
            if hoisted is None:
                return forward
            from .hoist import WithHoistedParameters

            return WithHoistedParameters(forward, hoisted, original_inputs)

        backend.megabake_last_prepared = prepared
        compile_flag = merged_options["compile_kernel"]
        should_compile = compile_flag is True or (
            compile_flag is None and _can_auto_compile(example_inputs)
        )
        compiled = None
        if should_compile:
            from .compiler import compile_inductor_fallback, compile_post_grad

            backend.megabake_last_compiled = None
            backend.megabake_last_compile_us = None
            backend.megabake_last_trace = None
            backend.megabake_last_callable = None
            compile_kwargs: dict[str, Any] = {
                "output_dir": (
                    Path(merged_options["dump_dir"]) / "generated"
                    if merged_options["dump_dir"] is not None
                    else None
                ),
                "cache": plan_cache,
                "autotune": merged_options["autotune"],
            }
            if merged_options["target"] is not None:
                compile_kwargs["target"] = merged_options["target"]
            if merged_options["search_budget"] is not None:
                compile_kwargs["search_budget"] = merged_options["search_budget"]
            for extra_key in (
                "verify",
                "allow_generic",
                "allow_tuned",
                "table_launch",
                "require_measured",
            ):
                compile_kwargs[extra_key] = merged_options[extra_key]
            try:
                compiled = compile_post_grad(prepared, **compile_kwargs)
            except CompilerError as error:
                if merged_options["fallback"] != "inductor" or not error.safe_for_fallback:
                    raise
                forward = wrap(compile_inductor_fallback(prepared, str(error)))
                prepared.context.execution = "inductor_fallback"
                prepared.context.fallback_reason = str(error)
                original_context.execution = "inductor_fallback"
                original_context.fallback_reason = str(error)
                backend.megabake_last_fallback = forward
                forward.megabake_contexts = contexts
                forward.megabake_cache = capture_cache
                forward.megabake_plan_cache = plan_cache
                return forward
            forward = compiled
            prepared.context.execution = "megakernel"
            original_context.execution = "megakernel"
            backend.megabake_last_fallback = None
        else:
            forward = prepared.forward
            backend.megabake_last_fallback = None
        forward = wrap(forward)
        use_capture_graph = bool(merged_options["capture_graph"])
        if compiled is not None and use_capture_graph:
            from .backends.registry import backend_for_inputs

            target_backend = backend_for_inputs(original_inputs)
            if target_backend is not None:
                forward = target_backend.wrap_execution(
                    forward,
                    compiled,
                    graph,
                    original_context,
                    original_inputs,
                    compiled.megabake_compiled,
                )
        forward.megabake_contexts = contexts
        forward.megabake_cache = capture_cache
        forward.megabake_plan_cache = plan_cache
        if compiled is not None:
            backend.megabake_last_compiled = compiled.megabake_compiled
            backend.megabake_last_compile_us = compiled.megabake_compile_us
            backend.megabake_last_trace = compiled.megabake_trace
            backend.megabake_last_callable = forward
        return forward

    backend.megabake_cache = capture_cache
    backend.megabake_plan_cache = plan_cache
    backend.megabake_contexts = contexts
    backend.megabake_options = MappingProxyType(validated_options)
    backend.megabake_prepare = prepare
    backend.__name__ = "megabake_backend"
    return backend


_DEFAULT_BACKEND: Callable[..., Any] | None = None
_DYNAMO_REGISTERED = False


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
    delegates target-specific compile option translation (such as device-graph
    capture and autotuning presets) to ``TargetBackend.parse_compile_options``.
    """
    global _DEFAULT_BACKEND
    if _DEFAULT_BACKEND is None:
        _DEFAULT_BACKEND = make_backend()
    raw_options = dict(options or {})
    # torch.compile(..., mode=...) reaches a custom backend as a ``mode`` kwarg.
    # It names an Inductor preset, not MegaBake's prefill/decode mode.
    compile_mode = kwargs.pop("mode", None)
    if compile_mode is not None:
        from torch._inductor import list_mode_options

        for key, value in list_mode_options(compile_mode).items():
            raw_options.setdefault(key, value)
    from .backends.registry import backend_for_inputs

    target_backend = backend_for_inputs(example_inputs) if example_inputs else None
    if target_backend is not None:
        raw_options = dict(target_backend.parse_compile_options(raw_options))
    if raw_options.pop("max_autotune", False) or raw_options.pop("coordinate_descent_tuning", False):
        raw_options.setdefault("autotune", True)
    filtered = {k: v for k, v in raw_options.items() if k in _ALLOWED_BACKEND_OPTIONS}
    return _DEFAULT_BACKEND(graph, example_inputs, options=filtered, **kwargs)


def register_dynamo_backend(name: str = "megabake") -> None:
    """Idempotently register ``name`` with ``torch._dynamo`` without importing any target backend."""
    global _DYNAMO_REGISTERED
    if _DYNAMO_REGISTERED and name == "megabake":
        return
    if name not in torch._dynamo.list_backends(exclude_tags=()):
        torch._dynamo.register_backend(name=name, compiler_fn=default_backend)
    if name == "megabake":
        _DYNAMO_REGISTERED = True


def _can_auto_compile(example_inputs: Sequence[Any]) -> bool:
    """Whether a registered target backend generates kernels for the inputs' device."""
    from .backends.registry import backend_for_inputs

    target_backend = backend_for_inputs(example_inputs)
    return target_backend is not None and target_backend.can_auto_compile(example_inputs)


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
        raise TypeError("backend must be created by make_backend")
    return prepare(
        graph,
        example_inputs,
        input_kinds=input_kinds,
        parameter_names=parameter_names,
        output_tree_spec=output_tree_spec,
        model_name=model_name,
    )


__all__ = [
    "PINNED_TORCH",
    "CaptureCache",
    "CaptureCacheEntry",
    "CaptureContext",
    "CaptureRecord",
    "PreparedFX",
    "TensorInputSpec",
    "default_backend",
    "eliminate_common_subexpressions",
    "make_backend",
    "prepare_fx_graph",
    "register_dynamo_backend",
    "split_to_slices",
    "torch_version",
]
