"""Hoist parameter-only work out of the captured graph.

A decode step recomputes, on every call, values that depend only on the
model's parameters: Gemma's ``1 + weight`` RMSNorm scales and their casts,
Qwen3.5's ``-exp(A_log)``, any ``weight.float()``. In a megakernel each of
these is a phase of its own. This pass moves them out of the graph: every
parameter-only node whose result feeds runtime work and which computes
something (not a pure view) becomes a new trailing placeholder, whose value
an extracted subgraph computes from the parameters. The values are cached
and recomputed when a source parameter's storage or version changes.

Generic by construction: it reads only the FX graph and which placeholders
are ``nn.Parameter``s. It hoists nothing with side effects (in-place,
random, cross-device transfer, or copy targets) and stops at
``_DEFAULT_MAX_BYTES`` (256 MiB) of derived tensors. Pass
``hoist_params=False`` to ``make_backend(...)`` to turn it off.

A captured device execution graph replays the cached values without calling
back into Python, so parameters changed in place between replays are not
seen there (as with Inductor's freezing).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.fx

from .fx_aliases import ALIAS_VIEW_TARGET_NAMES
from .fx_aliases import fx_target_name as _target_name
from .fx_aliases import mutated_placeholders as _mutated_placeholders

# Slicing/indexing views shrink or project tensors; stripping them when walking
# back to a compute root would accidentally hoist an entire unsliced source
# tensor into device memory. Pure shape/broadcast views derived from
# ALIAS_VIEW_TARGET_NAMES only reinterpret storage and are stripped instead.
_SLICING_VIEW_NAMES = frozenset(
    {
        "slice",
        "select",
        "narrow",
        "chunk",
        "split",
        "split_with_sizes",
        "unbind",
        "diagonal",
        "getitem",
    }
)
_PURE_VIEW_NAMES = ALIAS_VIEW_TARGET_NAMES - _SLICING_VIEW_NAMES

# Targets with side effects, nondeterminism, host extraction, or uninitialized
# allocation, never hoisted. Cross-device transfers are rejected target-neutrally
# in ``_safe`` by comparing input and output tensor devices.
_UNSAFE_NAMES = frozenset(
    {
        "copy_",
        "set_",
        "dropout",
        "rand",
        "randn",
        "rand_like",
        "randn_like",
        "randint",
        "bernoulli",
        "multinomial",
        "normal_",
        "uniform_",
        "manual_seed",
        "item",
        "tolist",
        "numpy",
        "to_dense",
        "empty",
        "empty_like",
        "empty_strided",
        "new_empty",
        "new_empty_strided",
        "randperm",
        "poisson",
        "philox_rand",
    }
)

_DEFAULT_MAX_BYTES = 256 << 20


def _node_target_name(node: torch.fx.Node) -> str:
    return _target_name(node.target)


def _example(node: torch.fx.Node) -> Any:
    return node.meta.get("example_value", node.meta.get("val"))


def _safe(node: torch.fx.Node) -> bool:
    if node.op not in {"call_function", "call_method"}:
        return False
    target = node.target
    if isinstance(target, torch._ops.OpOverload):
        schema = getattr(target, "_schema", None)
        if schema is not None and schema.is_mutable:
            return False
        if torch.Tag.nondeterministic_seeded in target.tags:
            return False
    name = _node_target_name(node)
    if (name.endswith("_") and not name.startswith("__")) or name in _UNSAFE_NAMES:
        return False
    if node.kwargs.get("out") is not None:
        return False
    example = _example(node)
    if not isinstance(example, torch.Tensor):
        return False
    # Reject any cross-device transfer target-neutrally without hardcoding
    # accelerator names.
    for inp in node.all_input_nodes:
        inp_example = _example(inp)
        if isinstance(inp_example, torch.Tensor) and inp_example.device != example.device:
            return False
    return True


def _is_view(node: torch.fx.Node) -> bool:
    return _node_target_name(node) in _PURE_VIEW_NAMES


@dataclass
class HoistedParameters:
    """The rewritten graph's extra inputs: ``derive(*args)`` computes them
    from the original call's arguments."""

    graph: torch.fx.GraphModule
    derive_module: torch.fx.GraphModule
    parameter_positions: tuple[int, ...]
    examples: tuple[torch.Tensor, ...]
    hoisted_nodes: int

    def derive(self, args: Sequence[Any]) -> tuple[torch.Tensor, ...]:
        with torch.no_grad():
            result = self.derive_module(*(args[position] for position in self.parameter_positions))
        return tuple(result) if isinstance(result, (tuple, list)) else (result,)


def hoist_parameter_work(
    graph: torch.fx.GraphModule, example_inputs: Sequence[Any], parameter_names: set[str]
) -> HoistedParameters | None:
    """Rewrite ``graph`` with its parameter-only work as trailing inputs, or
    None when there is nothing worth hoisting."""
    placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != len(example_inputs):
        return None
    # Never hoist work derived from a placeholder that is mutated in-place
    # inside this graph, and never hoist direct graph outputs (which callers
    # might mutate after returning, corrupting the cached derived tensors).
    mutated = _mutated_placeholders(graph)
    output_nodes: set[torch.fx.Node] = set()
    for node in graph.graph.nodes:
        if node.op == "output":
            output_nodes.update(node.all_input_nodes)

    parameter_nodes = {
        node
        for node, value in zip(placeholders, example_inputs, strict=True)
        if node.name in parameter_names
        and isinstance(value, torch.Tensor)
        and node not in mutated
    }
    if not parameter_nodes:
        return None

    # Parameter-only nodes: safe, every tensor input parameter-only.
    constant: set[torch.fx.Node] = set(parameter_nodes)
    for node in graph.graph.nodes:
        if node in constant or not _safe(node):
            continue
        inputs = node.all_input_nodes
        if inputs and all(item in constant for item in inputs):
            constant.add(node)

    computes_memo: dict[torch.fx.Node, bool] = {}

    def computes(node: torch.fx.Node) -> bool:
        """Whether ``node``'s value is more than a view of a parameter."""
        cached = computes_memo.get(node)
        if cached is not None:
            return cached
        if node in parameter_nodes:
            result = False
        elif not _is_view(node):
            result = True
        else:
            result = any(computes(item) for item in node.all_input_nodes)
        computes_memo[node] = result
        return result

    def strip_trailing_views(node: torch.fx.Node) -> torch.fx.Node:
        """Hoist the compute root before trailing expand/view ops so broadcasts
        are never materialized in device memory."""
        cur = node
        while _is_view(cur):
            tensor_inputs = [
                inp for inp in cur.all_input_nodes if isinstance(_example(inp), torch.Tensor)
            ]
            if len(tensor_inputs) != 1 or tensor_inputs[0] not in constant:
                break
            cur = tensor_inputs[0]
        return cur

    def _source_param_bytes(root: torch.fx.Node) -> int:
        seen: set[torch.fx.Node] = set()
        stack = [root]
        total = 0
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur in parameter_nodes:
                val = _example(cur)
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
            else:
                stack.extend(cur.all_input_nodes)
        return total

    raw_frontier = [
        node
        for node in graph.graph.nodes
        if node in constant
        and node not in parameter_nodes
        and node not in output_nodes
        and any(user not in constant for user in node.users)
        and computes(node)
    ]
    frontier: list[torch.fx.Node] = []
    seen_frontier: set[torch.fx.Node] = set()
    for node in raw_frontier:
        root = strip_trailing_views(node)
        if root not in parameter_nodes and root not in output_nodes and root not in seen_frontier:
            seen_frontier.add(root)
            frontier.append(root)

    budget = _DEFAULT_MAX_BYTES
    chosen: list[torch.fx.Node] = []
    for node in frontier:
        value = _example(node)
        size = value.numel() * value.element_size()
        # Do not hoist pure widening casts of >=2D weights (e.g. int8 -> bf16):
        # that would increase per-token memory read traffic.
        if (
            value.ndim >= 2
            and _node_target_name(node) in {"_to_copy", "convert_element_type", "to"}
            and size > _source_param_bytes(node)
        ):
            continue
        if size <= budget:
            chosen.append(node)
            budget -= size
    if not chosen:
        return None

    # The derive module: the chosen nodes' ancestors, on the parameters they read.
    needed: set[torch.fx.Node] = set()
    stack = list(chosen)
    while stack:
        node = stack.pop()
        if node in needed:
            continue
        needed.add(node)
        stack.extend(node.all_input_nodes)
    sources = [node for node in placeholders if node in needed]
    derive_graph = torch.fx.Graph()
    env: dict[torch.fx.Node, torch.fx.Node] = {}
    for node in sources:
        env[node] = derive_graph.placeholder(node.name)
    for node in graph.graph.nodes:
        if node in needed and node not in env:
            env[node] = derive_graph.node_copy(node, lambda item: env[item])
    derive_graph.output(tuple(env[node] for node in chosen))
    derive_module = torch.fx.GraphModule(graph, derive_graph)

    # The rewritten graph: each chosen node becomes a trailing placeholder.
    rewritten = torch.fx.GraphModule(graph, graph.graph.__deepcopy__())
    copies = {node.name: node for node in rewritten.graph.nodes}
    last = [node for node in rewritten.graph.nodes if node.op == "placeholder"][-1]
    for index, node in enumerate(chosen):
        copy = copies[node.name]
        with rewritten.graph.inserting_after(last):
            placeholder = rewritten.graph.placeholder(f"megabake_hoisted_{index}")
        placeholder.meta = dict(copy.meta)
        last = placeholder
        copy.replace_all_uses_with(placeholder)
    rewritten.graph.eliminate_dead_code()
    rewritten.recompile()

    positions = tuple(placeholders.index(node) for node in sources)
    hoisted = HoistedParameters(rewritten, derive_module, positions, (), len(needed) - len(sources))
    hoisted.examples = hoisted.derive(example_inputs)
    return hoisted


class WithHoistedParameters:
    """``forward`` called with the derived inputs appended; the derived values
    are cached and recomputed when a source parameter's storage or version
    changes. Attributes not set here are ``forward``'s."""

    def __init__(
        self, forward: Callable[..., Any], hoisted: HoistedParameters, example_inputs: Sequence[Any]
    ):
        self.megabake_inner = forward
        self.megabake_hoisted = hoisted
        # The examples were derived from the compile-time parameters.
        self._key = self._source_key(example_inputs)
        self._values: tuple[torch.Tensor, ...] = hoisted.examples

    def _source_key(self, args: Sequence[Any]) -> tuple[tuple[int, int], ...]:
        return tuple(
            (args[position].data_ptr(), args[position]._version)
            for position in self.megabake_hoisted.parameter_positions
        )

    def __call__(self, *args: Any) -> Any:
        key = self._source_key(args)
        if key != self._key:
            self._values = self.megabake_hoisted.derive(args)
            self._key = key
        return self.megabake_inner(*args, *self._values)

    def megabake_prepare_runtime(self, *args: Any) -> None:
        """``megabake_prepare_runtime`` of ``forward``, with the derived inputs."""
        key = self._source_key(args)
        if key != self._key:
            self._values = self.megabake_hoisted.derive(args)
            self._key = key
        self.megabake_inner.megabake_prepare_runtime(*args, *self._values)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("megabake_inner") or name == "__setstate__":
            raise AttributeError(name)
        return getattr(self.megabake_inner, name)


def hoist_prepared(prepared: Any) -> tuple[Any, HoistedParameters | None]:
    """``prepared`` (a ``frontend.PreparedFX``) with its post-grad graph's
    parameter-only work moved to trailing parameter inputs, and the hoisting
    record; ``prepared`` unchanged and None when nothing is worth hoisting.

    The post-grad graph's placeholders line up with ``example_inputs`` and
    with the capture context's input specs; the derived inputs are appended
    to both as parameters. The reference forward keeps running the original
    program on the original inputs."""
    from .frontend import TensorInputSpec

    context = prepared.context
    placeholders = [node for node in prepared.graph.graph.nodes if node.op == "placeholder"]
    parameter_names = {
        node.name
        for index, (node, value) in enumerate(
            zip(placeholders, prepared.example_inputs, strict=False)
        )
        if isinstance(value, torch.nn.Parameter)
        or (index < len(context.input_specs) and context.input_specs[index].kind == "parameter")
    }
    hoisted = hoist_parameter_work(prepared.graph, prepared.example_inputs, parameter_names)
    if hoisted is None:
        return prepared, None
    names = [node.name for node in hoisted.graph.graph.nodes if node.op == "placeholder"][
        len(placeholders) :
    ]
    specs = [
        TensorInputSpec(
            name=name,
            kind="parameter",
            shape=tuple(value.shape),
            dtype=str(value.dtype),
            device=str(value.device),
            stride=tuple(value.stride()),
            requires_grad=False,
        )
        for name, value in zip(names, hoisted.examples, strict=True)
    ]
    context = replace(
        context,
        input_order=[*context.input_order, *names],
        input_specs=[*context.input_specs, *specs],
        input_kinds={**context.input_kinds, **{name: "parameter" for name in names}},
        parameter_names={*context.parameter_names, *names},
        hoisted_inputs=(*context.hoisted_inputs, *names),
    )
    original = prepared.forward
    count = len(placeholders)

    def forward(*args: Any) -> Any:
        return original(*args[:count])

    return (
        replace(
            prepared,
            graph=hoisted.graph,
            context=context,
            forward=forward,
            example_inputs=(*prepared.example_inputs, *hoisted.examples),
        ),
        hoisted,
    )


__all__ = [
    "HoistedParameters",
    "WithHoistedParameters",
    "hoist_parameter_work",
    "hoist_prepared",
]
