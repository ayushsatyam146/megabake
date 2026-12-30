"""Canonical FX ATen schema alias and in-place mutation analysis.

Single source of truth shared by ``graph.py``, ``frontend.py``, and ``hoist.py``.
"""

from __future__ import annotations

import operator
from typing import Any

import torch
import torch.fx
from torch.fx.operator_schemas import normalize_function

_MISSING = object()

ALIAS_VIEW_TARGET_NAMES = frozenset(
    {
        "view",
        "_unsafe_view",
        "reshape",
        "permute",
        "transpose",
        "t",
        "expand",
        "expand_as",
        "unsqueeze",
        "squeeze",
        "flatten",
        "unflatten",
        "view_as",
        "detach",
        "movedim",
        "swapaxes",
        "alias",
        "as_strided",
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


def fx_target_name(target: Any) -> str:
    if isinstance(target, str):
        return target
    packet = getattr(target, "overloadpacket", None)
    if packet is not None:
        return packet.__name__
    raw = getattr(target, "__name__", str(target))
    return raw.split(".")[-1]


def fx_nodes_in(value: Any) -> list[torch.fx.Node]:
    found: list[torch.fx.Node] = []
    if isinstance(value, torch.fx.Node):
        found.append(value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(fx_nodes_in(item))
    elif isinstance(value, dict):
        for item in value.values():
            found.extend(fx_nodes_in(item))
    return found


def schema_alias_sources(
    node: torch.fx.Node,
) -> list[tuple[frozenset[str], list[torch.fx.Node]]] | None:
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return None
    normalized = None
    try:
        normalized = normalize_function(
            node.target,
            node.args,
            node.kwargs,
            normalize_to_only_use_kwargs=True,
        )
    except (TypeError, ValueError):
        normalized = None
    sources: list[tuple[frozenset[str], list[torch.fx.Node]]] = []
    for index, argument in enumerate(schema.arguments):
        if argument.alias_info is None:
            continue
        if normalized is not None:
            arg_name = "input" if argument.name == "self" else argument.name
            raw = normalized.kwargs.get(arg_name, _MISSING)
            if raw is _MISSING:
                raw = normalized.kwargs.get(argument.name, _MISSING)
            if raw is _MISSING:
                continue
        else:
            raw = (
                node.args[index]
                if index < len(node.args)
                else node.kwargs.get(argument.name, _MISSING)
            )
            if raw is _MISSING:
                continue
        operand_nodes = fx_nodes_in(raw)
        if operand_nodes:
            sources.append((frozenset(argument.alias_info.before_set), operand_nodes))
    return sources


def schema_mutated_inputs(node: torch.fx.Node) -> list[torch.fx.Node]:
    written: list[torch.fx.Node] = []
    schema = getattr(node.target, "_schema", None)
    if schema is not None:
        if schema.is_mutable:
            for index, argument in enumerate(schema.arguments):
                if argument.alias_info is None or not argument.alias_info.is_write:
                    continue
                raw = (
                    node.args[index]
                    if index < len(node.args)
                    else node.kwargs.get(argument.name)
                )
                written.extend(fx_nodes_in(raw))
    else:
        name = fx_target_name(node.target)
        if name.endswith("_") and not name.startswith("__") and node.args:
            written.extend(fx_nodes_in(node.args[0]))
    out_kw = node.kwargs.get("out")
    if out_kw is not None:
        written.extend(fx_nodes_in(out_kw))
    return written


def alias_input_nodes(
    node: torch.fx.Node,
    *,
    fallback_view_names: frozenset[str] = ALIAS_VIEW_TARGET_NAMES,
) -> list[torch.fx.Node]:
    if node.op not in {"call_function", "call_method"}:
        return []
    if node.target is operator.getitem:
        return [node.args[0]] if node.args and isinstance(node.args[0], torch.fx.Node) else []
    schema = getattr(node.target, "_schema", None)
    if schema is not None:
        return_sets = {
            name
            for ret in schema.returns
            if ret.alias_info is not None
            for name in ret.alias_info.before_set
        }
        if not return_sets:
            return []
        aliased: list[torch.fx.Node] = []
        for index, argument in enumerate(schema.arguments):
            if argument.alias_info is None:
                continue
            if not (set(argument.alias_info.before_set) & return_sets):
                continue
            raw = (
                node.args[index]
                if index < len(node.args)
                else node.kwargs.get(argument.name)
            )
            aliased.extend(fx_nodes_in(raw))
        return aliased
    if fx_target_name(node.target) in fallback_view_names:
        return list(node.all_input_nodes)
    return []


def mutated_alias_roots(
    node: torch.fx.Node,
    *,
    fallback_view_names: frozenset[str] = ALIAS_VIEW_TARGET_NAMES,
) -> frozenset[torch.fx.Node]:
    stack = schema_mutated_inputs(node)
    if not stack:
        return frozenset()
    roots: set[torch.fx.Node] = set()
    while stack:
        cur = stack.pop()
        if cur in roots:
            continue
        roots.add(cur)
        stack.extend(alias_input_nodes(cur, fallback_view_names=fallback_view_names))
    return frozenset(roots)


def mutated_placeholders(graph: torch.fx.GraphModule) -> set[torch.fx.Node]:
    found: set[torch.fx.Node] = set()
    for node in graph.graph.nodes:
        if node.op not in {"call_function", "call_method"}:
            continue
        for root in mutated_alias_roots(node):
            if root.op == "placeholder":
                found.add(root)
    return found
