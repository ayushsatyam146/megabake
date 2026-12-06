"""Graph preparation passes that run once, on the host, before planning.

RMSNorm absorption
------------------
``rms_norm(h) * gamma @ W`` is ``rstd(h) * (h @ (W * gamma))``: the
all-to-all norm does not have to materialize ``[tokens, hidden]``. When a
norm feeds only contractions, this pass

* rewrites each consumer's weight to ``W_scaled = (W.float() * gamma.float())
  .bfloat16()`` (parameter-only work, hoisted by :mod:`megabake.hoist`), and
  feeds it raw ``h`` instead of the normalized tensor;
* keeps only the norm's sum-of-squares -> ``rsqrt`` chain, whose ``[tokens]``
  FP32 result scales each consumer GEMM's output.

The byte-identity of the contraction is unchanged, while the norm phase
shrinks from ``[tokens, hidden]`` to one scalar per token.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

import torch
import torch.fx

# Nodes that only reinterpret their input; tracing the norm output through
# them reaches the contraction's activation.
_VIEW_TARGETS = frozenset(
    {
        "view",
        "reshape",
        "_unsafe_view",
        "permute",
        "transpose",
        "t",
        "squeeze",
        "unsqueeze",
        "expand",
        "contiguous",
        "clone",
        "detach",
        "slice",
        "__getitem__",
        "narrow",
        "alias",
        "as_strided",
    }
)

_CONTRACTION_TARGETS = frozenset({"mm", "matmul", "addmm", "bmm", "linear"})

# Marks the (parameter-only) scaled-weight nodes hoist must keep regardless of
# its byte budget: they replace the original weight in the running graph.
ABSORBED_WEIGHT = "megabake_absorbed_weight"
ABSORBED_NORM = "megabake_absorbed_norm"


def _target_name(node: torch.fx.Node) -> str:
    target = node.target
    if isinstance(target, str):
        return target.split(".")[-1]
    packet = getattr(target, "overloadpacket", None)
    if packet is not None:
        return packet.__name__
    return getattr(target, "__name__", str(target)).split(".")[-1]


def _is_view(node: torch.fx.Node) -> bool:
    return node.op in {"call_function", "call_method"} and _target_name(node) in _VIEW_TARGETS


def _val(node: torch.fx.Node) -> Any:
    value = node.meta.get("val")
    return value if value is not None else node.meta.get("example_value")


def _meta_like(value: Any, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    """A metadata-only tensor for an inserted node (shape/dtype/device)."""
    device = getattr(value, "device", None) or "meta"
    if str(device) == "meta" or getattr(value, "is_meta", False):
        return torch.empty(tuple(shape), dtype=dtype, device="meta")
    try:
        return torch.empty(tuple(shape), dtype=dtype, device=device)
    except Exception:  # noqa: BLE001 - metadata is advisory
        return torch.empty(tuple(shape), dtype=dtype, device="meta")


def _sole_user(node: torch.fx.Node) -> torch.fx.Node | None:
    users = list(node.users)
    return users[0] if len(users) == 1 else None


def _underlying(node: torch.fx.Node, targets: Iterable[str]) -> torch.fx.Node | None:
    """Follow view-only nodes to the first non-view producer."""
    seen = set()
    while node not in seen and _is_view(node):
        seen.add(node)
        if not node.args:
            return None
        node = node.args[0]
        if not isinstance(node, torch.fx.Node):
            return None
    return node


def _activation_index(node: torch.fx.Node) -> tuple[int, int] | None:
    """(activation, weight) arg indices of a contraction node."""
    name = _target_name(node)
    if name in {"mm", "matmul", "bmm"}:
        return 0, 1
    if name == "addmm":
        return 1, 2
    if name == "linear":
        return 0, 1
    return None


def _norm_chain(rsqrt: torch.fx.Node) -> dict[str, torch.fx.Node] | None:
    """The Llama/HF RMSNorm chain around ``rsqrt``, or None.

    ``rsqrt(mean(pow(cast(h), 2), -1) + eps)``, then ``(cast(h) * rstd)``,
    an optional BF16 cast, and ``weight * normalized``.
    """
    if _target_name(rsqrt) != "rsqrt" or not rsqrt.args:
        return None
    add = rsqrt.args[0]
    if not isinstance(add, torch.fx.Node) or _target_name(add) not in {"add", "add_"}:
        return None
    mean = add.args[0] if add.args else None
    if not isinstance(mean, torch.fx.Node) or _target_name(mean) != "mean":
        return None
    dims = mean.args[1] if len(mean.args) > 1 else mean.kwargs.get("dim")
    keepdim = mean.args[2] if len(mean.args) > 2 else mean.kwargs.get("keepdim", False)
    if dims not in ([-1], (-1,)) or keepdim is not True:
        return None
    pow_node = mean.args[0] if mean.args else None
    if not isinstance(pow_node, torch.fx.Node) or _target_name(pow_node) != "pow":
        return None
    exponent = pow_node.args[1] if len(pow_node.args) > 1 else None
    if exponent != 2:
        return None
    cast = pow_node.args[0] if pow_node.args else None
    if not isinstance(cast, torch.fx.Node) or _target_name(cast) not in {
        "convert_element_type",
        "_to_copy",
        "to",
    }:
        return None
    raw = cast.args[0] if cast.args else None
    if not isinstance(raw, torch.fx.Node):
        return None
    scale = _sole_user(rsqrt)
    if (
        scale is None
        or _target_name(scale) not in {"mul", "mul_"}
        or cast not in scale.all_input_nodes
        or rsqrt not in scale.all_input_nodes
    ):
        return None
    tail = scale
    cast_out = _sole_user(tail)
    if (
        cast_out is not None
        and _target_name(cast_out) in {"convert_element_type", "_to_copy", "to"}
        and len(cast_out.all_input_nodes) == 1
    ):
        tail = cast_out
    affine = _sole_user(tail)
    if (
        affine is None
        or _target_name(affine) not in {"mul", "mul_"}
        or tail not in affine.all_input_nodes
    ):
        return None
    weight = next((item for item in affine.all_input_nodes if item is not tail), None)
    if weight is None:
        return None
    return {
        "rsqrt": rsqrt,
        "add": add,
        "mean": mean,
        "pow": pow_node,
        "cast": cast,
        "raw": raw,
        "scale": scale,
        "tail": tail,
        "affine": affine,
        "weight": weight,
    }


def _consumer_nodes(graph: torch.fx.Graph, output: torch.fx.Node) -> list[torch.fx.Node]:
    """Contractions that read ``output`` through view-only chains."""
    consumers: list[torch.fx.Node] = []
    pending = [output]
    seen: set[torch.fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        for user in node.users:
            if _is_view(user):
                pending.append(user)
            elif _activation_index(user) is not None:
                consumers.append(user)
    return consumers


def _clone_weight(graph: torch.fx.Graph, weight: torch.fx.Node, scaled: torch.fx.Node) -> torch.fx.Node:
    """``weight``'s view chain rebuilt over ``scaled`` (W_scaled)."""
    if weight is scaled:
        return scaled
    if not _is_view(weight):
        return scaled
    parent = weight.args[0] if weight.args else None
    if not isinstance(parent, torch.fx.Node):
        return scaled
    base = _clone_weight(graph, parent, scaled)
    with graph.inserting_before(weight):
        args = tuple(base if item is parent else item for item in weight.args)
        kwargs = {
            key: (base if item is parent else item) for key, item in weight.kwargs.items()
        }
        clone = graph.call_function(weight.target, args, kwargs)
    source_val = _val(weight)
    clone.meta = dict(weight.meta)
    if source_val is not None:
        clone.meta["val"] = source_val
        clone.meta["example_value"] = source_val
    return clone


def _insert_scaled_weight(
    graph: torch.fx.Graph,
    weight: torch.fx.Node,
    gamma: torch.fx.Node,
    anchor: torch.fx.Node,
    w_val: Any = None,
    g_val: Any = None,
) -> torch.fx.Node:
    """``(weight.float() * gamma.float()).bfloat16()``, marked for hoisting."""
    w_val = w_val if w_val is not None else _val(weight)
    g_val = g_val if g_val is not None else _val(gamma)
    shape = tuple(w_val.shape) if w_val is not None else None
    if anchor is weight:
        with graph.inserting_after(anchor):
            w_f32 = graph.call_function(torch.ops.aten._to_copy.default, (weight,), {"dtype": torch.float32})
        with graph.inserting_after(w_f32):
            g_f32 = graph.call_function(torch.ops.aten._to_copy.default, (gamma,), {"dtype": torch.float32})
        with graph.inserting_after(g_f32):
            product = graph.call_function(torch.ops.aten.mul.Tensor, (w_f32, g_f32))
        with graph.inserting_after(product):
            scaled = graph.call_function(
                torch.ops.aten._to_copy.default, (product,), {"dtype": torch.bfloat16}
            )
    else:
        with graph.inserting_before(anchor):
            w_f32 = graph.call_function(torch.ops.aten._to_copy.default, (weight,), {"dtype": torch.float32})
        with graph.inserting_after(w_f32):
            g_f32 = graph.call_function(torch.ops.aten._to_copy.default, (gamma,), {"dtype": torch.float32})
        with graph.inserting_after(g_f32):
            product = graph.call_function(torch.ops.aten.mul.Tensor, (w_f32, g_f32))
        with graph.inserting_after(product):
            scaled = graph.call_function(
                torch.ops.aten._to_copy.default, (product,), {"dtype": torch.bfloat16}
            )
    for node in (w_f32, g_f32, product, scaled):
        node.meta[ABSORBED_WEIGHT] = True
    if shape is not None:
        w_f32.meta["val"] = _meta_like(w_val, shape, torch.float32)
        g_f32.meta["val"] = _meta_like(g_val, g_val.shape, torch.float32)
        product.meta["val"] = _meta_like(w_val, shape, torch.float32)
        scaled.meta["val"] = _meta_like(w_val, shape, torch.bfloat16)
    return scaled


def absorb_rms_norms(prepared: Any) -> tuple[Any, int]:
    """Rewrite ``prepared.graph`` for RMSNorm absorption; returns the number
    of norms absorbed (0 leaves ``prepared`` untouched).

    Off by default: quack's multiplicative column-vector epilogue costs
    ~1.25 µs per GEMM (65 GEMMs at b32/ctx1024 = ~81 µs), nearly the whole
    85.5 µs standalone RMSNorm phase, so absorption only breaks even. Opt in
    with ``MEGABAKE_ABSORB_RMSNORM=1`` on the quack path."""
    if os.environ.get("MEGABAKE_ABSORB_RMSNORM", "0") != "1":
        return prepared, 0
    # The rstd scale rides quack's multiplicative column-vector epilogue.
    # G0's per-element epilogue path makes the same scale slower than the
    # norm phase it replaces, so keep absorption on the table/quack path.
    if os.environ.get("MEGABAKE_QUACK_GEMM", "0") != "1":
        return prepared, 0
    graph_module = prepared.graph
    graph = graph_module.graph
    placeholders = [node for node in graph.nodes if node.op == "placeholder"]
    context = prepared.context
    parameter_nodes: set[torch.fx.Node] = {
        node
        for index, (node, value) in enumerate(
            zip(placeholders, prepared.example_inputs, strict=False)
        )
        if isinstance(value, torch.nn.Parameter)
        or (
            index < len(context.input_specs)
            and context.input_specs[index].kind == "parameter"
        )
    }
    example_by_node = dict(zip(placeholders, prepared.example_inputs, strict=False))
    absorbed = 0
    for rsqrt in [node for node in graph.nodes if _target_name(node) == "rsqrt"]:
        if rsqrt.graph is not graph:
            continue
        chain = _norm_chain(rsqrt)
        if chain is None:
            continue
        weight = chain["weight"]
        if weight not in parameter_nodes and weight.op != "get_attr":
            # Only parameters may be scaled once on the host.
            continue
        output = chain["affine"]
        # A residual add after the norm would have to stay in the graph.
        user = _sole_user(output)
        if user is not None and _target_name(user) in {"add", "add_"}:
            continue
        consumers = _consumer_nodes(graph, output)
        if not consumers:
            continue
        if len(consumers) == 2:
            # Two consumers are a gate/up pair. Their paired epilogue already
            # carries SiLU work; the scalar scale there costs more than the
            # norm phase it removes, so leave that norm materialized.
            continue
        raw = chain["raw"]
        raw_val = _val(raw)
        if raw_val is None:
            continue
        rows = 1
        for size in raw_val.shape[:-1]:
            rows *= int(size)
        # The reduction keeps one FP32 scalar per token row (``[tokens]``).
        with graph.inserting_before(next(iter(output.users))):
            rstd_view = graph.call_function(torch.ops.aten.reshape.default, (rsqrt, [rows, 1]))
            if _val(rsqrt) is not None:
                rstd_view.meta["val"] = _meta_like(_val(rsqrt), (rows, 1), torch.float32)
            rstd_view.meta[ABSORBED_NORM] = True
        scaled_cache: dict[torch.fx.Node, torch.fx.Node] = {}
        for consumer in consumers:
            indices = _activation_index(consumer)
            assert indices is not None
            activation_index, weight_index = indices
            activation = consumer.args[activation_index]
            weight_node = consumer.args[weight_index]
            if not isinstance(weight_node, torch.fx.Node):
                continue
            source_weight = _underlying(weight_node, _VIEW_TARGETS)
            if source_weight is None:
                continue
            if source_weight not in parameter_nodes and source_weight.op != "get_attr":
                continue
            scaled = scaled_cache.get(source_weight)
            if scaled is None:
                scaled = _insert_scaled_weight(
                    graph,
                    source_weight,
                    weight,
                    weight_node,
                    example_by_node.get(source_weight),
                    example_by_node.get(weight),
                )
                scaled_cache[source_weight] = scaled
            scaled_weight = _clone_weight(graph, weight_node, scaled)
            args = list(consumer.args)
            args[weight_index] = scaled_weight
            # Raw h through the same view chain as the normalized activation.
            raw_activation = _clone_weight(graph, activation, raw) if activation is not source_weight else raw
            args[activation_index] = raw_activation
            consumer.args = tuple(args)
            # The GEMM's own result is the unscaled ``h @ (W * gamma)``; the
            # compiler's per-region check must compare the scaled consumer.
            consumer.meta["megabake_unscaled_absorbed"] = True
            # Scale the GEMM output rows by rstd before its consumer chain.
            # The multiply is FP32 (rstd is FP32); round back to the GEMM's
            # dtype so the rest of the graph keeps its original type.
            meta = _val(consumer)
            with graph.inserting_after(consumer):
                scaled_out = graph.call_function(torch.ops.aten.mul.Tensor, (consumer, rstd_view))
            scaled_out.meta["megabake_absorbed_scale"] = True
            with graph.inserting_after(scaled_out):
                scaled_typed = graph.call_function(
                    torch.ops.aten._to_copy.default,
                    (scaled_out,),
                    {"dtype": meta.dtype if meta is not None else torch.bfloat16},
                )
            scaled_typed.meta["megabake_absorbed_scale_cast"] = True
            if meta is not None:
                scaled_out.meta["val"] = _meta_like(meta, meta.shape, torch.float32)
                scaled_typed.meta["val"] = _meta_like(meta, meta.shape, meta.dtype)
            consumer.replace_all_uses_with(scaled_typed)
            scaled_typed.args = (scaled_out,)
            scaled_out.args = (consumer, rstd_view)
        graph.eliminate_dead_code()
        absorbed += 1
    if not absorbed:
        return prepared, 0
    graph_module.recompile()
    return replace(prepared, graph=graph_module), absorbed
