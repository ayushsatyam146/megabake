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


def absorb_rms_norms(prepared: Any, *, backend_supported: bool = False) -> tuple[Any, int]:
    """Rewrite ``prepared.graph`` for RMSNorm absorption; returns the number
    of norms absorbed (0 leaves ``prepared`` untouched).

    ``backend_supported`` says the target's GEMM bodies scale output rows by
    a column vector in their epilogue cheaply enough for absorption to pay
    (``catalog.supports_norm_absorption``).

    Off by default: the epilogue scale measured ~1.25 µs per GEMM (65 GEMMs
    at b32/ctx1024 = ~81 µs), nearly the whole 85.5 µs standalone RMSNorm
    phase, so absorption only breaks even. Opt in with
    ``MEGABAKE_ABSORB_RMSNORM=1``."""
    if os.environ.get("MEGABAKE_ABSORB_RMSNORM", "0") != "1":
        return prepared, 0
    if not backend_supported:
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


def _find_swiglu_mms(graph: torch.fx.Graph) -> set[torch.fx.Node]:
    """Return ``aten.mm`` nodes participating in a gated-MLP pair such as ``silu(gate) * up``."""
    passthrough = _VIEW_TARGETS | {"_to_copy", "convert_element_type", "to"}
    activation_ops = frozenset(
        {
            "silu",
            "sigmoid",
            "gelu",
            "tanh",
            "erf",
            "exp",
            "neg",
            "relu",
            "rsqrt",
            "add",
            "add_",
            "sub",
            "sub_",
            "mul",
            "mul_",
            "div",
            "div_",
            "truediv",
            "pow",
            "clamp",
        }
    )
    memo: dict[torch.fx.Node, tuple[frozenset[torch.fx.Node], bool]] = {}

    def trace(node: torch.fx.Node) -> tuple[frozenset[torch.fx.Node], bool]:
        cached = memo.get(node)
        if cached is not None:
            return cached
        name = _target_name(node)
        if name == "mm":
            result = (frozenset({node}), False)
        elif node.op not in {"call_function", "call_method"} or not node.all_input_nodes:
            result = (frozenset(), False)
        elif name in passthrough and node.args and isinstance(node.args[0], torch.fx.Node):
            result = trace(node.args[0])
        elif name in activation_ops:
            roots: set[torch.fx.Node] = set()
            valid = True
            for inp in node.all_input_nodes:
                sub_roots, _ = trace(inp)
                if len(sub_roots) != 1:
                    valid = False
                    break
                roots.update(sub_roots)
            result = (frozenset(roots), True) if valid and len(roots) == 1 else (frozenset(), False)
        else:
            result = (frozenset(), False)
        memo[node] = result
        return result

    excluded: set[torch.fx.Node] = set()
    for node in graph.nodes:
        if _target_name(node) not in {"mul", "mul_"} or len(node.all_input_nodes) != 2:
            continue
        lhs, rhs = node.all_input_nodes
        l_mms, l_act = trace(lhs)
        r_mms, r_act = trace(rhs)
        if len(l_mms) == 1 and len(r_mms) == 1 and l_mms != r_mms and l_act != r_act:
            excluded.update(l_mms)
            excluded.update(r_mms)
    return excluded


def fuse_sibling_linears(prepared: Any) -> tuple[Any, int]:
    """Merge >=2 ``aten.mm.default`` nodes sharing the same 2D activation and
    K-contiguous parameter weights into one concatenated GEMM plus slices."""
    if os.environ.get("MEGABAKE_FUSE_SIBLING_LINEARS", "1") != "1":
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
    if not parameter_nodes:
        return prepared, 0

    param_only: set[torch.fx.Node] = set(parameter_nodes)
    for node in graph.nodes:
        if node in param_only or node.op not in {"call_function", "call_method"}:
            continue
        inputs = node.all_input_nodes
        if inputs and all(item in param_only for item in inputs):
            param_only.add(node)

    def row_major_weight(
        weight_arg: Any, k: int, dtype: torch.dtype
    ) -> tuple[torch.fx.Node, int, Any, bool] | None:
        if not isinstance(weight_arg, torch.fx.Node):
            return None
        name = _target_name(weight_arg)
        needs_t = False
        w_src: Any = None
        if name == "t" and weight_arg.args:
            w_src = weight_arg.args[0]
        elif (
            name == "transpose"
            and len(weight_arg.args) >= 3
            and {weight_arg.args[1], weight_arg.args[2]} in ({0, 1}, {-2, -1}, {0, -1}, {1, -2})
        ):
            w_src = weight_arg.args[0]
        elif name == "permute" and len(weight_arg.args) >= 2 and list(weight_arg.args[1]) == [1, 0]:
            w_src = weight_arg.args[0]
        else:
            w_val = _val(weight_arg)
            if (
                weight_arg in param_only
                and isinstance(w_val, torch.Tensor)
                and w_val.ndim == 2
                and w_val.shape[0] == k
                and w_val.stride(0) == 1
                and w_val.dtype == dtype
            ):
                return weight_arg, int(w_val.shape[1]), w_val, True
            return None

        if not isinstance(w_src, torch.fx.Node) or w_src not in param_only:
            return None
        w_val = _val(w_src)
        if (
            not isinstance(w_val, torch.Tensor)
            or w_val.ndim != 2
            or w_val.shape[1] != k
            or w_val.stride(1) != 1
            or w_val.dtype != dtype
        ):
            return None
        return w_src, int(w_val.shape[0]), w_val, needs_t

    swiglu = _find_swiglu_mms(graph)
    groups: dict[tuple[torch.fx.Node, torch.dtype, bool], list[tuple[torch.fx.Node, torch.fx.Node, int, Any, bool, Any, torch.fx.Node | None]]] = {}
    for node in graph.nodes:
        if node.op != "call_function" or node in swiglu:
            continue
        is_addmm = node.target is torch.ops.aten.addmm.default
        if node.target is not torch.ops.aten.mm.default and not is_addmm:
            continue
        if is_addmm:
            if len(node.args) < 3 or node.kwargs:
                continue
            bias_arg, act, weight_arg = node.args[0], node.args[1], node.args[2]
            if not isinstance(bias_arg, torch.fx.Node) or bias_arg not in param_only:
                continue
            b_val = _val(bias_arg)
            if not isinstance(b_val, torch.Tensor) or b_val.ndim != 1:
                continue
        else:
            if len(node.args) < 2:
                continue
            bias_arg = None
            act, weight_arg = node.args[0], node.args[1]
        if not isinstance(act, torch.fx.Node):
            continue
        act_val = _val(act)
        mm_val = _val(node)
        if (
            not isinstance(act_val, torch.Tensor)
            or act_val.ndim != 2
            or not isinstance(mm_val, torch.Tensor)
            or mm_val.ndim != 2
        ):
            continue
        k = int(act_val.shape[1])
        parsed = row_major_weight(weight_arg, k, act_val.dtype)
        if parsed is None:
            continue
        w_src, n, w_val, needs_t = parsed
        if is_addmm:
            b_val = _val(bias_arg)
            if int(b_val.shape[0]) != n or b_val.dtype != mm_val.dtype:
                continue
        groups.setdefault((act, mm_val.dtype, is_addmm), []).append(
            (node, w_src, n, w_val, needs_t, mm_val, bias_arg)
        )

    fused = 0
    for (act, out_dtype, is_addmm), items in groups.items():
        if len(items) < 2:
            continue
        act_val = _val(act)
        m, k = int(act_val.shape[0]), int(act_val.shape[1])
        total_n = sum(item[2] for item in items)
        first_mm = items[0][0]
        first_w_val = items[0][3]
        first_mm_val = items[0][5]
        fake_mode = (
            getattr(first_mm_val, "fake_mode", None)
            or getattr(act_val, "fake_mode", None)
            or getattr(first_w_val, "fake_mode", None)
        )

        offsets: list[int] = []
        offset = 0
        for _, _, n, _, _, _, _ in items:
            offsets.append(offset)
            offset += n

        def build_metas():
            w_dev = first_w_val.device if fake_mode is not None or first_w_val.is_meta else "meta"
            o_dev = first_mm_val.device if fake_mode is not None or first_mm_val.is_meta else "meta"
            cat_m = torch.empty((total_n, k), dtype=first_w_val.dtype, device=w_dev)
            t_m = torch.ops.aten.t.default(cat_m)
            cat_b_m = torch.empty((total_n,), dtype=out_dtype, device=w_dev) if is_addmm else None
            mm_m = torch.empty((m, total_n), dtype=out_dtype, device=o_dev)
            sl_ms = [
                torch.ops.aten.slice.Tensor(mm_m, 1, off, off + item[2])
                for off, item in zip(offsets, items, strict=True)
            ]
            return cat_m, t_m, cat_b_m, mm_m, sl_ms

        if fake_mode is not None:
            with fake_mode:
                cat_meta, t_meta, cat_b_meta, mm_meta, slice_metas = build_metas()
        else:
            cat_meta, t_meta, cat_b_meta, mm_meta, slice_metas = build_metas()

        with graph.inserting_before(first_mm):
            cat_inputs: list[torch.fx.Node] = []
            for _, w_src, n, _, needs_t, _, _ in items:
                if needs_t:
                    t_in = graph.call_function(torch.ops.aten.t.default, (w_src,))
                    t_in.meta["val"] = _meta_like(first_w_val, (n, k), first_w_val.dtype)
                    cat_inputs.append(t_in)
                else:
                    cat_inputs.append(w_src)
            cat_w = graph.call_function(torch.ops.aten.cat.default, (cat_inputs, 0))
            cat_w.meta[ABSORBED_WEIGHT] = True
            cat_w.meta["val"] = cat_meta
            t_w = graph.call_function(torch.ops.aten.t.default, (cat_w,))
            t_w.meta["val"] = t_meta
            if is_addmm:
                bias_inputs = [item[6] for item in items]
                cat_b = graph.call_function(torch.ops.aten.cat.default, (bias_inputs, 0))
                cat_b.meta[ABSORBED_WEIGHT] = True
                cat_b.meta["val"] = cat_b_meta
                fused_mm = graph.call_function(torch.ops.aten.addmm.default, (cat_b, act, t_w))
            else:
                fused_mm = graph.call_function(torch.ops.aten.mm.default, (act, t_w))
            fused_mm.meta["val"] = mm_meta
            slices: list[tuple[torch.fx.Node, torch.fx.Node]] = []
            for (mm_node, _, n, _, _, _, _), off, sl_meta in zip(items, offsets, slice_metas, strict=True):
                sl = graph.call_function(torch.ops.aten.slice.Tensor, (fused_mm, 1, off, off + n))
                sl.meta["val"] = sl_meta
                slices.append((mm_node, sl))

        dirty_views: set[torch.fx.Node] = set()
        for mm_node, sl in slices:
            mm_node.replace_all_uses_with(sl)
            dirty_views.update(user for user in sl.users if _is_view(user))

        if dirty_views:
            from torch.utils._pytree import tree_map

            def _node_meta_val(arg: Any) -> Any:
                return _val(arg) if isinstance(arg, torch.fx.Node) else arg

            for node in graph.nodes:
                if node not in dirty_views:
                    continue
                if node.op == "call_function" and node.target is torch.ops.aten.view.default:
                    node.target = torch.ops.aten.reshape.default
                re_args = tree_map(_node_meta_val, node.args)
                re_kwargs = tree_map(_node_meta_val, node.kwargs)
                try:
                    if fake_mode is not None:
                        with fake_mode:
                            updated = (
                                node.target(*re_args, **re_kwargs)
                                if node.op == "call_function"
                                else getattr(re_args[0], str(node.target))(*re_args[1:], **re_kwargs)
                            )
                    else:
                        updated = (
                            node.target(*re_args, **re_kwargs)
                            if node.op == "call_function"
                            else getattr(re_args[0], str(node.target))(*re_args[1:], **re_kwargs)
                        )
                    node.meta["val"] = updated
                    if "example_value" in node.meta:
                        node.meta["example_value"] = updated
                except Exception:  # noqa: BLE001 - best-effort metadata propagation
                    pass
                dirty_views.update(user for user in node.users if _is_view(user))

        fused += 1

    if not fused:
        return prepared, 0
    graph.eliminate_dead_code()
    graph_module.recompile()
    return replace(prepared, graph=graph_module), fused
