"""One CUDA-graph replay wrapper for every compiled callable.

``cudagraph_tree_runner`` wraps a boxed callable (``fn(list_of_inputs)``) in
PyTorch's ``cudagraphify_impl`` (``cudagraph_trees``), the replay path
Inductor uses for ``mode="max-autotune"``. MegaBake's backend wraps its
megakernel with it, and ``benchmark_harness.compile_same_post_grad`` wraps
Inductor's and MegaBake's compilations of one post-grad graph with it, so
both replay through the same code with the same static and mutated inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.utils._pytree as pytree


def mutated_placeholder_positions(graph: torch.fx.GraphModule) -> tuple[int, ...]:
    """Positions of the placeholders an op of ``graph`` writes in place
    (``copy_`` of a mutated input, an ``index_put_`` the reinplacing pass
    made, any op whose schema writes the argument)."""
    placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
    written: set[torch.fx.Node] = set()
    for node in graph.graph.nodes:
        schema = getattr(node.target, "_schema", None)
        if node.op != "call_function" or schema is None or not schema.is_mutable:
            continue
        for argument, declared in zip(node.args, schema.arguments):
            if (
                isinstance(argument, torch.fx.Node)
                and declared.alias_info is not None
                and declared.alias_info.is_write
            ):
                written.add(argument)
    return tuple(index for index, node in enumerate(placeholders) if node in written)


def output_stack_traces(graph: torch.fx.GraphModule) -> list[str | None]:
    """One stack trace per graph output, as Inductor records them;
    cudagraph_trees uses them in its diagnostics and requires one per output."""
    output_node = next(node for node in graph.graph.nodes if node.op == "output")
    traces = output_node.meta.get("output_stack_traces")
    if traces:
        return list(traces)
    return [
        argument.stack_trace if isinstance(argument, torch.fx.Node) else None
        for argument in pytree.tree_flatten(output_node.args[0])[0]
    ]


def cudagraph_tree_runner(
    boxed: Callable[[list[Any]], Any],
    example_inputs: Sequence[Any],
    graph: torch.fx.GraphModule,
    static_input_idxs: Sequence[int],
    mutated_input_idxs: Sequence[int],
) -> Callable[[list[Any]], Any]:
    """``boxed`` replayed through ``cudagraphify_impl``: the first calls warm
    up and record, later calls replay. ``static_input_idxs`` (parameters and
    inputs written in place) keep their addresses in the graph; other inputs
    are copied into it each call. ``graph`` supplies the placeholder and
    output metadata cudagraph_trees reports with."""
    from torch._inductor.cudagraph_trees import cudagraphify_impl
    from torch._inductor.cudagraph_utils import get_placeholder_info

    device_index = next(
        (
            value.device.index or 0
            for value in example_inputs
            if isinstance(value, torch.Tensor) and value.device.type == "cuda"
        ),
        0,
    )
    return cudagraphify_impl(
        boxed,
        list(example_inputs),
        sorted(static_input_idxs),
        device_index=device_index,
        stack_traces=output_stack_traces(graph),
        is_backward=False,
        is_inference=True,
        constants=(),
        placeholders=tuple(get_placeholder_info(graph.graph)),
        mutated_input_idxs=tuple(sorted(mutated_input_idxs)),
    )
