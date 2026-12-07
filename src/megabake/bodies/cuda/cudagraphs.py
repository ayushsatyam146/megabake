"""CUDA graphs of compiled callables (``TargetBackend.wrap_cudagraphs`` and
``TargetBackend.graphed``).

``cudagraph_tree_runner`` wraps a boxed callable (``fn(list_of_inputs)``) in
PyTorch's ``cudagraphify_impl`` (``cudagraph_trees``), the replay path
Inductor uses for ``mode="max-autotune"``. MegaBake's backend wraps its
megakernel with it (``wrap_cudagraph_trees``), so a MegaBake call replays
through the same code as an Inductor call compiled with its own CUDA graphs.
``GraphedCall`` captures one call in a plain ``torch.cuda.CUDAGraph``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.utils._pytree as pytree

from ...diagnostics import CompilerDiagnostic, CompilerError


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


def wrap_cudagraph_trees(
    forward: Callable[..., Any],
    inner_compiled: Callable[..., Any],
    dynamo_graph: Any,
    original_context: Any,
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
    from ...compiler import is_capturable_table_launch

    if not is_capturable_table_launch(compiled_kernel):
        return forward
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
    placeholders = [node for node in dynamo_graph.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != input_count or len(original_inputs) != input_count:
        return forward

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

    cg_runner = cudagraph_tree_runner(
        boxed_forward,
        original_inputs,
        dynamo_graph,
        static_input_idxs=parameter_positions | state_positions,
        mutated_input_idxs=state_positions,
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


class GraphedCall:
    """One MegaBake call captured in a CUDA graph; made by ``graphed``."""

    def __init__(self, function: Callable[..., Any], args: tuple[Any, ...], warmup: int):
        from ...runtime import recording_graph_launches

        # The graph retains kernel handles, so their compiled owner must stay alive.
        self._function = function
        self._inputs, self._spec = pytree.tree_flatten(args)
        saved = [leaf.clone() if isinstance(leaf, torch.Tensor) else None for leaf in self._inputs]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                function(*args)
            # Warm-up calls advance stateful arguments (KV caches); undo them.
            for leaf, original in zip(self._inputs, saved, strict=True):
                if original is not None:
                    leaf.copy_(original)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        del saved
        self._graph = torch.cuda.CUDAGraph()
        with recording_graph_launches() as launched:
            with torch.cuda.graph(self._graph):
                self.output = function(*args)
            self._states = tuple(dict.fromkeys(launched))
        if not self._states:
            raise CompilerError(
                CompilerDiagnostic(
                    "callable-binding",
                    "the captured call launched no MegaBake kernel",
                    requirement="a MegaBake-compiled function",
                )
            )

    def __call__(self, *args: Any) -> Any:
        leaves, spec = pytree.tree_flatten(args)
        if spec != self._spec:
            raise ValueError("a graphed call takes the argument structure it was captured with")
        for given, captured in zip(leaves, self._inputs, strict=True):
            if given is captured:
                continue
            if not isinstance(captured, torch.Tensor):
                if given != captured:
                    raise ValueError(f"graphed call captured {captured!r}, got {given!r}")
            elif given.shape != captured.shape or given.dtype != captured.dtype:
                raise ValueError(
                    f"graphed call captured a {captured.dtype} {tuple(captured.shape)} tensor, "
                    f"got {given.dtype} {tuple(given.shape)}"
                )
            else:
                captured.copy_(given)
        for state in self._states:
            state.graph_replayed()
        self._graph.replay()
        return self.output
