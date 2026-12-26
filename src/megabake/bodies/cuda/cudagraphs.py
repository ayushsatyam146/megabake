"""CUDA graphs of compiled callables (``TargetBackend.wrap_cudagraphs``).

``cudagraph_tree_runner`` wraps a boxed callable (``fn(list_of_inputs)``) in
PyTorch's ``cudagraphify_impl`` (``cudagraph_trees``), the replay path
Inductor uses for ``mode="max-autotune"``. MegaBake's backend wraps its
megakernel with it (``wrap_cudagraph_trees``), so a MegaBake call replays
through the same code as an Inductor call compiled with its own CUDA graphs.
"""

from __future__ import annotations

import operator
import os
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.utils._pytree as pytree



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
    fast_static_cg = os.environ.get("MEGABAKE_FAST_STATIC_CG", "1") == "1"
    static_idxs = tuple(sorted(parameter_positions | state_positions))
    copy_idxs = tuple(i for i in range(input_count) if i not in (parameter_positions | state_positions))
    static_getter = operator.itemgetter(*static_idxs) if len(static_idxs) >= 2 else None
    tensor_data_ptr = torch.Tensor.data_ptr
    direct: dict[str, Any] = {
        "ready": False,
        "failed": False,
        "warmed": 0,
        "static_ptrs": None,
        "copy_meta": None,
        "copy_bufs": None,
        "graph": None,
        "outputs": None,
    }

    def _can_use_direct(args: tuple[Any, ...]) -> bool:
        if not fast_static_cg or direct["failed"] or torch.cuda.is_current_stream_capturing():
            return False
        for i in static_idxs:
            t = args[i]
            if not isinstance(t, torch.Tensor) or not t.is_cuda:
                return False
        for i in copy_idxs:
            t = args[i]
            if not isinstance(t, torch.Tensor) or not t.is_cuda:
                return False
        return True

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
        if direct["ready"] and fast_static_cg and not torch.cuda.is_current_stream_capturing():
            s_ptrs = (
                tuple(map(tensor_data_ptr, static_getter(args)))
                if static_getter is not None
                else tuple(args[i].data_ptr() for i in static_idxs)
            )
            if s_ptrs == direct["static_ptrs"]:
                copy_bufs = direct["copy_bufs"]
                c_meta = direct["copy_meta"]
                ok = True
                for pos, idx in enumerate(copy_idxs):
                    t = args[idx]
                    if not isinstance(t, torch.Tensor) or not t.is_cuda or (t.shape, t.dtype) != c_meta[pos]:
                        ok = False
                        break
                if ok:
                    for pos, idx in enumerate(copy_idxs):
                        t = args[idx]
                        buf = copy_bufs[pos]
                        if t.data_ptr() != buf.data_ptr():
                            buf.copy_(t, non_blocking=True)
                    calls_before = state.begin_external_call()
                    direct["graph"].replay()
                    state.end_external_call(calls_before)
                    return direct["outputs"]
        if not direct["ready"] and _can_use_direct(args):
            if direct["warmed"] == 0:
                direct["warmed"] = 1
                return forward(*args)
            try:
                copy_bufs = tuple(args[i].detach().clone() for i in copy_idxs)
                cap_args = list(args)
                for pos, idx in enumerate(copy_idxs):
                    cap_args[idx] = copy_bufs[pos]
                cap_stream = torch.cuda.Stream()
                cap_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(cap_stream):
                    # One warmup on the capture stream so cublas/driver state is ready
                    # without mutating user KV state (skip warmup — already warmed on default stream;
                    # only record the single megakernel launch into the graph).
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        cap_out = forward(*cap_args)
                torch.cuda.current_stream().wait_stream(cap_stream)
                direct["static_ptrs"] = tuple(args[i].data_ptr() for i in static_idxs)
                direct["copy_meta"] = tuple((args[i].shape, args[i].dtype) for i in copy_idxs)
                direct["copy_bufs"] = copy_bufs
                direct["graph"] = g
                direct["outputs"] = cap_out
                direct["ready"] = True
                calls_before = state.begin_external_call()
                g.replay()
                state.end_external_call(calls_before)
                return cap_out
            except Exception:  # noqa: BLE001 - fall back seamlessly to cudagraph_trees
                direct["failed"] = True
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
