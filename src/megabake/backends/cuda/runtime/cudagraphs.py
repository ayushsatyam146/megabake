"""Direct-ring CUDAGraph capture and zero-copy replay (``TargetBackend.wrap_execution``).

Single canonical CUDA graph replay engine for table-launched megakernels:
captures one ``torch.cuda.CUDAGraph`` and patches non-aliased small dynamic
inputs and freshly allocated outputs straight into the 64-slot pinned
host-mapped ring with amortized per-slot CUDA event guards, guaranteeing
non-aliased output safety and PyTorch mutation contracts with clean
non-graphed fallback to ``forward``.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.utils._pytree as pytree

from ....binding import is_capturable_table_launch
from .session import DirectGraphRingSpec


class _GraphToggle:
    """Mutable flag allowing callers to disable CUDAGraph replay at runtime."""

    def __init__(self, enabled: bool = True) -> None:
        self.val = enabled

    def disable(self) -> None:
        self.val = False

    def __bool__(self) -> bool:
        return self.val


@dataclass
class _DirectGraphState:
    ready: bool = False
    failed: bool = False
    warmed: bool = False
    stream_id: int = 0
    captured_uploads: int = 0
    static_ptrs: tuple[int, ...] = ()
    state_storage_ptrs: frozenset[int] = frozenset()
    copy_meta: tuple[tuple[torch.Size, torch.dtype], ...] = ()
    copy_strides: tuple[tuple[int, ...], ...] = ()
    copy_bufs: tuple[torch.Tensor, ...] = ()
    copy_buf_ptrs: tuple[int, ...] = ()
    ring_spec: DirectGraphRingSpec | None = None
    graph: torch.cuda.CUDAGraph | None = None
    outputs: Any = None


def _clone_non_state_outputs(outputs: Any, state_storage_ptrs: frozenset[int]) -> Any:
    return pytree.tree_map_only(
        torch.Tensor,
        lambda t: t if t.untyped_storage().data_ptr() in state_storage_ptrs else t.clone(),
        outputs,
    )


def _reconstruct_ring_outputs(
    ring_spec: DirectGraphRingSpec,
    fresh_outs: list[torch.Tensor],
    args: tuple[Any, ...],
    output_tree_spec: Any,
) -> Any:
    out_map = ring_spec.output_graph_map
    assert out_map is not None
    first_out = ring_spec.output_num_inputs + 1
    if len(out_map) == 1 and out_map[0][4] and out_map[0][0] == first_out:
        return pytree.tree_unflatten((fresh_outs[0],), output_tree_spec)
    ws_base = ring_spec.workspace_base
    built = []
    for pos_r, shape, stride, elem_off, is_root in out_map:
        root = (
            fresh_outs[pos_r - first_out]
            if pos_r >= first_out
            else (ws_base if pos_r == first_out - 1 else args[pos_r])
        )
        built.append(
            root if is_root else root.as_strided(shape, stride, root.storage_offset() + elem_off)
        )
    return pytree.tree_unflatten(tuple(built), output_tree_spec)


def wrap_direct_cudagraph(
    forward: Callable[..., Any],
    inner_compiled: Callable[..., Any],
    dynamo_graph: Any,
    original_context: Any,
    original_inputs: Sequence[Any],
    compiled_kernel: Any,
) -> Callable[..., Any]:
    """Wrap a table-launched megakernel callable in direct-ring CUDAGraph replay."""
    if not is_capturable_table_launch(compiled_kernel):
        return forward
    input_count = len(original_context.input_order)
    placeholders = [node for node in dynamo_graph.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != input_count or len(original_inputs) != input_count:
        return forward

    param_positions = {
        i for i, name in enumerate(original_context.input_order)
        if name in original_context.parameter_names
    }
    state_ids = {b.value_id for b in compiled_kernel.plan.storage.bindings if b.kind == "state"}
    graph_inputs = compiled_kernel.plan.graph.inputs if compiled_kernel.plan.graph is not None else ()
    state_positions = {i for i, vid in enumerate(graph_inputs[:input_count]) if vid in state_ids}
    static_set = param_positions | state_positions
    static_idxs = tuple(sorted(static_set))
    copy_idxs = tuple(i for i in range(input_count) if i not in static_set)
    all_idxs = (*static_idxs, *copy_idxs)
    static_getter = operator.itemgetter(*static_idxs) if len(static_idxs) >= 2 else None
    tensor_data_ptr = torch.Tensor.data_ptr
    output_tree_spec = original_context.runtime_output_tree_spec or original_context.output_tree_spec
    enabled = _GraphToggle(True)
    cg = _DirectGraphState()

    def _replay_ring(state: Any, args: tuple[Any, ...], stream: torch.cuda.Stream) -> Any:
        ring_spec = cg.ring_spec
        assert ring_spec is not None and cg.graph is not None
        call_index, entry = state.next_ring_slot()
        rows = ring_spec.rows
        keep: list[torch.Tensor] = []
        for pos, idx in enumerate(copy_idxs):
            t = args[idx]
            upd = ring_spec.input_updates[pos]
            t_ptr = t.data_ptr()
            if (
                upd is not None
                and t.stride() == cg.copy_strides[pos]
                and t.nbytes <= ring_spec.max_zero_copy_bytes
                and (t_ptr % ring_spec.required_alignments[pos]) == 0
            ):
                for col, off in upd:
                    rows[entry, col] = t_ptr + off
                keep.append(t)
            else:
                buf_ptr = cg.copy_buf_ptrs[pos]
                if t_ptr != buf_ptr:
                    cg.copy_bufs[pos].copy_(t, non_blocking=True)
                if upd is not None:
                    for col, off in upd:
                        rows[entry, col] = buf_ptr + off
        fresh_outs: list[torch.Tensor] | None = None
        if ring_spec.output_updates is not None:
            assert ring_spec.output_layouts is not None
            alloc, dev = ring_spec.allocate_output, ring_spec.output_device
            fresh_outs = [alloc(layout, dev) for layout in ring_spec.output_layouts]
            for out_t, upd in zip(fresh_outs, ring_spec.output_updates, strict=True):
                out_ptr = out_t.data_ptr()
                for col, off in upd:
                    rows[entry, col] = out_ptr + off
            keep.extend(fresh_outs)
        rows[entry, 0] = call_index
        cg.graph.replay()
        state.record_ring_event(call_index, entry, stream, keep)
        if fresh_outs is not None:
            return _reconstruct_ring_outputs(ring_spec, fresh_outs, args, output_tree_spec)
        return _clone_non_state_outputs(cg.outputs, cg.state_storage_ptrs)

    def _capture_and_run(state: Any, args: tuple[Any, ...], stream: torch.cuda.Stream) -> Any:
        copy_bufs = tuple(args[i].detach().clone() for i in copy_idxs)
        cap_args = list(args)
        for pos, idx in enumerate(copy_idxs):
            cap_args[idx] = copy_bufs[pos]
        rings_before = state.captured_ring_count
        cap_stream = torch.cuda.Stream()
        cap_stream.wait_stream(stream)
        with torch.cuda.stream(cap_stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cap_out = forward(*cap_args)
        stream.wait_stream(cap_stream)
        ring_spec = (
            state.direct_graph_ring_spec(copy_idxs, max_direct_input_count=input_count)
            if state.captured_ring_count == rings_before + 1
            else None
        )
        cg.stream_id = stream.cuda_stream
        cg.captured_uploads = state.address_table_uploads
        cg.static_ptrs = tuple(args[i].data_ptr() for i in static_idxs)
        cg.state_storage_ptrs = frozenset(
            args[i].untyped_storage().data_ptr() for i in static_idxs if isinstance(args[i], torch.Tensor)
        )
        cg.copy_meta = tuple((args[i].shape, args[i].dtype) for i in copy_idxs)
        cg.copy_strides = tuple(buf.stride() for buf in copy_bufs)
        cg.copy_bufs = copy_bufs
        cg.copy_buf_ptrs = tuple(buf.data_ptr() for buf in copy_bufs)
        cg.ring_spec = ring_spec
        cg.graph = graph
        cg.outputs = None if (ring_spec is not None and ring_spec.output_updates is not None) else cap_out
        cg.ready = True
        if ring_spec is not None:
            call_index, entry = state.next_ring_slot()
            graph.replay()
            cap_tensors = [x for x in pytree.tree_flatten(cap_out)[0] if isinstance(x, torch.Tensor)]
            state.record_ring_event(call_index, entry, stream, cap_tensors)
        else:
            calls_before = state.begin_external_call()
            graph.replay()
            state.end_external_call(calls_before)
        return _clone_non_state_outputs(cap_out, cg.state_storage_ptrs)

    def wrapped(*args: Any) -> Any:
        if not enabled or len(args) != input_count:
            return forward(*args)
        state = getattr(inner_compiled, "megabake_runtime_state", None)
        if state is None:
            forward.megabake_prepare_runtime(*args)
            state = inner_compiled.megabake_runtime_state
        stream = torch.cuda.current_stream()
        if cg.ready and not torch.cuda.is_current_stream_capturing() and stream.cuda_stream == cg.stream_id:
            s_ptrs = (
                tuple(map(tensor_data_ptr, static_getter(args)))
                if static_getter is not None
                else tuple(args[i].data_ptr() for i in static_idxs)
            )
            if s_ptrs == cg.static_ptrs and all(
                isinstance(args[idx], torch.Tensor)
                and args[idx].is_cuda
                and (args[idx].shape, args[idx].dtype) == cg.copy_meta[pos]
                for pos, idx in enumerate(copy_idxs)
            ):
                if state.address_table_uploads != cg.captured_uploads:
                    forward.megabake_prepare_runtime(*args)
                    cg.captured_uploads = state.address_table_uploads
                if cg.ring_spec is not None:
                    return _replay_ring(state, args, stream)
                for pos, idx in enumerate(copy_idxs):
                    if args[idx].data_ptr() != cg.copy_buf_ptrs[pos]:
                        cg.copy_bufs[pos].copy_(args[idx], non_blocking=True)
                calls_before = state.begin_external_call()
                assert cg.graph is not None
                cg.graph.replay()
                state.end_external_call(calls_before)
                return _clone_non_state_outputs(cg.outputs, cg.state_storage_ptrs)
        if (
            not cg.ready
            and not cg.failed
            and not torch.cuda.is_current_stream_capturing()
            and all(isinstance(args[i], torch.Tensor) and args[i].is_cuda for i in all_idxs)
        ):
            if not cg.warmed:
                cg.warmed = True
                return forward(*args)
            try:
                return _capture_and_run(state, args, stream)
            except Exception:  # noqa: BLE001 - fall back cleanly to non-graphed forward
                cg.failed = True
        return forward(*args)

    wrapped.megabake_cudagraphs = True
    wrapped.megabake_disable_cudagraphs = enabled
    wrapped.megabake_eager_callable = forward
    for attr in (
        "megabake_compiled", "megabake_trace", "megabake_context",
        "megabake_compile_us", "megabake_cache_hit", "megabake_hoisted",
    ):
        if hasattr(forward, attr):
            setattr(wrapped, attr, getattr(forward, attr))
    return wrapped


__all__ = ["wrap_direct_cudagraph"]
