"""CUDA runtime session for a compiled megakernel (``backends.base.RuntimeSession``).

Manages bound tensors, static/dynamic device address tables, the 64-slot pinned
host-mapped dynamic address ring, TMA descriptor tables, cooperative ready state,
and zero-copy direct-ring CUDAGraph patching specs (``DirectGraphRingSpec``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from ....codegen import GeneratedKernelModule
from ....diagnostics import CompilerDiagnostic, CompilerError
from ....graph import ComputeGraph, root_storage_id
from ....plan import KernelPlan
from ..interface import TableGemmAdapter
from ..platform import cuda, cutlass, from_dlpack
from .metadata import CudaLaunchMetadata, cuda_metadata
from .primitives import DESCRIPTORS_PER_GEMM, TENSORMAP_INT64_STRIDE, stream_is_capturing
from .state import (
    DYNAMIC_ADDRESS_RING,
    make_ready,
    register_stall_region,
    reset_ready,
    stall_region_words,
)

# Barrier and turnstile epochs stay below signed int32's maximum.
_MAX_EPOCH = 2**31 - 1
# Table GEMM row layout: (variant, A, B, C, bias + 1, second_A + 1, epilogue_kind, *fused).
_GEMM_SECOND_A_COLUMN = 5
_MAX_ACTIVE_CLUSTERS_BY_DEVICE: dict[int, Any] = {}


@dataclass(frozen=True)
class DirectGraphRingSpec:
    """Immutable patching specification for zero-copy direct-ring CUDAGraph replay."""

    ring: torch.Tensor
    rows: np.ndarray
    ring_size: int
    input_updates: tuple[tuple[tuple[int, int], ...] | None, ...]
    required_alignments: tuple[int, ...]
    max_zero_copy_bytes: int
    output_layouts: tuple[Any, ...] | None
    output_updates: tuple[tuple[tuple[int, int], ...], ...] | None
    output_graph_map: (
        tuple[tuple[int, tuple[int, ...], tuple[int, ...], int, bool], ...] | None
    )
    output_num_inputs: int
    output_device: torch.device
    workspace_base: torch.Tensor
    allocate_output: Callable[[Any, torch.device], torch.Tensor]


@dataclass(frozen=True)
class _GemmTemplateEntry:
    adapter: TableGemmAdapter
    splits: int
    operands: tuple[torch.Tensor, ...]


@dataclass
class _TableRebind:
    """Address-table slots and graph outputs expressed as offsets from per-call roots."""

    inputs: list[torch.Tensor]
    output_layouts: list[Any]
    output_ids: list[str]
    slot_roots: np.ndarray
    slot_offsets: np.ndarray
    empty_slots: np.ndarray
    graph_outputs: tuple[tuple[int, tuple[int, ...], tuple[int, ...], int, bool], ...]
    pointers: np.ndarray | None = None

    def addresses(self, roots: Sequence[torch.Tensor]) -> np.ndarray:
        self.pointers = np.fromiter(
            (t.data_ptr() for t in roots), dtype=np.int64, count=len(roots)
        )
        return self.slot_addresses()

    def slot_addresses(self) -> np.ndarray:
        assert self.pointers is not None
        addresses = self.pointers[self.slot_roots] + self.slot_offsets
        addresses[self.empty_slots] = 0
        return addresses


@dataclass
class _DeviceTables:
    """Lazily allocated device-side tables and host-mapped eager ring for a session."""

    address_table: tuple[torch.Tensor, Any] | None = None
    address_mirror: np.ndarray | None = None
    ready_view: tuple[torch.Tensor, Any] | None = None
    phase_table: tuple[torch.Tensor, Any] | None = None
    gemm_table: tuple[torch.Tensor, Any] | None = None
    dynamic_slot_table: tuple[torch.Tensor, Any] | None = None
    phase_scratch: tuple[tuple[torch.Tensor, Any], tuple[torch.Tensor, Any]] | None = None
    tma_descriptors: tuple[torch.Tensor, Any] | None = None
    dynamic_ring: tuple[torch.Tensor, np.ndarray] | None = None


@dataclass
class _RingGuard:
    """Per-slot CUDA event guards and tensor keepalives for direct-ring CUDAGraph replay."""

    events: list[torch.cuda.Event | None] = field(
        default_factory=lambda: [None] * DYNAMIC_ADDRESS_RING
    )
    keepalive: list[tuple[torch.Tensor, ...] | None] = field(
        default_factory=lambda: [None] * DYNAMIC_ADDRESS_RING
    )
    sweep: int = 0

    def acquire(self, entry: int) -> None:
        ev = self.events[entry]
        if ev is not None and not ev.query():
            ev.synchronize()
        self.keepalive[entry] = None
        # Periodic O(1) amortized FIFO sweep (every 8 calls) releases completed
        # slots without adding event queries to 7/8 steady-state replays.
        if (entry & 7) == 0:
            sweep = self.sweep
            while sweep != entry:
                if self.keepalive[sweep] is not None:
                    sev = self.events[sweep]
                    if sev is not None and not sev.query():
                        break
                    self.keepalive[sweep] = None
                sweep = (sweep + 1) % DYNAMIC_ADDRESS_RING
            self.sweep = sweep

    def record(
        self, entry: int, stream: torch.cuda.Stream, keep: Sequence[torch.Tensor] | None
    ) -> None:
        ev = self.events[entry]
        if ev is None:
            ev = torch.cuda.Event()
            self.events[entry] = ev
        ev.record(stream)
        self.keepalive[entry] = tuple(keep) if keep else None

    def drain(self) -> None:
        for i, ev in enumerate(self.events):
            if ev is not None and not ev.query():
                ev.synchronize()
            self.events[i] = None
            self.keepalive[i] = None
        self.sweep = 0


class CudaRuntimeSession:
    """Bound execution state of one compiled CUDA megakernel, rebound per call."""

    def __init__(
        self,
        plan: KernelPlan,
        generated: GeneratedKernelModule,
        input_tensors: Mapping[str, torch.Tensor],
        ready: torch.Tensor,
        max_active_clusters: Any | None,
        workspace: Mapping[str, torch.Tensor],
        workspace_base: torch.Tensor,
        gemm_adapters: Mapping[str, TableGemmAdapter] | None = None,
    ) -> None:
        self.plan = plan
        self.generated = generated
        self.input_tensors: Mapping[str, torch.Tensor] = input_tensors
        self.ready = ready
        self.workspace = workspace
        self.workspace_base = workspace_base
        self.outputs: dict[str, torch.Tensor] = {}
        self.address_table_uploads = 0
        self._values: dict[str, torch.Tensor] = {}
        self._values_stale = False
        self._allocated_outputs: dict[str, Any] = {}
        self._gemm_adapters: dict[str, TableGemmAdapter] = dict(gemm_adapters or {})
        self._gemm_templates: tuple[_GemmTemplateEntry, ...] = ()
        self._max_active_clusters = max_active_clusters
        self._tables = _DeviceTables()
        self._ring_guard = _RingGuard()
        self._eager_ring_guard = _RingGuard()
        self._gemm_view_cache: dict[int, tuple[tuple[tuple[Any, ...], ...], tuple[Any, ...]]] = {}
        self._checked_layouts: dict[int, tuple[Any, ...]] = {}
        self._table_rebind: _TableRebind | None = None
        self._slot_addresses: np.ndarray | None = None
        self._resolved_index: np.ndarray | None = None
        self._dynamic_slot_indices: np.ndarray | None = None
        self._gemm_slots: np.ndarray | None = None
        self._pending_dynamic_addresses: np.ndarray | None = None
        self._calls = 0
        self._prepared_calls = 0
        self._calls_run = 0
        self._table_argument_cache: tuple[tuple[Any, ...], tuple[Any, ...], int] | None = None
        self._packed_arguments: tuple[Any, Any, Any] | None = None
        self._graph_rings: list[torch.Tensor] = []
        self._graph_ring_counter = 0

    @classmethod
    def create(
        cls,
        plan: KernelPlan,
        generated: GeneratedKernelModule,
        input_tensors: Mapping[str, torch.Tensor],
        *,
        max_active_clusters: Any | None = None,
        sync_state: torch.Tensor | None = None,
        gemm_adapters: Mapping[str, TableGemmAdapter] | None = None,
    ) -> CudaRuntimeSession:
        if plan.graph is None:
            raise _binding_error("plan is missing its source graph", req="source graph")
        device = next(iter(input_tensors.values())).device
        ready = sync_state if sync_state is not None else make_ready(plan.launch.worker_count, device)
        workspace_base = torch.empty(plan.storage.workspace_bytes, dtype=torch.uint8, device=device)
        workspace = {
            a.storage_id: _workspace_view(workspace_base, a) for a in plan.storage.workspace
        }
        session = cls(
            plan,
            generated,
            input_tensors,
            ready,
            _max_active_clusters(generated) if max_active_clusters is None else max_active_clusters,
            workspace,
            workspace_base,
            gemm_adapters=_resolve_gemm_adapters(plan, gemm_adapters),
        )
        session._refresh_values(input_tensors)
        return session

    @property
    def captured_ring_count(self) -> int:
        return self._graph_ring_counter

    @property
    def gemm_template_tensors(self) -> tuple[tuple[torch.Tensor, ...], ...]:
        return tuple(entry.operands for entry in self._gemm_templates)

    @property
    def values(self) -> dict[str, torch.Tensor]:
        if self._values_stale:
            self._values_stale = False
            outputs = {vid: self._values[vid] for vid in self._allocated_outputs}
            self._refresh_values(self.input_tensors, reuse_outputs=outputs)
        return self._values

    def rebind(
        self,
        input_tensors: Mapping[str, torch.Tensor],
        ordered: Sequence[torch.Tensor] | None = None,
    ) -> None:
        if self._table_rebind is not None and self._fast_table_rebind(input_tensors, ordered):
            return
        self._refresh_values(input_tensors)

    def reset_sync_state(self) -> None:
        """Synchronize in-flight ring launches and reset cooperative barrier/call state."""
        self._ring_guard.drain()
        self._eager_ring_guard.drain()
        reset_ready(self.ready)
        self._calls = 0

    def begin_external_call(self) -> int:
        self._wrap_calls()
        return self._calls

    def end_external_call(self, calls_before: int) -> None:
        if self._calls == calls_before:
            self._calls += 1

    def next_ring_slot(self) -> tuple[int, int]:
        """Reserve the next direct-ring slot, waiting on its prior launch if in flight."""
        call_index = self.begin_external_call()
        entry = call_index % DYNAMIC_ADDRESS_RING
        self._ring_guard.acquire(entry)
        return call_index, entry

    def record_ring_event(
        self,
        call_index: int,
        entry: int,
        stream: torch.cuda.Stream,
        keepalive: Sequence[torch.Tensor] | None = None,
    ) -> None:
        """Record completion event and tensor keepalive for a direct-ring replay slot."""
        self._ring_guard.record(entry, stream, keepalive)
        self.end_external_call(call_index)

    def direct_graph_ring_spec(
        self,
        copy_idxs: Sequence[int],
        *,
        max_zero_copy_bytes: int = 65536,
        max_direct_input_count: int | None = None,
    ) -> DirectGraphRingSpec | None:
        """Build a zero-copy patching spec for the most recently captured CUDA graph."""
        graph = self.plan.graph
        if graph is None or not self._graph_rings or self._dynamic_slot_indices is None:
            return None
        ring = self._graph_rings[-1]
        launch = self.generated.launch
        dynamic_slots = self._dynamic_slot_indices
        if dynamic_slots.size == 0:
            return None

        resolved = (
            self._resolved_index
            if self._resolved_index is not None
            else np.arange(len(launch.tensors), dtype=np.int64)
        )
        dynamic_list = [int(s) for s in dynamic_slots.tolist()]
        dynamic_set = set(dynamic_list)
        meta = cuda_metadata(launch)
        gemm_set = {int(s) for s in self._gemm_slot_indices().tolist()}
        base_to_expanded: dict[int, list[int]] = {}
        for exp_idx, base_idx in enumerate(resolved.tolist()):
            base_to_expanded.setdefault(int(base_idx), []).append(exp_idx)
        exp_to_col = {exp_idx: 1 + d_pos for d_pos, exp_idx in enumerate(dynamic_list)}
        values = self.values

        def _collect(
            target_vid: str, target_tensor: torch.Tensor, *, allow_gemm: bool
        ) -> tuple[tuple[tuple[int, int], ...], int] | None:
            storage_ptr = target_tensor.untyped_storage().data_ptr()
            cols: list[tuple[int, int]] = []
            align = 1
            for slot, arg in enumerate(launch.tensors):
                if arg.layout is None:
                    continue
                slot_tensor = values.get(arg.value_id)
                same_root = root_storage_id(graph.values, arg.value_id) == target_vid
                same_storage = (
                    slot_tensor is not None
                    and slot_tensor.untyped_storage().data_ptr() == storage_ptr
                )
                if not same_root and not same_storage:
                    continue
                if slot_tensor is None or not same_storage:
                    return None
                byte_off = slot_tensor.data_ptr() - target_tensor.data_ptr()
                in_gemm = slot in gemm_set
                if in_gemm and (not allow_gemm or (byte_off % 16) != 0):
                    return None
                align = max(align, int(arg.layout.alignment_bytes))
                for exp_idx in base_to_expanded.get(slot, ()):
                    if exp_idx not in dynamic_set:
                        return None
                    ring_col = exp_to_col[exp_idx]
                    if (
                        in_gemm
                        and meta.tma_valid_counter_slot is not None
                        and (ring_col - 1) >= meta.tma_dynamic_count
                    ):
                        return None
                    cols.append((ring_col, int(byte_off)))
            return tuple(cols), align

        output_storages = {
            values[vid].untyped_storage().data_ptr() for vid in graph.outputs if vid in values
        }
        output_roots = {root_storage_id(graph.values, vid) for vid in graph.outputs}
        input_updates: list[tuple[tuple[int, int], ...] | None] = []
        required_alignments: list[int] = []
        for idx in copy_idxs:
            vid = graph.inputs[idx] if idx < len(graph.inputs) else None
            tensor = self.input_tensors.get(vid) if vid is not None else None
            collected = (
                _collect(vid, tensor, allow_gemm=False)
                if (
                    vid is not None
                    and tensor is not None
                    and vid not in output_roots
                    and tensor.untyped_storage().data_ptr() not in output_storages
                )
                else None
            )
            input_updates.append(None if collected is None else collected[0])
            required_alignments.append(1 if collected is None else collected[1])

        output_layouts = output_updates = output_graph_map = None
        output_num_inputs = 0
        rebind = self._table_rebind
        if rebind is not None and rebind.output_ids:
            hoisted_alias = max_direct_input_count is not None and any(
                max_direct_input_count <= pos_r < len(rebind.inputs)
                for pos_r, *_ in rebind.graph_outputs
            )
            per_out: list[tuple[tuple[int, int], ...]] = []
            if not hoisted_alias:
                for out_vid in rebind.output_ids:
                    out_tensor = values.get(out_vid)
                    got = _collect(out_vid, out_tensor, allow_gemm=True) if out_tensor is not None else None
                    if got is None or not got[0]:
                        per_out.clear()
                        break
                    per_out.append(got[0])
            if per_out:
                output_layouts = tuple(rebind.output_layouts)
                output_updates = tuple(per_out)
                output_graph_map = rebind.graph_outputs
                output_num_inputs = len(rebind.inputs)

        if not any(u is not None for u in input_updates) and output_updates is None:
            return None
        if self._graph_rings and self._graph_rings[-1] is ring:
            self._graph_rings.pop()
        self._ring_guard.drain()
        return DirectGraphRingSpec(
            ring=ring,
            rows=ring.numpy(),
            ring_size=DYNAMIC_ADDRESS_RING,
            input_updates=tuple(input_updates),
            required_alignments=tuple(required_alignments),
            max_zero_copy_bytes=max_zero_copy_bytes,
            output_layouts=output_layouts,
            output_updates=output_updates,
            output_graph_map=output_graph_map,
            output_num_inputs=output_num_inputs,
            output_device=self.workspace_base.device,
            workspace_base=self.workspace_base,
            allocate_output=_allocate,
        )

    def tensor_for_value(self, value_id: str) -> torch.Tensor:
        return self.outputs[value_id] if value_id in self.outputs else self.values[value_id]

    def static_upload_needed(self) -> bool:
        t = self._tables
        if t.address_table is None or t.phase_table is None or t.phase_scratch is None:
            return True
        addresses = self._compute_addresses()
        if self._dynamic_slot_indices is None:
            self._dynamic_slot_indices = np.asarray(
                cuda_metadata(self.generated.launch).dynamic_slots, dtype=np.int64
            )
        static_addresses = addresses.copy()
        static_addresses[self._dynamic_slot_indices] = 0
        return not np.array_equal(t.address_mirror, static_addresses)

    def ensure_static_tables(self, stream: Any) -> None:
        self._table_arguments(_as_cu_stream(stream))

    @property
    def compile_arguments(self) -> tuple[Any, ...]:
        return self.arguments(
            cuda.CUstream(torch.cuda.current_stream().cuda_stream), include_constants=True
        )

    def arguments(self, stream: Any, *, include_constants: bool = False) -> tuple[Any, ...]:
        return self._table_arguments(_as_cu_stream(stream), include_constants=include_constants)

    def prepare_launch(self, compiled: Any, stream: torch.cuda.Stream) -> tuple[Any, ...]:
        """Bind launch arguments and populate the dynamic-address ring slot."""
        cu_stream = _as_cu_stream(stream)
        if stream_is_capturing(stream):
            ring = _pinned_address_ring(
                len(cuda_metadata(self.generated.launch).dynamic_slots) + 1,
                self.generated.launch.worker_count,
                _phase_names(self.generated),
            )
            arguments = self._table_arguments(cu_stream, ring=ring)
            assert self._pending_dynamic_addresses is not None
            ring[:, 0] = -1
            ring[:, 1:] = torch.from_numpy(self._pending_dynamic_addresses)
            self._graph_rings.append(ring)
            self._graph_ring_counter += 1
            del self._graph_rings[:-32]
            return (None, arguments, *_pack_arguments(compiled, arguments))
        self._wrap_calls()
        arguments = self._table_arguments(cu_stream)
        call = self._calls
        assert self._tables.dynamic_ring is not None and self._pending_dynamic_addresses is not None
        _host, rows = self._tables.dynamic_ring
        entry = call % DYNAMIC_ADDRESS_RING
        self._eager_ring_guard.acquire(entry)
        rows[entry, 0] = call
        rows[entry, 1 : 1 + len(self._pending_dynamic_addresses)] = self._pending_dynamic_addresses
        self._calls += 1
        self._prepared_calls += 1
        packed = self._packed_arguments
        if packed is None or packed[0] is not arguments:
            packed = (arguments, *_pack_arguments(compiled, arguments))
            self._packed_arguments = packed
        return (call, arguments, packed[1], packed[2])

    def run_launch(self, compiled: Any, token: tuple[Any, ...], stream: torch.cuda.Stream) -> None:
        call, arguments, execution, _ = token
        if execution is not None:
            compiled.run_compiled_program(execution)
        else:
            compiled(*arguments)
        if call is None:
            return
        self._calls_run += 1
        self._eager_ring_guard.record(call % DYNAMIC_ADDRESS_RING, stream, None)

    def launch(self, compiled: Any, stream: torch.cuda.Stream) -> None:
        """Enqueue one launch of ``compiled`` on ``stream`` without blocking."""
        self.run_launch(compiled, self.prepare_launch(compiled, stream), stream)

    # -- internal binding & table management ----------------------------------

    def _wrap_calls(self) -> None:
        meta = cuda_metadata(self.generated.launch)
        stride = max(
            _barrier_epochs(self.generated.launch, meta, len(self.plan.phases))
            * self.plan.launch.worker_count,
            max(meta.turnstile_count, 1),
        )
        if (self._calls + 1) * stride >= _MAX_EPOCH:
            if self._prepared_calls != self._calls_run:
                raise _binding_error(
                    "the call counter wraps while launches are still prepared",
                    req="ordered table launches",
                )
            self.reset_sync_state()

    def _refresh_values(
        self,
        input_tensors: Mapping[str, torch.Tensor],
        reuse_outputs: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        graph = self.plan.graph
        if graph is None:
            raise _binding_error("plan is missing its source graph", req="source graph")
        device = next(iter(input_tensors.values())).device
        values: dict[str, torch.Tensor] = {}
        self._allocated_outputs = {}
        for binding in self.plan.storage.bindings:
            vid = binding.value_id
            if binding.storage_id in self.workspace:
                values[vid] = self.workspace[binding.storage_id]
                continue
            if binding.kind in {"input", "parameter", "state"}:
                values[vid] = input_tensors[vid]
                continue
            if binding.kind in {"alias", "output"}:
                internal = _resolve_alias_source(vid, graph, values, include_self=False)
                if internal is not None and binding.layout is not None:
                    values[vid] = _rebased_view(
                        vid, internal[0], internal[1], graph,
                        shape=binding.layout.shape, strides=binding.layout.strides,
                    )
                    continue
                boundary = _resolve_alias_source(
                    vid, graph, input_tensors, include_self=True, match_whole_alias=False
                )
                if boundary is not None:
                    values[vid] = (
                        boundary[1]
                        if boundary[0] == vid
                        else _rebased_view(vid, boundary[0], boundary[1], graph)
                    )
                    continue
            if binding.kind == "output":
                if binding.layout is None:
                    raise _binding_error(f"output {vid} has no layout", vid, req="output layout")
                values[vid] = (
                    reuse_outputs[vid]
                    if reuse_outputs is not None and vid in reuse_outputs
                    else _allocate(binding.layout, device)
                )
                self._allocated_outputs[vid] = binding.layout
            elif binding.kind == "alias":
                raise _binding_error(f"cannot resolve alias {vid}", vid, req="boundary alias")

        self.input_tensors = input_tensors
        self._values = values
        self._values_stale = False
        self.outputs = {vid: values[vid] for vid in graph.outputs}
        if reuse_outputs is not None:
            return
        self._gemm_templates = self._build_gemm_templates(graph, input_tensors, values)
        self._slot_addresses = None
        self._table_rebind = None

    def _build_gemm_templates(
        self,
        graph: ComputeGraph,
        input_tensors: Mapping[str, torch.Tensor],
        values: Mapping[str, torch.Tensor],
    ) -> tuple[_GemmTemplateEntry, ...]:
        meta = cuda_metadata(self.generated.launch)
        template_phases = set(meta.gemm_template_phases)
        table_launch = self.generated.launch.launch_policy == "megabake_cooperative_table"
        selected_by_region = {sel.region_id: sel for sel in self.plan.selection.selections}
        explicit_splits = meta.gemm_splits
        entries: list[_GemmTemplateEntry] = []
        for phase in self.plan.phases:
            adapter = self._gemm_adapters.get(phase.body.provider)
            if adapter is None or (table_launch and phase.index not in template_phases):
                continue
            selected = selected_by_region[phase.region_id]
            operands = _gemm_operands(adapter, phase.body, selected, graph, input_tensors, values)
            idx = len(entries)
            if explicit_splits and idx < len(explicit_splits):
                splits = int(explicit_splits[idx])
            else:
                splits = int(adapter.codegen_config(phase.body, selected.program)[1])
            entries.append(_GemmTemplateEntry(adapter=adapter, splits=splits, operands=operands))
        return tuple(entries)

    def _prepare_table_rebind(self) -> None:
        graph = self.plan.graph
        assert graph is not None
        launch = self.generated.launch
        inputs = [self.input_tensors[vid] for vid in graph.inputs]
        outputs = list(self._allocated_outputs)
        roots = [*inputs, self.workspace_base, *(self.values[v] for v in outputs)]
        index = {vid: pos for pos, vid in enumerate(graph.inputs)}
        index.update({vid: len(inputs) + 1 + pos for pos, vid in enumerate(outputs)})
        ws_ids = {b.value_id for b in self.plan.storage.bindings if b.storage_id in self.workspace}

        def locate(vid: str) -> tuple[int, int] | None:
            tensor = self.values.get(vid)
            if tensor is None:
                return None
            root_id = root_storage_id(graph.values, vid)
            pos = (
                len(inputs)
                if (vid in ws_ids or root_id in ws_ids)
                else index.get(vid, index.get(root_id))
            )
            if pos is None:
                return None
            root = roots[pos]
            if tensor.untyped_storage().data_ptr() != root.untyped_storage().data_ptr():
                return None
            return pos, tensor.data_ptr() - root.data_ptr()

        slot_roots = np.full(len(launch.tensors), -1, dtype=np.int64)
        slot_offsets = np.zeros(len(launch.tensors), dtype=np.int64)
        for slot, arg in enumerate(launch.tensors):
            if arg.layout is None:
                continue
            located = locate(arg.value_id)
            if located is None:
                return
            slot_roots[slot], slot_offsets[slot] = located

        graph_outputs = []
        for vid in graph.outputs:
            located = locate(vid)
            if located is None:
                return
            tensor = self.values[vid]
            pos, offset = located
            elem = tensor.element_size()
            if offset % elem:
                return
            graph_outputs.append(
                (pos, tuple(tensor.shape), tuple(tensor.stride()), offset // elem, tensor is roots[pos])
            )
        self._table_rebind = _TableRebind(
            inputs,
            [self._allocated_outputs[vid] for vid in outputs],
            outputs,
            np.where(slot_roots < 0, 0, slot_roots),
            np.where(slot_roots < 0, 0, slot_offsets),
            slot_roots < 0,
            tuple(graph_outputs),
        )
        self._slot_addresses = self._table_rebind.addresses(roots)

    def _fast_table_rebind(
        self,
        input_tensors: Mapping[str, torch.Tensor],
        ordered: Sequence[torch.Tensor] | None = None,
    ) -> bool:
        rebind = self._table_rebind
        graph = self.plan.graph
        assert rebind is not None and graph is not None and rebind.pointers is not None
        inputs = list(ordered) if ordered is not None else [input_tensors[v] for v in graph.inputs]
        pointers = rebind.pointers
        for pos, (tensor, prev) in enumerate(zip(inputs, rebind.inputs)):
            if tensor is prev and tensor.data_ptr() == pointers[pos]:
                continue
            if (
                tensor.shape != prev.shape
                or tensor.stride() != prev.stride()
                or tensor.dtype != prev.dtype
                or tensor.device != prev.device
            ):
                return False
            pointers[pos] = tensor.data_ptr()
        device = self.workspace_base.device
        outputs = [_allocate(layout, device) for layout in rebind.output_layouts]
        first_output = len(inputs) + 1
        for i, tensor in enumerate(outputs):
            pointers[first_output + i] = tensor.data_ptr()
        roots = [*inputs, self.workspace_base, *outputs]
        self._slot_addresses = rebind.slot_addresses()
        rebind.inputs = inputs
        self.input_tensors = input_tensors
        for vid, tensor in zip(rebind.output_ids, outputs, strict=True):
            self._values[vid] = tensor
        graph_outputs = {
            vid: (
                roots[pos]
                if is_root
                else roots[pos].as_strided(shape, stride, roots[pos].storage_offset() + offset)
            )
            for vid, (pos, shape, stride, offset, is_root) in zip(
                graph.outputs, rebind.graph_outputs, strict=True
            )
        }
        self._values.update(graph_outputs)
        self.outputs = graph_outputs
        self._values_stale = True
        return True

    def _compute_addresses(self) -> np.ndarray:
        launch = self.generated.launch
        if self._slot_addresses is None:
            for slot, arg in enumerate(launch.tensors):
                if arg.layout is not None:
                    self._check_slot_layout(slot, arg, self.values[arg.value_id])
            self._prepare_table_rebind()
        addresses = (
            self._slot_addresses
            if self._slot_addresses is not None
            else np.array(
                [0 if a.layout is None else self.values[a.value_id].data_ptr() for a in launch.tensors]
                or [0],
                dtype=np.int64,
            )
        )
        meta = cuda_metadata(launch)
        if meta.gemm_rows or meta.tma_slots:
            self._check_gemm_alignment(addresses)
        if meta.resolved_slots:
            if self._resolved_index is None:
                self._resolved_index = np.concatenate(
                    (np.arange(len(addresses), dtype=np.int64), np.asarray(meta.resolved_slots, dtype=np.int64))
                )
            addresses = addresses[self._resolved_index]
        return addresses

    def _ensure_device_tables(self, meta: CudaLaunchMetadata, device: torch.device) -> tuple[Any, ...]:
        t = self._tables
        if t.phase_table is None:
            pt = torch.tensor(meta.phase_table, dtype=torch.int32, device=device)
            t.phase_table = (pt, _cute_view(pt))
        if t.ready_view is None or t.ready_view[0] is not self.ready:
            t.ready_view = (self.ready, _cute_view(self.ready))
        if t.dynamic_slot_table is None:
            st = torch.tensor(list(meta.dynamic_slots) or [0], dtype=torch.int32, device=device)
            t.dynamic_slot_table = (st, _cute_view(st))
        if t.phase_scratch is None:
            floats = torch.empty(max(meta.phase_float_elements, 4), dtype=torch.float32, device=device)
            counters = torch.zeros(max(meta.phase_counter_count, 4), dtype=torch.int32, device=device)
            t.phase_scratch = ((floats, _cute_view(floats)), (counters, _cute_view(counters)))
        if t.dynamic_ring is None:
            host = _pinned_address_ring(
                len(meta.dynamic_slots) + 1, self.generated.launch.worker_count, _phase_names(self.generated)
            )
            t.dynamic_ring = (host, host.numpy())
        if meta.gemm_rows:
            if t.gemm_table is None:
                gt = torch.tensor(meta.gemm_rows, dtype=torch.int32, device=device)
                t.gemm_table = (gt, _cute_view(gt))
            gemm_views = tuple(
                self._cached_gemm_tensors(i, entry) for i, entry in enumerate(self._gemm_templates)
            )
        else:
            gemm_views = ()
        if (meta.gemm_rows or meta.flash_descriptor_count) and t.tma_descriptors is None:
            total_desc = (
                len(meta.gemm_rows) * _descriptors_per_gemm(meta, self._gemm_adapters)
                + meta.flash_descriptor_count * 2
            )
            descs = torch.zeros(total_desc * TENSORMAP_INT64_STRIDE, dtype=torch.int64, device=device)
            t.tma_descriptors = (descs, from_dlpack(descs, assumed_align=128))
        return gemm_views

    def _table_arguments(
        self, stream: Any, *, include_constants: bool = False, ring: torch.Tensor | None = None
    ) -> tuple[Any, ...]:
        meta = cuda_metadata(self.generated.launch)
        device = self.ready.device
        t = self._tables
        addresses = self._compute_addresses()
        if self._dynamic_slot_indices is None:
            self._dynamic_slot_indices = np.asarray(meta.dynamic_slots, dtype=np.int64)
        dynamic_slots = self._dynamic_slot_indices
        static_addresses = addresses.copy()
        static_addresses[dynamic_slots] = 0
        handle = int(stream)
        if t.address_table is None or not np.array_equal(t.address_mirror, static_addresses):
            table = torch.from_numpy(static_addresses)
            stream_ctx = (
                torch.cuda.stream(torch.cuda.ExternalStream(handle)) if handle else nullcontext()
            )
            with stream_ctx:
                if t.address_table is None:
                    dev_table = table.to(device)
                    t.address_table = (dev_table, _cute_view(dev_table))
                else:
                    t.address_table[0].copy_(table)
                if t.phase_scratch is not None and meta.tma_valid_counter_slot is not None:
                    t.phase_scratch[1][0][meta.tma_valid_counter_slot] = 0
            t.address_mirror = static_addresses
            self.address_table_uploads += 1

        self._pending_dynamic_addresses = addresses[dynamic_slots]
        gemm_views = self._ensure_device_tables(meta, device)
        assert t.address_table is not None and t.ready_view is not None and t.phase_table is not None
        assert t.dynamic_slot_table is not None and t.phase_scratch is not None and t.dynamic_ring is not None
        address_view = t.address_table[1]
        parts = (
            t.ready_view[1],
            address_view,
            t.phase_table[1],
            t.dynamic_slot_table[1],
            t.phase_scratch[0][1],
            t.phase_scratch[1][1],
            *(
                (t.gemm_table[1], t.tma_descriptors[1], *gemm_views)
                if meta.gemm_rows
                else ((t.tma_descriptors[1],) if meta.flash_descriptor_count else ())
            ),
        )
        cached = self._table_argument_cache
        if (
            not include_constants
            and ring is None
            and cached is not None
            and cached[2] == handle
            and len(cached[0]) == len(parts)
            and all(old is new for old, new in zip(cached[0], parts))
        ):
            return cached[1]

        arguments: list[Any] = [
            t.ready_view[1],
            cutlass.Int32(self.plan.launch.worker_count),
            address_view,
            t.phase_table[1],
            cutlass.Int64((t.dynamic_ring[0] if ring is None else ring).data_ptr()),
            t.dynamic_slot_table[1],
            t.phase_scratch[0][1],
            t.phase_scratch[1][1],
        ]
        if meta.gemm_rows:
            assert t.gemm_table is not None and t.tma_descriptors is not None
            arguments.extend((t.gemm_table[1], t.tma_descriptors[1], gemm_views))
            if include_constants:
                arguments.append(self._max_active_clusters)
        elif meta.flash_descriptor_count:
            assert t.tma_descriptors is not None
            arguments.append(t.tma_descriptors[1])
        arguments.append(stream)
        result = tuple(arguments)
        if not include_constants and ring is None:
            self._table_argument_cache = (parts, result, handle)
        return result

    def _gemm_slot_indices(self) -> np.ndarray:
        if self._gemm_slots is not None:
            return self._gemm_slots
        meta = cuda_metadata(self.generated.launch)
        if meta.tma_slots:
            slots = np.asarray(meta.tma_slots, dtype=np.int64)
        elif meta.gemm_rows:
            table = np.asarray(meta.gemm_rows, dtype=np.int64)
            second = table[:, _GEMM_SECOND_A_COLUMN] if table.shape[1] > _GEMM_SECOND_A_COLUMN else ()
            slots = np.unique(
                np.concatenate(
                    (table[:, 1:4].ravel(), np.asarray([s - 1 for s in second if s > 0], dtype=np.int64))
                )
            )
        else:
            slots = np.empty(0, dtype=np.int64)
        self._gemm_slots = slots
        return slots

    def _check_gemm_alignment(self, addresses: np.ndarray) -> None:
        gemm_slots = self._gemm_slot_indices()
        if gemm_slots.size == 0:
            return
        misaligned = gemm_slots[addresses[gemm_slots] % 16 != 0]
        if misaligned.size:
            arg = self.generated.launch.tensors[int(misaligned[0])]
            raise _binding_error(
                f"{arg.value_id} is not 16-byte aligned for its TMA GEMM",
                arg.value_id,
                req="16-byte-aligned GEMM operand",
            )

    def _check_slot_layout(self, slot: int, argument: Any, tensor: torch.Tensor) -> None:
        identity = _tensor_identity(tensor)
        if self._checked_layouts.get(slot) == identity:
            return
        layout = argument.layout
        shape = tuple(layout.shape)
        if tuple(tensor.shape) != shape or any(
            size > 1 and actual != expected
            for size, actual, expected in zip(shape, tensor.stride(), layout.strides, strict=True)
        ):
            raise _binding_error(
                f"{argument.value_id} has shape {tuple(tensor.shape)} and strides "
                f"{tuple(tensor.stride())}; compiled for {shape} and {tuple(layout.strides)}",
                argument.value_id,
                req="compiled slot layout",
            )
        self._checked_layouts[slot] = identity

    def _cached_gemm_tensors(self, group_index: int, template: _GemmTemplateEntry) -> tuple[Any, ...]:
        entry = self._gemm_view_cache.get(group_index)
        identities = tuple(_tensor_identity(t) for t in template.operands)
        if (
            entry is None
            or len(entry[0]) != len(template.operands)
            or any(old != new for old, new in zip(entry[0], identities))
        ):
            views = template.adapter.cute_gemm_tensors(*template.operands, splits=template.splits)
            entry = (identities, views)
            self._gemm_view_cache[group_index] = entry
        return entry[1]


# --------------------------------------------------------------------------
# Helpers (single canonical alias resolver, TMA/GEMM binding, and CuTe views)


def _binding_error(
    message: str, *source_ids: str, stage: str = "runtime-binding", req: str
) -> CompilerError:
    return CompilerError(CompilerDiagnostic(stage, message, source_ids, requirement=req))


def _as_cu_stream(stream: Any) -> Any:
    if stream is None:
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if hasattr(stream, "cuda_stream"):
        return cuda.CUstream(stream.cuda_stream)
    return cuda.CUstream(stream) if isinstance(stream, int) else stream


def _max_active_clusters(generated: GeneratedKernelModule) -> Any | None:
    if "max_active_clusters" not in generated.launch.arguments:
        return None
    dev_idx = torch.cuda.current_device()
    cached = _MAX_ACTIVE_CLUSTERS_BY_DEVICE.get(dev_idx)
    if cached is None:
        cached = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
        _MAX_ACTIVE_CLUSTERS_BY_DEVICE[dev_idx] = cached
    return cached


def _barrier_epochs(launch: Any, meta: CudaLaunchMetadata, phase_count: int) -> int:
    del launch
    if meta.barrier_epochs > 0:
        return int(meta.barrier_epochs)
    if meta.phase_table:
        max_ord = max((row[1] for row in meta.phase_table if len(row) > 1), default=-1)
        if max_ord >= 0:
            return max_ord + 1
    return max(phase_count + 2, 2)


def _descriptors_per_gemm(
    meta: CudaLaunchMetadata, adapters: Mapping[str, TableGemmAdapter]
) -> int:
    if meta.tma_descriptors_per_gemm > 0:
        return int(meta.tma_descriptors_per_gemm)
    return max((a.descriptors_per_gemm for a in adapters.values()), default=DESCRIPTORS_PER_GEMM)


def _resolve_gemm_adapters(
    plan: KernelPlan, explicit: Mapping[str, TableGemmAdapter] | None
) -> dict[str, TableGemmAdapter]:
    from ..backend import table_gemm_adapter

    adapters = dict(explicit or {})
    for phase in plan.phases:
        name = phase.body.provider
        if name in adapters:
            continue
        found = table_gemm_adapter(name)
        if found is not None:
            adapters[name] = found
    return adapters


def _rebased_view(
    value_id: str,
    base_id: str,
    base: torch.Tensor,
    graph: ComputeGraph,
    *,
    shape: tuple[int, ...] | None = None,
    strides: tuple[int, ...] | None = None,
) -> torch.Tensor:
    value = graph.values.get(value_id)
    base_value = graph.values.get(base_id)
    val_off = 0 if value is None else value.storage_offset
    base_off = 0 if base_value is None else base_value.storage_offset
    tgt_shape = shape if shape is not None else (
        base.shape if value is None or value.shape is None else value.shape
    )
    tgt_strides = strides if strides is not None else (
        base.stride() if value is None or value.strides is None else value.strides
    )
    return base.as_strided(tgt_shape, tgt_strides, base.storage_offset() + val_off - base_off)


def _resolve_alias_source(
    value_id: str,
    graph: ComputeGraph,
    *tensor_maps: Mapping[str, torch.Tensor],
    include_self: bool = True,
    match_whole_alias: bool = True,
) -> tuple[str, torch.Tensor] | None:
    """Canonical alias & storage-root resolver backed by ``graph.root_storage_id``."""
    chain: list[str] = []
    seen: set[str] = set()
    pending = [value_id]
    while pending:
        cur = pending.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if include_self or cur != value_id:
            chain.append(cur)
        val = graph.values.get(cur)
        if val is None:
            continue
        rel = val.storage_relation
        if rel.storage_id and rel.storage_id not in seen:
            pending.append(rel.storage_id)
        pending.extend(a for a in reversed(rel.aliases) if a not in seen)
    root_id = root_storage_id(graph.values, value_id)
    if (include_self or root_id != value_id) and root_id not in seen:
        chain.append(root_id)

    for tensors in tensor_maps:
        if not tensors:
            continue
        for cid in chain:
            if cid in tensors:
                return cid, tensors[cid]
        if match_whole_alias:
            for cid in chain:
                target = graph.values.get(cid)
                if target is None:
                    continue
                for bound_id, tensor in tensors.items():
                    bound = graph.values.get(bound_id)
                    if (
                        bound is not None
                        and cid in bound.storage_relation.aliases
                        and bound.shape == target.shape
                        and bound.strides == target.strides
                        and bound.storage_offset == target.storage_offset
                    ):
                        return cid, tensor
    return None


def _gemm_operands(
    adapter: TableGemmAdapter,
    body: Any,
    selected: Any,
    graph: ComputeGraph,
    input_tensors: Mapping[str, torch.Tensor],
    values: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    activation_load, *weight_loads = selected.program.loads[:2]
    act_src = _gemm_source_tensor(activation_load.value_id, graph, input_tensors, values)
    val = graph.values.get(activation_load.value_id)
    if (
        val is not None
        and val.shape is not None
        and val.strides is not None
        and len(val.shape) == 2
        and tuple(act_src.shape[-1:]) != tuple(val.shape[-1:])
    ):
        activation = _rebased_view(
            activation_load.value_id, root_storage_id(graph.values, activation_load.value_id), act_src, graph
        )
    else:
        activation = act_src
    weights = tuple(
        _gemm_source_tensor(load.value_id, graph, input_tensors, values) for load in weight_loads
    )
    output = values[selected.program.store.value_id]
    if output.dim() != 2:
        output = output.reshape(selected.program.store.shape)
    return adapter.arrange_operands(activation, weights, output, swap_ab=adapter.is_swap_ab(body))


def _gemm_source_tensor(
    value_id: str,
    graph: ComputeGraph,
    input_tensors: Mapping[str, torch.Tensor],
    values: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    resolved = _resolve_alias_source(value_id, graph, input_tensors, values)
    if resolved is None:
        raise _binding_error(
            f"GEMM input {value_id} does not alias a bound tensor",
            value_id,
            req="GEMM input binding",
        )
    return resolved[1].detach()


def _phase_names(generated: Any) -> dict[int, str]:
    names: dict[int, str] = {}
    for entry in getattr(generated, "source_map", ()):
        if entry.phase_index is not None and entry.body_name and entry.phase_index not in names:
            names[entry.phase_index] = f"{entry.body_name} ({entry.region_id})"
    return names


def _pinned_address_ring(
    words: int, workers: int, phase_names: dict[int, str] | None = None
) -> torch.Tensor:
    ring_words = DYNAMIC_ADDRESS_RING * words
    flat = torch.zeros(
        ring_words + stall_region_words(workers), dtype=torch.int64, device="cpu"
    ).pin_memory()
    ring = flat[:ring_words].view(DYNAMIC_ADDRESS_RING, words)
    register_stall_region(ring, ring_words, workers, phase_names)
    return ring


def _pack_arguments(compiled: Any, arguments: tuple[Any, ...]) -> tuple[Any, Any]:
    if not (
        hasattr(compiled, "generate_execution_args") and hasattr(compiled, "run_compiled_program")
    ):
        return None, None
    generated = compiled.generate_execution_args(*arguments)
    execution = generated[0] if isinstance(generated, tuple) and len(generated) == 2 else generated
    return execution, generated


def _tensor_identity(tensor: torch.Tensor) -> tuple[Any, ...]:
    return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)


def _workspace_view(base: torch.Tensor, assignment: Any) -> torch.Tensor:
    dtype = getattr(torch, assignment.layout.dtype.removeprefix("torch."))
    if assignment.required_bytes % dtype.itemsize:
        raise _binding_error(
            f"workspace slice {assignment.storage_id} is not element-aligned",
            stage="workspace-binding",
            req="dtype-aligned workspace slice",
        )
    storage = base.narrow(0, assignment.offset_bytes, assignment.required_bytes).view(dtype)
    return storage.as_strided(assignment.layout.shape, assignment.layout.strides)


def _allocate(layout: Any, device: torch.device) -> torch.Tensor:
    dtype = getattr(torch, layout.dtype.removeprefix("torch."))
    return torch.empty_strided(layout.shape, layout.strides, dtype=dtype, device=device)


def _cute_view(tensor: torch.Tensor) -> Any:
    address = tensor.data_ptr()
    alignment = 16
    while alignment > tensor.element_size() and address % alignment:
        alignment //= 2
    if address % alignment:
        raise _binding_error(
            f"tensor at {address:#x} is not aligned to its {tensor.element_size()}-byte elements",
            req="element-aligned tensor",
        )
    result = from_dlpack(tensor.detach(), assumed_align=alignment)
    leading = next((i for i, stride in enumerate(tensor.stride()) if stride == 1), None)
    return result if leading is None else result.mark_layout_dynamic(leading_dim=leading)


__all__ = ["CudaRuntimeSession", "DirectGraphRingSpec"]
