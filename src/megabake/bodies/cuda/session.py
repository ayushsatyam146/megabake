"""The CUDA runtime session of one compiled megakernel: its bound tensors,
device tables (addresses, TMA descriptors, phase records), ready buffer and
launch arguments, rebound on every call (``CudaRuntimeSession``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ...codegen import GeneratedCuTeModule
from ...diagnostics import CompilerDiagnostic, CompilerError
from ...graph import ComputeGraph
from ...plan import KernelPlan
from ...runtime import (
    DYNAMIC_ADDRESS_RING,
    make_ready,
    note_graph_launch,
    register_stall_region,
    reset_ready,
    stall_region_words,
)
from ..catalog import is_table_gemm, table_gemm
from .codegen import GEMM_SECOND_A_COLUMN
from .platform import cuda, cutlass, from_dlpack
from .runtime_ops import stream_is_capturing as _stream_is_capturing
from .sm90.gemm import TABLE_DESCRIPTORS_PER_GEMM, cute_gemm_tensors, is_swap_ab

# Barrier epochs stay below int32's maximum.
_MAX_EPOCH = 2**31 - 1


def _max_active_clusters(generated: GeneratedCuTeModule) -> Any | None:
    if "max_active_clusters" not in generated.launch.arguments:
        return None
    return cutlass.utils.HardwareInfo().get_max_active_clusters(1)


@dataclass
class _TableRebind:
    """Slots and graph outputs as offsets from per-call root tensors."""

    inputs: list[torch.Tensor]
    output_layouts: list[Any]
    output_ids: list[str]
    slot_roots: np.ndarray
    slot_offsets: np.ndarray
    empty_slots: np.ndarray
    # (root, shape, strides, element offset, is the root itself) per output.
    graph_outputs: tuple[tuple[int, tuple[int, ...], tuple[int, ...], int, bool], ...]
    # Data pointer of every root for the current call.
    pointers: np.ndarray | None = None

    def addresses(self, roots: Sequence[torch.Tensor]) -> np.ndarray:
        self.pointers = np.fromiter(
            (tensor.data_ptr() for tensor in roots), dtype=np.int64, count=len(roots)
        )
        return self.slot_addresses()

    def slot_addresses(self) -> np.ndarray:
        addresses = self.pointers[self.slot_roots] + self.slot_offsets
        addresses[self.empty_slots] = 0
        return addresses


class _RuntimeState:
    def __init__(
        self,
        plan: KernelPlan,
        generated: GeneratedCuTeModule,
        input_tensors: Mapping[str, torch.Tensor],
        ready: torch.Tensor,
        work_iterators: Mapping[str, torch.Tensor],
        max_active_clusters: Any | None,
        workspace: Mapping[str, torch.Tensor],
        outputs: Mapping[str, torch.Tensor],
        values: Mapping[str, torch.Tensor],
        g0_tensors: tuple[tuple[torch.Tensor, ...], ...],
        workspace_base: torch.Tensor,
    ):
        self.plan = plan
        self.generated = generated
        self.input_tensors = input_tensors
        self.ready = ready
        self.work_iterators = work_iterators
        self.workspace = workspace
        self.workspace_base = workspace_base
        self.outputs = outputs
        self._values = values
        self._values_stale = False
        self.g0_tensors = g0_tensors
        self._normal_view_cache: dict[str, tuple[tuple[Any, ...], Any]] = {}
        self._work_iterator_view_cache: dict[str, tuple[tuple[Any, ...], Any]] = {}
        self._g0_view_cache: dict[int, tuple[tuple[tuple[Any, ...], ...], tuple[Any, ...]]] = {}
        self._ready_view: tuple[torch.Tensor, Any] | None = None
        self._max_active_clusters = max_active_clusters
        self._address_table: torch.Tensor | None = None
        self._address_mirror: np.ndarray | None = None
        self._phase_table: tuple[torch.Tensor, Any] | None = None
        self._gemm_table: tuple[torch.Tensor, Any] | None = None
        self._stream_table: tuple[torch.Tensor, Any] | None = None
        # Phase scratch of table launches: FP32 elements and Int32 counters.
        self._phase_scratch: tuple[tuple[torch.Tensor, Any], tuple[torch.Tensor, Any]] | None = None
        # Per-invocation TMA descriptors (three 128-byte maps per table GEMM),
        # rewritten by every call's kernel prologue.
        self._tma_descriptors: tuple[torch.Tensor, Any] | None = None
        self._checked_layouts: dict[int, tuple[Any, ...]] = {}
        self.address_table_uploads = 0
        # Outputs this state allocates per call, by value id.
        self._allocated_outputs: dict[str, Any] = {}
        # Table launches: per-call rebinding from root pointers (see
        # _prepare_table_rebind); None until the first full binding.
        self._table_rebind: _TableRebind | None = None
        self._slot_addresses: np.ndarray | None = None
        self._resolved_index: np.ndarray | None = None
        self._dynamic_slot_table: tuple[torch.Tensor, Any] | None = None
        self._dynamic_slot_indices: np.ndarray | None = None
        # Table launches: (pinned [ring, slots + 1] buffer, its NumPy view,
        # per-entry event of the launch that read it); see prepare_launch.
        self._dynamic_ring: tuple[torch.Tensor, np.ndarray, list[Any]] | None = None
        self._pending_dynamic_addresses: np.ndarray | None = None
        # Mirror of the device call counter; it is the next launch's number.
        self._calls = 0
        self._prepared_calls = 0
        self._calls_run = 0
        # (bound views, the argument tuple, its stream handle)
        self._table_argument_cache: tuple[tuple[Any, ...], tuple[Any, ...], int] | None = None
        # (arguments, packed execution arguments, what keeps them alive)
        self._packed_arguments: tuple[Any, Any, Any] | None = None
        self._work_iterator_views: tuple[Any, ...] | None = None
        # Address rings of CUDA graphs that captured this state; kept alive
        # with the state because the graphs read them on every replay.
        self._graph_rings: list[torch.Tensor] = []

    @classmethod
    def create(
        cls,
        plan: KernelPlan,
        generated: GeneratedCuTeModule,
        input_tensors: Mapping[str, torch.Tensor],
        max_active_clusters: Any | None = None,
        ready: torch.Tensor | None = None,
        work_iterators: Mapping[str, torch.Tensor] | None = None,
    ) -> _RuntimeState:
        if plan.graph is None:
            raise CompilerError(
                CompilerDiagnostic(
                    "runtime-binding",
                    "plan is missing its source graph",
                    requirement="source graph",
                )
            )
        device = next(iter(input_tensors.values())).device
        if ready is None:
            ready = make_ready(plan.launch.grid_size, device)
        if work_iterators is None:
            work_iterators = {
                iterator.name: torch.arange(
                    0,
                    iterator.length * iterator.step,
                    iterator.step,
                    device=device,
                    dtype=torch.int64,
                )
                for iterator in generated.launch.work_iterators
            }
        workspace_base = torch.empty(plan.storage.workspace_bytes, dtype=torch.uint8, device=device)
        workspace: dict[str, torch.Tensor] = {
            assignment.storage_id: _workspace_view(workspace_base, assignment)
            for assignment in plan.storage.workspace
        }
        state = cls(
            plan,
            generated,
            input_tensors,
            ready,
            work_iterators,
            max_active_clusters,
            workspace,
            {},
            {},
            (),
            workspace_base,
        )
        state._refresh_values(input_tensors)
        return state

    def rebind(
        self,
        input_tensors: Mapping[str, torch.Tensor],
        ordered: Sequence[torch.Tensor] | None = None,
    ) -> None:
        if self._table_rebind is not None and self._fast_table_rebind(input_tensors, ordered):
            return
        self._refresh_values(input_tensors)

    def reset_ready(self) -> None:
        reset_ready(self.ready)
        self._calls = 0

    def _wrap_calls(self) -> None:
        """Restart the call counter before barrier epochs would pass int32."""
        # Counting barriers reach (ordinal + 1) * workers within a call.
        stride = max(self.generated.launch.barrier_epochs, 1)
        if (self._calls + 1) * stride * self.plan.launch.grid_size > _MAX_EPOCH:
            if self._prepared_calls != self._calls_run:
                raise CompilerError(
                    CompilerDiagnostic(
                        "runtime-binding",
                        "the call counter wraps while launches are still prepared",
                        requirement="ordered table launches",
                    )
                )
            self.reset_ready()

    def graph_replayed(self) -> None:
        """Account for one replay of a graph that captured this state's launch."""
        limit = getattr(self, "_wrap_call_limit", None)
        if limit is None:
            stride = max(self.generated.launch.barrier_epochs, 1)
            limit = _MAX_EPOCH // (stride * self.plan.launch.grid_size)
            self._wrap_call_limit = limit
        if self._calls + 1 > limit:
            self._wrap_calls()
        self._calls += 1

    def snapshot_bindings(self) -> None:
        """Remember the current call bindings so ``restore_bindings`` can drop
        every tensor later calls bound: an external CUDA-graph runner
        (cudagraph_trees) passes tensors from its private pool, frees them
        after the call and rejects any that stay alive without being an
        output."""
        rebind = self._table_rebind
        self._binding_snapshot = (
            self.input_tensors,
            dict(self._values),
            dict(self.outputs),
            self._values_stale,
            self.g0_tensors,
            dict(self._g0_view_cache),
            rebind,
            None if rebind is None else list(rebind.inputs),
            None if rebind is None or rebind.pointers is None else rebind.pointers.copy(),
            None if self._slot_addresses is None else self._slot_addresses.copy(),
            self._table_argument_cache,
            self._packed_arguments,
        )

    def restore_bindings(self) -> None:
        snapshot = getattr(self, "_binding_snapshot", None)
        if snapshot is None:
            return
        (
            self.input_tensors,
            values,
            outputs,
            self._values_stale,
            self.g0_tensors,
            g0_view_cache,
            rebind,
            rebind_inputs,
            pointers,
            slot_addresses,
            self._table_argument_cache,
            self._packed_arguments,
        ) = snapshot
        self._values = dict(values)
        self.outputs = dict(outputs)
        self._g0_view_cache = dict(g0_view_cache)
        self._table_rebind = rebind
        if rebind is not None:
            rebind.inputs = list(rebind_inputs)
            rebind.pointers = None if pointers is None else pointers.copy()
        self._slot_addresses = None if slot_addresses is None else slot_addresses.copy()

    def begin_external_call(self) -> int:
        """Before a call through an external CUDA-graph runner (cudagraph_trees)
        that may replay a graph, record one, or run eagerly: restart the
        counter if it would wrap, and return it for ``end_external_call``."""
        self._wrap_calls()
        return self._calls

    def end_external_call(self, calls_before: int) -> None:
        """Every call advances the device call counter once. An eager launch
        (warm-up, or the runner falling back to eager) counts itself in
        ``prepare_launch``; a replay, including the one right after a
        recording, is counted here."""
        if self._calls == calls_before:
            self._calls += 1

    def poison_workspace(self, value: int = 0xE5) -> None:
        self.workspace_base.fill_(value)

    @property
    def values(self) -> dict[str, torch.Tensor]:
        """Tensor bound to each value for the current call.

        The table fast path updates only outputs; other bindings are derived
        again here, keeping this call's outputs, when something reads them."""
        if self._values_stale:
            self._values_stale = False
            outputs = {value_id: self._values[value_id] for value_id in self._allocated_outputs}
            self._refresh_values(self.input_tensors, reuse_outputs=outputs)
        return self._values

    def _refresh_values(
        self,
        input_tensors: Mapping[str, torch.Tensor],
        reuse_outputs: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        plan = self.plan
        if plan.graph is None:
            raise CompilerError(
                CompilerDiagnostic(
                    "runtime-binding",
                    "plan is missing its source graph",
                    requirement="source graph",
                )
            )
        device = next(iter(input_tensors.values())).device
        workspace = self.workspace
        values: dict[str, torch.Tensor] = {}
        self._allocated_outputs = {}
        for binding in plan.storage.bindings:
            if binding.storage_id in workspace:
                values[binding.value_id] = workspace[binding.storage_id]
                continue
            if binding.kind in {"input", "parameter", "state"}:
                values[binding.value_id] = input_tensors[binding.value_id]
                continue
            if binding.kind in {"alias", "output"}:
                internal_alias = _internal_alias(binding.value_id, plan.graph, values)
                if internal_alias is not None and binding.layout is not None:
                    alias_id, alias_tensor = internal_alias
                    values[binding.value_id] = alias_tensor.as_strided(
                        binding.layout.shape,
                        binding.layout.strides,
                        _alias_storage_offset(binding.value_id, alias_id, alias_tensor, plan.graph),
                    )
                    continue
                alias = _boundary_alias(binding.value_id, plan.graph, input_tensors)
                if alias is not None:
                    values[binding.value_id] = alias
                    continue
            if binding.kind == "output":
                if binding.layout is None:
                    raise CompilerError(
                        CompilerDiagnostic(
                            "runtime-binding",
                            f"output {binding.value_id} has no layout",
                            (binding.value_id,),
                            requirement="output layout",
                        )
                    )
                values[binding.value_id] = (
                    reuse_outputs[binding.value_id]
                    if reuse_outputs is not None and binding.value_id in reuse_outputs
                    else _allocate(binding.layout, device)
                )
                self._allocated_outputs[binding.value_id] = binding.layout
                continue
            if binding.kind == "alias":
                raise CompilerError(
                    CompilerDiagnostic(
                        "runtime-binding",
                        f"cannot resolve alias {binding.value_id}",
                        (binding.value_id,),
                        requirement="boundary alias",
                    )
                )
        # Table launches bind only one template group per GEMM variant; the
        # kernel writes every phase's descriptors from the address table.
        template_phases = set(self.generated.launch.gemm_template_phases)
        table_launch = self.generated.launch.launch_policy == "megabake_cooperative_table"
        g0_tensors = tuple(
            _g0_operands(phase.body, selected, plan.graph, input_tensors, values)
            for phase in plan.phases
            if is_table_gemm(phase.body.provider)
            and (not table_launch or phase.index in template_phases)
            for selected in plan.selection.selections
            if selected.region_id == phase.region_id
        )
        self.input_tensors = input_tensors
        self._values = values
        self._values_stale = False
        self.outputs = {value_id: values[value_id] for value_id in plan.graph.outputs}
        if reuse_outputs is not None:
            # Diagnostic re-derivation keeps the fast path and its templates.
            return
        self.g0_tensors = g0_tensors
        self._slot_addresses = None
        self._table_rebind = None

    def _prepare_table_rebind(self) -> None:
        """Express every slot and graph output as (root, byte offset).

        Roots are the graph inputs, the workspace, and the outputs allocated
        per call. After one full binding, later calls only re-check inputs
        whose tensor object changed and gather root pointers, instead of
        re-deriving thousands of bindings in Python. A value whose storage
        cannot be traced to a root keeps the full path.
        """
        graph = self.plan.graph
        launch = self.generated.launch
        inputs = [self.input_tensors[value_id] for value_id in graph.inputs]
        outputs = list(self._allocated_outputs)
        roots = [*inputs, self.workspace_base, *(self.values[v] for v in outputs)]
        index = {value_id: position for position, value_id in enumerate(graph.inputs)}
        index.update(
            {value_id: len(inputs) + 1 + position for position, value_id in enumerate(outputs)}
        )
        workspace_ids = {
            binding.value_id
            for binding in self.plan.storage.bindings
            if binding.storage_id in self.workspace
        }

        def locate(value_id: str) -> tuple[int, int] | None:
            tensor = self.values.get(value_id)
            if tensor is None:
                return None
            root_id = _storage_root(value_id, graph)
            if value_id in workspace_ids or root_id in workspace_ids:
                position = len(inputs)
            elif value_id in index:
                position = index[value_id]
            elif root_id in index:
                position = index[root_id]
            else:
                return None
            root = roots[position]
            if tensor.untyped_storage().data_ptr() != root.untyped_storage().data_ptr():
                return None
            return position, tensor.data_ptr() - root.data_ptr()

        slot_roots = np.full(len(launch.tensors), -1, dtype=np.int64)
        slot_offsets = np.zeros(len(launch.tensors), dtype=np.int64)
        for slot, argument in enumerate(launch.tensors):
            if argument.layout is None:
                continue
            located = locate(argument.value_id)
            if located is None:
                return
            slot_roots[slot], slot_offsets[slot] = located
        graph_outputs = []
        for value_id in graph.outputs:
            located = locate(value_id)
            if located is None:
                return
            tensor = self.values[value_id]
            position, offset = located
            element = tensor.element_size()
            if offset % element:
                return
            graph_outputs.append(
                (
                    position,
                    tuple(tensor.shape),
                    tuple(tensor.stride()),
                    offset // element,
                    tensor is roots[position],
                )
            )
        self._table_rebind = _TableRebind(
            inputs,
            [self._allocated_outputs[value_id] for value_id in outputs],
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
        """Rebind from root pointers; ``ordered`` lists the inputs in graph order.

        Only inputs passed as new tensor objects are checked and have their
        pointer re-read; parameters and state passed again cost nothing.
        """
        rebind = self._table_rebind
        graph = self.plan.graph
        inputs = (
            list(ordered)
            if ordered is not None
            else [input_tensors[value_id] for value_id in graph.inputs]
        )
        pointers = rebind.pointers
        for position, (tensor, previous) in enumerate(zip(inputs, rebind.inputs)):
            if tensor is previous:
                continue
            if (
                tensor.shape != previous.shape
                or tensor.stride() != previous.stride()
                or tensor.dtype != previous.dtype
                or tensor.device != previous.device
            ):
                return False
            pointers[position] = tensor.data_ptr()
        device = self.workspace_base.device
        outputs = [_allocate(layout, device) for layout in rebind.output_layouts]
        first_output = len(inputs) + 1
        for index, tensor in enumerate(outputs):
            pointers[first_output + index] = tensor.data_ptr()
        roots = [*inputs, self.workspace_base, *outputs]
        self._slot_addresses = rebind.slot_addresses()
        rebind.inputs = inputs
        self.input_tensors = input_tensors
        values = self._values
        for value_id, tensor in zip(rebind.output_ids, outputs, strict=True):
            values[value_id] = tensor
        graph_outputs = {}
        for value_id, (position, shape, stride, offset, is_root) in zip(
            graph.outputs, rebind.graph_outputs, strict=True
        ):
            root = roots[position]
            graph_outputs[value_id] = (
                root if is_root else root.as_strided(shape, stride, root.storage_offset() + offset)
            )
        values.update(graph_outputs)
        self.outputs = graph_outputs
        self._values_stale = True
        return True

    def tensor_for_value(self, value_id: str) -> torch.Tensor:
        if value_id in self.outputs:
            return self.outputs[value_id]
        return self.values[value_id]

    @property
    def compile_arguments(self) -> tuple[Any, ...]:
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return self.arguments(0, stream, include_constants=True)

    def arguments(
        self, epoch: int, stream: cuda.CUstream, *, include_constants: bool = False
    ) -> tuple[Any, ...]:
        if self.generated.launch.launch_policy == "megabake_cooperative_table":
            return self._table_arguments(stream, include_constants=include_constants)
        normal_views = {
            argument.name: self._cached_view(
                self._normal_view_cache,
                argument.name,
                self.values[argument.value_id],
            )
            for argument in self.generated.launch.tensors
            if not argument.kind.startswith("g0_")
        }
        g0_view_groups = tuple(
            self._cached_gemm_tensors(group_index, tensors)
            for group_index, tensors in enumerate(self.g0_tensors)
        )
        g0_views = tuple(view for group in g0_view_groups for view in group)
        g0_names = [
            argument.name
            for argument in self.generated.launch.tensors
            if argument.kind.startswith("g0_")
        ]
        g0_by_name = dict(zip(g0_names, g0_views, strict=True))
        max_active_clusters = self._max_active_clusters
        arguments = []
        for name in self.generated.launch.arguments:
            if name == "ready":
                if self._ready_view is None or self._ready_view[0] is not self.ready:
                    self._ready_view = (self.ready, _cute_view(self.ready))
                arguments.append(self._ready_view[1])
            elif name == "workers":
                arguments.append(cutlass.Int32(self.plan.launch.grid_size))
            elif name == "epoch":
                arguments.append(cutlass.Int32(epoch))
            elif name == "work_iterators":
                arguments.append(
                    tuple(
                        self._cached_view(
                            self._work_iterator_view_cache,
                            iterator.name,
                            self.work_iterators[iterator.name],
                        )
                        for iterator in self.generated.launch.work_iterators
                    )
                )
            elif name == "tensors":
                arguments.append((*normal_views.values(), *g0_views))
            elif name == "g0_tensors":
                arguments.append(g0_view_groups)
            elif name in normal_views:
                arguments.append(normal_views[name])
            elif name in g0_by_name:
                arguments.append(g0_by_name[name])
            elif name == "max_active_clusters":
                if include_constants:
                    arguments.append(max_active_clusters)
            elif name == "stream":
                arguments.append(stream)
            else:
                raise CompilerError(
                    CompilerDiagnostic(
                        "runtime-binding",
                        f"generated launch has unknown argument {name}",
                        requirement="complete launch binding",
                    )
                )
        return tuple(arguments)

    def _compute_addresses(self) -> np.ndarray:
        launch = self.generated.launch
        if self._slot_addresses is None:
            for slot, argument in enumerate(launch.tensors):
                if argument.layout is not None:
                    self._check_slot_layout(slot, argument, self.values[argument.value_id])
            self._prepare_table_rebind()
        if self._slot_addresses is None:
            addresses = np.array(
                [
                    0 if argument.layout is None else self.values[argument.value_id].data_ptr()
                    for argument in launch.tensors
                ]
                or [0],
                dtype=np.int64,
            )
        else:
            addresses = self._slot_addresses
        if launch.gemm_table:
            self._check_gemm_alignment(addresses)
        if launch.resolved_slots:
            if self._resolved_index is None:
                self._resolved_index = np.concatenate(
                    (
                        np.arange(len(addresses), dtype=np.int64),
                        np.asarray(launch.resolved_slots, dtype=np.int64),
                    )
                )
            addresses = addresses[self._resolved_index]
        return addresses

    def static_upload_needed(self) -> bool:
        if self.generated.launch.launch_policy != "megabake_cooperative_table":
            return False
        if self._address_table is None or self._phase_table is None or self._phase_scratch is None:
            return True
        addresses = self._compute_addresses()
        if self._dynamic_slot_indices is None:
            self._dynamic_slot_indices = np.asarray(
                self.generated.launch.dynamic_slots, dtype=np.int64
            )
        static_addresses = addresses.copy()
        static_addresses[self._dynamic_slot_indices] = 0
        return not np.array_equal(self._address_mirror, static_addresses)

    def ensure_static_tables(self, stream: cuda.CUstream) -> None:
        if self.generated.launch.launch_policy == "megabake_cooperative_table":
            self._table_arguments(stream)

    def _table_arguments(
        self,
        stream: cuda.CUstream,
        *,
        include_constants: bool = False,
        ring: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        """Kernel arguments of a table launch.

        None of them changes between calls: per-call boundary addresses go
        through the dynamic-address ring and barrier epochs come from the
        device call counter. The same tuple is returned while the bound
        tables and views are unchanged, so its packed form can be reused.
        """
        launch = self.generated.launch
        device = self.ready.device
        addresses = self._compute_addresses()
        if self._dynamic_slot_indices is None:
            self._dynamic_slot_indices = np.asarray(launch.dynamic_slots, dtype=np.int64)
        dynamic_slots = self._dynamic_slot_indices
        static_addresses = addresses.copy()
        static_addresses[dynamic_slots] = 0
        if self._address_table is None or not np.array_equal(
            self._address_mirror, static_addresses
        ):
            # Static slots (weights and workspace) change only on rebinding;
            # the kernel prologue writes the per-call boundary slots itself.
            table = torch.from_numpy(static_addresses)
            if self._address_table is None:
                self._address_table = table.to(device)
            else:
                self._address_table.copy_(table)
            self._address_mirror = static_addresses
            self.address_table_uploads += 1
        self._pending_dynamic_addresses = addresses[dynamic_slots]
        if self._phase_table is None:
            phase_table = torch.tensor(launch.phase_table, dtype=torch.int32, device=device)
            self._phase_table = (phase_table, _cute_view(phase_table))
        if self._ready_view is None or self._ready_view[0] is not self.ready:
            self._ready_view = (self.ready, _cute_view(self.ready))
        if self._work_iterator_views is None:
            self._work_iterator_views = tuple(
                _cute_view(self.work_iterators[iterator.name]) for iterator in launch.work_iterators
            )
        if self._dynamic_slot_table is None:
            slot_table = torch.tensor(
                list(launch.dynamic_slots) or [0], dtype=torch.int32, device=device
            )
            self._dynamic_slot_table = (slot_table, _cute_view(slot_table))

        if self._phase_scratch is None:
            # Counters start at zero, and every phase leaves its own at zero.
            floats = torch.empty(
                max(launch.phase_float_elements, 4), dtype=torch.float32, device=device
            )
            counters = torch.zeros(
                max(launch.phase_counter_count, 4), dtype=torch.int32, device=device
            )
            self._phase_scratch = (
                (floats, _cute_view(floats)),
                (counters, _cute_view(counters)),
            )
        if self._dynamic_ring is None:
            host = _pinned_address_ring(
                len(launch.dynamic_slots) + 1, launch.grid_size, _phase_names(self.generated)
            )
            self._dynamic_ring = (host, host.numpy(), [None] * DYNAMIC_ADDRESS_RING)
        if launch.gemm_table:
            if self._gemm_table is None:
                gemm_table = torch.tensor(launch.gemm_table, dtype=torch.int32, device=device)
                self._gemm_table = (gemm_table, _cute_view(gemm_table))
            if self._stream_table is None and launch.stream_table:
                stream_table = torch.tensor(launch.stream_table, dtype=torch.int32, device=device)
                self._stream_table = (stream_table, _cute_view(stream_table))
            if self._tma_descriptors is None:
                descriptors = torch.zeros(
                    len(launch.gemm_table) * TABLE_DESCRIPTORS_PER_GEMM * 16,
                    dtype=torch.int64,
                    device=device,
                )
                self._tma_descriptors = (
                    descriptors,
                    from_dlpack(descriptors, assumed_align=128),
                )
            gemm_views = tuple(
                self._cached_gemm_tensors(index, tensors)
                for index, tensors in enumerate(self.g0_tensors)
            )
        else:
            gemm_views = ()
        parts = (
            self._ready_view[1],
            self._cached_view(self._normal_view_cache, "addresses", self._address_table),
            self._phase_table[1],
            self._work_iterator_views,
            self._dynamic_slot_table[1],
            self._phase_scratch[0][1],
            self._phase_scratch[1][1],
            *(
                (
                    self._gemm_table[1],
                    *((self._stream_table[1],) if launch.stream_table else ()),
                    self._tma_descriptors[1],
                    *gemm_views,
                )
                if launch.gemm_table
                else ()
            ),
        )
        cached = self._table_argument_cache
        handle = int(stream)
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
            self._ready_view[1],
            cutlass.Int32(self.plan.launch.grid_size),
            parts[1],
            self._phase_table[1],
            self._work_iterator_views,
            cutlass.Int64((self._dynamic_ring[0] if ring is None else ring).data_ptr()),
            self._dynamic_slot_table[1],
            self._phase_scratch[0][1],
            self._phase_scratch[1][1],
        ]
        if launch.gemm_table:
            arguments.extend(
                (
                    self._gemm_table[1],
                    *((self._stream_table[1],) if launch.stream_table else ()),
                    self._tma_descriptors[1],
                    gemm_views,
                )
            )
            if include_constants:
                arguments.append(self._max_active_clusters)
        arguments.append(stream)
        result = tuple(arguments)
        if not include_constants and ring is None:
            self._table_argument_cache = (parts, result, handle)
        return result

    def prepare_launch(
        self, compiled: Any, epoch: int, stream: torch.cuda.Stream
    ) -> tuple[Any, ...]:
        """Bind this launch's arguments; ``run_launch`` enqueues it.

        Table launches are numbered in order: launch ``n`` reads ring entry
        ``n % DYNAMIC_ADDRESS_RING``, which is stamped with ``n``, and the
        kernel traps if the stamp does not match its device call counter.
        Up to ``DYNAMIC_ADDRESS_RING`` launches can be prepared ahead, and
        they must run in the order they were prepared.
        """
        cu_stream = cuda.CUstream(stream.cuda_stream)
        if self.generated.launch.launch_policy != "megabake_cooperative_table":
            arguments = self.arguments(epoch, cu_stream)
            execution, keep = _pack_arguments(compiled, arguments)
            return (None, arguments, execution, keep)
        if _stream_is_capturing(stream):
            # A graph replays these addresses on every call, so every ring
            # entry holds them, stamped -1; the eager ring stays untouched.
            ring = _pinned_address_ring(
                len(self.generated.launch.dynamic_slots) + 1,
                self.generated.launch.grid_size,
                _phase_names(self.generated),
            )
            arguments = self._table_arguments(cu_stream, ring=ring)
            ring[:, 0] = -1
            ring[:, 1:] = torch.from_numpy(self._pending_dynamic_addresses)
            self._graph_rings.append(ring)
            note_graph_launch(self)
            return (None, arguments, *_pack_arguments(compiled, arguments))
        self._wrap_calls()
        arguments = self._table_arguments(cu_stream)
        call = self._calls
        _host, rows, events = self._dynamic_ring
        entry = call % DYNAMIC_ADDRESS_RING
        if events[entry] is not None:
            # The launch that read this entry DYNAMIC_ADDRESS_RING calls ago.
            events[entry].synchronize()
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
        _, _, events = self._dynamic_ring
        entry = call % DYNAMIC_ADDRESS_RING
        event = events[entry] or torch.cuda.Event()
        event.record(stream)
        events[entry] = event

    def launch(self, compiled: Any, epoch: int, stream: torch.cuda.Stream) -> None:
        """Enqueue one launch of ``compiled`` on ``stream`` without blocking."""
        self.run_launch(compiled, self.prepare_launch(compiled, epoch, stream), stream)

    def _check_gemm_alignment(self, addresses: np.ndarray) -> None:
        """TMA descriptors need 16-byte-aligned operand base addresses."""
        gemm_slots = getattr(self, "_gemm_slots", None)
        if gemm_slots is None:
            table = np.asarray(self.generated.launch.gemm_table, dtype=np.int64)
            second = table[:, GEMM_SECOND_A_COLUMN] if table.shape[1] > GEMM_SECOND_A_COLUMN else []
            gemm_slots = np.unique(
                np.concatenate(
                    (
                        # Columns 1-3 are the A, B and C slots; paired GEMMs
                        # also load their second A with TMA.
                        table[:, 1:4].ravel(),
                        np.asarray([slot - 1 for slot in second if slot > 0], dtype=np.int64),
                    )
                )
            )
            self._gemm_slots = gemm_slots
        misaligned = gemm_slots[addresses[gemm_slots] % 16 != 0]
        if misaligned.size:
            argument = self.generated.launch.tensors[int(misaligned[0])]
            raise CompilerError(
                CompilerDiagnostic(
                    "runtime-binding",
                    f"{argument.value_id} is not 16-byte aligned for its TMA GEMM",
                    (argument.value_id,),
                    requirement="16-byte-aligned GEMM operand",
                )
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
            raise CompilerError(
                CompilerDiagnostic(
                    "runtime-binding",
                    f"{argument.value_id} has shape {tuple(tensor.shape)} and strides "
                    f"{tuple(tensor.stride())}; the kernel was compiled for "
                    f"{shape} and {tuple(layout.strides)}",
                    (argument.value_id,),
                    requirement="compiled slot layout",
                )
            )
        self._checked_layouts[slot] = identity

    @staticmethod
    def _cached_view(
        cache: dict[Any, tuple[tuple[Any, ...], Any]], key: Any, tensor: torch.Tensor
    ) -> Any:
        entry = cache.get(key)
        identity = _tensor_identity(tensor)
        if entry is None or entry[0] != identity:
            entry = (identity, _cute_view(tensor))
            cache[key] = entry
        return entry[1]

    def _cached_gemm_tensors(
        self, group_index: int, tensors: tuple[torch.Tensor, ...]
    ) -> tuple[Any, ...]:
        entry = self._g0_view_cache.get(group_index)
        identities = tuple(_tensor_identity(tensor) for tensor in tensors)
        if (
            entry is None
            or len(entry[0]) != len(tensors)
            or any(old != new for old, new in zip(entry[0], identities))
        ):
            splits = self.generated.launch.gemm_splits
            entry = (
                identities,
                cute_gemm_tensors(*tensors, splits=splits[group_index] if splits else 1),
            )
            self._g0_view_cache[group_index] = entry
        return entry[1]


def _phase_names(generated: Any) -> dict[int, str]:
    """Phase index -> "body (region)", for stall reports."""
    names: dict[int, str] = {}
    for entry in getattr(generated, "source_map", ()):
        if entry.phase_index is not None and entry.body_name and entry.phase_index not in names:
            names[entry.phase_index] = f"{entry.body_name} ({entry.region_id})"
    return names


def _pinned_address_ring(
    words: int, workers: int, phase_names: dict[int, str] | None = None
) -> torch.Tensor:
    """The host-mapped dynamic-address ring, (DYNAMIC_ADDRESS_RING, words),
    followed in the same pinned allocation by the stall region the kernel
    writes on a timeout (runtime.stall_report; X0.3)."""
    ring_words = DYNAMIC_ADDRESS_RING * words
    flat = torch.zeros(
        ring_words + stall_region_words(workers), dtype=torch.int64, device="cpu"
    ).pin_memory()
    ring = flat[:ring_words].view(DYNAMIC_ADDRESS_RING, words)
    register_stall_region(ring, ring_words, workers, phase_names)
    return ring


def _pack_arguments(compiled: Any, arguments: tuple[Any, ...]) -> tuple[Any, Any]:
    """CuTe execution arguments for ``arguments`` and what keeps them alive,
    or ``(None, None)`` when the executor cannot launch packed arguments."""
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
    element_size = dtype.itemsize
    if assignment.required_bytes % element_size:
        raise CompilerError(
            CompilerDiagnostic(
                "workspace-binding",
                f"workspace slice {assignment.storage_id} is not element-aligned",
                requirement="dtype-aligned workspace slice",
            )
        )
    storage = base.narrow(0, assignment.offset_bytes, assignment.required_bytes).view(dtype)
    return storage.as_strided(assignment.layout.shape, assignment.layout.strides)


def _allocate(layout: Any, device: torch.device) -> torch.Tensor:
    dtype = getattr(torch, layout.dtype.removeprefix("torch."))
    return torch.empty_strided(layout.shape, layout.strides, dtype=dtype, device=device)


def _boundary_alias(
    value_id: str,
    graph: ComputeGraph,
    input_tensors: Mapping[str, torch.Tensor],
    seen: set[str] | None = None,
) -> torch.Tensor | None:
    seen = seen or set()
    if value_id in seen:
        return None
    seen.add(value_id)
    if value_id in input_tensors:
        return input_tensors[value_id]
    value = graph.values.get(value_id)
    if value is None:
        return None
    for alias in value.storage_relation.aliases:
        base = _boundary_alias(alias, graph, input_tensors, seen)
        if base is not None:
            return base.as_strided(
                base.shape if value.shape is None else value.shape,
                base.stride() if value.strides is None else value.strides,
                _alias_storage_offset(value_id, alias, base, graph),
            )
    storage_id = value.storage_relation.storage_id
    if storage_id in input_tensors:
        base = input_tensors[storage_id]
        return base.as_strided(
            base.shape if value.shape is None else value.shape,
            base.stride() if value.strides is None else value.strides,
            _alias_storage_offset(value_id, storage_id, base, graph),
        )
    return None


def _alias_storage_offset(
    value_id: str, base_id: str, base: torch.Tensor, graph: ComputeGraph
) -> int:
    # FX offsets are relative to the shared source storage; rebase them onto
    # the runtime tensor that backs the aliased value.
    value = graph.values.get(value_id)
    base_value = graph.values.get(base_id)
    value_offset = 0 if value is None else value.storage_offset
    base_offset = 0 if base_value is None else base_value.storage_offset
    return base.storage_offset() + value_offset - base_offset


def _bound_alias_of(
    value_id: str, graph: ComputeGraph, values: Mapping[str, torch.Tensor]
) -> torch.Tensor | None:
    """A bound tensor of a value that aliases ``value_id`` with its whole
    storage (same shape and strides, no offset): ``getitem`` of a tuple op."""
    target = graph.values.get(value_id)
    if target is None:
        return None
    for candidate_id, tensor in values.items():
        candidate = graph.values.get(candidate_id)
        if (
            candidate is not None
            and value_id in candidate.storage_relation.aliases
            and candidate.shape == target.shape
            and candidate.strides == target.strides
            and candidate.storage_offset == target.storage_offset
        ):
            return tensor
    return None


def _internal_alias(
    value_id: str,
    graph: ComputeGraph,
    values: Mapping[str, torch.Tensor],
) -> tuple[str, torch.Tensor] | None:
    candidates = [value_id]
    seen: set[str] = set()
    while candidates:
        candidate = candidates.pop()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate != value_id and candidate in values:
            return candidate, values[candidate]
        holder = _bound_alias_of(candidate, graph, values) if candidate != value_id else None
        if holder is not None:
            return candidate, holder
        value = graph.values.get(candidate)
        if value is None:
            continue
        relation = value.storage_relation
        candidates.extend((*relation.aliases, relation.storage_id))
    return None


def _g0_operands(
    body: Any,
    selected: Any,
    graph: ComputeGraph,
    input_tensors: Mapping[str, torch.Tensor],
    values: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """CUTLASS ``(A, B, C)`` for a G0 GEMM: activation, weight and output, or
    weight, activation and the transposed output for swapAB."""
    # A bias (addmm) and fused epilogue operands are read by the GEMM
    # epilogue, not bound as operands; a paired GEMM's second weight shares
    # the first one's descriptor template.
    activation_load, *weight_loads = selected.program.loads[:2]
    activation = _g0_activation_view(
        activation_load.value_id,
        _g0_source_tensor(activation_load.value_id, graph, input_tensors, values),
        graph,
    )
    weights = tuple(
        _g0_source_tensor(load.value_id, graph, input_tensors, values) for load in weight_loads
    )
    output = values[selected.program.store.value_id]
    if output.dim() != 2:
        # A fused epilogue stores its chain's result, viewed as the GEMM output.
        output = output.reshape(selected.program.store.shape)
    gemm_impl = table_gemm(body.provider)
    if gemm_impl is not None:
        return gemm_impl.arrange_operands(activation, weights, output)
    if is_swap_ab(body):
        return (*weights, activation, output.t())
    return (activation, *weights, output)


def _g0_source_tensor(
    value_id: str,
    graph: ComputeGraph,
    input_tensors: Mapping[str, torch.Tensor],
    value_tensors: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    if value_id in input_tensors:
        return input_tensors[value_id].detach()
    value = graph.values.get(value_id)
    if value is None:
        raise CompilerError(
            CompilerDiagnostic(
                "runtime-binding",
                f"GEMM input {value_id} is missing",
                (value_id,),
                requirement="GEMM input binding",
            )
        )
    for alias in value.storage_relation.aliases:
        if alias in input_tensors:
            return input_tensors[alias].detach()
        return _g0_source_tensor(alias, graph, input_tensors, value_tensors)
    return _g0_value_source_tensor(value_id, graph, value_tensors)


def _g0_activation_view(value_id: str, source: torch.Tensor, graph: ComputeGraph) -> torch.Tensor:
    # The G0 body flattens leading axes of A, which is only valid when the
    # source root already ends in the GEMM K axis; otherwise bind the 2-D view.
    value = graph.values.get(value_id)
    if (
        value is None
        or value.shape is None
        or value.strides is None
        or len(value.shape) != 2
        or tuple(source.shape[-1:]) == tuple(value.shape[-1:])
    ):
        return source
    root = graph.values.get(_storage_root(value_id, graph))
    root_offset = 0 if root is None else root.storage_offset
    return source.as_strided(
        value.shape,
        value.strides,
        source.storage_offset() + value.storage_offset - root_offset,
    )


def _storage_root(value_id: str, graph: ComputeGraph) -> str:
    seen: set[str] = set()
    while value_id not in seen:
        seen.add(value_id)
        value = graph.values.get(value_id)
        if value is None or not value.storage_relation.aliases:
            return value_id
        value_id = value.storage_relation.aliases[0]
    return value_id


def _g0_value_source_tensor(
    value_id: str,
    graph: ComputeGraph,
    value_tensors: Mapping[str, torch.Tensor],
    seen: set[str] | None = None,
) -> torch.Tensor:
    seen = seen or set()
    if value_id in seen:
        raise CompilerError(
            CompilerDiagnostic(
                "runtime-binding",
                f"GEMM input {value_id} has a cyclic alias",
                (value_id,),
                requirement="acyclic boundary alias",
            )
        )
    seen.add(value_id)
    if value_id in value_tensors:
        return value_tensors[value_id].detach()
    value = graph.values.get(value_id)
    if value is None:
        raise CompilerError(
            CompilerDiagnostic(
                "runtime-binding",
                f"GEMM input {value_id} is missing",
                (value_id,),
                requirement="GEMM input binding",
            )
        )
    for alias in value.storage_relation.aliases:
        if alias in value_tensors:
            return value_tensors[alias].detach()
        return _g0_value_source_tensor(alias, graph, value_tensors, seen)
    storage_id = value.storage_relation.storage_id
    if storage_id in value_tensors:
        return value_tensors[storage_id].detach()
    # A tuple op's element (SDPA's ``.0``) that a region stores through its
    # ``getitem``: the bound value whose own aliases reach it holds it.
    holder = _bound_alias_of(value_id, graph, value_tensors)
    if holder is not None:
        return holder.detach()
    raise CompilerError(
        CompilerDiagnostic(
            "runtime-binding",
            f"GEMM input {value_id} does not alias a boundary tensor",
            (value_id,),
            requirement="GEMM boundary input",
        )
    )


def _cute_view(tensor: torch.Tensor) -> Any:
    # A view at an element offset (``x[:, 1:]`` of int64 positions, say) is
    # aligned to its address, not to 16 bytes: bind it with the alignment it
    # has (whole elements at least). TMA GEMM operands check their 16 bytes
    # themselves (_TableRebind).
    address = tensor.data_ptr()
    alignment = 16
    while alignment > tensor.element_size() and address % alignment:
        alignment //= 2
    if address % alignment:
        raise CompilerError(
            CompilerDiagnostic(
                "runtime-binding",
                f"tensor at {address:#x} is not aligned to its {tensor.element_size()}-byte elements",
                requirement="element-aligned tensor",
            )
        )
    result = from_dlpack(tensor.detach(), assumed_align=alignment)
    leading_dimension = next(
        (index for index, stride in enumerate(tensor.stride()) if stride == 1),
        None,
    )
    if leading_dimension is None:
        return result
    return result.mark_layout_dynamic(leading_dim=leading_dimension)


# Target-neutral name (bodies.backend.RuntimeSession).
CudaRuntimeSession = _RuntimeState
