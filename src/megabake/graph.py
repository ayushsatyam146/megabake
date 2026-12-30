"""ComputeGraph IR, FX import, typed side-effect/lowering metadata, and
canonical storage-root / mutation-target resolution."""

from __future__ import annotations

import copy
import operator
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from .fx_aliases import (
    fx_nodes_in as _nodes_in,
)
from .fx_aliases import (
    schema_alias_sources as _fx_schema_alias_sources,
)
from .fx_aliases import (
    schema_mutated_inputs as _fx_schema_mutated_inputs,
)

if TYPE_CHECKING:
    from .ir import LoweredProgram
    from .ops import Semantics


DTYPE_BYTES = {
    "torch.bool": 1,
    "torch.uint8": 1,
    "torch.int8": 1,
    "torch.int16": 2,
    "torch.int32": 4,
    "torch.int64": 8,
    "torch.float16": 2,
    "torch.bfloat16": 2,
    "torch.float32": 4,
    "torch.float64": 8,
}


@dataclass(frozen=True)
class StorageRelation:
    storage_id: str | None
    aliases: tuple[str, ...] = ()
    unknown: bool = False


@dataclass(frozen=True)
class OpEffects:
    """Typed side-effect and in-place mutation summary for one ``Op``."""

    unknown: bool = False
    mutates_inputs: bool = False
    may_mutate_inputs: bool = False
    mutated_operands: tuple[str, ...] = ()
    inplace_scatter: bool = False

    @property
    def has_side_effects(self) -> bool:
        return self.unknown or self.mutates_inputs or self.may_mutate_inputs


@dataclass(frozen=True)
class LoweringStatus:
    """Typed lowering status for one ``Op``."""

    known: bool = False
    reason: str = "not yet lowered"


@dataclass(frozen=True)
class Value:
    id: str
    name: str
    source_fx_id: str
    shape: tuple[int, ...] | None
    dtype: str | None
    device: str | None
    strides: tuple[int, ...] | None
    storage_relation: StorageRelation
    kind: str
    binding_name: str | None = None
    producer: str | None = None
    users: tuple[str, ...] = ()
    storage_offset: int = 0


@dataclass(frozen=True)
class Op:
    id: str
    source_fx_ids: tuple[str, ...]
    operands: tuple[str, ...]
    results: tuple[str, ...]
    attributes: dict[str, Any]
    tensor_program: LoweredProgram | None
    effects: OpEffects
    lowering: LoweringStatus
    source_location: str | None = None


@dataclass(frozen=True)
class Region:
    id: str
    source_op_ids: tuple[str, ...]
    external_inputs: tuple[str, ...]
    live_outputs: tuple[str, ...]
    semantics: Semantics | None = None
    tensor_programs: tuple[Any, ...] = ()
    fusion_candidates: tuple[RegionCandidate, ...] = ()


@dataclass(frozen=True)
class RegionCandidate:
    id: str
    source_op_ids: tuple[str, ...]
    external_inputs: tuple[str, ...]
    live_outputs: tuple[str, ...]
    tensor_program: Any | None
    semantics: Semantics | None = None
    rejections: tuple[str, ...] = ()

    @property
    def executable(self) -> bool:
        return self.tensor_program is not None and not self.rejections


@dataclass(frozen=True)
class ComputeGraph:
    values: dict[str, Value]
    ops: dict[str, Op]
    regions: tuple[Region, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    output_reconstruction: Any
    output_tree_spec: Any
    runtime_context: Any
    source_nodes: dict[str, torch.fx.Node]


# ---------------------------------------------------------------------------
# Canonical storage-root & mutation analysis (single source of truth across core)
# ---------------------------------------------------------------------------


def root_storage_id(values: Mapping[str, Value], value_id: str) -> str:
    """Resolve ``value_id`` transitively to its single canonical storage root ID."""
    seen: set[str] = set()
    cur = value_id
    while cur not in seen:
        seen.add(cur)
        val = values.get(cur)
        if val is None:
            return cur
        rel = val.storage_relation
        if rel.storage_id and rel.storage_id != cur and rel.storage_id in values:
            cur = rel.storage_id
            continue
        if rel.storage_id:
            return rel.storage_id
        if len(rel.aliases) == 1 and rel.aliases[0] in values:
            cur = rel.aliases[0]
            continue
        return cur
    return cur


def storage_roots(values: Mapping[str, Value], value_id: str) -> frozenset[str]:
    """All storage root IDs transitively aliased by ``value_id``."""
    roots: set[str] = set()
    stack = [value_id]
    seen: set[str] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        val = values.get(cur)
        if val is None:
            roots.add(cur)
            continue
        rel = val.storage_relation
        if rel.storage_id is not None:
            if rel.storage_id != cur and rel.storage_id in values:
                stack.append(rel.storage_id)
            else:
                roots.add(rel.storage_id)
        if rel.aliases:
            stack.extend(rel.aliases)
        elif rel.storage_id is None:
            roots.add(cur)
    return frozenset(roots)


def op_written_values(op: Op) -> tuple[str, ...]:
    """Canonical operand value IDs mutated in-place by ``op``."""
    eff = op.effects
    if not eff.has_side_effects:
        return ()
    if eff.mutated_operands:
        return eff.mutated_operands
    if eff.mutates_inputs or eff.may_mutate_inputs or eff.unknown:
        return op.operands
    return ()


def op_written_storages(values: Mapping[str, Value], op: Op) -> frozenset[str]:
    """All storage root IDs written in-place by ``op``."""
    written: set[str] = set()
    for vid in op_written_values(op):
        written.update(storage_roots(values, vid))
    return frozenset(written)


# ---------------------------------------------------------------------------
# FX GraphModule -> ComputeGraph import
# ---------------------------------------------------------------------------


def _source_id(node: torch.fx.Node) -> str:
    return f"fx:{node.name}"


def _value_id(node: torch.fx.Node, result_index: int, result_count: int) -> str:
    suffix = "" if result_count == 1 else f".{result_index}"
    return f"value:{node.name}{suffix}"


def _static_dimensions(dimensions: Any, description: str) -> tuple[int, ...]:
    if any(not isinstance(dimension, int) for dimension in dimensions):
        raise ValueError(f"Symbolic {description} is unsupported")
    return tuple(int(dimension) for dimension in dimensions)


def _tensor_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, torch.Tensor):
        return {
            "shape": _static_dimensions(value.shape, "tensor shape"),
            "dtype": str(value.dtype),
            "device": str(value.device),
            "strides": _static_dimensions(value.stride(), "tensor strides"),
            "storage_offset": int(value.storage_offset()),
        }
    return {"shape": None, "dtype": None, "device": None, "strides": None, "storage_offset": 0}


def _spec_metadata(spec: Any) -> dict[str, Any]:
    return {
        "shape": _static_dimensions(spec.shape, "input shape") if spec.shape is not None else None,
        "dtype": spec.dtype,
        "device": spec.device,
        "strides": (
            _static_dimensions(spec.stride, "input strides") if spec.stride is not None else None
        ),
        "storage_offset": 0,
    }


def _metadata(node: torch.fx.Node, graph: torch.fx.GraphModule, spec: Any) -> Any:
    if "val" in node.meta:
        return node.meta["val"]
    if spec is not None:
        return spec
    if node.op == "get_attr":
        try:
            return graph.get_attr(node.target)
        except AttributeError:
            pass
    return None


def _placeholder_metadata(
    node: torch.fx.Node, graph: torch.fx.GraphModule, spec: Any
) -> dict[str, Any]:
    if "val" in node.meta:
        return _tensor_metadata(node.meta["val"])
    if spec is not None:
        return _spec_metadata(spec)
    return _tensor_metadata(None)


def _is_functional_higher_order_op(target: Any) -> bool:
    flex = getattr(getattr(torch.ops, "higher_order", None), "flex_attention", None)
    return flex is not None and target is flex


def _schema_alias_sources(
    node: torch.fx.Node, node_values: Mapping[torch.fx.Node, tuple[str, ...]]
) -> list[tuple[frozenset[str], tuple[str, ...]]] | None:
    raw_sources = _fx_schema_alias_sources(node)
    if raw_sources is None:
        return None
    return [
        (
            symbols,
            tuple(
                vid
                for operand_node in operand_nodes
                for vid in node_values[operand_node]
            ),
        )
        for symbols, operand_nodes in raw_sources
    ]


def _storage_relation(
    node: torch.fx.Node,
    result_index: int,
    values: Mapping[str, Value],
    node_values: Mapping[torch.fx.Node, tuple[str, ...]],
    value_id: str,
) -> StorageRelation:
    if node.target is operator.getitem:
        source_node, item_idx = node.args
        source_id = node_values[source_node][item_idx]
        source = values[source_id].storage_relation
        return StorageRelation(
            storage_id=source.storage_id or source_id,
            aliases=(source_id,),
            unknown=source.unknown,
        )
    if _is_functional_higher_order_op(node.target):
        return StorageRelation(storage_id=value_id)
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        operand_ids = tuple(
            vid
            for operand_node in _nodes_in((node.args, node.kwargs))
            for vid in node_values[operand_node]
        )
        return StorageRelation(storage_id=None, aliases=operand_ids, unknown=True)
    if result_index >= len(schema.returns):
        return StorageRelation(storage_id=value_id)
    return_alias = schema.returns[result_index].alias_info
    if return_alias is None:
        return StorageRelation(storage_id=value_id)
    return_symbols = frozenset(return_alias.before_set)
    alias_sources = _schema_alias_sources(node, node_values) or []
    aliases = tuple(
        source_vid
        for source_symbols, source_vids in alias_sources
        if source_symbols & return_symbols
        for source_vid in source_vids
    )
    if not aliases:
        return StorageRelation(storage_id=value_id)
    if len(aliases) == 1:
        source = values[aliases[0]].storage_relation
        if source.unknown:
            return StorageRelation(storage_id=None, aliases=aliases, unknown=True)
        return StorageRelation(storage_id=source.storage_id or aliases[0], aliases=aliases)
    return StorageRelation(storage_id=None, aliases=aliases, unknown=True)


def _node_effects(
    node: torch.fx.Node, node_values: Mapping[torch.fx.Node, tuple[str, ...]]
) -> OpEffects:
    if node.op == "get_attr" or node.target is operator.getitem or _is_functional_higher_order_op(node.target):
        return OpEffects()
    schema = getattr(node.target, "_schema", None)
    if schema is None:
        return OpEffects(unknown=True, may_mutate_inputs=True)
    if not schema.is_mutable:
        return OpEffects()
    mutated = tuple(
        dict.fromkeys(
            item
            for written_node in _fx_schema_mutated_inputs(node)
            if written_node in node_values
            for item in node_values[written_node]
        )
    )
    return OpEffects(mutates_inputs=True, mutated_operands=mutated)


def _operand_ids(
    node: torch.fx.Node, node_values: Mapping[torch.fx.Node, tuple[str, ...]]
) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for operand_node in _nodes_in((node.args, node.kwargs)):
        for vid in node_values[operand_node]:
            seen.setdefault(vid, None)
    return tuple(seen)


def _output_value_ids(
    leaves: list[Any],
    node_values: Mapping[torch.fx.Node, tuple[str, ...]],
    values: dict[str, Value],
) -> tuple[str, ...]:
    output_ids: list[str] = []
    for leaf in leaves:
        if isinstance(leaf, torch.fx.Node):
            output_ids.extend(node_values[leaf])
            continue
        vid = f"value:output:{len(values)}"
        while vid in values:
            vid += ".constant"
        meta = _tensor_metadata(leaf)
        values[vid] = Value(
            id=vid,
            name=vid,
            source_fx_id="fx:output",
            shape=meta["shape"],
            dtype=meta["dtype"],
            device=meta["device"],
            strides=meta["strides"],
            storage_relation=StorageRelation(storage_id=vid),
            kind="constant",
        )
        output_ids.append(vid)
    return tuple(output_ids)


def _is_self_copy(node: torch.fx.Node) -> bool:
    return (
        node.op == "call_function"
        and node.target is torch.ops.aten.copy_.default
        and len(node.args) >= 2
        and node.args[0] is node.args[1]
        and not node.kwargs.get("non_blocking", False)
    )


_INDEX_PUT_TARGETS = frozenset(
    {
        torch.ops.aten.index_put.default,
        torch.ops.aten._unsafe_index_put,
        getattr(torch.ops.aten, "_unsafe_index_put", None)
        and torch.ops.aten._unsafe_index_put.default,
    }
    - {None}
)
_FUNCTIONAL_SCATTER_TARGETS = _INDEX_PUT_TARGETS | frozenset(
    {
        torch.ops.aten.index_copy.default,
        torch.ops.aten.scatter.src,
        torch.ops.aten.slice_scatter.default,
    }
)
_INPLACE_SCATTER_TARGETS = frozenset(
    {
        torch.ops.aten.index_put_.default,
        torch.ops.aten.index_copy_.default,
        torch.ops.aten.scatter_.src,
    }
)


def _scatter_accumulates(node: torch.fx.Node) -> bool:
    if node.target in _INDEX_PUT_TARGETS or node.target is torch.ops.aten.index_put_.default:
        return bool(node.args[3] if len(node.args) > 3 else node.kwargs.get("accumulate", False))
    return bool(node.kwargs.get("reduce"))


def _is_inplace_index_put_copy(node: torch.fx.Node) -> bool:
    if (
        node.op != "call_function"
        or node.target is not torch.ops.aten.copy_.default
        or len(node.args) < 2
        or node.kwargs.get("non_blocking", False)
    ):
        return False
    dest, src = node.args[0], node.args[1]
    if (
        not isinstance(dest, torch.fx.Node)
        or not isinstance(src, torch.fx.Node)
        or dest.op != "placeholder"
        or src.op != "call_function"
        or src.target not in _FUNCTIONAL_SCATTER_TARGETS
        or len(src.args) < 3
        or src.args[0] is not dest
    ):
        return False
    return not _scatter_accumulates(src)


def _is_inplace_index_put(node: torch.fx.Node) -> bool:
    if (
        node.op != "call_function"
        or node.target not in _INPLACE_SCATTER_TARGETS
        or len(node.args) < 3
        or not isinstance(node.args[0], torch.fx.Node)
    ):
        return False
    if node.target is not torch.ops.aten.index_put_.default and node.args[0].op != "placeholder":
        return False
    return not _scatter_accumulates(node)


def _decompose_var_mean(graph: torch.fx.GraphModule) -> None:
    target = torch.ops.aten.var_mean.correction
    rewritten = False
    for node in list(graph.graph.nodes):
        if node.op != "call_function" or node.target is not target:
            continue
        source = node.args[0]
        dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
        correction = node.kwargs.get("correction")
        correction = 1 if correction is None else correction
        if not node.kwargs.get("keepdim", False) or not dims or not isinstance(source, torch.fx.Node):
            continue
        source_meta = source.meta.get("val")
        results = node.meta.get("val")
        if source_meta is None or not isinstance(results, (tuple, list)) or len(results) != 2:
            continue
        if not all(user.target is operator.getitem for user in node.users):
            continue
        dims = [int(dim) % source_meta.dim() for dim in dims]
        count = 1
        for dim in dims:
            count *= int(source_meta.shape[dim])
        variance_meta, mean_meta = results
        with graph.graph.inserting_before(node):
            mean = graph.graph.call_function(torch.ops.aten.mean.dim, (source, dims, True))
            mean.meta["val"] = mean_meta
            deviation = graph.graph.call_function(torch.ops.aten.sub.Tensor, (source, mean))
            deviation.meta["val"] = source_meta
            square = graph.graph.call_function(torch.ops.aten.mul.Tensor, (deviation, deviation))
            square.meta["val"] = source_meta
            variance = graph.graph.call_function(torch.ops.aten.mean.dim, (square, dims, True))
            variance.meta["val"] = variance_meta
            if correction:
                scale = float("nan") if count <= correction else count / (count - correction)
                variance = graph.graph.call_function(torch.ops.aten.mul.Tensor, (variance, scale))
                variance.meta["val"] = variance_meta
        for user in list(node.users):
            user.replace_all_uses_with(variance if user.args[1] == 0 else mean)
            graph.graph.erase_node(user)
        graph.graph.erase_node(node)
        rewritten = True
    if rewritten:
        graph.recompile()


def import_fx(graph: torch.fx.GraphModule, context: Any) -> ComputeGraph:
    if any(
        node.op == "call_function" and node.target is torch.ops.aten.var_mean.correction
        for node in graph.graph.nodes
    ):
        graph = copy.deepcopy(graph)
        _decompose_var_mean(graph)
    graph.graph.lint()

    values: dict[str, Value] = {}
    ops: dict[str, Op] = {}
    node_values: dict[torch.fx.Node, tuple[str, ...]] = {}
    source_nodes: dict[str, torch.fx.Node] = {}
    inputs: list[str] = []
    input_specs = list(getattr(context, "input_specs", []))
    input_order = list(getattr(context, "input_order", []))
    inplace_scatter_nodes: dict[torch.fx.Node, torch.fx.Node] = {}
    for candidate in graph.graph.nodes:
        if _is_inplace_index_put_copy(candidate):
            inplace_scatter_nodes[candidate.args[1]] = candidate.args[0]
        elif _is_inplace_index_put(candidate):
            inplace_scatter_nodes[candidate] = candidate.args[0]

    for node in graph.graph.nodes:
        source_id = _source_id(node)
        if source_id in source_nodes:
            raise ValueError(f"Duplicate FX source ID {source_id}")
        source_nodes[source_id] = node

        if node.op == "placeholder":
            idx = len(inputs)
            spec = input_specs[idx] if idx < len(input_specs) else None
            meta = _placeholder_metadata(node, graph, spec)
            kind = getattr(spec, "kind", None) or "runtime"
            vid = _value_id(node, 0, 1)
            binding_name = input_order[idx] if idx < len(input_order) else node.name
            values[vid] = Value(
                id=vid,
                name=node.name,
                source_fx_id=source_id,
                shape=meta["shape"],
                dtype=meta["dtype"],
                device=meta["device"],
                strides=meta["strides"],
                storage_relation=StorageRelation(storage_id=vid),
                kind=kind,
                binding_name=binding_name,
            )
            node_values[node] = (vid,)
            inputs.append(vid)
            continue

        if node.op == "output":
            continue

        if _is_self_copy(node) or _is_inplace_index_put_copy(node):
            node_values[node] = node_values[
                node.args[1] if _is_inplace_index_put_copy(node) else node.args[0]
            ]
            continue

        meta = _metadata(node, graph, None)
        result_leaves, _ = tree_flatten(meta)
        result_count = len(result_leaves)
        result_ids = tuple(_value_id(node, i, result_count) for i in range(result_count))
        node_values[node] = result_ids
        operand_ids = _operand_ids(node, node_values)

        for i, (vid, leaf) in enumerate(zip(result_ids, result_leaves)):
            rmeta = _tensor_metadata(leaf)
            if node in inplace_scatter_nodes:
                dest_id = node_values[inplace_scatter_nodes[node]][0]
                dest_storage = values[dest_id].storage_relation
                relation = StorageRelation(
                    storage_id=dest_storage.storage_id or dest_id,
                    aliases=(dest_id,),
                )
            else:
                relation = _storage_relation(node, i, values, node_values, vid)
            values[vid] = Value(
                id=vid,
                name=f"{node.name}{'' if result_count == 1 else f'.{i}'}",
                source_fx_id=source_id,
                shape=rmeta["shape"],
                dtype=rmeta["dtype"],
                device=rmeta["device"],
                strides=rmeta["strides"],
                storage_relation=relation,
                kind="attribute" if node.op == "get_attr" else "result",
                binding_name=node.target if node.op == "get_attr" else None,
                producer=f"op:{node.name}",
                storage_offset=rmeta["storage_offset"],
            )

        op_id = f"op:{node.name}"
        if node in inplace_scatter_nodes:
            dest_id = node_values[inplace_scatter_nodes[node]][0]
            effects = OpEffects(
                mutates_inputs=True,
                mutated_operands=(dest_id,),
                inplace_scatter=True,
            )
        else:
            effects = _node_effects(node, node_values)
        ops[op_id] = Op(
            id=op_id,
            source_fx_ids=(source_id,),
            operands=operand_ids,
            results=result_ids,
            attributes={
                "target": str(node.target),
                "fx_args": node.args,
                "fx_kwargs": node.kwargs,
            },
            tensor_program=None,
            effects=effects,
            lowering=LoweringStatus(),
            source_location=getattr(node, "stack_trace", None),
        )
        for operand_id in operand_ids:
            operand = values[operand_id]
            values[operand_id] = replace(operand, users=(*operand.users, op_id))

    output_node = next(node for node in graph.graph.nodes if node.op == "output")
    output_leaves, source_output_spec = tree_flatten(output_node.args[0])
    outputs = _output_value_ids(output_leaves, node_values, values)
    output_tree_spec = (
        getattr(context, "runtime_output_tree_spec", None)
        or getattr(context, "output_tree_spec", None)
        or source_output_spec
    )
    output_reconstruction = tree_unflatten(list(outputs), output_tree_spec)
    boundary_strides = output_node.meta.get("original_output_strides")
    if boundary_strides is not None:
        flat_strides = list(boundary_strides)
        if len(flat_strides) != len(outputs):
            raise ValueError("Boundary stride inventory does not match outputs")
        for vid, strides in zip(outputs, flat_strides):
            val = values[vid]
            if strides is not None and val.shape is not None:
                values[vid] = replace(val, strides=tuple(int(s) for s in strides))

    result = ComputeGraph(
        values=values,
        ops=ops,
        regions=(),
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        output_reconstruction=output_reconstruction,
        output_tree_spec=output_tree_spec,
        runtime_context=context,
        source_nodes=source_nodes,
    )
    verify_compute_graph(result)
    return result


def dump_compute_graph(graph: ComputeGraph, path: str | Path) -> Path:
    lines = [
        "# ComputeGraph",
        f"values={len(graph.values)} operations={len(graph.ops)} inputs={len(graph.inputs)} outputs={len(graph.outputs)}",
        "",
        "## Values",
    ]
    for value in graph.values.values():
        storage = value.storage_relation
        lines.append(
            f"{value.id} name={value.name} kind={value.kind} "
            f"shape={value.shape} dtype={value.dtype} device={value.device} "
            f"strides={value.strides} storage_id={storage.storage_id} "
            f"aliases={storage.aliases} storage_unknown={storage.unknown} "
            f"producer={value.producer} users={list(value.users)}"
        )
    lines.extend(["", "## Operations"])
    for operation in graph.ops.values():
        lines.append(
            f"{operation.id} source={list(operation.source_fx_ids)} "
            f"operands={list(operation.operands)} results={list(operation.results)} "
            f"target={operation.attributes.get('target')} effects={operation.effects} "
            f"tensor_program={operation.tensor_program!r}"
        )
    lines.extend(
        [
            "",
            "## Inputs",
            *graph.inputs,
            "",
            "## Outputs",
            *graph.outputs,
            "",
            "## Output Reconstruction",
            repr(graph.output_reconstruction),
            "",
        ]
    )
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _check_cycle(ops: Mapping[str, Op], values: Mapping[str, Value]) -> None:
    adjacency = {
        op_id: {
            values[operand_id].producer
            for operand_id in op.operands
            if values[operand_id].producer is not None
        }
        for op_id, op in ops.items()
    }
    state: dict[str, int] = {}

    def visit(op_id: str) -> None:
        mark = state.get(op_id, 0)
        if mark == 1:
            raise ValueError(f"Compute graph contains a cycle at {op_id}")
        if mark == 2:
            return
        state[op_id] = 1
        for dep in adjacency[op_id]:
            visit(dep)
        state[op_id] = 2

    for op_id in ops:
        visit(op_id)


def verify_compute_graph(graph: ComputeGraph) -> None:
    for vid, value in graph.values.items():
        if value.id != vid:
            raise ValueError(f"Value ID mismatch for {vid}")
        tensor_fields = (value.shape, value.dtype, value.device, value.strides)
        if any(field is not None for field in tensor_fields):
            if any(field is None for field in tensor_fields):
                raise ValueError(f"Incomplete tensor metadata for {vid}")
            if len(value.shape) != len(value.strides):
                raise ValueError(f"Shape and stride rank mismatch for {vid}")
            if any(dim < 0 for dim in value.shape):
                raise ValueError(f"Negative dimension for {vid}")
        if value.producer is not None:
            producer = graph.ops.get(value.producer)
            if producer is None or vid not in producer.results:
                raise ValueError(f"Invalid producer for {vid}")
        for user in value.users:
            user_op = graph.ops.get(user)
            if user_op is None or vid not in user_op.operands:
                raise ValueError(f"Invalid user {user} for {vid}")
        if value.kind == "parameter" and value.binding_name is None:
            raise ValueError(f"Parameter {vid} has no live binding")

    for op_id, op in graph.ops.items():
        if op.id != op_id:
            raise ValueError(f"Operation ID mismatch for {op_id}")
        for operand_id in op.operands:
            if operand_id not in graph.values:
                raise ValueError(f"Missing operand {operand_id} in {op_id}")
            if op_id not in graph.values[operand_id].users:
                raise ValueError(f"Missing user {op_id} for {operand_id}")
        for result_id in op.results:
            if result_id not in graph.values:
                raise ValueError(f"Missing result {result_id} in {op_id}")
        for source_id in op.source_fx_ids:
            if source_id not in graph.source_nodes:
                raise ValueError(f"Missing source FX node {source_id}")

    for input_id in graph.inputs:
        if input_id not in graph.values:
            raise ValueError(f"Invalid graph input {input_id}")
    for output_id in graph.outputs:
        if output_id not in graph.values:
            raise ValueError(f"Invalid graph output {output_id}")
    if tree_unflatten(list(graph.outputs), graph.output_tree_spec) != graph.output_reconstruction:
        raise ValueError("Output reconstruction does not match flattened outputs")

    input_bindings = tuple(graph.values[input_id].binding_name for input_id in graph.inputs)
    expected_order = tuple(getattr(graph.runtime_context, "input_order", ()))
    if expected_order and input_bindings != expected_order:
        raise ValueError("Input order does not match the capture context")

    operation_source_ids = {sid for op in graph.ops.values() for sid in op.source_fx_ids}
    for source_id, node in graph.source_nodes.items():
        if node.op in {"get_attr", "call_function", "call_method", "call_module"}:
            if (
                source_id not in operation_source_ids
                and not _is_self_copy(node)
                and not _is_inplace_index_put_copy(node)
            ):
                raise ValueError(f"FX operation {source_id} was not imported")

    _check_cycle(graph.ops, graph.values)
