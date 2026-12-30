"""Numerical verification and teacher-forced per-region checking for candidate plans."""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from torch.utils import _pytree as pytree

from .backends.registry import backend_for_target
from .binding import CompiledKernel, _current_parameter_tensors, bind_callable
from .graph import ComputeGraph, op_written_values, root_storage_id, storage_roots
from .memory import distinct_workspace

if TYPE_CHECKING:
    from .frontend import PreparedFX

_REGION_RELATIVE_L2_LIMIT = 0.01


@dataclass(frozen=True)
class _StateSnapshot:
    """Private copies of mutable state inputs used while searching plans."""

    inputs: tuple[Any, ...]
    pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...]

    @classmethod
    def create(cls, graph: ComputeGraph, example_inputs: Sequence[Any]) -> _StateSnapshot:
        graph_inputs = set(graph.inputs)
        state_ids: set[str] = set()
        for operation in graph.ops.values():
            if not (operation.effects.mutates_inputs or operation.effects.may_mutate_inputs):
                continue
            for value_id in op_written_values(operation):
                if value_id in graph_inputs:
                    state_ids.add(value_id)
                state_ids.update(storage_roots(graph.values, value_id) & graph_inputs)
        inputs = list(example_inputs)
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for position, value_id in enumerate(graph.inputs):
            if value_id in state_ids and isinstance(inputs[position], torch.Tensor):
                original = inputs[position].detach().clone()
                inputs[position] = original.clone()
                pairs.append((inputs[position], original))
        return cls(tuple(inputs), tuple(pairs))

    def reset(self) -> None:
        for private, original in self.pairs:
            private.copy_(original)


@dataclass
class _TeacherForcedCheck:
    """Verify a candidate region by region on the inputs it computed itself."""

    prepared: PreparedFX
    snapshot: _StateSnapshot

    def failure(
        self,
        compiled: CompiledKernel,
        actual: Any,
        *,
        state_failed: bool = False,
        live_states: Sequence[torch.Tensor] = (),
    ) -> str | None:
        """Return ``None`` when verified, otherwise the failure reason."""
        plan = compiled.plan
        if plan.graph is None:
            return "needs a source graph"
        saved_states = tuple(tensor.detach().clone() for tensor in live_states)
        distinct = replace(compiled, plan=distinct_workspace(plan))
        bound = bind_callable(
            distinct,
            self.prepared.context,
            parameter_tensors=_current_parameter_tensors(
                distinct, self.prepared.context, self.snapshot.inputs
            ),
        )
        self.snapshot.reset()
        with torch.no_grad():
            rerun = bound(*self.snapshot.inputs)
        backend_for_target(plan.target).synchronize()
        if not _outputs_identical(actual, rerun):
            return "outputs change when workspace is not reused"
        if saved_states and not _outputs_identical(saved_states, live_states):
            return "mutated state changes when workspace is not reused"

        values = bound.megabake_runtime_state.values
        folded = set(getattr(compiled.generated.launch, "folded_regions", ()))
        hidden = {
            value_id
            for selected in plan.selection.selections
            if selected.region_id in folded
            for value_id in selected.outputs
        }
        graph_values = plan.graph.values

        def storage_of(value_id: str) -> str:
            return root_storage_id(graph_values, value_id)

        aliased_values = {
            binding.value_id
            for binding in plan.storage.bindings
            if binding.storage_id != binding.value_id
        }
        aliased_storage = {
            binding.storage_id
            for binding in plan.storage.bindings
            if binding.storage_id != binding.value_id
        }
        hidden |= aliased_values
        nodes = list(self.prepared.graph.graph.nodes)
        by_name = {node.name: node for node in nodes}
        hidden_storage = {storage_of(value_id) for value_id in hidden} | aliased_storage
        values = {
            key: value
            for key, value in values.items()
            if key not in hidden and storage_of(key) not in hidden_storage
        }
        originals = {id(private): original for private, original in self.snapshot.pairs}
        placeholders = [node.name for node in nodes if node.op == "placeholder"]
        inputs = {
            name: originals.get(id(value), value)
            for name, value in zip(placeholders, self.snapshot.inputs, strict=True)
        }
        state = {
            name for name, value in inputs.items() if any(value is o for o in originals.values())
        }

        def all_outputs_hidden(selected: Any) -> bool:
            return bool(selected.outputs) and all(
                value_id in hidden or storage_of(value_id) in hidden_storage
                for value_id in selected.outputs
            )

        order = {node.name: index for index, node in enumerate(nodes)}
        eval_cache: dict[str, Any] = {}
        live_state_env: dict[str, torch.Tensor] = {
            name: inputs[name].clone() for name in state
        }
        verified_regions = 0
        verified_outputs: set[str] = set()
        skipped_state_regions: list[str] = []

        def _mutates_state(selected: Any) -> bool:
            prog = selected.program
            if getattr(prog, "absorbed_scatters", ()) or getattr(prog, "inplace_targets", ()):
                return True
            for op_id in selected.source_op_ids:
                op = plan.graph.ops.get(op_id)
                if op is not None and (op.effects.mutates_inputs or op.effects.may_mutate_inputs):
                    return True
            return False

        for selected in plan.selection.selections:
            if selected.region_id in folded or all_outputs_hidden(selected):
                if _mutates_state(selected):
                    skipped_state_regions.append(selected.region_id)
                continue
            reason = _region_failure(
                selected,
                values,
                inputs,
                state,
                by_name,
                order,
                self.prepared.graph,
                eval_cache=eval_cache,
                live_state_env=live_state_env,
            )
            if reason is not None:
                return reason
            if _mutates_state(selected):
                eval_cache.clear()
            verified_regions += 1
            verified_outputs.update(selected.outputs)

        verified_storage = {storage_of(vid) for vid in verified_outputs}
        missing_graph_outputs = [
            vid
            for vid in plan.graph.outputs
            if vid not in verified_outputs and storage_of(vid) not in verified_storage
        ]
        if verified_regions == 0 or missing_graph_outputs:
            return (
                "overall output exceeded L2 limit and folded/aliased regions "
                f"skipped verification for outputs {missing_graph_outputs or 'all'}"
            )
        if state_failed and skipped_state_regions:
            return (
                "mutated state exceeded L2 limit and state-mutating regions "
                f"were skipped: {skipped_state_regions}"
            )
        if state_failed and self.snapshot.pairs:
            placeholder_by_orig_id = {
                id(originals[id(private)]): name
                for name, value in zip(placeholders, self.snapshot.inputs, strict=True)
                for private, _ in self.snapshot.pairs
                if value is private and id(private) in originals
            }
            for private, original in self.snapshot.pairs:
                name = placeholder_by_orig_id.get(id(original))
                if name is None or name not in live_state_env:
                    continue
                expected_state = live_state_env[name]
                if not expected_state.is_floating_point():
                    if not torch.equal(private, expected_state):
                        return f"mutated state {name} differs from teacher-forced PyTorch"
                    continue
                ok, finite = _finite_mask_compatible(expected_state, private)
                if not ok:
                    return f"mutated state {name} has incompatible non-finite entries"
                diff = (private.float() - expected_state.float())[finite].norm()
                scale = expected_state.float()[finite].norm()
                err = (diff / scale).item() if scale > 0 else diff.item()
                if err > _REGION_RELATIVE_L2_LIMIT:
                    return f"mutated state {name} is {err:.3g} from teacher-forced PyTorch"
        return None


def _region_failure(
    selected: Any,
    values: Any,
    inputs: Any,
    state: set[str],
    by_name: dict[str, torch.fx.Node],
    order: dict[str, int],
    module: Any = None,
    *,
    eval_cache: dict[str, Any] | None = None,
    live_state_env: dict[str, torch.Tensor] | None = None,
) -> str | None:
    members = sorted(
        (op_id.removeprefix("op:") for op_id in selected.source_op_ids), key=order.__getitem__
    )
    member_set = set(members)
    env: dict[str, Any] = {}

    def fetch(argument: Any) -> Any:
        if not isinstance(argument, torch.fx.Node):
            return argument
        name = argument.name
        if name in env:
            return env[name]
        if name in inputs:
            if name in state:
                if live_state_env is not None and name in live_state_env:
                    return live_state_env[name]
                return inputs[name].clone()
            return inputs[name]
        value = values.get(f"value:{name}")
        if value is not None:
            return value
        parts = []
        while (part := values.get(f"value:{name}.{len(parts)}")) is not None:
            parts.append(part)
        if parts:
            return tuple(parts)
        if eval_cache is not None and name not in member_set and name in eval_cache:
            return eval_cache[name]
        if (
            argument.op == "placeholder"
            or getattr(argument.target, "_schema", None) is not None
            and argument.target._schema.is_mutable
        ):
            raise KeyError(f"{name} is not materialized")
        computed = evaluate(argument)
        env[name] = computed
        if eval_cache is not None and name not in member_set:
            eval_cache[name] = computed
        return computed

    def evaluate(node: torch.fx.Node) -> Any:
        args = torch.fx.node.map_aggregate(node.args, fetch)
        kwargs = torch.fx.node.map_aggregate(node.kwargs, fetch)
        if node.op == "get_attr":
            return functools.reduce(getattr, str(node.target).split("."), module)
        if node.op == "call_method":
            return getattr(args[0], str(node.target))(*args[1:], **kwargs)
        assert callable(node.target)
        return node.target(*args, **kwargs)

    try:
        for name in members:
            env[name] = evaluate(by_name[name])
    except Exception as error:  # noqa: BLE001  # Report candidate evaluation failures.
        return f"cannot evaluate {selected.region_id}: {type(error).__name__}: {error}"

    compared = 0
    for value_id in selected.outputs:
        actual = values.get(value_id)
        name, _, index = value_id.removeprefix("value:").partition(".")
        expected = env.get(name)
        if index and isinstance(expected, (tuple, list)):
            expected = expected[int(index)]
        if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
            continue
        compared += 1
        if actual.shape != expected.shape:
            return f"{value_id} has shape {tuple(actual.shape)}, PyTorch {tuple(expected.shape)}"
        if not expected.is_floating_point():
            if not torch.equal(actual, expected):
                return f"{value_id} differs from PyTorch on its own inputs"
            continue
        ok, finite = _finite_mask_compatible(expected, actual)
        if not ok:
            return f"{value_id} has incompatible non-finite entries vs PyTorch"
        difference = (actual.float() - expected.float())[finite].norm()
        scale = expected.float()[finite].norm()
        error = (difference / scale).item() if scale > 0 else difference.item()
        if error > _REGION_RELATIVE_L2_LIMIT:
            return f"{value_id} is {error:.3g} from PyTorch on its own inputs"
    if compared == 0:
        return f"{selected.region_id} has no output to verify"
    return None


def _finite_mask_compatible(
    expected: torch.Tensor, actual: torch.Tensor
) -> tuple[bool, torch.Tensor]:
    """Check non-finite compatibility and return the mask of finite expected entries."""
    finite_expected = torch.isfinite(expected)
    finite_actual = torch.isfinite(actual)
    if bool(finite_expected.all()) and bool(finite_actual.all()):
        return True, finite_expected
    if not bool(finite_actual[finite_expected].all()):
        return False, finite_expected
    nonfinite = ~finite_expected
    exp_nf = expected[nonfinite]
    act_nf = actual[nonfinite]
    exp_nan = torch.isnan(exp_nf)
    nan_ok = bool((torch.isnan(act_nf[exp_nan]) | (act_nf[exp_nan] == 0)).all())
    inf_ok = bool(torch.equal(act_nf[~exp_nan], exp_nf[~exp_nan]))
    return nan_ok and inf_ok, finite_expected


def _outputs_identical(expected: Any, actual: Any) -> bool:
    expected_values, _ = pytree.tree_flatten(expected)
    actual_values, _ = pytree.tree_flatten(actual)
    return len(expected_values) == len(actual_values) and all(
        torch.equal(left, right)
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
        else left == right
        for left, right in zip(expected_values, actual_values, strict=True)
    )


def _output_relative_l2(expected: Any, actual: Any) -> float:
    expected_values, _ = pytree.tree_flatten(expected)
    actual_values, _ = pytree.tree_flatten(actual)
    if len(expected_values) != len(actual_values):
        return float("inf")
    numerator = 0.0
    denominator = 0.0
    for expected_value, actual_value in zip(expected_values, actual_values, strict=True):
        if type(expected_value) is not type(actual_value):
            return float("inf")
        if not isinstance(expected_value, torch.Tensor):
            if expected_value != actual_value:
                return float("inf")
            continue
        if (
            not isinstance(actual_value, torch.Tensor)
            or expected_value.shape != actual_value.shape
            or expected_value.dtype != actual_value.dtype
        ):
            return float("inf")
        if expected_value.is_floating_point():
            ok, finite_expected = _finite_mask_compatible(expected_value, actual_value)
            if not ok:
                return float("inf")
            if not bool(finite_expected.all()):
                expected_f = expected_value.float()[finite_expected]
                actual_f = actual_value.float()[finite_expected]
            else:
                expected_f = expected_value.float()
                actual_f = actual_value.float()
        else:
            if not torch.equal(expected_value, actual_value):
                return float("inf")
            continue
        difference = (expected_f - actual_f).square().sum()
        denominator_value = expected_f.square().sum()
        diff_val = float(difference.item())
        denom_val = float(denominator_value.item())
        if not math.isfinite(diff_val) or not math.isfinite(denom_val):
            return float("inf")
        numerator += diff_val
        denominator += denom_val
    if denominator == 0:
        return numerator**0.5
    result = (numerator / denominator) ** 0.5
    return float("inf") if math.isnan(result) else result
