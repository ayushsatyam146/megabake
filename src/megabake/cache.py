"""Thread-safe single-flight plan cache and canonical SHA-256 plan keying."""

from __future__ import annotations

import hashlib
import platform
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import torch

from .backends.registry import backend_for_target
from .graph import ComputeGraph, Op
from .plan import BodySelectionPlan, KernelPlan

if TYPE_CHECKING:
    from .frontend import CaptureContext


@dataclass(frozen=True)
class PlanCacheResult:
    compiled: Any
    hit: bool
    diagnostics: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True)
class PlanCacheEntry:
    key: str
    compiled: Any
    diagnostics: Mapping[str, Any] = MappingProxyType({})


@dataclass
class PlanCache:
    entries: dict[str, PlanCacheEntry] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Event] = {}

    def get_or_compile(self, key: str, compiler: Callable[[], Any]) -> PlanCacheResult:
        while True:
            with self._lock:
                entry = self.entries.get(key)
                if entry is not None:
                    self.hits += 1
                    return PlanCacheResult(entry.compiled, True, entry.diagnostics)
                event = self._inflight.get(key)
                if event is None:
                    event = threading.Event()
                    self._inflight[key] = event
                    self.misses += 1
                    break
            event.wait()
        try:
            compiled = compiler()
            diagnostics = _diagnostics(compiled)
            entry = PlanCacheEntry(key, compiled, diagnostics)
            with self._lock:
                self.entries[key] = entry
                self._inflight.pop(key, None)
            return PlanCacheResult(compiled, False, diagnostics)
        except BaseException:
            with self._lock:
                self._inflight.pop(key, None)
            raise
        finally:
            event.set()


def make_plan_key(
    plan: KernelPlan | BodySelectionPlan,
    context: CaptureContext,
    *,
    toolchain: Mapping[str, str] | None = None,
    body_revisions: Sequence[tuple[str, str, str]] | None = None,
    device: str | None = None,
    kv_valid_length: int | None = None,
    autotune: bool = False,
    search_budget: tuple[int, int] | None = None,
    policy: Any = None,
) -> str:
    policy_data = (
        {
            "table_launch": getattr(policy, "table_launch", True),
            "allow_generic": getattr(policy, "allow_generic", True),
            "allow_tuned": getattr(policy, "allow_tuned", True),
            "numerical_policy": getattr(policy, "numerical_policy", None),
            "require_measured": getattr(policy, "require_measured", False),
            "autotuned_variants": getattr(policy, "autotuned_variants", ()),
        }
        if policy is not None
        else None
    )
    payload = {
        "plan": _plan_data(plan, body_revisions),
        "context": _context_data(context),
        "toolchain": dict(toolchain or {}) or _toolchain_versions(),
        "device": device,
        "kv_valid_length": kv_valid_length,
        "autotune": autotune,
        "search_budget": search_budget,
        "policy": policy_data,
        "backend": _backend_data(plan),
    }
    hasher = hashlib.sha256()
    _hash_value(hasher, payload)
    return hasher.hexdigest()


def _context_data(context: CaptureContext) -> dict[str, Any]:
    return {
        "mode": context.mode,
        "input_order": context.input_order,
        "input_specs": context.input_specs,
        "input_kinds": context.input_kinds,
        "parameter_names": context.parameter_names,
        "output_structure": context.output_structure,
        "output_count": context.output_count,
        "prepared_graph_hash": context.prepared_graph_hash,
        "hoisted_inputs": getattr(context, "hoisted_inputs", ()),
    }


def _plan_data(
    plan: KernelPlan | BodySelectionPlan,
    body_revisions: Sequence[tuple[str, str, str]] | None,
) -> dict[str, Any]:
    selection = plan.selection if isinstance(plan, KernelPlan) else plan
    graph = selection.graph
    if graph is None:
        raise ValueError("cannot key a plan without its source graph")
    return {
        "graph": graph,
        "target": selection.target,
        "target_options": getattr(selection, "target_options", None),
        "body_revisions": tuple(body_revisions or ())
        or tuple(
            (
                body.provider,
                body.evidence.revision,
                body.semantic.numerical_policy,
            )
            for body in (selected.body for selected in selection.selections)
        ),
    }


def _toolchain_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def _backend_data(plan: KernelPlan | BodySelectionPlan) -> Any:
    selection = plan.selection if isinstance(plan, KernelPlan) else plan
    return dict(backend_for_target(selection.target).cache_key_data(selection.target))


def _diagnostics(compiled: Any) -> Mapping[str, Any]:
    search = getattr(compiled, "search", None)
    report = getattr(search, "report", None)
    if callable(report):
        try:
            return report()
        except Exception:  # noqa: BLE001  # Preserve diagnostic/fallback boundary.
            return {}
    return {}


_EXCLUDED_GRAPH_FIELDS = frozenset(
    {"output_reconstruction", "output_tree_spec", "runtime_context", "source_nodes"}
)
_EXCLUDED_OP_FIELDS = frozenset({"source_location"})


def _hash_value(hasher: Any, value: Any) -> None:
    """Stream canonical tagged representation directly into ``hasher``."""
    if value is None:
        hasher.update(b"N;")
        return
    if isinstance(value, bool):
        hasher.update(b"B1;" if value else b"B0;")
        return
    if isinstance(value, int):
        hasher.update(f"I{value};".encode())
        return
    if isinstance(value, float):
        if value != value or abs(value) == float("inf"):  # noqa: PLR0124
            hasher.update(f"FS{value};".encode())
        else:
            hasher.update(f"F{value!r};".encode())
        return
    if isinstance(value, str):
        raw = value.encode("utf-8")
        hasher.update(f"S{len(raw)}:".encode())
        hasher.update(raw)
        hasher.update(b";")
        return
    if isinstance(value, ComputeGraph):
        hasher.update(b"G{")
        for f in fields(value):
            if f.name in _EXCLUDED_GRAPH_FIELDS:
                continue
            hasher.update(f.name.encode("utf-8"))
            hasher.update(b"=")
            _hash_value(hasher, getattr(value, f.name))
        hasher.update(b"}")
        return
    if is_dataclass(value) and not isinstance(value, type):
        excluded = _EXCLUDED_OP_FIELDS if isinstance(value, Op) else ()
        hasher.update(b"D")
        hasher.update(type(value).__qualname__.encode("utf-8"))
        hasher.update(b"{")
        for f in fields(value):
            if f.name in excluded:
                continue
            hasher.update(f.name.encode("utf-8"))
            hasher.update(b"=")
            _hash_value(hasher, getattr(value, f.name))
        hasher.update(b"}")
        return
    if isinstance(value, Mapping):
        hasher.update(b"M{")
        for key in sorted(value.keys(), key=repr):
            _hash_value(hasher, key)
            hasher.update(b":")
            _hash_value(hasher, value[key])
        hasher.update(b"}")
        return
    if isinstance(value, (set, frozenset)):
        hasher.update(b"E{")
        digests = []
        for item in value:
            sub = hashlib.sha256()
            _hash_value(sub, item)
            digests.append(sub.digest())
        for digest in sorted(digests):
            hasher.update(digest)
        hasher.update(b"}")
        return
    if isinstance(value, (tuple, list)):
        hasher.update(b"L[")
        for item in value:
            _hash_value(hasher, item)
        hasher.update(b"]")
        return
    if isinstance(value, torch.Tensor):
        hasher.update(
            f"T:{value.dtype}:{tuple(value.shape)}:{tuple(value.stride())}:{value.device};".encode()
        )
        return
    if isinstance(value, (type, Callable)):
        hasher.update(
            f"C:{type(value).__qualname__}:{getattr(value, '__module__', None)}:"
            f"{getattr(value, '__qualname__', None)};".encode()
        )
        return
    hasher.update(f"O:{type(value).__qualname__}:{value!r};".encode())
