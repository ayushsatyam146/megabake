"""Typed CUDA persistent-CTA execution schedule IR.

Replaces the old core ``execution.py`` hollow-core inversion and untyped
``dict[str, Any]`` ``phase_decisions`` / ``metadata`` bags with explicit,
frozen dataclasses owned strictly by the CUDA backend.

The CUDA scheduler builds a ``CudaExecutionPlan`` once, derives a core
``BarrierElisionSpec`` for ``safety.verify_barrier_elisions``, and hands the
verified frozen plan read-only to ``backends/cuda/codegen/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ....plan import SelectedBody
from ....safety import BarrierElisionSpec, SyncEdge


@dataclass(frozen=True)
class SiblingGroup:
    """Horizontal sibling phases sharing an activation / dispatch wave."""

    kind: str  # "warp_row" | "quack_gemm"
    leader_phase: int
    member_phases: tuple[int, ...]


@dataclass(frozen=True)
class CountedSyncPlan:
    """Fine-grained tile/head publish-wait counters for counted hand-offs."""

    publish_bases: Mapping[int, int] = field(default_factory=dict)
    head_publish_bases: Mapping[int, int] = field(default_factory=dict)
    sync_pair_overrides: Mapping[int, int] = field(default_factory=dict)
    wait_bases: Mapping[int, int] = field(default_factory=dict)
    wait_blocks: Mapping[int, int] = field(default_factory=dict)
    wait_counters: int = 0


@dataclass(frozen=True)
class TurnstileSyncPlan:
    """L0 cross-barrier atomic turnstile edges and cleared barrier positions."""

    edges: tuple[SyncEdge, ...] = ()
    signals: Mapping[int, int] = field(default_factory=dict)  # phase_pos -> ordinal
    waits: Mapping[int, int] = field(default_factory=dict)  # phase_idx -> ordinal
    cleared_barriers: frozenset[int] = frozenset()  # phase_pos
    pre_body_wait_phases: frozenset[int] = frozenset()  # phase_idx
    count: int = 0


@dataclass(frozen=True)
class GemmPhaseDecision:
    """Typed per-phase scheduling decision for a table-GEMM phase."""

    tile: tuple[int, int]
    splits: int
    bias: bool
    fused: bool
    paired: bool
    swap_ab: bool
    c_operand: int | None = None
    add_to_output: bool = False
    stream_k: bool = False
    stream_k_slices: int = 0
    hybrid_tail_spec: tuple[int, int, int, int] | None = None
    row_shape: tuple[int, int, int, bool] = (0, 0, 0, False)
    base_out_tiles: int = 0
    out_tiles: int = 0
    scratch_bytes: int = 0
    strided_ctas: bool | None = None
    segment_tiles: tuple[int, ...] = ()

    @property
    def hybrid_tail(self) -> bool:
        return self.hybrid_tail_spec is not None


@dataclass(frozen=True)
class WarpRowPhaseDecision:
    """Typed per-phase scheduling decision for a warp-row contraction phase."""

    free_attention_workers: int | None = None
    free_attn_producer_ctas: int | None = None
    free_attn_rotation: int | None = None
    epilogue_only_turnstile: bool = False
    split_k: int = 1


@dataclass(frozen=True)
class AttentionPhaseDecision:
    """Typed per-phase scheduling decision for a decode/prefill attention phase."""

    internal_turnstile: bool = False
    flash_choice: Any = None


@dataclass(frozen=True)
class CudaExecutionPlan:
    """Frozen, verified CUDA persistent-CTA execution plan.

    Produced once by ``planning.scheduler.plan_cuda_execution`` and consumed
    read-only by ``planning.costmodel`` and ``codegen.passes``.
    """

    selected: Mapping[str, SelectedBody]
    phase_units: Mapping[int, int]
    body_threads: int
    has_gemm: bool
    gemm_provider: str | None = None
    wr_turnstile_eligible: bool = False
    recompute_fence_indices: frozenset[int] = frozenset()
    norm_folds: Mapping[int, str] = field(default_factory=dict)
    folded_norm_phases: frozenset[int] = frozenset()
    argmax_folds: Mapping[int, int] = field(default_factory=dict)
    folded_argmax_phases: frozenset[int] = frozenset()
    sibling_groups: tuple[SiblingGroup, ...] = ()
    partitions: Mapping[int, tuple[int, int]] = field(default_factory=dict)
    strides: Mapping[int, int] = field(default_factory=dict)
    rotations: Mapping[int, int] = field(default_factory=dict)
    phase_workers: Mapping[int, int] = field(default_factory=dict)
    counted: CountedSyncPlan = field(default_factory=CountedSyncPlan)
    sync: TurnstileSyncPlan = field(default_factory=TurnstileSyncPlan)
    gemm_decisions: Mapping[int, GemmPhaseDecision] = field(default_factory=dict)
    warp_row_decisions: Mapping[int, WarpRowPhaseDecision] = field(default_factory=dict)
    attention_decisions: Mapping[int, AttentionPhaseDecision] = field(default_factory=dict)
    batchable_u1_phases: frozenset[int] = frozenset()

    def sibling_groups_of(self, kind: str) -> tuple[SiblingGroup, ...]:
        return tuple(g for g in self.sibling_groups if g.kind == kind)

    def sibling_leaders(self, kind: str) -> dict[int, tuple[int, ...]]:
        return {g.leader_phase: g.member_phases for g in self.sibling_groups if g.kind == kind}

    def sibling_followers(self, kind: str) -> dict[int, int]:
        return {
            member: g.leader_phase
            for g in self.sibling_groups
            if g.kind == kind
            for member in g.member_phases[1:]
        }

    def to_barrier_elision_spec(self) -> BarrierElisionSpec:
        """Convert CUDA's elided barriers into core's target-agnostic
        ``BarrierElisionSpec`` for ``safety.verify_barrier_elisions``."""
        leader_maps: dict[str, dict[int, tuple[int, ...]]] = {}
        for grp in self.sibling_groups:
            leader_maps.setdefault(grp.kind, {})[grp.leader_phase] = grp.member_phases
        return BarrierElisionSpec(
            cleared_barriers=self.sync.cleared_barriers,
            sync_edges=self.sync.edges,
            waiter_phases=frozenset(self.sync.waits),
            active_units=self.phase_units,
            selected=self.selected,
            sibling_leader_maps=tuple(leader_maps.values()),
        )


__all__ = [
    "AttentionPhaseDecision",
    "CountedSyncPlan",
    "CudaExecutionPlan",
    "GemmPhaseDecision",
    "SiblingGroup",
    "TurnstileSyncPlan",
    "WarpRowPhaseDecision",
]
