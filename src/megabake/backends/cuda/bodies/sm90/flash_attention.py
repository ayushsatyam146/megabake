"""Hopper (sm90a) FlashDecode attention provider and ``FlashDecodeAdapter``.

Serves one-token decode over a static KV cache in table launches via
``FlashDecodeSm90`` (supporting both the 8-warp transposed ``swap_qk`` path
and the WGMMA PackGQA split/unsplit path). Exposes:
- ``FlashAttentionBodyProvider`` (``provider_name = "flash_decode"``) with
  ``plan_body(...) -> BodyPlan`` as the single source of truth;
- ``FLASH_DECODE_ADAPTER`` implementing ``backends/cuda/interface.py:FlashDecodeAdapter``
  so ``planning/`` and ``codegen/`` never import ``bodies/sm90/*`` directly.
"""

from __future__ import annotations

import hashlib
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil
from typing import Any

from .....graph import Region
from .....ops.attention import (
    FLEX_NUMERICS,
    SDPA_NUMERICS,
    Attention,
    NumericalPolicy,
    absorbed_kv_scatters,
)
from ....interface import (
    BodyConfig,
    BodyPlan,
    CandidateSet,
    ParticipantContract,
    ProviderRejection,
    ScratchContract,
    SelectionPolicy,
    SyncContract,
)
from ...config import flash_decode_enabled, flash_tile_n_override
from ...interface import FlashDecodeAdapter, TargetFacts
from ...runtime.primitives import (
    PERSISTENT_MAX_FLAGS as FLASH_MAX_FLAGS,
)
from ...runtime.primitives import (
    PERSISTENT_MAX_MBARRIERS as FLASH_MAX_MBARRIERS,
)
from ...runtime.primitives import (
    format_jit_body,
)
from ..attention.common import (
    ATTENTION_STAGING_SYMBOL,
    AttentionProviderBase,
    GeneratedAttentionBody,
    UnsupportedAttentionBody,
    _attention_sequence_length,
    attention_bindings,
    decode_window,
    planning_kv_length,
)
from ..attention.decode import (
    _DecodeScratch,
    _split_length_preamble,
    _write_position_preamble,
)
from ..attention.prologues import _PrologueEmitter, prologue_staging
from ..attention.rope_prepass import emit_vectorized_norm_rope_prepass
from ..vector_emit import smem_vec_tensor
from ..writer import CodeWriter
from .flash_plan import split_decode_plan, swap_qk_smem_layout

FLASH_THREADS = 256
FLASH_BODY_NAME = "attention_flash_decode"
FLASH_HEAD_DIMS = (64, 128, 256)
FLASH_MAX_TILE_N = 208
FLASH_MIN_TILE_N = 64
FLASH_STAGE_COUNTS = (2, 3, 4, 5)

FLASH_NUMERICS: frozenset[NumericalPolicy] = frozenset({SDPA_NUMERICS, FLEX_NUMERICS})


def _use_swap_qk(
    group_size: int,
    head_dim: int,
    chosen: Any,
    *,
    allow_split: bool = True,
) -> bool:
    forced_tn = flash_tile_n_override()
    if not allow_split or (forced_tn != 0 and forced_tn % 64 != 0):
        return False
    enabled = bool(getattr(chosen, "swap_qk", True)) if chosen is not None else True
    return bool(enabled and group_size <= 8 and head_dim in FLASH_HEAD_DIMS)


def flash_numerics_rejection(numerics: NumericalPolicy) -> str | None:
    """Why ``FlashDecodeSm90``'s rounding cannot stand in for ``numerics``, or None."""
    if numerics in FLASH_NUMERICS:
        return None
    return (
        "FlashAttention decode serves PyTorch SDPA's and flex_attention's numerics only "
        f"(captured: scores {numerics.score_dtype}, statistics {numerics.statistics_dtype}, "
        f"probabilities {numerics.probability_dtype}, accumulator {numerics.accumulator_dtype})"
    )


def flash_tile_n(lent_bytes: int, head_dim: int) -> int:
    """Keys per K/V stage: multiple of 16 fitting two K and two V stages in ``lent_bytes``."""
    tile = min(FLASH_MAX_TILE_N, lent_bytes // (4 * head_dim * 2)) // 16 * 16
    forced = flash_tile_n_override()
    if forced:
        tile = min(tile, forced)
    return tile if tile >= FLASH_MIN_TILE_N else 0


def stage_depth_seconds(tree: Any, num_stages: int) -> float:
    return max(0, num_stages - 2) * tree.body("flash_decode").get("stage_s", 0.0)


def flash_decode_knobs(
    lent_bytes: int,
    spec: Mapping[str, Any],
    workers: int,
    tree: Any | None = None,
    *,
    flash_choice: Any = None,
) -> tuple[int, int]:
    """Return ``(tile_n, num_stages)`` for ``FlashDecodeSm90``."""
    head_dim = int(spec["head_dim"])
    default = flash_tile_n(lent_bytes, head_dim)
    if flash_tile_n_override():
        return default, 2
    if flash_choice is not None and flash_choice.use_flash:
        stages = (
            int(flash_choice.num_stages) if flash_choice.num_stages in FLASH_STAGE_COUNTS else 2
        )
        max_for_stages = min(FLASH_MAX_TILE_N, lent_bytes // (2 * stages * head_dim * 2)) // 16 * 16
        if max_for_stages >= FLASH_MIN_TILE_N:
            wanted_tile = int(flash_choice.tile_n) if flash_choice.tile_n else max_for_stages
            tile = min(max_for_stages, wanted_tile) // 16 * 16
            if tile >= FLASH_MIN_TILE_N:
                return tile, stages
    if default < FLASH_MIN_TILE_N or tree is None or workers < 1:
        return default, 2

    batch = int(spec["batch"])
    kv_heads = int(spec["kv_heads"])
    if workers > 0 and batch * kv_heads < workers and default >= 64:
        return 64, 2
    query_heads = int(spec["query_heads"])
    keys = int(spec["capacity"])
    rows = batch * kv_heads
    group = max(1, query_heads // kv_heads)
    if rows < 1 or keys < 1:
        return default, 2

    def widest(stages: int) -> int:
        tile = min(FLASH_MAX_TILE_N, lent_bytes // (2 * stages * head_dim * 2)) // 16 * 16
        return tile if tile >= FLASH_MIN_TILE_N else 0

    from .....search import Candidate, ShapeClass, join
    from ...planning.costmodel import Interval, Work, interval_time

    fixed = tree.body("attention_decode").get("item_fixed_s", 0.0)
    latency = tree.mechanism().latency_s
    item_bytes = float(keys * head_dim * 2 * 2)
    item_flops = float(4 * group * head_dim * keys)

    def seconds(tile: int, stages: int) -> float:
        fill = ceil(keys / tile) * latency
        depth = stage_depth_seconds(tree, stages)
        work = Work(
            name="flash_decode",
            items=rows,
            item_bytes=item_bytes,
            item_flops=item_flops,
            item_fixed_s=fixed + fill + depth,
            dtype="bfloat16",
        )
        return interval_time(Interval((work,), workers, "grid"), tree).total_s

    options: list[tuple[int, int]] = [(default, 2)]
    seen = set(options)
    for stages in FLASH_STAGE_COUNTS:
        widest_tile = widest(stages)
        for tile in range(widest_tile, FLASH_MIN_TILE_N - 1, -16):
            option = (tile, stages)
            if option not in seen:
                seen.add(option)
                options.append(option)
    joined = join(
        (
            ShapeClass(
                "flash_decode",
                1,
                tuple(Candidate(option, seconds(*option)) for option in options),
            ),
        )
    )
    return joined.choices["flash_decode"] if joined is not None else (default, 2)


def _kv_contiguous(load: Any, kv_heads: int, kv_length: int | None, head_dim: int) -> bool:
    if kv_length is None or len(load.axes) != 4 or load.axes[2] != "k" or load.strides is None:
        return False
    return tuple(load.strides) == (
        kv_heads * kv_length * head_dim,
        kv_length * head_dim,
        head_dim,
        1,
    )


def _output_row_major(program: Any, attention: Attention) -> bool:
    grouping = attention.grouping
    shape, strides = tuple(program.store.shape), tuple(program.store.strides or ())
    if len(shape) == 4 and len(strides) == 4:
        return (strides[0], strides[1], strides[3]) == (
            grouping.query_heads * grouping.head_dim,
            grouping.head_dim,
            1,
        )
    if len(shape) == 3 and len(strides) == 3:
        return (strides[0], strides[2]) == (grouping.head_dim, 1)
    return False


def _flash_rejection(program: Any, attention: Attention, policy: SelectionPolicy) -> str | None:
    grouping = attention.grouping
    loads = {load.id: load for load in program.loads}
    loads.update(
        {load_id: prologue.operand for load_id, prologue in attention.prologues.items()}
    )
    if not policy.table_launch:
        return "FlashAttention decode runs in the table launch only"
    numerics = flash_numerics_rejection(attention.numerics)
    if numerics is not None:
        return numerics
    if program.store.dtype != "torch.bfloat16" or any(
        loads[load_id].dtype != "torch.bfloat16"
        for load_id in ("attention:q", "attention:k", "attention:v")
    ):
        return "FlashAttention decode is built for BF16"
    if _attention_sequence_length(attention.q) != 1 or "attention:valid_length" not in loads:
        return "FlashAttention decode serves one-token decode over a valid length"
    if attention.mask.kind not in {"none", "stateful_causal"}:
        return "FlashAttention decode masks by the valid length only"
    if decode_window(attention):
        return "FlashAttention decode has no sliding window"
    if attention.score_mod_expr is not None or attention.mask_mod_expr is not None:
        return "FlashAttention decode applies no flex score_mod or mask_mod"
    if attention.outputs != (program.store.value_id,):
        return "FlashAttention decode stores the attention output only"
    if grouping.head_dim not in FLASH_HEAD_DIMS:
        return f"FlashAttention decode is built for head_dim {FLASH_HEAD_DIMS}"
    swap_qk_allowed = grouping.group_size <= 8
    if grouping.head_dim == 256 and not swap_qk_allowed:
        return "FlashAttention decode head_dim=256 requires swap_qk (group_size <= 8)"
    if 64 % grouping.group_size and not swap_qk_allowed:
        return "PackGQA needs a KV head's query heads in one 64-row tile"
    if not isinstance(attention.scale, (int, float)):
        return "attention scale must be static"
    kv_length = _attention_sequence_length(loads["attention:k"])
    for load_id in ("attention:k", "attention:v"):
        if not _kv_contiguous(loads[load_id], grouping.kv_heads, kv_length, grouping.head_dim):
            return (
                "FlashAttention decode reads a contiguous (batch, kv_heads, keys, head_dim) cache"
            )
    if not _output_row_major(program, attention):
        return "FlashAttention decode stores (batch, query_heads, head_dim) row-major output"
    scatters = absorbed_kv_scatters(program)
    if scatters:
        if not {"attention:new_k", "attention:new_v"} <= set(scatters):
            return "absorbed K/V scatters lack their new rows"
        k, v = scatters["attention:new_k"], scatters["attention:new_v"]
        if (k.index_load_id, k.index_offset) != (v.index_load_id, v.index_offset):
            return "absorbed K and V scatters write different slots"
    return None


def flash_scratch_bytes(group_size: int, head_dim: int, *, swap_qk: bool = False) -> int:
    """Shared scratch of the flash decode body: pre-pass ``_DecodeScratch`` plus
    ``FlashDecodeSm90``'s Q/O tiles and pipeline barriers."""
    staging = -(-_DecodeScratch(FLASH_THREADS // 32, group_size, head_dim).bytes() // 16) * 16
    if swap_qk:
        flash = 1023 + swap_qk_smem_layout(head_dim, group_size)["total_bytes"]
    else:
        tile = 64 * head_dim * 2
        flash = 1023 + 2 * tile + 8 * (2 + 4 * max(FLASH_STAGE_COUNTS))
    return staging + flash


# --------------------------------------------------------------------------
# FlashDecodeAdapter implementation (decouples planning/codegen from bodies/sm90/)


class _Sm90FlashDecodeAdapter:
    """Concrete ``FlashDecodeAdapter`` for SM90 Hopper FlashDecode."""

    provider_name: str = "flash_decode"
    max_mbarriers: int = FLASH_MAX_MBARRIERS
    max_flags: int = FLASH_MAX_FLAGS
    staging_symbol: str = ATTENTION_STAGING_SYMBOL

    def knobs(
        self,
        staging_bytes: int,
        spec: Mapping[str, Any],
        workers: int,
        tree: Any = None,
        *,
        flash_choice: Any = None,
    ) -> tuple[int, int]:
        return flash_decode_knobs(
            staging_bytes, spec, workers, tree=tree, flash_choice=flash_choice
        )

    def split_decode_plan(
        self,
        batch: int,
        kv_heads: int,
        capacity: int,
        workers: int,
        *,
        flash_choice: Any = None,
    ) -> Mapping[str, Any]:
        return split_decode_plan(
            batch, kv_heads, capacity, workers, flash_choice=flash_choice
        )

    def flash_import_spec(self) -> str:
        return "from megabake.backends.cuda.bodies.sm90.flash_decode import FlashDecodeSm90\n"

    def flash_definition(
        self,
        symbol: str,
        spec: Mapping[str, Any],
        *,
        tile_n: int,
        num_stages: int,
        swap_qk: bool = False,
        mbar_offset: int | None = None,
        flag_offset: int | None = None,
    ) -> str:
        arguments = ", ".join(f"{key}={value!r}" for key, value in spec.items())
        mbar_extra = (
            f", mbar_offset={mbar_offset}, flag_offset={flag_offset}"
            if mbar_offset is not None and flag_offset is not None
            else ""
        )
        return (
            f"{symbol} = FlashDecodeSm90({arguments}, tile_n={tile_n}, "
            f"num_stages={num_stages}"
            + (", swap_qk=True" if swap_qk else "")
            + f"{mbar_extra})"
        )


FLASH_DECODE_ADAPTER: FlashDecodeAdapter = _Sm90FlashDecodeAdapter()


# --------------------------------------------------------------------------
# Single-source-of-truth FlashDecodePlan (shared by plan_body and emit)


@dataclass(frozen=True)
class FlashDecodePlan:
    """Canonical geometry, split mode, and scratch layout for FlashDecode."""

    batch: int
    query_heads: int
    kv_heads: int
    group: int
    head_dim: int
    kv_length: int
    items: int
    split_info: Mapping[str, int]
    use_split: bool
    zero_permit_uniform: bool
    num_tasks: int
    dp_items: int
    num_merges: int
    partial_slots: int
    s_uniform: int
    use_swap_qk: bool
    direct_smem: bool
    internal_ts: bool
    q_bytes: int
    part_o_bytes: int
    part_lse_bytes: int
    phase_floats: int
    phase_counters: int
    scratch_bytes: int


def plan_flash_decode_body(
    program: Any,
    config: BodyConfig,
    workers: int,
    *,
    publish_heads: bool = False,
    hoist_descriptors: bool = True,
    turnstile_wait: bool = False,
    flash_choice: Any = None,
) -> BodyPlan:
    """Compute the single-source-of-truth ``BodyPlan`` for ``FlashAttentionBodyProvider``."""
    attention = config.semantic.semantics
    assert isinstance(attention, Attention)
    grouping = attention.grouping
    batch, query_heads, kv_heads = grouping.batch, grouping.query_heads, grouping.kv_heads
    group, head_dim = grouping.group_size, grouping.head_dim
    kv_length = _attention_sequence_length(
        next(load for load in program.loads if load.id == "attention:k")
    )
    assert isinstance(kv_length, int)
    threads = config.participants.participating_threads
    if threads != FLASH_THREADS:
        raise UnsupportedAttentionBody("the flash decode body runs on exactly two warpgroups")

    items = batch * kv_heads
    split_info = split_decode_plan(
        batch, kv_heads, kv_length, workers, publish_heads=publish_heads, flash_choice=flash_choice
    )
    use_split = split_info["mode"] > 0
    zero_permit_uniform = split_info["mode"] == 1
    num_tasks = split_info["num_tasks"]
    dp_items = split_info["dp_items"]
    num_merges = split_info["num_merges"]
    partial_slots = split_info["partial_slots"]
    s_uniform = split_info["q_lo"]
    use_swap_qk = _use_swap_qk(
        group, head_dim, flash_choice, allow_split=(not use_split or zero_permit_uniform)
    )
    direct_smem = use_swap_qk and num_tasks <= workers

    if zero_permit_uniform:
        q_bytes = (num_tasks * group * head_dim * 2 + 127) // 128 * 128
    else:
        q_bytes = (batch * query_heads * head_dim * 2 + 127) // 128 * 128
    part_o_elem_bytes = 4 if use_swap_qk else 2
    part_o_bytes = (
        (partial_slots * group * head_dim * part_o_elem_bytes + 127) // 128 * 128
        if use_split
        else 0
    )
    part_lse_bytes = (
        ((partial_slots + (items if dp_items > 0 else 0)) * group * 4 + 127) // 128 * 128
        if use_split
        else 0
    )
    inline_desc_bytes = 0 if hoist_descriptors else (128 + workers * 256)
    phase_floats = (128 + q_bytes + part_o_bytes + part_lse_bytes + inline_desc_bytes) // 4
    phase_counters = (num_merges if zero_permit_uniform else 2 * num_merges) if use_split else 0
    internal_ts = bool(turnstile_wait and use_swap_qk)
    scratch_bytes = flash_scratch_bytes(group, head_dim, swap_qk=use_swap_qk)

    details = FlashDecodePlan(
        batch=batch,
        query_heads=query_heads,
        kv_heads=kv_heads,
        group=group,
        head_dim=head_dim,
        kv_length=kv_length,
        items=items,
        split_info=split_info,
        use_split=use_split,
        zero_permit_uniform=zero_permit_uniform,
        num_tasks=num_tasks,
        dp_items=dp_items,
        num_merges=num_merges,
        partial_slots=partial_slots,
        s_uniform=s_uniform,
        use_swap_qk=use_swap_qk,
        direct_smem=direct_smem,
        internal_ts=internal_ts,
        q_bytes=q_bytes,
        part_o_bytes=part_o_bytes,
        part_lse_bytes=part_lse_bytes,
        phase_floats=phase_floats,
        phase_counters=phase_counters,
        scratch_bytes=scratch_bytes,
    )
    return BodyPlan(
        tile_count=num_tasks,
        threads_per_worker=FLASH_THREADS,
        scratch_bytes=scratch_bytes,
        work_step=1,
        details=details,
    )


# --------------------------------------------------------------------------
# Provider


class FlashAttentionBodyProvider(AttentionProviderBase):
    """One-token decode attention on Hopper's ``FlashDecodeSm90`` kernel."""

    provider_name = "flash_decode"
    staged_rows = True
    supported_architectures = frozenset({"sm90a"})
    require_wgmma = True

    def flash_adapter(self) -> FlashDecodeAdapter:
        return FLASH_DECODE_ADAPTER

    def decode_item_extra_s(self, config: BodyConfig, tree: Any) -> float:
        return stage_depth_seconds(tree, 2)

    def get_candidates(
        self, region: Region, target: TargetFacts, policy: SelectionPolicy
    ) -> CandidateSet:
        def reject(reason: str) -> CandidateSet:
            return CandidateSet((), (ProviderRejection(self.provider_name, reason),))

        if not flash_decode_enabled():
            return reject("MEGABAKE_FLASH_DECODE=0")
        base = super().get_candidates(region, target, policy)
        if not base.configurations:
            return base
        program = region.tensor_programs[0]
        attention = region.semantics
        assert isinstance(attention, Attention)
        reason = _flash_rejection(program, attention, policy)
        if reason is not None:
            return reject(reason)
        loads_by_id = {load.id: load for load in program.loads}
        loads_by_id.update(
            {load_id: prologue.operand for load_id, prologue in attention.prologues.items()}
        )
        kv_length = _attention_sequence_length(loads_by_id["attention:k"])
        grouping = attention.grouping
        forced_flash = bool(flash_tile_n_override())
        chosen = None
        if (
            kv_length is not None
            and not forced_flash
            and getattr(policy, "target_options", None) is not None
            and hasattr(policy.target_options, "flash_choice_for")
        ):
            chosen = policy.target_options.flash_choice_for(
                grouping.batch,
                grouping.query_heads,
                grouping.kv_heads,
                grouping.head_dim,
                kv_length,
            )
        if chosen is not None:
            if not chosen.use_flash:
                return reject("planner selected attention_stateful_decode_rows")
            if kv_length is not None and kv_length < FLASH_MIN_TILE_N:
                return reject(
                    f"short context ({kv_length} < {FLASH_MIN_TILE_N}) uses attention_stateful_decode_rows"
                )
        elif not forced_flash:
            effective_kv = (
                planning_kv_length(kv_length, policy.kv_valid_length)
                if kv_length is not None and policy.kv_valid_length is not None
                else kv_length
            )
            if effective_kv is not None and effective_kv < FLASH_MIN_TILE_N:
                return reject(
                    f"short context ({effective_kv} < {FLASH_MIN_TILE_N}) uses attention_stateful_decode_rows"
                )
        config = base.configurations[0]
        use_swap_qk_cfg = _use_swap_qk(
            grouping.group_size,
            grouping.head_dim,
            chosen,
            allow_split=(chosen is None or chosen.split_mode in (0, 1)),
        )
        scratch_bytes = flash_scratch_bytes(
            grouping.group_size, grouping.head_dim, swap_qk=use_swap_qk_cfg
        )
        return CandidateSet(
            (
                replace(
                    config,
                    name=FLASH_BODY_NAME,
                    sync=(
                        SyncContract(
                            publish_block_elements=grouping.group_size * grouping.head_dim
                        )
                        if grouping.batch == 1
                        else SyncContract()
                    ),
                    tiles=replace(
                        config.tiles,
                        work_partition="one (batch, KV head) item per CTA, all keys",
                        accelerator_op_family="wgmma",
                    ),
                    participants=ParticipantContract(
                        participating_threads=FLASH_THREADS,
                        waiting_threads=0,
                        participant_roles=(
                            "FlashAttention MMA warpgroup: WGMMA, online softmax, O store",
                        )
                        * 4
                        + ("FlashAttention producer warpgroup: Q cp.async, K/V TMA",) * 4,
                        private_state_per_thread=config.participants.private_state_per_thread,
                    ),
                    scratch=ScratchContract(
                        owner="cta",
                        size_bytes=scratch_bytes,
                        alignment_bytes=16,
                        memory_space="smem",
                    ),
                    evidence=replace(
                        config.evidence,
                        measured=False,
                        source="FlashDecodeSm90 CuTe-DSL Hopper decode body (bodies/sm90/flash_decode.py)",
                        revision="flash_decode_v2",
                        resources={
                            **config.evidence.resources,
                            "threads": FLASH_THREADS,
                            "shared_bytes": scratch_bytes,
                        },
                    ),
                    selection_priority=-1,
                ),
            ),
            (),
        )

    def widen(self, program: Any, config: BodyConfig, threads: int) -> BodyConfig:
        # Exactly two warpgroups (256 threads).
        return config

    def plan_body(
        self,
        program: Any,
        config: BodyConfig,
        *,
        workers: int | None = None,
        publish_heads: bool = False,
        hoist_descriptors: bool = True,
        turnstile_wait: bool = False,
        flash_choice: Any = None,
        **options: Any,
    ) -> BodyPlan:
        if workers is None:
            raise UnsupportedAttentionBody("the flash decode body runs in the table launch only")
        return plan_flash_decode_body(
            program,
            config,
            workers,
            publish_heads=publish_heads,
            hoist_descriptors=hoist_descriptors,
            turnstile_wait=turnstile_wait,
            flash_choice=flash_choice,
        )

    def emit(
        self,
        program: Any,
        config: BodyConfig,
        *,
        workers: int | None = None,
        publish_heads: bool = False,
        hoist_descriptors: bool = True,
        turnstile_wait: bool = False,
        flash_choice: Any = None,
        **options: Any,
    ) -> GeneratedAttentionBody:
        if workers is None:
            raise UnsupportedAttentionBody("the flash decode body runs in the table launch only")
        planned = self.plan_body(
            program,
            config,
            workers=workers,
            publish_heads=publish_heads,
            hoist_descriptors=hoist_descriptors,
            turnstile_wait=turnstile_wait,
            flash_choice=flash_choice,
        )
        return emit_flash_decode_body(
            program,
            config,
            workers,
            publish_heads=publish_heads,
            hoist_descriptors=hoist_descriptors,
            turnstile_wait=turnstile_wait,
            flash_choice=flash_choice,
            body_plan=planned,
        )


# --------------------------------------------------------------------------
# Prepass & dispatch emitters


def _flat_value(
    prologue: Any, program: Any, name: str, head: str, indent: str
) -> tuple[str, str] | None:
    if any(stage.program.reduction_axes for stage in prologue.stages):
        return None
    emitter = _PrologueEmitter(prologue, program, name)
    lines: list[str] = []
    last = len(prologue.stages) - 1
    stage = prologue.stages[last].program
    coordinates = emitter.operand("b", head, "d", lines, indent)
    value = emitter.evaluate(
        last, stage.combine, coordinates, None, lines, indent, stage.store.dtype
    )
    return "".join(lines), value


def flash_symbol(spec: Mapping[str, Any]) -> str:
    digest = hashlib.sha1(repr(sorted(spec.items())).encode()).hexdigest()[:10]
    return f"_flash_decode_{digest}"


def _split_kv_write_owner_lines(symbol: str, s_uniform: int, indent: str = "        ") -> str:
    return (
        f"{indent}_tn = cutlass.Int32({symbol}.tile_n)\n"
        f"{indent}_nb = (keys + _tn - cutlass.Int32(1)) // _tn\n"
        f"{indent}_as = cutlass.min(cutlass.Int32({s_uniform}), cutlass.max(cutlass.Int32(1), _nb))\n"
        f"{indent}_wkv = cutlass.Int32(0)\n"
        f"{indent}if split_idx < _as:\n"
        f"{indent}    _bb = _nb // _as\n"
        f"{indent}    _rb = _nb - _bb * _as\n"
        f"{indent}    _nmin = split_idx * _bb + cutlass.min(split_idx, _rb)\n"
        f"{indent}    _nmax = _nmin + _bb + (cutlass.Int32(1) if split_idx < _rb else cutlass.Int32(0))\n"
        f"{indent}    if write_pos >= _nmin * _tn and write_pos < _nmax * _tn:\n"
        f"{indent}        _wkv = cutlass.Int32(1)\n"
        f"{indent}if split_idx == cutlass.Int32(0) and (write_pos < cutlass.Int32(0) or write_pos >= _nb * _tn):\n"
        f"{indent}    _wkv = cutlass.Int32(1)\n"
    )


def _emit_flash_prepass(
    *,
    program: Any,
    prologues: Any,
    symbol: str,
    batch: int,
    query_heads: int,
    kv_heads: int,
    group: int,
    head_dim: int,
    items: int,
    num_tasks: int,
    workers: int,
    warps: int,
    layout: _DecodeScratch,
    s_uniform: int,
    zero_permit_uniform: bool,
    k_index: int,
    v_index: int,
    new_v_index: int | None,
    scatters: Any,
    flat_q: tuple[str, str] | None,
    flat_k: tuple[str, str] | None,
    q_staging_prefix: str,
    q_direct_lines: str,
    q_targets: list[Any],
    k_targets: list[Any],
    staging: str,
    write_rows: str,
) -> str:
    """Emit the global-buffer Q/K/V prepass for standard or uniform Split-KV FlashDecode."""
    w = CodeWriter(initial_level=1)
    if not zero_permit_uniform:
        if flat_q is not None and (not scatters or flat_k is not None):
            if items <= workers and group * head_dim == FLASH_THREADS:
                with w.block(f"if block < {items}:"):
                    w.line(f"b = block // {kv_heads}")
                    w.line(f"kv_head = block % {kv_heads}")
                    w.line(f"head = kv_head * {group} + thread // {head_dim}")
                    w.line(f"d = thread % {head_dim}")
                    w.raw_dedented(flat_q[0])
                    w.line(f"query_rows[b, head, d] = ({flat_q[1]}).to(cutlass.BFloat16)")
                    if scatters:
                        assert flat_k is not None
                        with w.block(f"if thread < {head_dim}:"):
                            w.line("d = thread")
                            w.raw_dedented(flat_k[0])
                            w.line(
                                f"tensor_bindings[{k_index}][b, kv_head, write_pos, d] = "
                                f"({flat_k[1]}).to(cutlass.BFloat16)"
                            )
                            w.line(
                                f"tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
                                f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]"
                            )
            else:
                local = f"((cutlass.Int32({items}) - block + workers - 1) // workers)"
                with w.block(
                    f"for e in cutlass.range(thread, {local} * {group * head_dim}, {FLASH_THREADS}, unroll=1):"
                ):
                    w.line(f"item = block + e // {group * head_dim} * workers")
                    w.line(f"b = item // {kv_heads}")
                    w.line(f"head = item % {kv_heads} * {group} + e // {head_dim} % {group}")
                    w.line(f"d = e % {head_dim}")
                    w.raw_dedented(flat_q[0])
                    w.line(f"query_rows[b, head, d] = ({flat_q[1]}).to(cutlass.BFloat16)")
                if scatters:
                    assert flat_k is not None
                    with w.block(
                        f"for e in cutlass.range(thread, {local} * {head_dim}, {FLASH_THREADS}, unroll=1):"
                    ):
                        w.line(f"item = block + e // {head_dim} * workers")
                        w.line(f"b = item // {kv_heads}")
                        w.line(f"kv_head = item % {kv_heads}")
                        w.line(f"d = e % {head_dim}")
                        w.raw_dedented(flat_k[0])
                        w.line(
                            f"tensor_bindings[{k_index}][b, kv_head, write_pos, d] = "
                            f"({flat_k[1]}).to(cutlass.BFloat16)"
                        )
                        w.line(
                            f"tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
                            f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]"
                        )
        else:
            with w.block(f"for item in cutlass.range(block, {items}, workers, unroll=1):"):
                w.line(f"b = item // {kv_heads}")
                w.line(f"kv_head = item % {kv_heads}")
                w.line(f"head_base = kv_head * {group}")
                w.raw_dedented(staging)
                w.line("cute.arch.sync_threads()")
                with w.block(f"for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}):"):
                    w.line(
                        f"query_rows[b, head_base + e // {head_dim}, e % {head_dim}] = "
                        f"scratch[{layout.query_rows} + e].to(cutlass.BFloat16)"
                    )
                w.raw_dedented(write_rows)
                w.line("cute.arch.sync_threads()")
        return emit_vectorized_norm_rope_prepass(
            prologues,
            program,
            batch,
            query_heads,
            kv_heads,
            group,
            head_dim,
            items,
            k_index,
            v_index,
            new_v_index,
            scatters,
            w.render(),
        )

    owner_lines = _split_kv_write_owner_lines(symbol, s_uniform, "") if scatters else ""
    if flat_q is not None and (not scatters or flat_k is not None):
        if num_tasks <= workers and group * head_dim == FLASH_THREADS:
            with w.block(f"if block < {num_tasks}:"):
                w.line(f"item = block // {s_uniform}")
                w.line(f"split_idx = block % {s_uniform}")
                w.line(f"b = item // {kv_heads}")
                w.line(f"kv_head = item % {kv_heads}")
                w.line(f"g_q_idx = thread // {head_dim}")
                w.line(f"head = kv_head * {group} + g_q_idx")
                w.line(f"d = thread % {head_dim}")
                w.raw_dedented(flat_q[0])
                w.line(f"query_rows[block, g_q_idx, d] = ({flat_q[1]}).to(cutlass.BFloat16)")
                if scatters:
                    assert flat_k is not None
                    w.raw_dedented(owner_lines)
                    with w.block(f"if _wkv != cutlass.Int32(0) and thread < {head_dim}:"):
                        w.line("d = thread")
                        w.raw_dedented(flat_k[0])
                        w.line(
                            f"tensor_bindings[{k_index}][b, kv_head, write_pos, d] = "
                            f"({flat_k[1]}).to(cutlass.BFloat16)"
                        )
                        w.line(
                            f"tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
                            f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]"
                        )
                    with w.block("if _wkv != cutlass.Int32(0):"):
                        w.line('cute.arch.fence_proxy("async.global")')
            return w.render()

        with w.block(f"for _task in cutlass.range(block, {num_tasks}, workers, unroll=1):"):
            w.line(f"item = _task // {s_uniform}")
            w.line(f"split_idx = _task % {s_uniform}")
            w.line(f"b = item // {kv_heads}")
            w.line(f"kv_head = item % {kv_heads}")
            with w.block(
                f"for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}, unroll=1):"
            ):
                w.line(f"g_q_idx = e // {head_dim}")
                w.line(f"head = kv_head * {group} + g_q_idx")
                w.line(f"d = e % {head_dim}")
                w.raw_dedented(flat_q[0])
                w.line(f"query_rows[_task, g_q_idx, d] = ({flat_q[1]}).to(cutlass.BFloat16)")
            if scatters:
                assert flat_k is not None
                w.raw_dedented(owner_lines)
                with w.block("if _wkv != cutlass.Int32(0):"):
                    with w.block(
                        f"for d in cutlass.range(thread, {head_dim}, {FLASH_THREADS}, unroll=1):"
                    ):
                        w.raw_dedented(flat_k[0])
                        w.line(
                            f"tensor_bindings[{k_index}][b, kv_head, write_pos, d] = "
                            f"({flat_k[1]}).to(cutlass.BFloat16)"
                        )
                        w.line(
                            f"tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
                            f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]"
                        )
                    w.line('cute.arch.fence_proxy("async.global")')
        return w.render()

    q_staging_256 = q_staging_prefix + q_direct_lines.format(threads=FLASH_THREADS)
    if q_targets:
        q_staging_256 += prologue_staging(
            q_targets, program, batch, head_dim, FLASH_THREADS, warps, layout.values
        )
    k_staging_256 = (
        prologue_staging(k_targets, program, batch, head_dim, FLASH_THREADS, warps, layout.values)
        if k_targets
        else ""
    )
    with w.block(f"for _task in cutlass.range(block, {num_tasks}, workers, unroll=1):"):
        w.line(f"item = _task // {s_uniform}")
        w.line(f"split_idx = _task % {s_uniform}")
        w.line(f"b = item // {kv_heads}")
        w.line(f"kv_head = item % {kv_heads}")
        w.line(f"head_base = kv_head * {group}")
        w.raw_dedented(q_staging_256)
        w.line("cute.arch.sync_threads()")
        with w.block(f"for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}):"):
            w.line(
                f"query_rows[_task, e // {head_dim}, e % {head_dim}] = "
                f"scratch[{layout.query_rows} + e].to(cutlass.BFloat16)"
            )
        w.line("cute.arch.sync_threads()")
        if scatters:
            w.raw_dedented(owner_lines)
            with w.block("if _wkv != cutlass.Int32(0):"):
                w.raw_dedented(k_staging_256)
                w.line("cute.arch.sync_threads()")
                w.raw_dedented(write_rows)
                w.line("cute.arch.sync_threads()")
                w.line('cute.arch.fence_proxy("async.global")')
    return w.render()


def _emit_swap_qk_overlap_body(
    *,
    program: Any,
    prologues: Any,
    symbol: str,
    batch: int,
    query_heads: int,
    kv_heads: int,
    group: int,
    head_dim: int,
    items: int,
    num_tasks: int,
    warps: int,
    layout: _DecodeScratch,
    staging_floats: int,
    eff_s: int,
    direct_smem: bool,
    hoist_descriptors: bool,
    internal_ts: bool,
    k_index: int,
    v_index: int,
    new_v_index: int | None,
    output_index: int,
    scatters: Any,
    flat_q: tuple[str, str] | None,
    flat_k: tuple[str, str] | None,
    q_staging_prefix: str,
    q_direct_lines: str,
    q_targets: list[Any],
    k_targets: list[Any],
    written_key: str,
    prepass: str,
    inline_desc_setup: str,
    desc_arg: str,
    shared_desc_arg: str,
    pub_arg: str,
    q_bytes: int,
    part_o_bytes: int,
) -> str:
    """Emit the 8-warp ``swap_qk`` prepass + overlap + ``run_swap_qk`` dispatch body."""
    sq_lay = swap_qk_smem_layout(head_dim, group)
    tk_off = sq_lay["tk_off"]
    tv_off = sq_lay["tv_off"]

    def _split_scatter_cond(s_var: str) -> str:
        if eff_s <= 1:
            return "True"
        return (
            f"((_fast_overlap and ({s_var}) == cutlass.Int32(0)) or "
            f"((not _fast_overlap) and (("
            f"({s_var}) < _w_as and "
            f"(({s_var}) * _w_bb + cutlass.min(({s_var}), _w_rb)) <= _w_blk and "
            f"_w_blk < (({s_var}) * _w_bb + cutlass.min(({s_var}), _w_rb) + _w_bb + (cutlass.Int32(1) if ({s_var}) < _w_rb else cutlass.Int32(0)))"
            f") or (({s_var}) == cutlass.Int32(0) and _w_blk >= _w_nb))))"
        )

    scatter_owner_setup = (
        f"        _w_tn = cutlass.Int32({symbol}.tile_n)\n"
        "        _w_nb = (keys + _w_tn - cutlass.Int32(1)) // _w_tn\n"
        f"        _w_as = cutlass.min(cutlass.Int32({eff_s}), cutlass.max(cutlass.Int32(1), _w_nb))\n"
        "        _w_bb = _w_nb // _w_as\n"
        "        _w_rb = _w_nb - _w_bb * _w_as\n"
        "        _w_blk = write_pos // _w_tn\n"
        if (scatters and eff_s > 1)
        else ""
    )
    scatter_all_expr = (
        _split_scatter_cond(f"_k_task % cutlass.Int32({eff_s})") if scatters else "False"
    )
    wp_expr = "write_pos" if scatters else "cutlass.Int32(-1)"
    fast_ov_line = (
        "        _fast_overlap = write_pos >= cutlass.Int32(0) and write_pos == keys - cutlass.Int32(1)\n"
        f"{scatter_owner_setup}"
        if scatters
        else "        _fast_overlap = True\n"
    )
    if direct_smem:
        sw = CodeWriter(initial_level=1)
        q_smem_cell = smem_vec_tensor("cutlass.BFloat16", f"_sq_base + (_gq_r * {head_dim} + d) * 2", 1, align_bytes=2)
        q_smem_flat = smem_vec_tensor("cutlass.BFloat16", "_sq_base + e * 2", 1, align_bytes=2)
        tk_smem_cell = smem_vec_tensor("cutlass.BFloat16", f"_sq_base + {tk_off} + d * 2", 1, align_bytes=2)
        tv_smem_cell = smem_vec_tensor("cutlass.BFloat16", f"_sq_base + {tv_off} + d * 2", 1, align_bytes=2)
        if flat_q is not None and (not scatters or flat_k is not None):
            with sw.block(f"if block < cutlass.Int32({num_tasks}):"):
                sw.line(f"item = block // cutlass.Int32({eff_s})")
                sw.line(f"split_idx = block - item * cutlass.Int32({eff_s})")
                sw.line(f"b = item // cutlass.Int32({kv_heads})")
                sw.line(f"kv_head = item - b * cutlass.Int32({kv_heads})")
                with sw.block(
                    f"for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}, unroll=1):"
                ):
                    sw.line(f"_gq_r = e // {head_dim}")
                    sw.line(f"head = kv_head * {group} + _gq_r")
                    sw.line(f"d = e % {head_dim}")
                    sw.raw_dedented(flat_q[0])
                    sw.line(f"{q_smem_cell}[0] = ({flat_q[1]}).to(cutlass.BFloat16)")
                if scatters:
                    assert flat_k is not None
                    with (
                        sw.block(f"if {_split_scatter_cond('split_idx')}:"),
                        sw.block(
                            f"for d in cutlass.range(thread, {head_dim}, {FLASH_THREADS}, unroll=1):"
                        ),
                    ):
                            sw.raw_dedented(flat_k[0])
                            sw.line(f"_k_val = ({flat_k[1]}).to(cutlass.BFloat16)")
                            sw.line(f"_v_val = tensor_bindings[{new_v_index}][b, kv_head, 0, d]")
                            sw.line(f"tensor_bindings[{k_index}][b, kv_head, write_pos, d] = _k_val")
                            sw.line(f"tensor_bindings[{v_index}][b, kv_head, write_pos, d] = _v_val")
                            sw.line(f"{tk_smem_cell}[0] = _k_val")
                            sw.line(f"{tv_smem_cell}[0] = _v_val")
        else:
            q_stg_256 = q_staging_prefix + q_direct_lines.format(threads=FLASH_THREADS)
            if q_targets:
                q_stg_256 += prologue_staging(
                    q_targets, program, batch, head_dim, FLASH_THREADS, warps, layout.values
                )
            k_stg_256 = (
                prologue_staging(
                    k_targets, program, batch, head_dim, FLASH_THREADS, warps, layout.values
                )
                if k_targets
                else ""
            )
            with sw.block(f"if block < cutlass.Int32({num_tasks}):"):
                sw.line(f"item = block // cutlass.Int32({eff_s})")
                sw.line(f"split_idx = block - item * cutlass.Int32({eff_s})")
                sw.line(f"b = item // cutlass.Int32({kv_heads})")
                sw.line(f"kv_head = item - b * cutlass.Int32({kv_heads})")
                sw.line(f"head_base = kv_head * {group}")
                sw.raw_dedented(q_stg_256)
                sw.line("cute.arch.sync_threads()")
                with sw.block(f"for e in cutlass.range(thread, {group * head_dim}, {FLASH_THREADS}):"):
                    sw.line(f"{q_smem_flat}[0] = scratch[{layout.query_rows} + e].to(cutlass.BFloat16)")
                if scatters:
                    sw.line("cute.arch.sync_threads()")
                    with sw.block(f"if {_split_scatter_cond('split_idx')}:"):
                        sw.raw_dedented(k_stg_256)
                        sw.line("cute.arch.sync_threads()")
                        with sw.block(f"for d in cutlass.range(thread, {head_dim}, {FLASH_THREADS}):"):
                            sw.line(f"_k_val = {written_key}")
                            sw.line(f"_v_val = tensor_bindings[{new_v_index}][b, kv_head, 0, d]")
                            sw.line(f"tensor_bindings[{k_index}][b, kv_head, write_pos, d] = _k_val")
                            sw.line(f"tensor_bindings[{v_index}][b, kv_head, write_pos, d] = _v_val")
                            sw.line(f"{tk_smem_cell}[0] = _k_val")
                            sw.line(f"{tv_smem_cell}[0] = _v_val")
        scalar_sq = sw.render()
        sq_prepass = emit_vectorized_norm_rope_prepass(
            prologues,
            program,
            batch,
            query_heads,
            kv_heads,
            group,
            head_dim,
            items,
            k_index,
            v_index,
            new_v_index,
            scatters,
            scalar_sq,
            num_threads=FLASH_THREADS,
            direct_smem=True,
            s_uniform=eff_s,
            tail_k_off=tk_off,
            tail_v_off=tv_off,
            scatter_all_splits_expr=scatter_all_expr,
        )
    else:
        sq_prepass = emit_vectorized_norm_rope_prepass(
            prologues,
            program,
            batch,
            query_heads,
            kv_heads,
            group,
            head_dim,
            items,
            k_index,
            v_index,
            new_v_index,
            scatters,
            prepass,
            num_threads=FLASH_THREADS,
            direct_smem=False,
            s_uniform=eff_s,
            scatter_all_splits_expr=scatter_all_expr,
        )

    ts_wait_code = (
        "        if ts_wait_epoch != cutlass.Int32(0):\n"
        "            if warp == cutlass.Int32(0):\n"
        "                warp_wait_at_least(counters.iterator + ts_slot, ts_wait_epoch)\n"
        "            cute.arch.sync_threads()\n"
        if internal_ts
        else ""
    )
    part_addrs = (
        f"        part_o_address = query_address + cutlass.Int64({q_bytes})\n"
        f"        part_lse_address = part_o_address + cutlass.Int64({part_o_bytes})\n"
        if eff_s > 1
        else "        part_o_address = cutlass.Int64(0)\n        part_lse_address = cutlass.Int64(0)\n"
    )
    guard_open = f"    if block < cutlass.Int32({num_tasks}):\n" if direct_smem else "    if True:\n"
    sq_base_line = (
        f"        _sq_base = ((scratch.iterator + {staging_floats}).toint() + cutlass.Int32(1023)) // cutlass.Int32(1024) * cutlass.Int32(1024)\n"
        if direct_smem
        else ""
    )
    prefetch_block = (
        "        _did_prefetch = cutlass.Int32(0)\n"
        f"        if cutlass.const_expr(mbar_storage is not None and {symbol}.mbar_offset >= 0 and {symbol}.flag_offset >= 0):\n"
        "            if _fast_overlap:\n"
        "                if warp == cutlass.Int32(0):\n"
        '                    cute.arch.fence_proxy("async.shared", space="cta")\n'
        f"                    {symbol}.prefetch_swap_qk(\n"
        "                        flash_prepared,\n"
        "                        keys,\n"
        f"                        {wp_expr},\n"
        f"                        {desc_arg},\n"
        "                        mbar_storage,\n"
        "                        staging_memory,\n"
        "                        block,\n"
        f"                        s_uniform={eff_s},\n"
        f"                        shared_descriptors={shared_desc_arg},\n"
        f"                        acquire_desc={not hoist_descriptors!r},\n"
        "                    )\n"
        "                _did_prefetch = cutlass.Int32(1)\n"
        if (direct_smem and hoist_descriptors)
        else "        _did_prefetch = cutlass.Int32(0)\n"
    )
    if direct_smem and scatters:
        post_prepass_fence = (
            "        if not _fast_overlap:\n"
            '            cute.arch.fence_proxy("async.global")\n'
            '            cute.arch.fence_proxy("async.shared", space="cta")\n'
            "            cute.arch.sync_threads()\n"
            if hoist_descriptors
            else "        if not _fast_overlap:\n"
            '            cute.arch.fence_proxy("async.global")\n'
            '        cute.arch.fence_proxy("async.shared", space="cta")\n'
            "        cute.arch.sync_threads()\n"
        )
    elif scatters:
        post_prepass_fence = (
            "        if not _fast_overlap:\n"
            '            cute.arch.fence_proxy("async.global")\n'
            '        cute.arch.fence_proxy("async.shared", space="cta")\n'
            "        cute.arch.sync_threads()\n"
        )
    else:
        post_prepass_fence = (
            ""
            if direct_smem
            else '        cute.arch.fence_proxy("async.shared", space="cta")\n'
            "        cute.arch.sync_threads()\n"
        )
    return (
        f"{inline_desc_setup}"
        f"{guard_open}"
        f"{fast_ov_line}"
        f"{part_addrs}"
        f"{prefetch_block}"
        f"{ts_wait_code}"
        f"{sq_base_line}"
        f"{textwrap.indent(sq_prepass, '    ')}"
        f"{post_prepass_fence}"
        f"        {symbol}.run_swap_qk(\n"
        "            flash_prepared,\n"
        "            query_address,\n"
        f"            tensor_bindings[{output_index}].iterator.toint(),\n"
        "            part_o_address,\n"
        "            part_lse_address,\n"
        f"            tensor_bindings[{k_index}].iterator.toint(),\n"
        f"            tensor_bindings[{v_index}].iterator.toint(),\n"
        "            keys,\n"
        f"            {wp_expr},\n"
        f"            {desc_arg},\n"
        "            counters,\n"
        "            counter_base,\n"
        "            mbar_storage,\n"
        f"            scratch.iterator + {staging_floats},\n"
        "            staging_memory,\n"
        "            block,\n"
        "            workers,\n"
        f"            s_uniform={eff_s},\n"
        f"            publish_base={pub_arg},\n"
        f"            q_in_smem=cutlass.Int32({1 if direct_smem else 0}),\n"
        "            prefetched=_did_prefetch,\n"
        f"            q_per_task={eff_s > 1!r},\n"
        f"            descriptors_ready={hoist_descriptors!r},\n"
        f"            shared_descriptors={shared_desc_arg},\n"
        f"            acquire_desc={not hoist_descriptors!r},\n"
        "        )\n"
    )


def _emit_standard_flash_overlap_body(
    *,
    symbol: str,
    use_split: bool,
    zero_permit_uniform: bool,
    items: int,
    dp_items: int,
    num_merges: int,
    k_index: int,
    v_index: int,
    output_index: int,
    staging_floats: int,
    q_bytes: int,
    part_o_bytes: int,
    split_cfg: tuple[Any, ...],
    prepass: str,
    inline_desc_setup: str,
    desc_arg: str,
    shared_desc_arg: str,
    pub_arg: str,
) -> str:
    """Emit the non-``swap_qk`` WGMMA PackGQA prepass + phase call."""
    permit_release = (
        "    if thread == 0:\n"
        f"        for _p_item in cutlass.range(block, {items}, workers, unroll=1):\n"
        f"            if _p_item >= cutlass.Int32({dp_items}):\n"
        f'                cute.arch.atomic_exch(counters.iterator + counter_base + {num_merges} + (_p_item - cutlass.Int32({dp_items})), cutlass.Int32(1), sem="release", scope="gpu")\n'
        if (use_split and not zero_permit_uniform)
        else ""
    )
    if use_split:
        permit_off_arg = (
            "counter_base"
            if zero_permit_uniform
            else f"counter_base + cutlass.Int32({num_merges})"
        )
        phase_call = f"""    part_o_address = query_address + cutlass.Int64({q_bytes})
    part_lse_address = part_o_address + cutlass.Int64({part_o_bytes})
    {symbol}.phase_split(
        flash_prepared,
        query_address,
        tensor_bindings[{output_index}].iterator.toint(),
        part_o_address,
        part_lse_address,
        keys,
        {desc_arg},
        scratch.iterator + {staging_floats},
        staging_memory,
        counters,
        counter_base,
        counters,
        {permit_off_arg},
        block,
        workers,
        {split_cfg!r},
        {pub_arg},
        q_per_task={zero_permit_uniform!r},
        need_permit={not zero_permit_uniform!r},
        shared_descriptors={shared_desc_arg},
    )"""
    else:
        phase_call = f"""    {symbol}.phase(
        flash_prepared,
        query_address,
        tensor_bindings[{output_index}].iterator.toint(),
        tensor_bindings[{k_index}].iterator.toint(),
        tensor_bindings[{v_index}].iterator.toint(),
        keys,
        {desc_arg},
        scratch.iterator + {staging_floats},
        staging_memory,
        block,
        workers,
        descriptors_ready=True,
        shared_descriptors={shared_desc_arg},
    )"""
    pre_async_fence = "" if zero_permit_uniform else '    cute.arch.fence_proxy("async.global")\n'
    return (
        f"{inline_desc_setup}"
        f"    if thread < {FLASH_THREADS}:\n"
        f"{textwrap.indent(prepass, '    ')}"
        f'{pre_async_fence}    cute.arch.fence_proxy("async.shared", space="cta")\n'
        "    cute.arch.sync_threads()\n"
        f"{permit_release}    if thread < {FLASH_THREADS}:\n"
        f"{textwrap.indent(phase_call, '    ')}\n"
        "    cute.arch.sync_threads()\n"
    )


def emit_flash_decode_body(
    program: Any,
    config: BodyConfig,
    workers: int,
    *,
    publish_heads: bool = False,
    hoist_descriptors: bool = True,
    turnstile_wait: bool = False,
    flash_choice: Any = None,
    body_plan: BodyPlan | None = None,
) -> GeneratedAttentionBody:
    """Emit the Hopper ``FlashDecodeSm90`` phase wrapper from ``FlashDecodePlan``."""
    planned = (
        body_plan
        if body_plan is not None
        else plan_flash_decode_body(
            program,
            config,
            workers,
            publish_heads=publish_heads,
            hoist_descriptors=hoist_descriptors,
            turnstile_wait=turnstile_wait,
            flash_choice=flash_choice,
        )
    )
    fp = planned.details
    assert isinstance(fp, FlashDecodePlan)
    attention = config.semantic.semantics
    assert isinstance(attention, Attention)

    batch, query_heads, kv_heads = fp.batch, fp.query_heads, fp.kv_heads
    group, head_dim, kv_length = fp.group, fp.head_dim, fp.kv_length
    loads, output_index = attention_bindings(program)
    k_index, v_index = loads["attention:k"], loads["attention:v"]
    warps = FLASH_THREADS // 32
    layout = _DecodeScratch(warps, group, head_dim)
    staging_floats = -(-layout.bytes() // 16) * 4
    spec = {
        "batch": batch,
        "query_heads": query_heads,
        "kv_heads": kv_heads,
        "capacity": kv_length,
        "head_dim": head_dim,
        "softmax_scale": float(attention.scale),
    }
    symbol = flash_symbol(spec)

    prologues = attention.prologues
    q_index = loads["attention:q"]
    q_load = next(load for load in program.loads if load.id == "attention:q")
    q_bhsd = len(q_load.axes) == 4 and q_load.axes[2] == "s"
    q_staging_prefix = "".join(f"            head_{g} = head_base + {g}\n" for g in range(group))
    q_targets: list[Any] = []
    q_direct_lines = ""
    for g in range(group):
        if "attention:q" in prologues:
            q_targets.append(
                (
                    f"query_{g}",
                    prologues["attention:q"],
                    f"head_{g}",
                    str(layout.query_rows + g * head_dim),
                    query_heads,
                )
            )
        else:
            q_elem = (
                f"tensor_bindings[{q_index}][b, head_{g}, 0, d]"
                if q_bhsd
                else f"tensor_bindings[{q_index}][b, 0, head_{g}, d]"
            )
            q_direct_lines += (
                f"            for d in cutlass.range(thread, {head_dim}, {{threads}}):\n"
                f"                scratch[{layout.query_rows + g * head_dim} + d] = {q_elem}.to(cutlass.Float32)\n"
            )
    scatters = absorbed_kv_scatters(program)
    kv_write = None
    write_rows = ""
    k_targets: list[Any] = []
    new_k_index = new_v_index = None
    written_key = ""
    if scatters:
        write = scatters["attention:new_k"]
        kv_write = (write.index_load_id, write.index_offset)
        new_k_index = loads.get("attention:new_k", k_index)
        new_v_index = loads.get("attention:new_v", v_index)
        if "attention:new_k" in prologues:
            k_targets.append(
                ("key", prologues["attention:new_k"], "kv_head", str(layout.key_row), kv_heads)
            )
            written_key = f"scratch[{layout.key_row} + d].to(cutlass.BFloat16)"
        else:
            written_key = f"tensor_bindings[{new_k_index}][b, kv_head, 0, d]"
        write_rows = (
            "            if warp == 0:\n"
            f"                for d in cutlass.range(lane, {head_dim}, 32):\n"
            f"                    tensor_bindings[{k_index}][b, kv_head, write_pos, d] = {written_key}\n"
            f"                    tensor_bindings[{v_index}][b, kv_head, write_pos, d] = "
            f"tensor_bindings[{new_v_index}][b, kv_head, 0, d]\n"
        )
    targets = [*q_targets, *k_targets]
    staging = q_staging_prefix + q_direct_lines.format(threads=FLASH_THREADS)
    if targets:
        staging += prologue_staging(
            targets, program, batch, head_dim, FLASH_THREADS, warps, layout.values
        )

    split_cfg = (
        fp.dp_items,
        fp.num_tasks,
        fp.split_info["c_lo"],
        fp.split_info["q_lo"],
        fp.split_info["c_hi"],
        fp.split_info["q_hi"],
        fp.partial_slots,
    )

    flat_q = (
        _flat_value(prologues["attention:q"], program, "query", "head", "            ")
        if "attention:q" in prologues
        else (
            "",
            f"tensor_bindings[{q_index}][" + ("b, head, 0, d]" if q_bhsd else "b, 0, head, d]"),
        )
    )
    flat_k = None
    if scatters:
        flat_k = (
            _flat_value(prologues["attention:new_k"], program, "key", "kv_head", "            ")
            if "attention:new_k" in prologues
            else ("", f"tensor_bindings[{new_k_index}][b, kv_head, 0, d]")
        )
    prepass = (
        ""
        if fp.direct_smem
        else _emit_flash_prepass(
            program=program,
            prologues=prologues,
            symbol=symbol,
            batch=batch,
            query_heads=query_heads,
            kv_heads=kv_heads,
            group=group,
            head_dim=head_dim,
            items=fp.items,
            num_tasks=fp.num_tasks,
            workers=workers,
            warps=warps,
            layout=layout,
            s_uniform=fp.s_uniform,
            zero_permit_uniform=fp.zero_permit_uniform,
            k_index=k_index,
            v_index=v_index,
            new_v_index=new_v_index,
            scatters=scatters,
            flat_q=flat_q,
            flat_k=flat_k,
            q_staging_prefix=q_staging_prefix,
            q_direct_lines=q_direct_lines,
            q_targets=q_targets,
            k_targets=k_targets,
            staging=staging,
            write_rows=write_rows,
        )
    )

    if fp.zero_permit_uniform:
        query_layout_code = (
            f"cute.make_layout(({fp.num_tasks}, {group}, {head_dim}), "
            f"stride=({group * head_dim}, {head_dim}, 1))"
        )
    else:
        query_layout_code = (
            f"cute.make_layout(({batch}, {query_heads}, {head_dim}), "
            f"stride=({query_heads * head_dim}, {head_dim}, 1))"
        )

    pub_part = ", publish_base" if publish_heads else ""
    desc_part = ", flash_desc_address" if hoist_descriptors else ""
    ts_part = ", ts_slot, ts_wait_epoch" if fp.internal_ts else ""
    epilogue_unpack = (
        f"floats, counters, float_base, counter_base{pub_part}, staging_memory, "
        f"flash_prepared{desc_part}, mbar_storage{ts_part} = epilogue"
    )
    if hoist_descriptors:
        inline_desc_setup = ""
        desc_arg = "flash_desc_address"
        shared_desc_arg = "True"
    else:
        inline_desc_setup = (
            f"    descriptors = query_address + cutlass.Int64({fp.q_bytes + fp.part_o_bytes + fp.part_lse_bytes})\n"
            f"    {symbol}.phase_descriptors(\n"
            "        flash_prepared,\n"
            f"        tensor_bindings[{k_index}].iterator.toint(),\n"
            f"        tensor_bindings[{v_index}].iterator.toint(),\n"
            "        descriptors,\n"
            "        block,\n"
            "    )\n"
        )
        desc_arg = "descriptors"
        shared_desc_arg = "False"
    pub_arg = "publish_base" if publish_heads else "cutlass.Int32(0)"

    if fp.use_swap_qk:
        overlap_body = _emit_swap_qk_overlap_body(
            program=program,
            prologues=prologues,
            symbol=symbol,
            batch=batch,
            query_heads=query_heads,
            kv_heads=kv_heads,
            group=group,
            head_dim=head_dim,
            items=fp.items,
            num_tasks=fp.num_tasks,
            warps=warps,
            layout=layout,
            staging_floats=staging_floats,
            eff_s=fp.s_uniform if fp.zero_permit_uniform else 1,
            direct_smem=fp.direct_smem,
            hoist_descriptors=hoist_descriptors,
            internal_ts=fp.internal_ts,
            k_index=k_index,
            v_index=v_index,
            new_v_index=new_v_index,
            output_index=output_index,
            scatters=scatters,
            flat_q=flat_q,
            flat_k=flat_k,
            q_staging_prefix=q_staging_prefix,
            q_direct_lines=q_direct_lines,
            q_targets=q_targets,
            k_targets=k_targets,
            written_key=written_key,
            prepass=prepass,
            inline_desc_setup=inline_desc_setup,
            desc_arg=desc_arg,
            shared_desc_arg=shared_desc_arg,
            pub_arg=pub_arg,
            q_bytes=fp.q_bytes,
            part_o_bytes=fp.part_o_bytes,
        )
    else:
        overlap_body = _emit_standard_flash_overlap_body(
            symbol=symbol,
            use_split=fp.use_split,
            zero_permit_uniform=fp.zero_permit_uniform,
            items=fp.items,
            dp_items=fp.dp_items,
            num_merges=fp.num_merges,
            k_index=k_index,
            v_index=v_index,
            output_index=output_index,
            staging_floats=staging_floats,
            q_bytes=fp.q_bytes,
            part_o_bytes=fp.part_o_bytes,
            split_cfg=split_cfg,
            prepass=prepass,
            inline_desc_setup=inline_desc_setup,
            desc_arg=desc_arg,
            shared_desc_arg=shared_desc_arg,
            pub_arg=pub_arg,
        )

    unsplit_publish = (
        "    if publish_base != cutlass.Int32(0) and thread == 0:\n"
        f"        for _pub_item in cutlass.range(block, {fp.items}, workers, unroll=1):\n"
        f"            _pub_b = _pub_item // {kv_heads}\n"
        f"            _pub_kh = _pub_item % {kv_heads}\n"
        f'            cute.arch.red(counters.iterator + publish_base + _pub_b * {kv_heads} + _pub_kh, cutlass.Int32(1), op="add", dtype="s32", sem="release", scope="gpu")\n'
        if (not fp.use_swap_qk and not fp.use_split and publish_heads)
        else ""
    )
    binding_type = ", ".join("cute.Tensor" for _ in range(output_index + 1))
    source = format_jit_body(
        f"    {epilogue_unpack}\n"
        f"{_split_length_preamble(program, loads['attention:valid_length'], kv_length, attention.mask.valid_length_offset)}\n"
        f"{_write_position_preamble(program, loads, kv_write, kv_length) if kv_write is not None else ''}"
        "    warp = thread // 32\n"
        "    lane = thread % 32\n"
        "    query_address = (\n"
        "        (floats.iterator + float_base).toint() + cutlass.Int64(127)\n"
        "    ) // cutlass.Int64(128) * cutlass.Int64(128)\n"
        "    query_rows = cute.make_tensor(\n"
        "        cute.make_ptr(cutlass.BFloat16, query_address, cute.AddressSpace.gmem, assumed_align=128),\n"
        f"        {query_layout_code},\n"
        "    )\n"
        f"{overlap_body}{unsplit_publish}"
        '    cute.arch.fence_proxy("async.shared", space="cta")\n',
        binding_type=binding_type,
    )
    return GeneratedAttentionBody(
        source=source,
        threads_per_worker=FLASH_THREADS,
        tile_count=fp.num_tasks,
        phase_floats=fp.phase_floats,
        phase_counters=fp.phase_counters,
        staging=True,
        internal_turnstile=fp.internal_ts,
        flash=(symbol, spec),
        flash_kv_columns=(k_index, v_index) if hoist_descriptors else None,
    )


__all__ = [
    "FLASH_BODY_NAME",
    "FLASH_DECODE_ADAPTER",
    "FLASH_HEAD_DIMS",
    "FLASH_MAX_FLAGS",
    "FLASH_MAX_MBARRIERS",
    "FLASH_MAX_TILE_N",
    "FLASH_MIN_TILE_N",
    "FLASH_NUMERICS",
    "FLASH_STAGE_COUNTS",
    "FLASH_THREADS",
    "FlashAttentionBodyProvider",
    "FlashDecodePlan",
    "emit_flash_decode_body",
    "flash_decode_enabled",
    "flash_decode_knobs",
    "flash_numerics_rejection",
    "flash_scratch_bytes",
    "flash_symbol",
    "flash_tile_n",
    "plan_flash_decode_body",
    "stage_depth_seconds",
]
