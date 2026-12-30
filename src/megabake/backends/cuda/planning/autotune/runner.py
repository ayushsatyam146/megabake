"""Compile-time Hopper interval shape-class exploratory autotuner.

Deduplicates a decoded graph's barrier intervals into unique tunable shape
classes using core ``safety.barrier_intervals`` and shared ``scheduler``
sibling-grouping predicates, prunes legal realizations with the calibrated
``DeviceTree`` cost model, runs SOL-gap-driven cold-HBM micro-probes persisted
through ``autotune.cache``, and joins classes globally via
``search.top_k_joins`` across shared SMEM and register reservations.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .....graph import DTYPE_BYTES, root_storage_id
from .....planner import select_bodies
from .....safety import barrier_intervals
from .....schedule import derive_dependencies, make_phase_schedule
from .....search import Candidate, ShapeClass, top_k_joins
from ....interface import SelectionPolicy
from ...bodies.attention.common import (
    fast_short_max_keys,
    is_fast_short_eligible,
    planning_kv_length,
)
from ...bodies.contraction.provider import (
    WARP_ROW_MIN_STAGES,
    WARP_ROW_PARTITION_MAX_ROWS,
    body_bytes,
    is_warp_row_body,
    reduction_size,
    warp_row_counted_bytes,
    warp_row_free_cta_max_rows,
    warp_row_max_shared_bytes,
    warp_row_vectors,
    warp_row_wave_candidates,
)
from ...bodies.contraction.provider import (
    paired as contraction_paired,
)
from ...hardware.machine import cached_machine_model
from ...interface import TargetFacts
from ..costmodel import spec_sol_seconds
from ..scheduler import find_table_gemm_sibling_groups, find_warp_row_sibling_groups
from .cache import implementation_digest, load_cache, save_cache
from .probes import IntervalClassSpec, measure_probe

MEASURED_MARGIN = 0.01
SOL_HIGH_STOP = 0.85
SOL_GAP_EXPAND = 0.80

_PROBEABLE_KINDS = frozenset(
    {
        "quack_single",
        "quack_wide",
        "quack_paired",
        "quack_sibling",
        "flash_attn",
        "wr_counted_pair",
        "wr_attn_pair",
        "wr_sibling_group",
    }
)


def _dtype_bytes(dtype: str | None) -> int:
    return DTYPE_BYTES.get(dtype or "", 2)


def _load_flash_helpers() -> tuple[Any, Any, int, tuple[int, ...], Any]:
    from ...bodies.sm90.flash_attention import (
        FLASH_HEAD_DIMS,
        FLASH_MIN_TILE_N,
        flash_scratch_bytes,
    )
    from ...bodies.sm90.flash_decode import (
        enumerate_flash_decode_choices,
        flash_decode_interval_seconds,
    )

    return (
        enumerate_flash_decode_choices,
        flash_decode_interval_seconds,
        FLASH_MIN_TILE_N,
        FLASH_HEAD_DIMS,
        flash_scratch_bytes,
    )


# --------------------------------------------------------------------------
# Interval class extraction


def extract_interval_classes(
    graph: Any,
    target: TargetFacts,
    policy: SelectionPolicy,
    token_rows: int,
    *,
    kv_valid_length: int | None = None,
    sibling_value_ids_out: dict[str, list[str]] | None = None,
) -> tuple[IntervalClassSpec, ...]:
    """Deduplicate a post-fusion decode graph into unique tunable interval classes."""
    from ...bodies.sm90.flash_attention import FLASH_MIN_TILE_N
    from ...bodies.sm90.gemm import (
        HopperLaunchOptions,
        add_residual_enabled,
        residual_add_input,
    )

    if policy.mode != "decode":
        return ()
    workers = target.worker_count
    base_options = policy.target_options
    seed_options = (
        replace(base_options, quack_choices=(), flash_choices=(), warp_row_choices=())
        if isinstance(base_options, HopperLaunchOptions)
        else base_options
    )
    seed_policy = replace(policy, target_options=seed_options, autotuned_variants=())
    selection = select_bodies(graph, target, seed_policy)
    if not selection.selections:
        return ()
    schedule = make_phase_schedule(
        selection,
        derive_dependencies(selection),
        worker_count=workers,
        fold_small_intervals=policy.table_launch,
        device=policy.device,
    )
    selected = {s.region_id: s for s in selection.selections}
    values = graph.values

    def storage_of(value_id: str) -> str:
        return root_storage_id(values, value_id)

    def attn_info(sel: Any) -> dict[str, Any] | None:
        att = getattr(getattr(sel.body, "semantic", None), "semantics", None)
        if att is None or getattr(att, "cache", None) is None or att.cache.policy != "stateful":
            return None
        k_load = next((ld for ld in sel.program.loads if ld.id == "attention:k"), None)
        if k_load is None or not k_load.source_shape or len(k_load.source_shape) < 3:
            return None
        g = att.grouping
        k_axis = (
            k_load.axes.index("k")
            if "k" in k_load.axes
            else (2 if len(k_load.source_shape) >= 3 else 0)
        )
        prologues = getattr(att, "prologues", {}) or {}
        return {
            "batch": g.batch,
            "query_heads": g.query_heads,
            "kv_heads": g.kv_heads,
            "head_dim": g.head_dim,
            "capacity": int(k_load.source_shape[k_axis]),
            "kv_dtype": k_load.dtype,
            "kv_elem_bytes": _dtype_bytes(k_load.dtype),
            "has_rope_prologue": bool("attention:q" in prologues and "attention:new_k" in prologues),
            "has_reduction_prologue": any(
                any(stage.program.reduction_axes for stage in prologue.stages)
                for prologue in prologues.values()
            ),
        }

    intervals = barrier_intervals(schedule.phases)
    classes: dict[tuple[str, tuple[Any, ...]], IntervalClassSpec] = {}
    counts: dict[tuple[str, tuple[Any, ...]], int] = {}

    def add_spec(spec: IntervalClassSpec) -> None:
        ckey = (spec.kind, spec.key)
        counts[ckey] = counts.get(ckey, 0) + 1
        classes.setdefault(ckey, spec)

    has_b1 = any(is_warp_row_body(s.body) for s in selection.selections)
    use_quack = any(s.body.scratch.pool == "table_gemm" for s in selection.selections)
    attn_pair_regions: set[str] = set()

    if use_quack:
        sibling_regions: set[str] = set()
        for grp in find_table_gemm_sibling_groups(
            intervals,
            selected,
            storage_of,
            exclude_residual=(
                (lambda prog: residual_add_input(prog) is not None)
                if add_residual_enabled()
                else None
            ),
        ):
            sibling_regions.update(p.region_id for p in grp)
            progs = [selected[p.region_id].program for p in grp]
            rows = progs[0].store.shape[0]
            k_val = reduction_size(progs[0])
            w_dtype = progs[0].loads[1].dtype
            cols_tuple = tuple(int(pr.store.shape[1]) for pr in progs)
            tiles_n = -(-rows // token_rows)
            total_out_tiles = sum(c // 64 for c in cols_tuple) * tiles_n
            k_tiles = k_val // 64
            key = (total_out_tiles, k_tiles, False, False, True)
            spec = IntervalClassSpec(
                "quack_sibling",
                key,
                1,
                (
                    ("m_tokens", rows),
                    ("cols", cols_tuple),
                    ("k", k_val),
                    ("tile_n", token_rows),
                    ("out_tiles", total_out_tiles),
                    ("k_tiles", k_tiles),
                    ("tiles_n", tiles_n),
                    ("dtype", w_dtype),
                    ("elem_bytes", _dtype_bytes(w_dtype)),
                ),
            )
            add_spec(spec)
            if sibling_value_ids_out is not None:
                sibling_value_ids_out.setdefault(spec.signature, []).extend(
                    pr.store.value_id for pr in progs
                )

        for phase in schedule.phases:
            if (
                phase.recompute
                or phase.body.scratch.pool != "table_gemm"
                or phase.region_id in sibling_regions
            ):
                continue
            p = selected[phase.region_id].program
            if not p.store.shape or len(p.store.shape) != 2 or p.store.shape[0] <= 1:
                continue
            rows, cols = p.store.shape
            k = reduction_size(p)
            if cols % 64 or k % 64:
                continue
            paired = contraction_paired(p)
            residual = add_residual_enabled() and residual_add_input(p) is not None
            tiles_n = -(-rows // token_rows)
            out_tiles = (cols // 64) * tiles_n
            k_tiles = k // 64
            w_dtype = p.loads[1].dtype
            common_params = (
                ("m_tokens", rows),
                ("k", k),
                ("n", cols),
                ("tile_n", token_rows),
                ("out_tiles", out_tiles),
                ("k_tiles", k_tiles),
                ("tiles_n", tiles_n),
                ("dtype", w_dtype),
                ("elem_bytes", _dtype_bytes(w_dtype)),
            )
            if paired and tiles_n == 1 and out_tiles > workers and (out_tiles % workers) > 0:
                add_spec(
                    IntervalClassSpec(
                        "quack_paired",
                        (out_tiles, k_tiles, True, False, False),
                        1,
                        (*common_params, ("paired", True), ("residual_add", False)),
                    )
                )
            elif not paired and residual and 0 < out_tiles < workers:
                add_spec(
                    IntervalClassSpec(
                        "quack_single",
                        (out_tiles, k_tiles, False, True, False),
                        1,
                        (*common_params, ("paired", False), ("residual_add", True)),
                    )
                )
            elif (
                not paired
                and not residual
                and tiles_n == 1
                and out_tiles > workers
                and (out_tiles % 2) == 0
            ):
                add_spec(
                    IntervalClassSpec(
                        "quack_wide",
                        (out_tiles, k_tiles, False, False, False),
                        1,
                        (*common_params, ("paired", False), ("residual_add", False)),
                    )
                )

    if has_b1:
        used_regions: set[str] = set()
        for phase in schedule.phases:
            if phase.recompute or not phase.counted or len(phase.counted) != 1:
                continue
            prod_id = phase.counted[0]
            if prod_id not in selected or not is_warp_row_body(phase.body):
                continue
            prod_sel = selected[prod_id]
            cons_sel = selected[phase.region_id]
            if prod_sel.program.family == "attention":
                att = attn_info(prod_sel)
                if att is None:
                    continue
                used_regions.add(prod_id)
                used_regions.add(phase.region_id)
                attn_pair_regions.add(prod_id)
                items = att["batch"] * att["kv_heads"]
                c_cols = cons_sel.program.store.shape[1]
                c_k = reduction_size(cons_sel.program)
                c_dtype = cons_sel.program.loads[1].dtype
                valid_k = planning_kv_length(att["capacity"], kv_valid_length)
                assert valid_k is not None
                add_spec(
                    IntervalClassSpec(
                        "wr_attn_pair",
                        ("attn_consumer", items, c_cols, c_k),
                        1,
                        (
                            ("batch", att["batch"]),
                            ("query_heads", att["query_heads"]),
                            ("kv_heads", att["kv_heads"]),
                            ("head_dim", att["head_dim"]),
                            ("capacity", att["capacity"]),
                            ("valid_keys", valid_k),
                            ("cons_cols", c_cols),
                            ("cons_k", c_k),
                            ("kv_dtype", att["kv_dtype"]),
                            ("kv_elem_bytes", att["kv_elem_bytes"]),
                            ("cons_dtype", c_dtype),
                            ("cons_elem_bytes", _dtype_bytes(c_dtype)),
                            ("has_rope_prologue", bool(att["has_rope_prologue"])),
                            ("has_reduction_prologue", bool(att["has_reduction_prologue"])),
                        ),
                    )
                )
            elif prod_sel.program.family == "contraction" and contraction_paired(prod_sel.program):
                used_regions.add(prod_id)
                used_regions.add(phase.region_id)
                p_cols = prod_sel.program.store.shape[1]
                p_k = reduction_size(prod_sel.program)
                p_dtype = prod_sel.program.loads[1].dtype
                c_cols = cons_sel.program.store.shape[1]
                c_k = reduction_size(cons_sel.program)
                c_dtype = cons_sel.program.loads[1].dtype
                add_spec(
                    IntervalClassSpec(
                        "wr_counted_pair",
                        ("counted_pair", p_cols, p_k, c_cols, c_k),
                        1,
                        (
                            ("prod_cols", p_cols),
                            ("prod_k", p_k),
                            ("cons_cols", c_cols),
                            ("cons_k", c_k),
                            ("paired", True),
                            ("dtype", p_dtype),
                            ("elem_bytes", _dtype_bytes(p_dtype)),
                            ("prod_dtype", p_dtype),
                            ("prod_elem_bytes", _dtype_bytes(p_dtype)),
                            ("cons_dtype", c_dtype),
                            ("cons_elem_bytes", _dtype_bytes(c_dtype)),
                        ),
                    )
                )

        for grp in find_warp_row_sibling_groups(
            intervals,
            selected,
            lambda _cand, prog: (storage_of(prog.loads[0].value_id), reduction_size(prog)),
            excluded_regions=frozenset(used_regions),
            check_single_chunk=False,
        ):
            progs = [selected[p.region_id].program for p in grp]
            tot_cols = sum(p.store.shape[1] for p in progs)
            k_val = reduction_size(progs[0])
            w_dtype = progs[0].loads[1].dtype
            add_spec(
                IntervalClassSpec(
                    "wr_sibling_group",
                    ("sibling_group", tot_cols, k_val),
                    1,
                    (
                        ("cols", tuple(p.store.shape[1] for p in progs)),
                        ("total_cols", tot_cols),
                        ("k", k_val),
                        ("dtype", w_dtype),
                        ("elem_bytes", _dtype_bytes(w_dtype)),
                    ),
                )
            )

    if use_quack or not has_b1:
        for phase in schedule.phases:
            if phase.recompute or phase.region_id in attn_pair_regions:
                continue
            sel = selected[phase.region_id]
            if sel.program.family != "attention":
                continue
            att = attn_info(sel)
            if att is None or att["capacity"] < FLASH_MIN_TILE_N:
                continue
            valid_k = planning_kv_length(att["capacity"], kv_valid_length)
            assert valid_k is not None
            add_spec(
                IntervalClassSpec(
                    "flash_attn",
                    (att["batch"], att["query_heads"], att["kv_heads"], att["head_dim"], att["capacity"]),
                    1,
                    (
                        ("batch", att["batch"]),
                        ("query_heads", att["query_heads"]),
                        ("kv_heads", att["kv_heads"]),
                        ("head_dim", att["head_dim"]),
                        ("capacity", att["capacity"]),
                        ("valid_keys", valid_k),
                        ("kv_dtype", att["kv_dtype"]),
                        ("kv_elem_bytes", att["kv_elem_bytes"]),
                    ),
                )
            )

    return tuple(replace(spec, count=counts[ckey]) for ckey, spec in classes.items())


# --------------------------------------------------------------------------
# Diverse regime representative pruning


def _representative_candidates(
    spec: IntervalClassSpec,
    target: TargetFacts,
    tree: Any,
    *,
    max_probes: int = 3,
) -> tuple[tuple[str, Any, float], ...]:
    """Enumerate legal realizations and prune to diverse regime representatives."""
    from ...bodies.sm90.gemm import (
        FlashDecodeChoice,
        WarpRowChoice,
        legal_quack_choices,
        quack_interval_seconds,
    )

    workers = target.worker_count
    cta_smem = target.leaf_capacity_bytes

    if spec.kind == "quack_single":
        out_t = spec.param("out_tiles")
        k_t = spec.param("k_tiles")
        t_n = spec.param("tile_n")
        m_tok = spec.param("m_tokens", t_n)
        tiles_n = spec.param("tiles_n", 1)
        choices = legal_quack_choices(
            out_t,
            k_t,
            workers,
            paired=False,
            residual_add=True,
            tiles_n=tiles_n,
            token_rows=m_tok,
        )
        scored = [
            (
                f"{c.mode}:{c.splits}:{int(c.strided_ctas)}:tm{c.tile_m}:tn{c.tile_n}",
                c,
                quack_interval_seconds(c, out_t, k_t, t_n, tree, paired=False, residual_add=True),
            )
            for c in choices
        ]
        by_regime: dict[tuple[str, int], tuple[str, Any, float]] = {}
        for item in sorted(scored, key=lambda x: x[2]):
            by_regime.setdefault((item[1].mode, item[1].tile_n), item)
        unsplit = [by_regime.pop(("unsplit", 0))] if ("unsplit", 0) in by_regime else []
        others = sorted(by_regime.values(), key=lambda x: x[2])
        picked_q: list[tuple[str, Any, float]] = list(unsplit)
        seen_modes = {x[1].mode for x in picked_q}
        for item in others:
            if len(picked_q) >= max_probes:
                break
            if item[1].mode not in seen_modes:
                picked_q.append(item)
                seen_modes.add(item[1].mode)
        for item in others:
            if len(picked_q) >= max_probes:
                break
            if item[0] not in {x[0] for x in picked_q}:
                picked_q.append(item)
        return tuple(picked_q[:max_probes])

    if spec.kind == "quack_wide":
        out_t = spec.param("out_tiles")
        k_t = spec.param("k_tiles")
        t_n = spec.param("tile_n")
        tiles_n = spec.param("tiles_n", 1)
        choices = legal_quack_choices(
            out_t, k_t, workers, paired=False, residual_add=False, tiles_n=tiles_n
        )
        scored = [
            (
                f"{c.mode}:{c.splits}:tm{c.tile_m}:tn{c.tile_n}",
                c,
                quack_interval_seconds(c, out_t, k_t, t_n, tree, paired=False, residual_add=False),
            )
            for c in choices
        ]
        default = [x for x in scored if x[1].tile_m == 64]
        others = sorted([x for x in scored if x[1].tile_m != 64], key=lambda x: x[2])
        return tuple((default[:1] + others)[:max_probes])

    if spec.kind == "quack_paired":
        out_t = spec.param("out_tiles")
        k_t = spec.param("k_tiles")
        t_n = spec.param("tile_n")
        tiles_n = spec.param("tiles_n")
        choices = legal_quack_choices(
            out_t, k_t, workers, paired=True, residual_add=False, tiles_n=tiles_n
        )
        scored = sorted(
            (
                (
                    f"{c.mode}:{c.splits}",
                    c,
                    quack_interval_seconds(c, out_t, k_t, t_n, tree, paired=True, residual_add=False),
                )
                for c in choices
            ),
            key=lambda x: x[2],
        )
        unsplit = [x for x in scored if x[1].mode == "unsplit"]
        hybrids = [x for x in scored if x[1].mode == "hybrid_tail"]
        picked: list[tuple[str, Any, float]] = []
        if unsplit:
            picked.append(unsplit[0])
        if hybrids:
            picked.append(hybrids[0])
            max_fill = max(hybrids, key=lambda x: x[1].splits)
            if max_fill[0] not in {p[0] for p in picked}:
                picked.append(max_fill)
        return tuple(picked[:max_probes])

    if spec.kind == "quack_sibling":
        out_t = spec.param("out_tiles")
        k_t = spec.param("k_tiles")
        t_n = spec.param("tile_n")
        choices = legal_quack_choices(out_t, k_t, workers, is_sibling_group=True)
        scored = [
            (
                f"{c.mode}:{c.splits}",
                c,
                quack_interval_seconds(c, out_t, k_t, t_n, tree, paired=False, residual_add=False),
            )
            for c in choices
        ]
        by_regime_s: dict[str, tuple[str, Any, float]] = {}
        for item in sorted(scored, key=lambda x: x[2]):
            by_regime_s.setdefault(item[1].mode, item)
        grouped = [by_regime_s.pop("grouped")] if "grouped" in by_regime_s else []
        others = sorted(by_regime_s.values(), key=lambda x: x[2])
        return tuple((grouped + others)[:max_probes])

    if spec.kind == "flash_attn":
        (
            enumerate_flash_decode_choices,
            flash_decode_interval_seconds,
            flash_min_tile_n,
            _flash_head_dims,
            _flash_scratch_bytes,
        ) = _load_flash_helpers()
        batch = spec.param("batch")
        qh = spec.param("query_heads")
        kvh = spec.param("kv_heads")
        hd = spec.param("head_dim")
        cap = spec.param("capacity")
        valid_k = planning_kv_length(cap, spec.param("valid_keys"))
        assert valid_k is not None
        if cap < flash_min_tile_n or valid_k < flash_min_tile_n:
            fc = FlashDecodeChoice(use_flash=False)
            t = flash_decode_interval_seconds(fc, batch, qh, kvh, hd, valid_k, tree)
            return (("f0:m0:tn0:s0:q1-1", fc, t),)
        lent = min(200 * 1024, max(64 * 1024, cta_smem - 48 * 1024))
        choices = enumerate_flash_decode_choices(
            batch,
            kvh,
            hd,
            cap,
            lent,
            workers,
            valid_keys=valid_k,
            allow_non_flash=False,
            query_heads=qh,
        )
        scored = sorted(
            (
                (
                    f"f{int(c.use_flash)}:m{c.split_mode}:tn{c.tile_n}:s{c.num_stages}:q{c.q_lo}-{c.q_hi}"
                    + (":sq1" if getattr(c, "swap_qk", False) else ""),
                    c,
                    flash_decode_interval_seconds(c, batch, qh, kvh, hd, valid_k, tree),
                )
                for c in choices
            ),
            key=lambda x: x[2],
        )
        mode0_base = [
            x
            for x in scored
            if x[1].use_flash and x[1].split_mode == 0 and not getattr(x[1], "swap_qk", False)
        ]
        mode0_sq = [
            x
            for x in scored
            if x[1].use_flash and x[1].split_mode == 0 and getattr(x[1], "swap_qk", False)
        ]
        split_cands = [x for x in scored if x[1].use_flash and x[1].split_mode in (1, 2)]
        picked_f: list[tuple[str, Any, float]] = []
        if mode0_base:
            picked_f.append(mode0_base[0])
        if split_cands:
            mode2 = [x for x in split_cands if x[1].split_mode == 2]
            if mode2:
                picked_f.append(
                    max(
                        mode2,
                        key=lambda x: (
                            x[1].c_lo * x[1].q_lo + x[1].c_hi * x[1].q_hi,
                            x[1].tile_n,
                            -x[2],
                        ),
                    )
                )
            else:
                picked_f.append(split_cands[0])
        if mode0_sq and len(picked_f) < max_probes:
            picked_f.append(mode0_sq[0])
            sq_tn0 = mode0_sq[0][1].tile_n
            sq_alt = next((x for x in mode0_sq[1:] if x[1].tile_n != sq_tn0), None)
            if sq_alt is not None and len(picked_f) < max_probes:
                picked_f.append(sq_alt)
        seen_tn = {p[1].tile_n for p in picked_f if p[1].split_mode == 0}
        by_tn: dict[int, tuple[str, Any, float]] = {}
        for item in mode0_base:
            tn = item[1].tile_n
            if tn not in seen_tn and tn not in by_tn:
                by_tn[tn] = item
        if 64 in by_tn:
            s3_64 = next(
                (it for it in mode0_base if it[1].tile_n == 64 and it[1].num_stages == 3), None
            )
            if s3_64 is not None:
                by_tn[64] = s3_64
        rem_slots = max_probes - len(picked_f)
        if rem_slots > 0 and by_tn:
            tns = sorted(by_tn)
            if len(tns) <= rem_slots:
                chosen_tns = list(reversed(tns))
            else:
                tn_lo = tns[0]
                tn_hi = max(seen_tn) if seen_tn else tns[-1]
                chosen_tns = []
                if rem_slots >= 2:
                    mid_target = (tn_lo + tn_hi) // 2
                    chosen_tns.append(min(tns, key=lambda x: (abs(x - mid_target), -x)))
                if tn_lo not in chosen_tns:
                    chosen_tns.append(tn_lo)
                for tn in reversed(tns):
                    if len(chosen_tns) >= rem_slots:
                        break
                    if tn not in chosen_tns:
                        chosen_tns.append(tn)
            for tn in chosen_tns[:rem_slots]:
                picked_f.append(by_tn[tn])
        if len(picked_f) < max_probes:
            picked_labels = {p[0] for p in picked_f}
            for item in mode0_base:
                if len(picked_f) >= max_probes:
                    break
                if item[1].num_stages >= 3 and item[0] not in picked_labels:
                    picked_f.append(item)
                    picked_labels.add(item[0])
        return tuple(picked_f[:max_probes])

    if spec.kind == "wr_attn_pair":
        (
            enumerate_flash_decode_choices,
            flash_decode_interval_seconds,
            flash_min_tile_n,
            flash_head_dims,
            flash_scratch_bytes,
        ) = _load_flash_helpers()
        batch = spec.param("batch")
        qh = spec.param("query_heads")
        kvh = spec.param("kv_heads")
        hd = spec.param("head_dim")
        cap = spec.param("capacity")
        valid_k = planning_kv_length(cap, spec.param("valid_keys"))
        assert valid_k is not None
        c_cols = spec.param("cons_cols")
        c_k = spec.param("cons_k")
        items = batch * kvh
        cons_eb = int(spec.param("cons_elem_bytes", 2))
        cons_bytes = float(c_cols * c_k * cons_eb)
        sq_scratch = flash_scratch_bytes(max(1, qh // max(1, kvh)), hd, swap_qk=True)
        lent = min(212 * 1024, max(64 * 1024, (cta_smem - sq_scratch - 4096) // 4096 * 4096))
        max_r_free = warp_row_free_cta_max_rows(target)

        if cap < flash_min_tile_n:
            fc = FlashDecodeChoice(use_flash=False)
            free = max(0, workers - items)
            free_fits = free > 0 and free * 8 * max_r_free >= c_cols
            wc = WarpRowChoice(counted_mode="free_cta" if free_fits else "shared")
            t = flash_decode_interval_seconds(
                fc,
                batch,
                qh,
                kvh,
                hd,
                valid_k,
                tree,
                co_consumer_bytes=cons_bytes,
                co_consumer_free_fits=free_fits,
            )
            return ((f"nonflash:{wc.counted_mode}", (fc, wc), t),)

        fast_short_cap = fast_short_max_keys(hd)
        if (
            is_fast_short_eligible(
                batch=batch,
                head_dim=hd,
                has_rope_prologues=bool(spec.param("has_rope_prologue", True)),
                has_reduction_prologue=bool(spec.param("has_reduction_prologue", False)),
            )
            and cap <= fast_short_cap
            and valid_k <= fast_short_cap
        ):
            free_short = max(0, workers - batch * qh)
            if free_short > 0 and free_short * 8 * max_r_free >= c_cols:
                nf = FlashDecodeChoice(use_flash=False)
                wc_nf = WarpRowChoice(counted_mode="free_cta")
                t_nf = flash_decode_interval_seconds(
                    nf,
                    batch,
                    qh,
                    kvh,
                    hd,
                    valid_k,
                    tree,
                    co_consumer_bytes=cons_bytes,
                    co_consumer_free_fits=True,
                )
                return (("nonflash:free_cta", (nf, wc_nf), t_nf),)

        cands: list[tuple[str, tuple[Any, Any], float]] = []
        if valid_k <= 2048:
            nf = FlashDecodeChoice(use_flash=False)
            wc_nf = WarpRowChoice(counted_mode="shared")
            t_nf = flash_decode_interval_seconds(
                nf,
                batch,
                qh,
                kvh,
                hd,
                valid_k,
                tree,
                co_consumer_bytes=cons_bytes,
                co_consumer_free_fits=False,
            )
            cands.append(("nonflash:shared", (nf, wc_nf), t_nf))
        if cap >= flash_min_tile_n and hd in flash_head_dims:
            f_choices = enumerate_flash_decode_choices(
                batch,
                kvh,
                hd,
                cap,
                lent,
                workers,
                valid_keys=valid_k,
                allow_non_flash=False,
                query_heads=qh,
            )
            for fc in f_choices:
                if fc.split_mode == 0:
                    active_a = items
                elif fc.split_mode == 1:
                    active_a = items * fc.q_lo
                else:
                    continue
                free = max(0, workers - active_a)
                free_fits = free > 0 and free * 8 * max_r_free >= c_cols
                sq_tag = ":sq1" if getattr(fc, "swap_qk", False) else ""
                if free_fits:
                    wc = WarpRowChoice(counted_mode="free_cta")
                    t = flash_decode_interval_seconds(
                        fc,
                        batch,
                        qh,
                        kvh,
                        hd,
                        valid_k,
                        tree,
                        co_consumer_bytes=cons_bytes,
                        co_consumer_free_fits=True,
                    )
                    cands.append(
                        (f"flash:m{fc.split_mode}:tn{fc.tile_n}:st{fc.num_stages}:s{fc.q_lo}{sq_tag}:free", (fc, wc), t)
                    )
                if (not free_fits) or (
                    fc.split_mode == 1
                    and (fc.q_lo >= 8 or active_a >= max(1, workers // 2))
                    and valid_k >= 512
                ):
                    wc_s = WarpRowChoice(counted_mode="shared")
                    t_s = flash_decode_interval_seconds(
                        fc,
                        batch,
                        qh,
                        kvh,
                        hd,
                        valid_k,
                        tree,
                        co_consumer_bytes=cons_bytes,
                        co_consumer_free_fits=False,
                    )
                    cands.append(
                        (f"flash:m{fc.split_mode}:tn{fc.tile_n}:st{fc.num_stages}:s{fc.q_lo}{sq_tag}:shared", (fc, wc_s), t_s)
                    )

        cands.sort(key=lambda x: x[2])
        limit = min(max_probes, 6)
        picked_a: list[tuple[str, tuple[Any, Any], float]] = []
        picked_names: set[str] = set()

        def _take(pool: list[tuple[str, tuple[Any, Any], float]]) -> None:
            if len(picked_a) >= limit:
                return
            for item in pool:
                if item[0] not in picked_names:
                    picked_a.append(item)
                    picked_names.add(item[0])
                    return

        sq_splits_free = [
            x
            for x in cands
            if getattr(x[1][0], "swap_qk", False) and x[1][0].split_mode == 1 and "free" in x[0]
        ]
        best_tn = max(
            (x[1][0].tile_n for x in cands if getattr(x[1][0], "swap_qk", False)),
            default=128,
        )
        _take([x for x in sq_splits_free if x[1][0].q_lo == 4 and x[1][0].tile_n == best_tn])
        _take([x for x in sq_splits_free if x[1][0].q_lo == 2 and x[1][0].tile_n == best_tn])
        _take(
            [
                x
                for x in cands
                if getattr(x[1][0], "swap_qk", False)
                and x[1][0].split_mode == 0
                and x[1][0].tile_n == best_tn
                and "free" in x[0]
            ]
        )
        _take([x for x in sq_splits_free if x[1][0].q_lo >= 8 and x[1][0].tile_n == best_tn])
        _take(
            [
                x
                for x in cands
                if getattr(x[1][0], "swap_qk", False)
                and x[1][0].split_mode == 1
                and x[1][0].q_lo >= 8
                and x[1][0].tile_n == best_tn
                and "shared" in x[0]
            ]
        )
        if best_tn > 64:
            _take(
                [
                    x
                    for x in cands
                    if getattr(x[1][0], "swap_qk", False)
                    and x[1][0].split_mode == 0
                    and x[1][0].tile_n == 64
                    and "free" in x[0]
                ]
            )
            _take([x for x in sq_splits_free if x[1][0].q_lo == 4 and x[1][0].tile_n == 64])
        _take([x for x in cands if not x[1][0].use_flash and x[1][0].split_mode == 0])
        for item in cands:
            if len(picked_a) >= limit:
                break
            if item[0] not in picked_names:
                picked_a.append(item)
                picked_names.add(item[0])
        return tuple(picked_a[:limit])

    if spec.kind == "wr_counted_pair":
        p_cols = spec.param("prod_cols")
        p_k = spec.param("prod_k")
        c_cols = spec.param("cons_cols")
        c_k = spec.param("cons_k")
        p_eb = int(spec.param("prod_elem_bytes", 2))
        c_eb = int(spec.param("cons_elem_bytes", 2))
        max_smem = warp_row_max_shared_bytes(target)
        c_rs = warp_row_wave_candidates(c_cols, 1, c_k, workers, max_smem)
        p_bytes = 2.0 * p_cols * p_k * p_eb
        c_bytes = float(c_cols * c_k * c_eb)
        best_c_1w = max((r for r in c_rs if -(-c_cols // (8 * r)) <= workers), default=c_rs[-1])
        share = c_bytes / (p_bytes + c_bytes)
        cons_ctas = min(workers - 8, max(8, round(workers * share)))
        rates = tree.body("gemm")
        start_s = rates.get("start_s", 1.4e-6)
        t_shared = start_s + (p_bytes + c_bytes) / tree.read_bandwidth(workers)
        wc_1w = WarpRowChoice(
            rows_per_warp=0,
            consumer_rows_per_warp=best_c_1w,
            norm_staging=True,
            counted_mode="shared",
        )
        share_bw = tree.read_share(workers)
        t_part = (
            max(
                p_bytes / max(1.0, share_bw * (workers - cons_ctas)),
                c_bytes / max(1.0, share_bw * cons_ctas),
            )
            + start_s
        )
        wc_part = WarpRowChoice(
            norm_staging=True, counted_mode="partition", consumer_ctas=cons_ctas
        )
        wr_cands: list[tuple[str, Any, float]] = [(f"shared:cR{best_c_1w}:n1", wc_1w, t_shared)]
        sk_smem = warp_row_counted_bytes(target)
        for sk in (2, 4):
            if c_k >= 4096 and workers % sk == 0 and c_k % (sk * 8) == 0:
                n_ctas = workers // sk
                eff_k = c_k // sk
                sk_r = -(-c_cols // (n_ctas * 8))
                if (
                    1 <= sk_r <= WARP_ROW_PARTITION_MAX_ROWS
                    and body_bytes(
                        256,
                        WARP_ROW_MIN_STAGES,
                        sk_r,
                        1,
                        warp_row_vectors(sk_r, 1, target=target, threads=256),
                        eff_k,
                    )
                    <= sk_smem
                ):
                    wc_sk = WarpRowChoice(
                        rows_per_warp=0,
                        consumer_rows_per_warp=best_c_1w,
                        norm_staging=True,
                        counted_mode="shared",
                        consumer_split_k=sk,
                    )
                    floor_s = (p_bytes + c_bytes) / tree.read_bandwidth(workers)
                    wr_cands.append(
                        (
                            f"shared:cR{best_c_1w}:sk{sk}:n1",
                            wc_sk,
                            max(floor_s, t_shared - 0.1e-6),
                        )
                    )
        wr_cands.append((f"part:{cons_ctas}:n1", wc_part, t_part))
        return tuple(wr_cands[: min(max(max_probes, 5), len(wr_cands))])

    if spec.kind == "wr_sibling_group":
        tot_cols = spec.param("total_cols")
        k_val = spec.param("k")
        eb = int(spec.param("elem_bytes", 2))
        max_smem = warp_row_max_shared_bytes(target)
        r_cands = warp_row_wave_candidates(tot_cols, 1, k_val, workers, max_smem)
        best_1w = max((r for r in r_cands if -(-tot_cols // (8 * r)) <= workers), default=r_cands[-1])
        bytes_t = float(tot_cols * k_val * eb)
        t_base = bytes_t / tree.read_bandwidth(min(workers, max(1, -(-tot_cols // (8 * best_1w)))))
        return (
            (
                f"grp:R{best_1w}:n1",
                WarpRowChoice(rows_per_warp=0, norm_staging=True, group_siblings=True),
                t_base,
            ),
        )

    return ()


# --------------------------------------------------------------------------
# Join & top-level autotune entrypoint


def _join_to_options(
    base_options: Any,
    specs: tuple[IntervalClassSpec, ...],
    chosen: dict[Any, Any],
    sibling_value_ids: dict[str, list[str]] | None = None,
) -> Any:
    quack_map = dict(base_options.quack_choices)
    flash_map = dict(base_options.flash_choices)
    wr_map = dict(base_options.warp_row_choices)
    prog_splits = dict(base_options.program_splits)
    for spec in specs:
        pick = chosen.get(spec.signature)
        if pick is None:
            continue
        if spec.kind in {"quack_single", "quack_paired", "quack_wide"}:
            quack_map[spec.key] = pick
        elif spec.kind == "quack_sibling":
            quack_map[spec.key] = pick
            if sibling_value_ids and spec.signature in sibling_value_ids:
                split_val = int(pick.splits) if pick.mode == "split_k" else 1
                for vid in sibling_value_ids[spec.signature]:
                    prog_splits[vid] = split_val
        elif spec.kind == "flash_attn":
            flash_map[spec.key] = pick
        elif spec.kind == "wr_attn_pair":
            fc, wc = pick
            f_key = (
                spec.param("batch"),
                spec.param("query_heads"),
                spec.param("kv_heads"),
                spec.param("head_dim"),
                spec.param("capacity"),
            )
            flash_map[f_key] = fc
            wr_map[spec.key] = wc
        elif spec.kind in {"wr_counted_pair", "wr_sibling_group"}:
            wr_map[spec.key] = pick
    return replace(
        base_options,
        program_splits=tuple(sorted(prog_splits.items())),
        quack_choices=tuple(sorted(quack_map.items())),
        flash_choices=tuple(sorted(flash_map.items())),
        warp_row_choices=tuple(sorted(wr_map.items())),
    )


def autotune_hopper_options(
    graph: Any,
    target: TargetFacts,
    policy: SelectionPolicy,
    example_inputs: Any = (),
    *,
    max_probes: int = 4,
    probe_runner: Any = None,
) -> tuple[Any, ...]:
    """Return 1..2 Pareto-ranked ``HopperLaunchOptions`` for ``graph``."""
    from ...bodies.sm90.gemm import HopperLaunchOptions

    del example_inputs
    tree = policy.device
    if tree is None or not getattr(tree, "measured", False):
        return ()
    base_options = policy.target_options
    if not isinstance(base_options, HopperLaunchOptions):
        return ()

    sibling_value_ids: dict[str, list[str]] = {}
    specs = extract_interval_classes(
        graph,
        target,
        policy,
        base_options.swap_ab_rows,
        kv_valid_length=policy.kv_valid_length,
        sibling_value_ids_out=sibling_value_ids,
    )
    if not specs:
        return (base_options,)

    machine = cached_machine_model()
    device_key = machine.fingerprint.key if machine is not None else tree.digest
    l2_bytes = (
        machine.fingerprint.l2_cache_bytes
        if machine is not None
        else int(tree.levels[1].capacity_bytes)
        if len(tree.levels) > 1
        else (32 << 20)
    )
    impl_sha = implementation_digest()
    kind_caches: dict[str, dict[str, dict[str, Any]]] = {}
    dirty_kinds: set[str] = set()
    run_probe = measure_probe if probe_runner is None else probe_runner
    reg_cap = float(target.max_registers_per_thread)
    spill_guard = min(216.0, reg_cap - 39.0) if reg_cap > 64.0 else reg_cap

    shape_classes: list[ShapeClass] = []
    workers = target.worker_count

    for spec in specs:
        sol_s = spec_sol_seconds(spec, tree, workers)
        expanded_limit = max(max_probes, 6)
        all_reps = _representative_candidates(spec, target, tree, max_probes=expanded_limit)
        if not all_reps:
            continue
        if spec.kind not in kind_caches:
            kind_caches[spec.kind] = load_cache(f"{device_key}.{spec.kind}", impl_sha)
        class_entries = kind_caches[spec.kind].setdefault(spec.signature, {})

        measured_cands: list[Candidate] = []
        est_cands: list[Candidate] = []
        probeable = spec.kind in _PROBEABLE_KINDS
        best_measured_s: float | None = None

        for idx, (label, choice_obj, est_s) in enumerate(all_reps):
            if idx >= max_probes and (
                best_measured_s is None
                or sol_s <= 0.0
                or (sol_s / best_measured_s) >= SOL_GAP_EXPAND
            ):
                break
            cached = class_entries.get(label)
            if (
                cached is None
                and idx > 0
                and best_measured_s is not None
                and sol_s > 0.0
                and (sol_s / best_measured_s) >= SOL_HIGH_STOP
            ):
                continue
            if cached is None and len(all_reps) > 1 and probeable:
                measured = run_probe(spec, choice_obj, target, tree, l2_bytes)
                if measured is not None:
                    class_entries[label] = measured
                    cached = measured
                    dirty_kinds.add(spec.kind)
            if cached is not None:
                cand_s = float(cached["interval_us"]) * 1e-6
                if best_measured_s is None or cand_s < best_measured_s:
                    best_measured_s = cand_s
                measured_cands.append(
                    Candidate(
                        choice_obj,
                        cand_s,
                        {"smem": float(cached["smem"]), "regs": float(cached["regs"])},
                    )
                )
            else:
                est_cands.append(Candidate(choice_obj, float(est_s), {"smem": 0.0, "regs": 0.0}))

        if measured_cands:
            if len(measured_cands) >= 2:
                default_cand = measured_cands[0]
                default_regs = default_cand.reservations.get("regs", 0.0)
                cands = [default_cand] + [
                    cand
                    for cand in measured_cands[1:]
                    if cand.time_s < default_cand.time_s * (1.0 - MEASURED_MARGIN)
                    or (
                        default_regs > spill_guard
                        and cand.reservations.get("regs", 0.0) < default_regs
                        and cand.time_s <= default_cand.time_s * 1.10
                    )
                ]
            else:
                cands = measured_cands
        else:
            cands = est_cands
        if cands:
            shape_classes.append(ShapeClass(spec.signature, spec.count, tuple(cands)))

    for kind in dirty_kinds:
        save_cache(f"{device_key}.{kind}", impl_sha, kind_caches[kind])
    if not shape_classes:
        return (base_options,)

    joins = top_k_joins(
        shape_classes,
        capacity={"smem": float(target.leaf_capacity_bytes), "regs": reg_cap},
        k=3,
        margin=0.0,
    )
    if not joins:
        return (base_options,)

    options_list: list[Any] = [
        _join_to_options(base_options, specs, dict(joins[0].choices), sibling_value_ids)
    ]
    top_regs = joins[0].reservations.get("regs", 0.0)
    if top_regs > spill_guard and len(joins) > 1:
        alt = next((j for j in joins[1:] if j.reservations.get("regs", 0.0) <= spill_guard), None)
        if alt is None:
            lower = [j for j in joins[1:] if j.reservations.get("regs", 0.0) < top_regs]
            alt = min(lower, key=lambda j: j.reservations.get("regs", 0.0)) if lower else None
        if alt is not None:
            alt_opt = _join_to_options(base_options, specs, dict(alt.choices), sibling_value_ids)
            if alt_opt != options_list[0]:
                options_list.append(alt_opt)
    return tuple(options_list)


__all__ = [
    "MEASURED_MARGIN",
    "SOL_GAP_EXPAND",
    "SOL_HIGH_STOP",
    "IntervalClassSpec",
    "autotune_hopper_options",
    "extract_interval_classes",
]
