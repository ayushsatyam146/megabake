"""Compile-time Hopper (sm90a) interval shape-class exploratory autotuner.

Extracts the unique repeating barrier-interval shape classes from a captured
graph (typically 4-6 classes for an LLM), enumerates all mathematically and
hardware-legal realizations with zero hardcoded partition ratios, prunes to top
diverse regime representatives using the calibrated ``DeviceTree`` cost model,
benchmarks uncached candidates inside a stacked cold-HBM cooperative table
micro-megakernel, persists measured ``(interval_us, regs, smem_bytes)`` on disk
keyed by ``(DeviceFingerprint, implementation_sha256, class_signature)``, and
joins the classes globally via ``search.top_k_joins`` across shared SMEM and
register reservations.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any

from ...interface import SelectionPolicy, TargetFacts
from .flash_attention import FLASH_MIN_TILE_N, flash_scratch_bytes
from .flash_decode import enumerate_flash_decode_choices, flash_decode_interval_seconds
from .gemm import (
    FlashDecodeChoice,
    HopperLaunchOptions,
    QuackShapeChoice,
    WarpRowChoice,
    add_residual_enabled,
    legal_quack_choices,
    paired_contraction,
    quack_interval_seconds,
    residual_add_input,
    swap_ab_rows,
    wants_swap_ab,
)
from .quack_table import shared_capacity

AUTOTUNE_CACHE_SCHEMA = 4
MEASURED_MARGIN = 0.01


def _cache_dir() -> Path:
    root = os.environ.get("MEGABAKE_AUTOTUNE_CACHE")
    if root:
        return Path(root)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "megabake" / "autotune"


def implementation_digest() -> str:
    """SHA-256 of the Hopper kernels and codegen files affecting timing."""
    here = Path(__file__).resolve().parent
    cuda_dir = here.parent
    files = (
        here / "autotune.py",
        here / "gemm.py",
        here / "quack_gemm.py",
        here / "quack_table.py",
        here / "flash_decode.py",
        here / "flash_attention.py",
        cuda_dir / "codegen.py",
        cuda_dir / "contraction.py",
        cuda_dir / "attention_common.py",
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes() if path.is_file() else b"<missing>")
    return digest.hexdigest()[:16]


def _cache_path(device_key: str) -> Path:
    return _cache_dir() / f"{device_key}.json"


def load_cache(device_key: str, impl_sha: str) -> dict[str, dict[str, Any]]:
    path = _cache_path(device_key)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    if (
        not isinstance(data, dict)
        or data.get("schema") != AUTOTUNE_CACHE_SCHEMA
        or data.get("device_key") != device_key
        or data.get("impl_sha") != impl_sha
        or not isinstance(data.get("entries"), dict)
    ):
        return {}
    return data["entries"]


def save_cache(device_key: str, impl_sha: str, entries: dict[str, dict[str, Any]]) -> None:
    path = _cache_path(device_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": AUTOTUNE_CACHE_SCHEMA,
        "device_key": device_key,
        "impl_sha": impl_sha,
        "entries": entries,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".autotune_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class IntervalClassSpec:
    """One unique tunable interval shape class extracted from a model graph."""

    kind: str  # "quack_single" | "quack_paired" | "flash_attn" | "wr_attn_pair" | "wr_counted_pair" | "wr_sibling_group"
    key: tuple[Any, ...]
    count: int
    params: tuple[tuple[str, Any], ...]

    @property
    def signature(self) -> str:
        raw = json.dumps({"kind": self.kind, "key": self.key, "params": self.params}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def param(self, name: str, default: Any = None) -> Any:
        for k, v in self.params:
            if k == name:
                return v
        return default


def _reduction_size(program: Any) -> int:
    return next(
        d.size for d in program.iteration_domains if d.axis in program.reduction_axes
    )


def _attention_specs(graph: Any) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for region in graph.regions:
        semantics = region.semantics
        if semantics is None or getattr(semantics, "cache", None) is None:
            continue
        if semantics.cache.policy != "stateful":
            continue
        program = region.tensor_programs[0] if region.tensor_programs else None
        if program is None:
            continue
        g = semantics.grouping
        k_load = next((ld for ld in program.loads if ld.id == "attention:k"), None)
        cap = (
            k_load.source_shape[2]
            if k_load is not None and k_load.source_shape and len(k_load.source_shape) >= 3
            else None
        )
        if cap is None:
            continue
        specs.append(
            {
                "region_id": region.id,
                "output_id": program.store.value_id,
                "batch": g.batch,
                "query_heads": g.query_heads,
                "kv_heads": g.kv_heads,
                "head_dim": g.head_dim,
                "capacity": cap,
            }
        )
    return specs


def extract_interval_classes(
    graph: Any,
    target: TargetFacts,
    policy: SelectionPolicy,
    token_rows: int,
    *,
    kv_valid_length: int | None = None,
    sibling_value_ids_out: dict[str, list[str]] | None = None,
) -> tuple[IntervalClassSpec, ...]:
    """Deduplicate a post-fusion, post-selection decode graph into its unique
    tunable Hopper interval shape classes."""
    from ....planner import select_bodies
    from ....schedule import derive_dependencies, make_phase_schedule
    from ..contraction import is_warp_row_body

    if policy.mode != "decode":
        return ()
    workers = target.multiprocessor_count
    base_options = policy.target_options
    if isinstance(base_options, HopperLaunchOptions):
        seed_options = replace(
            base_options,
            quack_choices=(),
            flash_choices=(),
            warp_row_choices=(),
        )
    else:
        seed_options = base_options
    seed_policy = replace(
        policy,
        target_options=seed_options,
        autotuned_variants=(),
    )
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
        val = values.get(value_id)
        if val is None:
            return value_id
        return val.storage_relation.storage_id or value_id

    def attn_info(sel: Any) -> dict[str, Any] | None:
        att = getattr(getattr(sel.body, "semantic", None), "semantics", None)
        if att is None or getattr(att, "cache", None) is None or att.cache.policy != "stateful":
            return None
        k_load = next((ld for ld in sel.program.loads if ld.id == "attention:k"), None)
        if k_load is None or not k_load.source_shape or len(k_load.source_shape) < 3:
            return None
        g = att.grouping
        return {
            "batch": g.batch,
            "query_heads": g.query_heads,
            "kv_heads": g.kv_heads,
            "head_dim": g.head_dim,
            "capacity": k_load.source_shape[2],
        }

    # Partition scheduled phases into barrier intervals.
    intervals: list[list[Any]] = []
    current: list[Any] = []
    for phase in schedule.phases:
        current.append(phase)
        if phase.barrier is not None:
            intervals.append(current)
            current = []
    if current:
        intervals.append(current)

    classes: dict[tuple[str, tuple[Any, ...]], IntervalClassSpec] = {}
    counts: dict[tuple[str, tuple[Any, ...]], int] = {}

    def add_spec(spec: IntervalClassSpec) -> None:
        ckey = (spec.kind, spec.key)
        counts[ckey] = counts.get(ckey, 0) + 1
        classes.setdefault(ckey, spec)

    has_b1 = any(is_warp_row_body(s.body) for s in selection.selections)
    use_quack = any(s.body.provider == "quack_sm90" for s in selection.selections)
    attn_pair_regions: set[str] = set()

    if use_quack:
        # Detect horizontal sibling groups (e.g. [Q, K, V]) sharing one
        # activation in a barrier interval so the autotuner chooses between
        # single-phase run_grouped_table and split-K rather than hardcoding.
        sibling_regions: set[str] = set()
        for interval in intervals:
            groups: dict[tuple[str, int], list[Any]] = {}
            for phase in interval:
                if phase.recompute or phase.counted or phase.body.provider != "quack_sm90":
                    continue
                sel = selected[phase.region_id]
                prog = sel.program
                if (
                    prog.family != "contraction"
                    or len(prog.store.shape) != 2
                    or prog.store.shape[0] <= 1
                    or paired_contraction(prog)
                    or (add_residual_enabled() and residual_add_input(prog) is not None)
                ):
                    continue
                k_val = _reduction_size(prog)
                if prog.store.shape[1] % 64 or k_val % 64:
                    continue
                groups.setdefault((storage_of(prog.loads[0].value_id), k_val), []).append(phase)
            for (_, k_val), grp in groups.items():
                if len(grp) < 2:
                    continue
                sibling_regions.update(p.region_id for p in grp)
                progs = [selected[p.region_id].program for p in grp]
                rows = progs[0].store.shape[0]
                if any(pr.store.shape[0] != rows for pr in progs):
                    continue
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
                    ),
                )
                add_spec(spec)
                if sibling_value_ids_out is not None:
                    sibling_value_ids_out.setdefault(spec.signature, []).extend(
                        pr.store.value_id for pr in progs
                    )

        for phase in schedule.phases:
            if phase.recompute or phase.body.provider != "quack_sm90":
                continue
            if phase.region_id in sibling_regions:
                continue
            p = selected[phase.region_id].program
            if not p.store.shape or len(p.store.shape) != 2 or p.store.shape[0] <= 1:
                continue
            rows, cols = p.store.shape
            k = _reduction_size(p)
            if cols % 64 or k % 64:
                continue
            paired = paired_contraction(p)
            residual = add_residual_enabled() and residual_add_input(p) is not None
            tiles_n = -(-rows // token_rows)
            out_tiles = (cols // 64) * tiles_n
            k_tiles = k // 64
            if paired and tiles_n == 1 and out_tiles > workers and (out_tiles % workers) > 0:
                key = (out_tiles, k_tiles, True, False, False)
                add_spec(
                    IntervalClassSpec(
                        "quack_paired",
                        key,
                        1,
                        (
                            ("m_tokens", rows),
                            ("k", k),
                            ("n", cols),
                            ("tile_n", token_rows),
                            ("out_tiles", out_tiles),
                            ("k_tiles", k_tiles),
                            ("tiles_n", tiles_n),
                            ("paired", True),
                            ("residual_add", False),
                        ),
                    )
                )
            elif not paired and residual and 0 < out_tiles < workers:
                key = (out_tiles, k_tiles, False, True, False)
                add_spec(
                    IntervalClassSpec(
                        "quack_single",
                        key,
                        1,
                        (
                            ("m_tokens", rows),
                            ("k", k),
                            ("n", cols),
                            ("tile_n", token_rows),
                            ("out_tiles", out_tiles),
                            ("k_tiles", k_tiles),
                            ("tiles_n", tiles_n),
                            ("paired", False),
                            ("residual_add", True),
                        ),
                    )
                )
            elif not paired and not residual and tiles_n == 1 and out_tiles > workers and (out_tiles % 2) == 0:
                key = (out_tiles, k_tiles, False, False, False)
                add_spec(
                    IntervalClassSpec(
                        "quack_wide",
                        key,
                        1,
                        (
                            ("m_tokens", rows),
                            ("k", k),
                            ("n", cols),
                            ("tile_n", token_rows),
                            ("out_tiles", out_tiles),
                            ("k_tiles", k_tiles),
                            ("tiles_n", tiles_n),
                            ("paired", False),
                            ("residual_add", False),
                        ),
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
                c_k = _reduction_size(cons_sel.program)
                valid_k = min(att["capacity"], kv_valid_length) if kv_valid_length else att["capacity"]
                key = ("attn_consumer", items, c_cols, c_k)
                add_spec(
                    IntervalClassSpec(
                        "wr_attn_pair",
                        key,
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
                        ),
                    )
                )
            elif prod_sel.program.family == "contraction" and paired_contraction(prod_sel.program):
                used_regions.add(prod_id)
                used_regions.add(phase.region_id)
                p_cols = prod_sel.program.store.shape[1]
                p_k = _reduction_size(prod_sel.program)
                c_cols = cons_sel.program.store.shape[1]
                c_k = _reduction_size(cons_sel.program)
                key = ("counted_pair", p_cols, p_k, c_cols, c_k)
                add_spec(
                    IntervalClassSpec(
                        "wr_counted_pair",
                        key,
                        1,
                        (
                            ("prod_cols", p_cols),
                            ("prod_k", p_k),
                            ("cons_cols", c_cols),
                            ("cons_k", c_k),
                            ("paired", True),
                        ),
                    )
                )

        # Sibling warp-row groups (e.g. [Q, K, V]) sharing one activation in an interval.
        for iv_idx, interval in enumerate(intervals):
            groups = {}
            for phase in interval:
                if (
                    phase.recompute
                    or phase.counted
                    or phase.region_id in used_regions
                    or not is_warp_row_body(phase.body)
                    or phase.body.provider != "contraction"
                ):
                    continue
                prog = selected[phase.region_id].program
                if paired_contraction(prog) or len(prog.store.shape) != 2:
                    continue
                k_val = _reduction_size(prog)
                groups.setdefault((iv_idx, storage_of(prog.loads[0].value_id), k_val), []).append(
                    prog
                )
            for (_, _, k_val), grp in groups.items():
                if len(grp) >= 2:
                    tot_cols = sum(p.store.shape[1] for p in grp)
                    key = ("sibling_group", tot_cols, k_val)
                    add_spec(
                        IntervalClassSpec(
                            "wr_sibling_group",
                            key,
                            1,
                            (
                                ("cols", tuple(p.store.shape[1] for p in grp)),
                                ("total_cols", tot_cols),
                                ("k", k_val),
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
            key = (att["batch"], att["query_heads"], att["kv_heads"], att["head_dim"], att["capacity"])
            valid_k = min(att["capacity"], kv_valid_length) if kv_valid_length else att["capacity"]
            add_spec(
                IntervalClassSpec(
                    "flash_attn",
                    key,
                    1,
                    (
                        ("batch", att["batch"]),
                        ("query_heads", att["query_heads"]),
                        ("kv_heads", att["kv_heads"]),
                        ("head_dim", att["head_dim"]),
                        ("capacity", att["capacity"]),
                        ("valid_keys", valid_k),
                    ),
                )
            )
    return tuple(replace(spec, count=counts[ckey]) for ckey, spec in classes.items())


def _representative_candidates(
    spec: IntervalClassSpec,
    target: TargetFacts,
    tree: Any,
    *,
    max_probes: int = 3,
) -> tuple[tuple[str, Any, float], ...]:
    """Enumerate all legal realizations and prune to the top ``max_probes``
    diverse regime representatives scored by ``DeviceTree``."""
    from ..contraction import (
        warp_row_max_shared_bytes,
        warp_row_wave_candidates,
    )

    workers = target.multiprocessor_count
    cta_smem = target.max_shared_memory_per_cta
    # Safe lent SMEM budget for FlashDecode inside a table launch.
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
        # Keep default unsplit (tile_n=0) at index 0 for empirical noise-margin gating.
        unsplit = [by_regime.pop(("unsplit", 0))] if ("unsplit", 0) in by_regime else []
        others = sorted(by_regime.values(), key=lambda x: x[2])
        # When max_probes <= 3, ensure distinct modes (unsplit, split_k, stream_k)
        # are covered before adding duplicate-mode tile_n variants.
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
        choices = legal_quack_choices(out_t, k_t, workers, paired=True, residual_add=False, tiles_n=tiles_n)
        scored = [
            (
                f"{c.mode}:{c.splits}",
                c,
                quack_interval_seconds(c, out_t, k_t, t_n, tree, paired=True, residual_add=False),
            )
            for c in choices
        ]
        scored.sort(key=lambda x: x[2])
        unsplit = [x for x in scored if x[1].mode == "unsplit"]
        hybrids = [x for x in scored if x[1].mode == "hybrid_tail"]
        picked: list[tuple[str, Any, float]] = []
        if unsplit:
            picked.append(unsplit[0])
        if hybrids:
            picked.append(hybrids[0])
            # Also include the maximal-SM-fill hybrid_tail split if different.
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
        by_regime: dict[str, tuple[str, Any, float]] = {}
        for item in sorted(scored, key=lambda x: x[2]):
            by_regime.setdefault(item[1].mode, item)
        grouped = [by_regime.pop("grouped")] if "grouped" in by_regime else []
        others = sorted(by_regime.values(), key=lambda x: x[2])
        return tuple((grouped + others)[:max_probes])

    if spec.kind == "flash_attn":
        batch = spec.param("batch")
        qh = spec.param("query_heads")
        kvh = spec.param("kv_heads")
        hd = spec.param("head_dim")
        cap = spec.param("capacity")
        valid_k = spec.param("valid_keys")
        # Sub-tile active context uses attention_stateful_decode_rows with 0 probes.
        if valid_k < FLASH_MIN_TILE_N:
            fc = FlashDecodeChoice(use_flash=False)
            t = flash_decode_interval_seconds(fc, batch, qh, kvh, hd, valid_k, tree)
            return (("f0:m0:tn0:s0:q1-1", fc, t),)
        # Typical lent SMEM when sharing with quack on Hopper.
        lent = min(200 * 1024, max(64 * 1024, cta_smem - 48 * 1024))
        choices = enumerate_flash_decode_choices(
            batch, kvh, hd, cap, lent, workers, valid_keys=valid_k, allow_non_flash=False, query_heads=qh
        )
        scored = [
            (
                f"f{int(c.use_flash)}:m{c.split_mode}:tn{c.tile_n}:s{c.num_stages}:q{c.q_lo}-{c.q_hi}"
                + (":sq1" if getattr(c, "swap_qk", False) else ""),
                c,
                flash_decode_interval_seconds(c, batch, qh, kvh, hd, valid_k, tree),
            )
            for c in choices
        ]
        scored.sort(key=lambda x: x[2])
        mode0_base = [x for x in scored if x[1].use_flash and x[1].split_mode == 0 and not getattr(x[1], "swap_qk", False)]
        mode0_sq = [x for x in scored if x[1].use_flash and x[1].split_mode == 0 and getattr(x[1], "swap_qk", False)]
        mode0 = mode0_base
        split_cands = [x for x in scored if x[1].use_flash and x[1].split_mode in (1, 2)]
        picked: list[tuple[str, Any, float]] = []
        if mode0_base:
            picked.append(mode0_base[0])
        if split_cands:
            mode2 = [x for x in split_cands if x[1].split_mode == 2]
            if mode2:
                full_fill = max(
                    mode2,
                    key=lambda x: (x[1].c_lo * x[1].q_lo + x[1].c_hi * x[1].q_hi, x[1].tile_n, -x[2]),
                )
                picked.append(full_fill)
            else:
                picked.append(split_cands[0])
        # Always include top swap_qk (small-GQA low-register path) when available,
        # plus a distinct smaller-tile_n swap_qk (e.g. tn=64 vs tn=128) when probe
        # budget allows, since smaller tile_n reduces post-barrier HBM queue bursts.
        if mode0_sq and len(picked) < max_probes:
            picked.append(mode0_sq[0])
            sq_tn0 = mode0_sq[0][1].tile_n
            sq_alt = next((x for x in mode0_sq[1:] if x[1].tile_n != sq_tn0), None)
            if sq_alt is not None and len(picked) < max_probes:
                picked.append(sq_alt)
        # Always include distinct lower-register (smaller tile_n) unsplit options
        # AND deeper pipeline stages (s=3) across the legal range up to max_probes
        # so the autotuner empirically discovers stage-depth wins (e.g. tn=64, s=3).
        seen_tn = {p[1].tile_n for p in picked if p[1].split_mode == 0}
        by_tn: dict[int, tuple[str, Any, float]] = {}
        for item in mode0:
            tn = item[1].tile_n
            if tn not in seen_tn and tn not in by_tn:
                by_tn[tn] = item
        # Prefer 3-stage pipeline for small tile_n=64 where 2 stages under-hide HBM latency.
        if 64 in by_tn:
            s3_64 = next((it for it in mode0 if it[1].tile_n == 64 and it[1].num_stages == 3), None)
            if s3_64 is not None:
                by_tn[64] = s3_64
        rem_slots = max_probes - len(picked)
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
                    mid_tn = min(tns, key=lambda x: (abs(x - mid_target), -x))
                    chosen_tns.append(mid_tn)
                if tn_lo not in chosen_tns:
                    chosen_tns.append(tn_lo)
                for tn in reversed(tns):
                    if len(chosen_tns) >= rem_slots:
                        break
                    if tn not in chosen_tns:
                        chosen_tns.append(tn)
            for tn in chosen_tns[:rem_slots]:
                picked.append(by_tn[tn])
        if len(picked) < max_probes:
            picked_labels = {p[0] for p in picked}
            for item in mode0:
                if len(picked) >= max_probes:
                    break
                if item[1].num_stages >= 3 and item[0] not in picked_labels:
                    picked.append(item)
                    picked_labels.add(item[0])
        return tuple(picked[:max_probes])

    if spec.kind == "wr_attn_pair":
        from ..contraction import warp_row_free_cta_max_rows

        batch = spec.param("batch")
        qh = spec.param("query_heads")
        kvh = spec.param("kv_heads")
        hd = spec.param("head_dim")
        cap = spec.param("capacity")
        valid_k = spec.param("valid_keys")
        c_cols = spec.param("cons_cols")
        c_k = spec.param("cons_k")
        items = batch * kvh
        cons_bytes = c_cols * c_k * 2.0
        lent = min(200 * 1024, max(64 * 1024, cta_smem - 48 * 1024))
        max_r_smem = max(1, (cta_smem - 8192 - 16384 - 4 * 64 * hd * 2) // 16384)
        max_r_free = min(warp_row_free_cta_max_rows(target), max_r_smem)
        # Include nonflash candidate for short/medium context; when cap >= FLASH_MIN_TILE_N
        # also let FlashDecode (especially swap_qk) compete even if trace-time valid_k < 64,
        # because decode context grows across subsequent tokens.
        if cap < FLASH_MIN_TILE_N:
            fc = FlashDecodeChoice(use_flash=False)
            free = max(0, workers - items)
            free_fits = free > 0 and free * 8 * max_r_free >= c_cols
            wc = WarpRowChoice(counted_mode="free_cta" if free_fits else "shared")
            t = flash_decode_interval_seconds(
                fc, batch, qh, kvh, hd, valid_k, tree,
                co_consumer_bytes=cons_bytes, co_consumer_free_fits=free_fits,
            )
            return (("nonflash:" + wc.counted_mode, (fc, wc), t),)
        # At short B=1 decode contexts (valid_k <= 256, D in {64, 128}), CUDA-core
        # decode attention runs the pre-turnstile K/V-overlapped fast path on
        # batch*qh CTAs while free CTAs preload 100% of o_proj weights at 226
        # registers (avoiding FlashDecode's global 128-reg cap on QKV/MLP).
        if (
            os.environ.get("MEGABAKE_ATTN_FAST_SHORT", "1") == "1"
            and batch == 1
            and hd in {64, 128}
            and valid_k <= min(256, 32768 // (hd * 2))
        ):
            free_short = max(0, workers - batch * qh)
            if free_short > 0 and free_short * 8 * max_r_free >= c_cols:
                nf = FlashDecodeChoice(use_flash=False)
                wc_nf = WarpRowChoice(counted_mode="free_cta")
                t_nf = flash_decode_interval_seconds(
                    nf, batch, qh, kvh, hd, valid_k, tree,
                    co_consumer_bytes=cons_bytes, co_consumer_free_fits=True,
                )
                return (("nonflash:free_cta", (nf, wc_nf), t_nf),)
        cands: list[tuple[str, tuple[FlashDecodeChoice, WarpRowChoice], float]] = []
        if valid_k <= 2048:
            nf = FlashDecodeChoice(use_flash=False)
            wc_nf = WarpRowChoice(counted_mode="shared")
            t_nf = flash_decode_interval_seconds(
                nf, batch, qh, kvh, hd, valid_k, tree,
                co_consumer_bytes=cons_bytes, co_consumer_free_fits=False,
            )
            cands.append(("nonflash:shared", (nf, wc_nf), t_nf))
        if cap >= FLASH_MIN_TILE_N:
            f_choices = enumerate_flash_decode_choices(
                batch, kvh, hd, cap, lent, workers, valid_keys=valid_k, allow_non_flash=False, query_heads=qh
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
                        fc, batch, qh, kvh, hd, valid_k, tree,
                        co_consumer_bytes=cons_bytes, co_consumer_free_fits=True,
                    )
                    cands.append((f"flash:m{fc.split_mode}:tn{fc.tile_n}:st{fc.num_stages}:s{fc.q_lo}{sq_tag}:free", (fc, wc), t))
                else:
                    wc = WarpRowChoice(counted_mode="shared")
                    t = flash_decode_interval_seconds(
                        fc, batch, qh, kvh, hd, valid_k, tree,
                        co_consumer_bytes=cons_bytes, co_consumer_free_fits=False,
                    )
                    cands.append((f"flash:m{fc.split_mode}:tn{fc.tile_n}:st{fc.num_stages}:s{fc.q_lo}{sq_tag}:shared", (fc, wc), t))
        cands.sort(key=lambda x: x[2])
        # Probe diverse regimes: swap_qk Split-KV across distinct split counts
        # (e.g. s=2, s=4, s=8), swap_qk unsplit, and nonflash.
        limit = min(max_probes, 6)
        picked: list[tuple[str, tuple[FlashDecodeChoice, WarpRowChoice], float]] = []
        picked_names: set[str] = set()

        def _take(pool: list[tuple[str, tuple[FlashDecodeChoice, WarpRowChoice], float]]) -> None:
            if len(picked) >= limit:
                return
            for item in pool:
                if item[0] not in picked_names:
                    picked.append(item)
                    picked_names.add(item[0])
                    return

        sq_splits_free = [
            x for x in cands if getattr(x[1][0], "swap_qk", False) and x[1][0].split_mode == 1 and "free" in x[0]
        ]
        sq_splits_shared = [
            x for x in cands if getattr(x[1][0], "swap_qk", False) and x[1][0].split_mode == 1 and "shared" in x[0]
        ]
        # Take up to 2 distinct split counts (free_cta) + m0 + nonflash so
        # max_probes=4 always compares Split-KV swap_qk against unsplit swap_qk.
        target_splits = (4, 8, 2) if valid_k >= 2048 else (4, 2, 8)
        seen_s: set[int] = set()
        for target_s in target_splits:
            if len(seen_s) >= 2:
                break
            cand_s = [x for x in sq_splits_free if x[1][0].q_lo == target_s]
            if cand_s:
                _take(cand_s)
                seen_s.add(target_s)
        _take([x for x in cands if getattr(x[1][0], "swap_qk", False) and x[1][0].split_mode == 0 and x[1][0].tile_n == 128 and "free" in x[0]])
        _take([x for x in cands if not x[1][0].use_flash])
        _take([x for x in cands if getattr(x[1][0], "swap_qk", False) and x[1][0].split_mode == 0 and x[1][0].tile_n == 64 and "free" in x[0]])
        if sq_splits_shared:
            _take(sq_splits_shared)
        for item in cands:
            if len(picked) >= limit:
                break
            if item[0] not in picked_names:
                picked.append(item)
                picked_names.add(item[0])
        return tuple(picked[:limit])

    if spec.kind == "wr_counted_pair":
        p_cols = spec.param("prod_cols")
        p_k = spec.param("prod_k")
        c_cols = spec.param("cons_cols")
        c_k = spec.param("cons_k")
        max_smem = warp_row_max_shared_bytes(target)
        c_rs = warp_row_wave_candidates(c_cols, 1, c_k, workers, max_smem)
        p_bytes = 2.0 * p_cols * p_k * 2.0
        c_bytes = c_cols * c_k * 2.0
        best_c_1w = max((r for r in c_rs if -(-c_cols // (8 * r)) <= workers), default=c_rs[-1])
        share = c_bytes / (p_bytes + c_bytes)
        cons_ctas = min(workers - 8, max(8, round(workers * share)))
        rates = tree.body("gemm")
        start_s = rates.get("start_s", 1.4e-6)
        t_shared = start_s + (p_bytes + c_bytes) / tree.read_bandwidth(workers)
        wc_1w = WarpRowChoice(rows_per_warp=0, consumer_rows_per_warp=best_c_1w, norm_staging=True, counted_mode="shared")
        # Concurrent producer and consumer share total HBM bandwidth proportionally to CTA counts.
        share_bw = tree.read_share(workers)
        prod_bw = share_bw * (workers - cons_ctas)
        cons_bw = share_bw * cons_ctas
        t_part = max(
            p_bytes / max(1.0, prod_bw),
            c_bytes / max(1.0, cons_bw),
        ) + start_s
        wc_part = WarpRowChoice(norm_staging=True, counted_mode="partition", consumer_ctas=cons_ctas)
        cands = [
            (f"shared:cR{best_c_1w}:n1", wc_1w, t_shared),
            (f"part:{cons_ctas}:n1", wc_part, t_part),
        ]
        return tuple(cands[: min(max_probes, 2)])

    if spec.kind == "wr_sibling_group":
        tot_cols = spec.param("total_cols")
        k_val = spec.param("k")
        max_smem = warp_row_max_shared_bytes(target)
        r_cands = warp_row_wave_candidates(tot_cols, 1, k_val, workers, max_smem)
        best_1w = max((r for r in r_cands if -(-tot_cols // (8 * r)) <= workers), default=r_cands[-1])
        bytes_t = tot_cols * k_val * 2.0
        t_base = bytes_t / tree.read_bandwidth(min(workers, max(1, -(-tot_cols // (8 * best_1w)))))
        return (
            (f"grp:R{best_1w}:n1", WarpRowChoice(rows_per_warp=0, norm_staging=True, group_siblings=True), t_base),
        )

    return ()


def _stack_count(layer_bytes: int, l2_bytes: int) -> int:
    # Target 3× L2 so stacked layers truly evict L2 and measure cold-HBM
    # weight traffic (e.g. 150 MB on H200's 50 MB L2); single-layer large
    # projections (like lm_head) already exceed L2 and need only 1 copy.
    target_bytes = max(3 * max(l2_bytes, 16 << 20), 96 << 20)
    if layer_bytes >= target_bytes:
        return 1
    return max(2, min(24, ceil(target_bytes / max(1, layer_bytes))))


def _measure_probe(
    spec: IntervalClassSpec,
    choice_obj: Any,
    target: TargetFacts,
    tree: Any,
    l2_bytes: int,
) -> dict[str, Any] | None:
    """Compile and time one stacked cold-HBM micro-megakernel probe using
    parameterless ``make_fx`` pure functions (zero ``get_attr`` nodes, zero
    ``torch._dynamo`` interaction)."""
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx

    from .... import compiler, make_backend
    from ....plan import SearchBudget

    prev_auto = os.environ.get("MEGABAKE_AUTOTUNE")
    os.environ["MEGABAKE_AUTOTUNE"] = "0"
    try:
        reset = None
        torch.manual_seed(0)
        if spec.kind == "quack_single":
            m_tok = int(spec.param("m_tokens"))
            k = int(spec.param("k"))
            n = int(spec.param("n"))
            layer_bytes = n * k * 2
            r_stack = _stack_count(layer_bytes, l2_bytes)
            x = torch.randn(m_tok, k, device="cuda", dtype=torch.bfloat16)
            seed = torch.zeros(m_tok, n, device="cuda", dtype=torch.bfloat16)
            ws = [
                torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
                for _ in range(r_stack)
            ]
            example_args: tuple[Any, ...] = (x, seed, *ws)

            def probe_fn(x_in, seed_in, *weights):
                acc = seed_in + seed_in
                for w in weights:
                    acc = acc + torch.nn.functional.linear(x_in, w)
                # Keep the final residual add internal (not a graph output) so
                # all r_stack layers alias their residual buffer identically.
                return acc + seed_in

            opts = HopperLaunchOptions(
                swap_ab=True,
                swap_ab_rows=int(spec.param("tile_n")),
                quack_choices=((spec.key, choice_obj),),
            )
            policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
            divisor = r_stack

        elif spec.kind == "quack_wide":
            m_tok = int(spec.param("m_tokens"))
            k = int(spec.param("k"))
            n = int(spec.param("n"))
            layer_bytes = n * k * 2
            r_stack = _stack_count(layer_bytes, l2_bytes)
            x = torch.randn(m_tok, k, device="cuda", dtype=torch.bfloat16)
            ws = [
                torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
                for _ in range(r_stack)
            ]
            example_args = (x, *ws)

            def probe_fn(x_in, *weights):
                outs = [torch.nn.functional.linear(x_in, w) for w in weights]
                return outs[0] if len(outs) == 1 else tuple(outs)

            opts = HopperLaunchOptions(
                swap_ab=True,
                swap_ab_rows=int(spec.param("tile_n")),
                quack_choices=((spec.key, choice_obj),),
            )
            policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
            divisor = r_stack

        elif spec.kind == "quack_sibling":
            m_tok = int(spec.param("m_tokens"))
            cols_tuple = tuple(int(c) for c in spec.param("cols"))
            k = int(spec.param("k"))
            layer_bytes = sum(cols_tuple) * k * 2
            r_stack = _stack_count(layer_bytes, l2_bytes)
            x = torch.randn(m_tok, 1, k, device="cuda", dtype=torch.bfloat16)
            ws_per_layer = [
                tuple(
                    torch.randn(c, k, device="cuda", dtype=torch.bfloat16) * 0.02
                    for c in cols_tuple
                )
                for _ in range(r_stack)
            ]
            flat_ws = [w for grp in ws_per_layer for w in grp]
            example_args = (x, *flat_ws)
            n_sibs = len(cols_tuple)
            chain_idx = next((idx for idx, c in enumerate(cols_tuple) if c == k), None)

            def probe_fn(x_in, *weights):
                cur = x_in
                outs = []
                for layer in range(r_stack):
                    base = layer * n_sibs
                    sibs = [
                        torch.nn.functional.linear(cur, weights[base + s])
                        for s in range(n_sibs)
                    ]
                    if chain_idx is not None and layer + 1 < r_stack:
                        cur = sibs[chain_idx]
                        outs.extend(sibs[s] for s in range(n_sibs) if s != chain_idx)
                    else:
                        outs.extend(sibs)
                return tuple(outs)

            if choice_obj.mode == "split_k" and choice_obj.splits > 1:
                splits_cfg = tuple(
                    sorted({(c // 64, k // 64): int(choice_obj.splits) for c in cols_tuple}.items())
                )
            else:
                splits_cfg = ()
            opts = HopperLaunchOptions(
                swap_ab=True,
                swap_ab_rows=int(spec.param("tile_n")),
                splits=splits_cfg,
            )
            policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
            divisor = r_stack

        elif spec.kind == "quack_paired":
            m_tok = int(spec.param("m_tokens"))
            k = int(spec.param("k"))
            n = int(spec.param("n"))
            layer_bytes = 2 * n * k * 2
            r_stack = _stack_count(layer_bytes, l2_bytes)
            x = torch.randn(m_tok, k, device="cuda", dtype=torch.bfloat16)
            gws = [
                torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
                for _ in range(r_stack)
            ]
            uws = [
                torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
                for _ in range(r_stack)
            ]
            example_args = (x, *gws, *uws)
            chain = m_tok * n >= m_tok * k

            def probe_fn(x_in, *weights):
                cur_x = x_in
                outs = []
                last_y = x_in
                for i in range(r_stack):
                    gw = weights[i]
                    uw = weights[r_stack + i]
                    y = (
                        torch.nn.functional.silu(torch.nn.functional.linear(cur_x, gw))
                        * torch.nn.functional.linear(cur_x, uw)
                    )
                    last_y = y
                    if chain and i + 1 < r_stack:
                        cur_x = y.reshape(-1)[: m_tok * k].reshape(m_tok, k)
                    else:
                        outs.append(y)
                return last_y if chain else tuple(outs)

            opts = HopperLaunchOptions(
                swap_ab=True,
                swap_ab_rows=int(spec.param("tile_n")),
                quack_choices=((spec.key, choice_obj),),
            )
            policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
            divisor = r_stack

        elif spec.kind == "quack_wide":
            m_tok = int(spec.param("m_tokens"))
            k = int(spec.param("k"))
            n = int(spec.param("n"))
            layer_bytes = n * k * 2
            r_stack = _stack_count(layer_bytes, l2_bytes)
            x = torch.randn(m_tok, k, device="cuda", dtype=torch.bfloat16)
            ws = [
                torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
                for _ in range(r_stack)
            ]
            example_args = (x, *ws)

            def probe_fn(x_in, *weights):
                outs = [torch.nn.functional.linear(x_in, w) for w in weights]
                return outs[0] if len(outs) == 1 else tuple(outs)

            opts = HopperLaunchOptions(
                swap_ab=True,
                swap_ab_rows=int(spec.param("tile_n")),
                quack_choices=((spec.key, choice_obj),),
            )
            policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
            divisor = r_stack

        elif spec.kind == "flash_attn":
            batch = int(spec.param("batch"))
            qh = int(spec.param("query_heads"))
            kvh = int(spec.param("kv_heads"))
            hd = int(spec.param("head_dim"))
            cap = int(spec.param("capacity"))
            valid_k = int(spec.param("valid_keys"))
            kv_layer_bytes = batch * kvh * cap * hd * 2 * 2
            r_stack = max(1, min(4, _stack_count(kv_layer_bytes, l2_bytes)))
            groups = qh // kvh
            m_tok = 32 if batch >= 17 else 16
            # Decode at ``context`` cached tokens appends 1 new token at
            # ``write_pos = context`` (``valid_keys = context + 1`` active keys).
            init_pos = min(valid_k, cap - 2) if valid_k < cap - 1 else min(valid_k - 1, cap - 2)
            dw = torch.randn(64, qh * hd, device="cuda", dtype=torch.bfloat16) * 0.02
            pos = torch.tensor([init_pos], device="cuda", dtype=torch.int64)
            q = torch.randn(batch, qh, 1, hd, device="cuda", dtype=torch.bfloat16)
            per_layer: list[torch.Tensor] = []
            for _ in range(r_stack):
                per_layer.extend(
                    (
                        torch.randn(batch, kvh, 1, hd, device="cuda", dtype=torch.bfloat16),
                        torch.randn(batch, kvh, 1, hd, device="cuda", dtype=torch.bfloat16),
                        torch.randn(batch, kvh, cap, hd, device="cuda", dtype=torch.bfloat16),
                        torch.randn(batch, kvh, cap, hd, device="cuda", dtype=torch.bfloat16),
                    )
                )
            example_args = (dw, pos, q, *per_layer)

            def probe_fn(dw_in, pos_in, q_in, *tensors):
                cur_q = q_in
                stride = 4
                for i in range(r_stack):
                    nk = tensors[i * stride]
                    nv = tensors[i * stride + 1]
                    kc = tensors[i * stride + 2]
                    vc = tensors[i * stride + 3]
                    kc.index_copy_(2, pos_in, nk)
                    vc.index_copy_(2, pos_in, nv)
                    vis = (torch.arange(cap, device=pos_in.device, dtype=torch.int64) <= pos_in).view(1, 1, 1, cap)
                    kr = kc[:, :, None].expand(batch, kvh, groups, cap, hd).reshape(batch, qh, cap, hd)
                    vr = vc[:, :, None].expand(batch, kvh, groups, cap, hd).reshape(batch, qh, cap, hd)
                    cur_q = torch.nn.functional.scaled_dot_product_attention(
                        cur_q, kr, vr, attn_mask=vis
                    )
                dx = cur_q.transpose(1, 2).reshape(batch, qh * hd)
                return torch.nn.functional.linear(dx, dw_in)

            def _reset_flash() -> None:
                pos.fill_(init_pos)

            reset = _reset_flash
            opts = HopperLaunchOptions(
                swap_ab=True,
                swap_ab_rows=m_tok,
                flash_choices=((spec.key, choice_obj),),
            )
            policy = SelectionPolicy(
                mode="decode",
                table_launch=True,
                target_options=opts,
                device=tree,
                kv_valid_length=valid_k,
            )
            divisor = r_stack

        elif spec.kind == "wr_counted_pair":
            p_cols = int(spec.param("prod_cols"))
            p_k = int(spec.param("prod_k"))
            c_cols = int(spec.param("cons_cols"))
            c_k = int(spec.param("cons_k"))
            layer_bytes = (2 * p_cols * p_k + c_cols * c_k) * 2
            r_stack = max(2, min(6, _stack_count(layer_bytes, l2_bytes)))
            h = torch.randn(1, p_k, device="cuda", dtype=torch.bfloat16)
            per_layer_w: list[torch.Tensor] = []
            for _ in range(r_stack):
                per_layer_w.extend(
                    (
                        torch.ones(p_k, device="cuda", dtype=torch.bfloat16),
                        torch.randn(p_cols, p_k, device="cuda", dtype=torch.bfloat16) * 0.02,
                        torch.randn(p_cols, p_k, device="cuda", dtype=torch.bfloat16) * 0.02,
                        torch.randn(c_cols, c_k, device="cuda", dtype=torch.bfloat16) * 0.02,
                    )
                )
            example_args = (h, *per_layer_w)

            def probe_fn(h_in, *weights):
                cur_h = h_in
                stride = 4
                for i in range(r_stack):
                    nw = weights[i * stride]
                    gw = weights[i * stride + 1]
                    uw = weights[i * stride + 2]
                    dw = weights[i * stride + 3]
                    hf = cur_h.float()
                    normed = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(cur_h.dtype) * nw
                    fused = (
                        torch.nn.functional.silu(torch.nn.functional.linear(normed, gw))
                        * torch.nn.functional.linear(normed, uw)
                    )
                    cur_h = cur_h + torch.nn.functional.linear(fused, dw)
                return cur_h

            opts = HopperLaunchOptions(
                swap_ab=True,
                swap_ab_rows=16,
                warp_row_choices=((spec.key, choice_obj),),
            )
            policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
            divisor = r_stack

        elif spec.kind == "wr_attn_pair":
            batch = int(spec.param("batch"))
            qh = int(spec.param("query_heads"))
            kvh = int(spec.param("kv_heads"))
            hd = int(spec.param("head_dim"))
            cap = int(spec.param("capacity"))
            valid_k = int(spec.param("valid_keys"))
            c_cols = int(spec.param("cons_cols"))
            c_k = int(spec.param("cons_k"))
            layer_bytes = (batch * kvh * cap * hd * 2 + c_cols * c_k) * 2
            r_stack = max(2, min(4, _stack_count(layer_bytes, l2_bytes)))
            groups = qh // kvh
            init_pos = min(valid_k - 1, cap - 2)
            fc, wc = choice_obj
            f_key = (batch, qh, kvh, hd, cap)
            h = torch.randn(batch, c_cols, device="cuda", dtype=torch.bfloat16)
            pos = torch.tensor([init_pos], device="cuda", dtype=torch.int64)
            per_layer_t: list[torch.Tensor] = []
            for _ in range(r_stack):
                per_layer_t.extend(
                    (
                        torch.randn(c_cols, c_k, device="cuda", dtype=torch.bfloat16) * 0.02,
                        torch.randn(batch, qh, 1, hd, device="cuda", dtype=torch.bfloat16),
                        torch.randn(batch, kvh, 1, hd, device="cuda", dtype=torch.bfloat16),
                        torch.randn(batch, kvh, 1, hd, device="cuda", dtype=torch.bfloat16),
                        torch.randn(batch, kvh, cap, hd, device="cuda", dtype=torch.bfloat16),
                        torch.randn(batch, kvh, cap, hd, device="cuda", dtype=torch.bfloat16),
                    )
                )
            example_args = (h, pos, *per_layer_t)

            def probe_fn(h_in, pos_in, *tensors):
                cur_h = h_in
                stride = 6
                for i in range(r_stack):
                    ow = tensors[i * stride]
                    q = tensors[i * stride + 1]
                    nk = tensors[i * stride + 2]
                    nv = tensors[i * stride + 3]
                    kc = tensors[i * stride + 4]
                    vc = tensors[i * stride + 5]
                    kc.index_copy_(2, pos_in, nk)
                    vc.index_copy_(2, pos_in, nv)
                    vis = (torch.arange(cap, device=pos_in.device, dtype=torch.int64) <= pos_in).view(1, 1, 1, cap)
                    kr = kc[:, :, None].expand(batch, kvh, groups, cap, hd).reshape(batch, qh, cap, hd)
                    vr = vc[:, :, None].expand(batch, kvh, groups, cap, hd).reshape(batch, qh, cap, hd)
                    att = torch.nn.functional.scaled_dot_product_attention(
                        q, kr, vr, attn_mask=vis
                    )
                    cur_h = cur_h + torch.nn.functional.linear(
                        att.transpose(1, 2).reshape(batch, c_k), ow
                    )
                return cur_h

            def _reset_attn_pair() -> None:
                pos.fill_(init_pos)

            reset = _reset_attn_pair
            opts = HopperLaunchOptions(
                swap_ab=True,
                swap_ab_rows=16,
                flash_choices=((f_key, fc),),
                warp_row_choices=((spec.key, wc),),
            )
            policy = SelectionPolicy(
                mode="decode",
                table_launch=True,
                target_options=opts,
                device=tree,
                kv_valid_length=valid_k,
            )
            divisor = r_stack
        else:
            return None

        from torch._guards import tracing
        from torch.utils._python_dispatch import _disable_current_modes

        prev_cudnn_sdp = torch.backends.cuda.cudnn_sdp_enabled()
        torch.backends.cuda.enable_cudnn_sdp(False)
        try:
            with _disable_current_modes(), tracing(None):
                gm = make_fx(probe_fn, tracing_mode="fake")(*example_args)
                probe_backend = make_backend(
                    mode="decode", compile_kernel=False, cache=False, scheduler="phase", autotune=False
                )
                probe_backend(gm, example_args)
                prepared = probe_backend.megabake_last_prepared
                compiled_fn = compiler.compile_post_grad(
                    prepared,
                    target=target,
                    policy=policy,
                    search_budget=SearchBudget(max_plans=1, max_compilations=1, timing_samples=1),
                    scheduler="phase",
                    autotune=False,
                )
        finally:
            torch.backends.cuda.enable_cudnn_sdp(prev_cudnn_sdp)
        compiled = compiled_fn.megabake_compiled
        if compiled is None:
            return None
        # Verify the compiled probe actually materialized the requested choice
        # so a miscompiled fallback never pollutes the disk autotune cache.
        if not _probe_matches_choice(spec, choice_obj, compiled):
            return None
        res = compiled.resources
        if res.local_memory_bytes_per_thread > 64:
            return None
        # Warm up P0 boost clock, then record 25 isolated GPU kernel launches
        # with launch arguments staged outside the CUDA events.
        _ = compiler._isolated_kernel_samples(
            compiled, prepared.context, prepared.example_inputs, 30, reset
        )
        samples = compiler._isolated_kernel_samples(
            compiled, prepared.context, prepared.example_inputs, 25, reset
        )
        per_iv_us = float(median(samples)) / max(1, divisor)
        return {
            "interval_us": round(per_iv_us, 3),
            "regs": int(res.registers_per_thread),
            "smem": int(compiled.generated.launch.shared_memory_bytes),
            "local_bytes": int(res.local_memory_bytes_per_thread),
        }
    except Exception:  # noqa: BLE001
        return None
    finally:
        if prev_auto is None:
            os.environ.pop("MEGABAKE_AUTOTUNE", None)
        else:
            os.environ["MEGABAKE_AUTOTUNE"] = prev_auto
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _probe_matches_choice(spec: IntervalClassSpec, choice_obj: Any, compiled: Any) -> bool:
    """Confirm the compiled probe actually emitted the realization it is
    measuring (guards against silent fallback to an unsplit or wrong body)."""
    src_path = getattr(getattr(compiled, "generated", None), "source_path", None)
    if src_path is None:
        return True
    try:
        src = Path(src_path).read_text(encoding="utf-8")
    except OSError:
        return True
    if spec.kind == "quack_single":
        if choice_obj.tile_n and f"QuackGemmSm90(\n    {int(choice_obj.tile_n)}," not in src:
            return False
        if choice_obj.mode == "stream_k":
            return "stream_k=True" in src and "add_to_output=True" in src
        if choice_obj.mode == "split_k":
            return f"split_k={int(choice_obj.splits)}," in src
        if choice_obj.mode == "unsplit":
            return "stream_k=True" not in src and "add_to_output=True" in src
    elif spec.kind == "quack_wide":
        if choice_obj.tile_m == 128 and "tile_m=128," not in src:
            return False
        if choice_obj.tile_m == 64 and "tile_m=128," in src:
            return False
        return True
    elif spec.kind == "quack_paired":
        if choice_obj.mode == "hybrid_tail":
            return "hybrid_tail=" in src
        if choice_obj.mode == "unsplit":
            return "hybrid_tail=" not in src
    elif spec.kind == "quack_sibling":
        if choice_obj.mode == "grouped":
            return "run_grouped_table(" in src
        if choice_obj.mode == "split_k":
            return f"split_k={int(choice_obj.splits)}," in src
    elif spec.kind == "flash_attn":
        if choice_obj.use_flash:
            if choice_obj.split_mode > 0 and "phase_split(" not in src:
                return False
            if choice_obj.split_mode == 0 and "phase_split(" in src:
                return False
            if choice_obj.tile_n and f"'tile_n': {int(choice_obj.tile_n)}" not in src and f"tile_n={int(choice_obj.tile_n)}" not in src:
                return False
            if choice_obj.num_stages and f"'num_stages': {int(choice_obj.num_stages)}" not in src and f"num_stages={int(choice_obj.num_stages)}" not in src:
                return False
            if getattr(choice_obj, "swap_qk", False) and "swap_qk=True" not in src:
                return False
            if not getattr(choice_obj, "swap_qk", False) and "swap_qk=True" in src:
                return False
    elif spec.kind == "wr_attn_pair":
        fc, _ = choice_obj
        if fc.use_flash:
            if "FlashDecodeSm90(" not in src:
                return False
            if fc.split_mode > 0 and "phase_split(" not in src:
                return False
            if fc.split_mode == 0 and "phase_split(" in src:
                return False
            if getattr(fc, "swap_qk", False) and "swap_qk=True" not in src:
                return False
            if not getattr(fc, "swap_qk", False) and "swap_qk=True" in src:
                return False
        else:
            if "FlashDecodeSm90(" in src:
                return False
    return True


def _choice_to_json(choice: Any) -> dict[str, Any]:
    if isinstance(choice, tuple):
        return {"pair": [asdict(choice[0]), asdict(choice[1])]}
    return asdict(choice)


def _join_to_options(
    base_options: HopperLaunchOptions,
    specs: tuple[IntervalClassSpec, ...],
    chosen: dict[Any, Any],
    sibling_value_ids: dict[str, list[str]] | None = None,
) -> HopperLaunchOptions:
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
) -> tuple[HopperLaunchOptions, ...]:
    """Return 1..2 Pareto-ranked ``HopperLaunchOptions`` for ``graph``.

    Uses disk-cached cold-HBM interval measurements when available; falls back
    cleanly to analytical ``DeviceTree`` rankings for unprobed classes.
    """
    from ..machine import cached_machine_model
    from ..search import Candidate, ShapeClass, top_k_joins

    tree = policy.device
    if tree is None or not tree.measured:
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
    l2_bytes = machine.fingerprint.l2_cache_bytes if machine is not None else int(tree.levels[1].capacity_bytes) if len(tree.levels) > 1 else (32 << 20)
    impl_sha = implementation_digest()
    disk_cache = load_cache(device_key, impl_sha)
    cache_dirty = False
    run_probe = _measure_probe if probe_runner is None else probe_runner
    reg_cap = float(target.max_registers_per_thread)
    spill_guard = min(216.0, reg_cap - 39.0) if reg_cap > 64.0 else reg_cap

    shape_classes: list[ShapeClass] = []
    for spec in specs:
        reps = _representative_candidates(spec, target, tree, max_probes=max_probes)
        if not reps:
            continue
        class_entries = disk_cache.setdefault(spec.signature, {})
        measured_cands: list[Candidate] = []
        est_cands: list[Candidate] = []
        for label, choice_obj, est_s in reps:
            cached = class_entries.get(label)
            if cached is None and len(reps) > 1 and spec.kind in {
                "quack_single",
                "quack_wide",
                "quack_paired",
                "quack_sibling",
                "flash_attn",
                "wr_counted_pair",
                "wr_attn_pair",
            }:
                # Micro-probe competing realizations inside the cold-HBM
                # cooperative table shell and persist on disk.
                measured = run_probe(spec, choice_obj, target, tree, l2_bytes)
                if measured is not None:
                    class_entries[label] = measured
                    cached = measured
                    cache_dirty = True
            if cached is not None:
                measured_cands.append(
                    Candidate(
                        choice_obj,
                        float(cached["interval_us"]) * 1e-6,
                        {"smem": float(cached["smem"]), "regs": float(cached["regs"])},
                    )
                )
            else:
                est_cands.append(Candidate(choice_obj, float(est_s), {"smem": 0.0, "regs": 0.0}))
        # Never mix measured micro-probe times with analytical estimates in the
        # same class (different fixed-overhead baselines). When multiple
        # candidates are measured, require MEASURED_MARGIN (1%) over default
        # unless the challenger lowers register pressure (wider tolerance when
        # the default itself exceeds the spill guard so whole-kernel compile
        # can evaluate the register/spill trade-off end to end).
        if measured_cands:
            if len(measured_cands) >= 2:
                default_cand = measured_cands[0]
                default_regs = default_cand.reservations.get("regs", 0.0)
                reg_tol = 0.10 if default_regs > spill_guard else MEASURED_MARGIN
                cands = [default_cand] + [
                    cand
                    for cand in measured_cands[1:]
                    if cand.time_s < default_cand.time_s * (1.0 - MEASURED_MARGIN)
                    or (
                        cand.reservations.get("regs", 0.0) < default_regs
                        and cand.time_s <= default_cand.time_s * (1.0 + reg_tol)
                    )
                ]
            else:
                cands = measured_cands
        else:
            cands = est_cands
        if cands:
            shape_classes.append(ShapeClass(spec.signature, spec.count, tuple(cands)))

    if cache_dirty:
        save_cache(device_key, impl_sha, disk_cache)
    if not shape_classes:
        return (base_options,)

    joins = top_k_joins(
        shape_classes,
        capacity={"smem": float(target.max_shared_memory_per_cta), "regs": reg_cap},
        k=3,
        margin=0.0,
    )
    if not joins:
        return (base_options,)

    options_list: list[HopperLaunchOptions] = [
        _join_to_options(base_options, specs, dict(joins[0].choices), sibling_value_ids)
    ]
    # Keep a second lower-register Pareto alternative when the top join exceeds
    # the register spill guard so whole-kernel timing decides the spill trade-off.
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


def tune_model(args: Any, profiler: Any) -> None:
    """CLI entry point for ``tools/phase_profile.py --tune-model`` on Hopper."""
    import torch

    from benchmarks.backend_compare import decode_capacity, decode_setup
    from megabake import make_backend

    del profiler
    cap = args.capacity or decode_capacity(args.context, 9)
    setup = decode_setup(
        args.model, args.revision, args.attention, args.context, cap, args.batch, calls=1
    )
    kwargs, reset = setup.call_kwargs(0), setup.reset_counters
    reset()
    backend = make_backend(mode="decode", compile_kernel=True, cache=False, autotune=True)
    mod = torch.compile(setup.model, backend=backend, fullgraph=True, dynamic=False)
    with torch.no_grad():
        mod(**kwargs)
    compiled = backend.megabake_last_compiled
    opts = compiled.plan.selection.target_options if compiled is not None else None
    result = {
        "model": args.model,
        "batch": args.batch,
        "context": args.context,
        "selected_options": repr(opts),
    }
    print(json.dumps(result, indent=2))
    if getattr(args, "out", None) is not None:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
