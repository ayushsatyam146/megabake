"""Modular cold-HBM micro-megakernel probe builders and measurement harness.

Splits the legacy monolithic probe builder into per-family builders dispatched
by ``IntervalClassSpec.kind`` and compiles each probe via
``megabake.compiler.compile_post_grad``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from statistics import median
from typing import Any

from ....interface import SelectionPolicy
from ...interface import TargetFacts
from ...runtime.metadata import cuda_metadata


@dataclass(frozen=True)
class IntervalClassSpec:
    """One unique tunable interval shape class extracted from a model graph."""

    kind: str
    key: tuple[Any, ...]
    count: int
    params: tuple[tuple[str, Any], ...]

    @property
    def signature(self) -> str:
        raw = json.dumps(
            {"kind": self.kind, "key": self.key, "params": self.params}, sort_keys=True
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def param(self, name: str, default: Any = None) -> Any:
        for k, v in self.params:
            if k == name:
                return v
        return default


@dataclass(frozen=True)
class ProbeSpec:
    """One ready-to-trace pure-function cold-HBM probe workload."""

    probe_fn: Callable[..., Any]
    example_args: tuple[Any, ...]
    policy: SelectionPolicy
    divisor: int
    reset: Callable[[], None] | None = None


def _torch_dtype(name: str | None) -> Any:
    import torch

    mapping = {
        "torch.bfloat16": torch.bfloat16,
        "torch.float16": torch.float16,
        "torch.float32": torch.float32,
    }
    return mapping.get(name or "", torch.bfloat16)


def _stack_count(layer_bytes: int, l2_bytes: int) -> int:
    """Repeat count needed to exceed 3x L2 so probes measure cold-HBM traffic."""
    target_bytes = max(3 * max(l2_bytes, 16 << 20), 96 << 20)
    if layer_bytes >= target_bytes:
        return 1
    return max(2, min(24, ceil(target_bytes / max(1, layer_bytes))))


def _hopper_options(**kwargs: Any) -> Any:
    from ...bodies.sm90.gemm import HopperLaunchOptions

    return HopperLaunchOptions(**kwargs)


# --------------------------------------------------------------------------
# Per-family micro-probe builders


def _build_quack_single_probe(
    spec: IntervalClassSpec, choice: Any, tree: Any, l2_bytes: int
) -> ProbeSpec:
    import torch

    m_tok = int(spec.param("m_tokens"))
    k = int(spec.param("k"))
    n = int(spec.param("n"))
    elem_bytes = int(spec.param("elem_bytes", 2))
    dtype = _torch_dtype(spec.param("dtype"))
    r_stack = _stack_count(n * k * elem_bytes, l2_bytes)
    x = torch.randn(m_tok, k, device="cuda", dtype=dtype)
    seed = torch.zeros(m_tok, n, device="cuda", dtype=dtype)
    ws = [torch.randn(n, k, device="cuda", dtype=dtype) * 0.02 for _ in range(r_stack)]

    def probe_fn(x_in: Any, seed_in: Any, *weights: Any) -> Any:
        acc = seed_in + seed_in
        for w in weights:
            acc = acc + torch.nn.functional.linear(x_in, w)
        return acc + seed_in

    opts = _hopper_options(
        swap_ab=True,
        swap_ab_rows=int(spec.param("tile_n")),
        quack_choices=((spec.key, choice),),
    )
    policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
    return ProbeSpec(probe_fn, (x, seed, *ws), policy, r_stack)


def _build_quack_wide_probe(
    spec: IntervalClassSpec, choice: Any, tree: Any, l2_bytes: int
) -> ProbeSpec:
    import torch

    m_tok = int(spec.param("m_tokens"))
    k = int(spec.param("k"))
    n = int(spec.param("n"))
    elem_bytes = int(spec.param("elem_bytes", 2))
    dtype = _torch_dtype(spec.param("dtype"))
    r_stack = _stack_count(n * k * elem_bytes, l2_bytes)
    x = torch.randn(m_tok, k, device="cuda", dtype=dtype)
    ws = [torch.randn(n, k, device="cuda", dtype=dtype) * 0.02 for _ in range(r_stack)]

    def probe_fn(x_in: Any, *weights: Any) -> Any:
        outs = [torch.nn.functional.linear(x_in, w) for w in weights]
        return outs[0] if len(outs) == 1 else tuple(outs)

    opts = _hopper_options(
        swap_ab=True,
        swap_ab_rows=int(spec.param("tile_n")),
        quack_choices=((spec.key, choice),),
    )
    policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
    return ProbeSpec(probe_fn, (x, *ws), policy, r_stack)


def _build_quack_sibling_probe(
    spec: IntervalClassSpec, choice: Any, tree: Any, l2_bytes: int
) -> ProbeSpec:
    import torch

    m_tok = int(spec.param("m_tokens"))
    cols_tuple = tuple(int(c) for c in spec.param("cols"))
    k = int(spec.param("k"))
    elem_bytes = int(spec.param("elem_bytes", 2))
    dtype = _torch_dtype(spec.param("dtype"))
    r_stack = _stack_count(sum(cols_tuple) * k * elem_bytes, l2_bytes)
    x = torch.randn(m_tok, 1, k, device="cuda", dtype=dtype)
    flat_ws = [
        torch.randn(c, k, device="cuda", dtype=dtype) * 0.02
        for _ in range(r_stack)
        for c in cols_tuple
    ]
    n_sibs = len(cols_tuple)
    chain_idx = next((idx for idx, c in enumerate(cols_tuple) if c == k), None)

    def probe_fn(x_in: Any, *weights: Any) -> Any:
        cur = x_in
        outs = []
        for layer in range(r_stack):
            base = layer * n_sibs
            sibs = [torch.nn.functional.linear(cur, weights[base + s]) for s in range(n_sibs)]
            if chain_idx is not None and layer + 1 < r_stack:
                cur = sibs[chain_idx]
                outs.extend(sibs[s] for s in range(n_sibs) if s != chain_idx)
            else:
                outs.extend(sibs)
        return tuple(outs)

    splits_cfg = (
        tuple(sorted({(c // 64, k // 64): int(choice.splits) for c in cols_tuple}.items()))
        if (choice.mode == "split_k" and choice.splits > 1)
        else ()
    )
    opts = _hopper_options(
        swap_ab=True,
        swap_ab_rows=int(spec.param("tile_n")),
        splits=splits_cfg,
    )
    policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
    return ProbeSpec(probe_fn, (x, *flat_ws), policy, r_stack)


def _build_quack_paired_probe(
    spec: IntervalClassSpec, choice: Any, tree: Any, l2_bytes: int
) -> ProbeSpec:
    import torch

    m_tok = int(spec.param("m_tokens"))
    k = int(spec.param("k"))
    n = int(spec.param("n"))
    elem_bytes = int(spec.param("elem_bytes", 2))
    dtype = _torch_dtype(spec.param("dtype"))
    r_stack = _stack_count(2 * n * k * elem_bytes, l2_bytes)
    x = torch.randn(m_tok, k, device="cuda", dtype=dtype)
    gws = [torch.randn(n, k, device="cuda", dtype=dtype) * 0.02 for _ in range(r_stack)]
    uws = [torch.randn(n, k, device="cuda", dtype=dtype) * 0.02 for _ in range(r_stack)]
    chain = m_tok * n >= m_tok * k

    def probe_fn(x_in: Any, *weights: Any) -> Any:
        cur_x = x_in
        outs = []
        last_y = x_in
        for i in range(r_stack):
            y = (
                torch.nn.functional.silu(torch.nn.functional.linear(cur_x, weights[i]))
                * torch.nn.functional.linear(cur_x, weights[r_stack + i])
            )
            last_y = y
            if chain and i + 1 < r_stack:
                cur_x = y.reshape(-1)[: m_tok * k].reshape(m_tok, k)
            else:
                outs.append(y)
        return last_y if chain else tuple(outs)

    opts = _hopper_options(
        swap_ab=True,
        swap_ab_rows=int(spec.param("tile_n")),
        quack_choices=((spec.key, choice),),
    )
    policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
    return ProbeSpec(probe_fn, (x, *gws, *uws), policy, r_stack)


def _build_flash_attn_probe(
    spec: IntervalClassSpec, choice: Any, tree: Any, l2_bytes: int
) -> ProbeSpec:
    import torch

    batch = int(spec.param("batch"))
    qh = int(spec.param("query_heads"))
    kvh = int(spec.param("kv_heads"))
    hd = int(spec.param("head_dim"))
    cap = int(spec.param("capacity"))
    valid_k = int(spec.param("valid_keys"))
    kv_eb = int(spec.param("kv_elem_bytes", 2))
    dtype = _torch_dtype(spec.param("kv_dtype"))
    r_stack = max(1, min(4, _stack_count(batch * kvh * cap * hd * 2 * kv_eb, l2_bytes)))
    groups = qh // kvh
    m_tok = 64 if batch >= 33 else (32 if batch >= 17 else 16)
    init_pos = min(valid_k, cap - 2) if valid_k < cap - 1 else min(valid_k - 1, cap - 2)
    dw = torch.randn(64, qh * hd, device="cuda", dtype=dtype) * 0.02
    pos = torch.tensor([init_pos], device="cuda", dtype=torch.int64)
    q = torch.randn(batch, qh, 1, hd, device="cuda", dtype=dtype)
    per_layer: list[Any] = []
    for _ in range(r_stack):
        per_layer.extend(
            (
                torch.randn(batch, kvh, 1, hd, device="cuda", dtype=dtype),
                torch.randn(batch, kvh, 1, hd, device="cuda", dtype=dtype),
                torch.randn(batch, kvh, cap, hd, device="cuda", dtype=dtype),
                torch.randn(batch, kvh, cap, hd, device="cuda", dtype=dtype),
            )
        )

    def probe_fn(dw_in: Any, pos_in: Any, q_in: Any, *tensors: Any) -> Any:
        cur_q = q_in
        for i in range(r_stack):
            nk, nv, kc, vc = tensors[i * 4 : (i + 1) * 4]
            kc.index_copy_(2, pos_in, nk)
            vc.index_copy_(2, pos_in, nv)
            vis = (
                torch.arange(cap, device=pos_in.device, dtype=torch.int64) <= pos_in
            ).view(1, 1, 1, cap)
            kr = kc[:, :, None].expand(batch, kvh, groups, cap, hd).reshape(batch, qh, cap, hd)
            vr = vc[:, :, None].expand(batch, kvh, groups, cap, hd).reshape(batch, qh, cap, hd)
            cur_q = torch.nn.functional.scaled_dot_product_attention(cur_q, kr, vr, attn_mask=vis)
        dx = cur_q.transpose(1, 2).reshape(batch, qh * hd)
        return torch.nn.functional.linear(dx, dw_in)

    def _reset() -> None:
        pos.fill_(init_pos)

    opts = _hopper_options(
        swap_ab=True,
        swap_ab_rows=m_tok,
        flash_choices=((spec.key, choice),),
    )
    policy = SelectionPolicy(
        mode="decode",
        table_launch=True,
        target_options=opts,
        device=tree,
        kv_valid_length=valid_k,
    )
    return ProbeSpec(probe_fn, (dw, pos, q, *per_layer), policy, r_stack, reset=_reset)


def _build_wr_counted_pair_probe(
    spec: IntervalClassSpec, choice: Any, tree: Any, l2_bytes: int
) -> ProbeSpec:
    import torch

    p_cols = int(spec.param("prod_cols"))
    p_k = int(spec.param("prod_k"))
    c_cols = int(spec.param("cons_cols"))
    c_k = int(spec.param("cons_k"))
    eb = int(spec.param("elem_bytes", 2))
    dtype = _torch_dtype(spec.param("dtype"))
    r_stack = max(2, min(6, _stack_count((2 * p_cols * p_k + c_cols * c_k) * eb, l2_bytes)))
    h = torch.randn(1, p_k, device="cuda", dtype=dtype)
    per_layer_w: list[Any] = []
    for _ in range(r_stack):
        per_layer_w.extend(
            (
                torch.ones(p_k, device="cuda", dtype=dtype),
                torch.randn(p_cols, p_k, device="cuda", dtype=dtype) * 0.02,
                torch.randn(p_cols, p_k, device="cuda", dtype=dtype) * 0.02,
                torch.randn(c_cols, c_k, device="cuda", dtype=dtype) * 0.02,
            )
        )

    def probe_fn(h_in: Any, *weights: Any) -> Any:
        cur_h = h_in
        for i in range(r_stack):
            nw, gw, uw, dw = weights[i * 4 : (i + 1) * 4]
            hf = cur_h.float()
            normed = (
                hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            ).to(cur_h.dtype) * nw
            fused = (
                torch.nn.functional.silu(torch.nn.functional.linear(normed, gw))
                * torch.nn.functional.linear(normed, uw)
            )
            cur_h = cur_h + torch.nn.functional.linear(fused, dw)
        return cur_h

    opts = _hopper_options(
        swap_ab=True,
        swap_ab_rows=16,
        warp_row_choices=((spec.key, choice),),
        warp_row_threads=int(getattr(choice, "cta_threads", 256) or 256),
    )
    policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
    return ProbeSpec(probe_fn, (h, *per_layer_w), policy, r_stack)


def _build_wr_attn_pair_probe(
    spec: IntervalClassSpec, choice: Any, tree: Any, l2_bytes: int
) -> ProbeSpec:
    import torch

    batch = int(spec.param("batch"))
    qh = int(spec.param("query_heads"))
    kvh = int(spec.param("kv_heads"))
    hd = int(spec.param("head_dim"))
    cap = int(spec.param("capacity"))
    valid_k = int(spec.param("valid_keys"))
    c_cols = int(spec.param("cons_cols"))
    c_k = int(spec.param("cons_k"))
    has_red_prol = bool(spec.param("has_reduction_prologue", False))
    has_rope_prol = bool(spec.param("has_rope_prologue", False)) or has_red_prol
    kv_eb = int(spec.param("kv_elem_bytes", 2))
    cons_eb = int(spec.param("cons_elem_bytes", 2))
    dtype = _torch_dtype(spec.param("kv_dtype"))
    layer_bytes = batch * kvh * cap * hd * 2 * kv_eb + c_cols * c_k * cons_eb
    r_stack = max(2, min(4, _stack_count(layer_bytes, l2_bytes)))
    groups = qh // kvh
    init_pos = min(valid_k - 1, cap - 2)
    fc, wc = choice
    f_key = (batch, qh, kvh, hd, cap)

    h = torch.randn(batch, c_cols, device="cuda", dtype=dtype)
    pos = torch.tensor([init_pos], device="cuda", dtype=torch.int64)
    cos_t = torch.ones(batch, 1, 1, hd, device="cuda", dtype=dtype)
    sin_t = torch.zeros(batch, 1, 1, hd, device="cuda", dtype=dtype)
    per_layer_t: list[Any] = []
    for _ in range(r_stack):
        per_layer_t.extend(
            (
                torch.randn(c_cols, c_k, device="cuda", dtype=dtype) * 0.02,
                torch.randn(batch, qh, 1, hd, device="cuda", dtype=dtype),
                torch.randn(batch, kvh, 1, hd, device="cuda", dtype=dtype),
                torch.randn(batch, kvh, 1, hd, device="cuda", dtype=dtype),
                torch.randn(batch, kvh, cap, hd, device="cuda", dtype=dtype),
                torch.randn(batch, kvh, cap, hd, device="cuda", dtype=dtype),
            )
        )
        if has_red_prol:
            per_layer_t.extend(
                (
                    torch.ones(hd, device="cuda", dtype=dtype),
                    torch.ones(hd, device="cuda", dtype=dtype),
                )
            )
    example_args = (
        (h, pos, cos_t, sin_t, *per_layer_t) if has_rope_prol else (h, pos, *per_layer_t)
    )
    chain_nv = c_cols >= kvh * hd

    def _run_layers(
        h_in: Any,
        pos_in: Any,
        tensors: tuple[Any, ...],
        cos_in: Any = None,
        sin_in: Any = None,
    ) -> Any:
        cur_h = h_in
        stride = 8 if has_red_prol else 6
        half = hd // 2
        for i in range(r_stack):
            ow, q, nk, nv, kc, vc = tensors[i * stride : i * stride + 6]
            if i > 0 and chain_nv:
                nv = nv + cur_h[:, : kvh * hd].view(batch, kvh, 1, hd)
            if has_red_prol:
                qn_w = tensors[i * stride + 6]
                kn_w = tensors[i * stride + 7]
                qf = q.float()
                q = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(q.dtype) * qn_w
                kf = nk.float()
                nk = (
                    kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                ).to(nk.dtype) * kn_w
            if has_rope_prol:
                q = q * cos_in + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin_in
                nk = nk * cos_in + torch.cat((-nk[..., half:], nk[..., :half]), dim=-1) * sin_in
            kc.index_copy_(2, pos_in, nk)
            vc.index_copy_(2, pos_in, nv)
            vis = (
                torch.arange(cap, device=pos_in.device, dtype=torch.int64) <= pos_in
            ).view(1, 1, 1, cap)
            kr = kc[:, :, None].expand(batch, kvh, groups, cap, hd).reshape(batch, qh, cap, hd)
            vr = vc[:, :, None].expand(batch, kvh, groups, cap, hd).reshape(batch, qh, cap, hd)
            att = torch.nn.functional.scaled_dot_product_attention(q, kr, vr, attn_mask=vis)
            cur_h = cur_h + torch.nn.functional.linear(att.transpose(1, 2).reshape(batch, c_k), ow)
        return cur_h

    if has_rope_prol:
        def probe_fn(h_in: Any, pos_in: Any, cos_in: Any, sin_in: Any, *tensors: Any) -> Any:
            return _run_layers(h_in, pos_in, tensors, cos_in, sin_in)
    else:
        def probe_fn(h_in: Any, pos_in: Any, *tensors: Any) -> Any:
            return _run_layers(h_in, pos_in, tensors)

    def _reset() -> None:
        pos.fill_(init_pos)

    opts = _hopper_options(
        swap_ab=True,
        swap_ab_rows=16,
        flash_choices=((f_key, fc),),
        warp_row_choices=((spec.key, wc),),
        warp_row_threads=int(getattr(wc, "cta_threads", 256) or 256),
    )
    policy = SelectionPolicy(
        mode="decode",
        table_launch=True,
        target_options=opts,
        device=tree,
        kv_valid_length=valid_k,
    )
    return ProbeSpec(probe_fn, example_args, policy, r_stack, reset=_reset)


def _build_wr_sibling_group_probe(
    spec: IntervalClassSpec, choice: Any, tree: Any, l2_bytes: int
) -> ProbeSpec:
    import torch

    cols = tuple(int(c) for c in spec.param("cols"))
    tot_cols = int(spec.param("total_cols"))
    k_val = int(spec.param("k"))
    eb = int(spec.param("elem_bytes", 2))
    dtype = _torch_dtype(spec.param("dtype"))
    r_stack = max(2, min(8, _stack_count(tot_cols * k_val * eb, l2_bytes)))
    h = torch.randn(1, k_val, device="cuda", dtype=dtype)
    per_layer_w: list[Any] = []
    for _ in range(r_stack):
        per_layer_w.append(torch.ones(k_val, device="cuda", dtype=dtype))
        for c in cols:
            per_layer_w.append(torch.randn(c, k_val, device="cuda", dtype=dtype) * 0.02)
    n_sibs = len(cols)

    def probe_fn(h_in: Any, *weights: Any) -> Any:
        cur_h = h_in
        stride = 1 + n_sibs
        outs = []
        for i in range(r_stack):
            nw = weights[i * stride]
            hf = cur_h.float()
            normed = (
                hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            ).to(cur_h.dtype) * nw
            outs.extend(
                torch.nn.functional.linear(normed, weights[i * stride + 1 + s])
                for s in range(n_sibs)
            )
        return tuple(outs)

    opts = _hopper_options(
        swap_ab=True,
        swap_ab_rows=16,
        warp_row_choices=((spec.key, choice),),
    )
    policy = SelectionPolicy(mode="decode", table_launch=True, target_options=opts, device=tree)
    return ProbeSpec(probe_fn, (h, *per_layer_w), policy, r_stack)


PROBE_BUILDERS: dict[str, Callable[[IntervalClassSpec, Any, Any, int], ProbeSpec]] = {
    "quack_single": _build_quack_single_probe,
    "quack_wide": _build_quack_wide_probe,
    "quack_sibling": _build_quack_sibling_probe,
    "quack_paired": _build_quack_paired_probe,
    "flash_attn": _build_flash_attn_probe,
    "wr_counted_pair": _build_wr_counted_pair_probe,
    "wr_attn_pair": _build_wr_attn_pair_probe,
    "wr_sibling_group": _build_wr_sibling_group_probe,
}


def build_probe(
    spec: IntervalClassSpec, choice: Any, tree: Any, l2_bytes: int
) -> ProbeSpec | None:
    builder = PROBE_BUILDERS.get(spec.kind)
    return builder(spec, choice, tree, l2_bytes) if builder is not None else None


# --------------------------------------------------------------------------
# Realization confirmation & execution


def probe_matches_choice(spec: IntervalClassSpec, choice: Any, compiled: Any) -> bool:
    """Confirm the compiled probe materialized the requested realization via
    structured ``CudaLaunchMetadata``."""
    launch = getattr(getattr(compiled, "generated", None), "launch", None)
    if launch is None:
        return True
    meta = cuda_metadata(launch)
    gemms = meta.gemm_realizations
    flashes = meta.flash_realizations

    if spec.kind == "quack_single":
        if choice.tile_n and not any(g["tile_n"] == int(choice.tile_n) for g in gemms):
            return False
        if choice.mode == "stream_k":
            return any(g["stream_k"] and g["add_to_output"] for g in gemms)
        if choice.mode == "split_k":
            return any(g["splits"] == int(choice.splits) for g in gemms)
        if choice.mode == "unsplit":
            return any(not g["stream_k"] and g["add_to_output"] for g in gemms)
    elif spec.kind == "quack_wide":
        if choice.tile_m == 128:
            return any(g["tile_m"] == 128 for g in gemms)
        if choice.tile_m == 64:
            return not any(g["tile_m"] == 128 for g in gemms)
    elif spec.kind == "quack_paired":
        if choice.mode == "hybrid_tail":
            return any(g["hybrid_tail"] for g in gemms)
        if choice.mode == "unsplit":
            return not any(g["hybrid_tail"] for g in gemms)
    elif spec.kind == "quack_sibling":
        if choice.mode == "grouped":
            return any(g["is_grouped"] for g in gemms)
        if choice.mode == "split_k":
            return any(g["splits"] == int(choice.splits) for g in gemms)
    elif spec.kind == "flash_attn":
        if choice.use_flash:
            is_sq = bool(getattr(choice, "swap_qk", False))
            for f in flashes:
                if bool(f["swap_qk"]) != is_sq:
                    continue
                if is_sq:
                    expected_s = int(choice.q_lo) if choice.split_mode == 1 else 1
                    if f["s_uniform"] != expected_s:
                        continue
                elif (choice.split_mode > 0) != (f["split_mode"] > 0):
                    continue
                if choice.tile_n and f["tile_n"] != int(choice.tile_n):
                    continue
                if choice.num_stages and f["num_stages"] != int(choice.num_stages):
                    continue
                return True
            return False
    elif spec.kind == "wr_attn_pair":
        fc, _wc = choice
        if fc.use_flash:
            is_sq = bool(getattr(fc, "swap_qk", False))
            for f in flashes:
                if bool(f["swap_qk"]) != is_sq:
                    continue
                if is_sq:
                    expected_s = int(fc.q_lo) if fc.split_mode == 1 else 1
                    if f["s_uniform"] == expected_s:
                        return True
                elif (fc.split_mode > 0) == (f["split_mode"] > 0):
                    return True
            return False
        return not flashes
    elif spec.kind == "wr_counted_pair":
        if getattr(choice, "consumer_split_k", 1) > 1 and not meta.has_split_k_contraction:
            return False
    return True


def measure_probe(
    spec: IntervalClassSpec,
    choice: Any,
    target: TargetFacts,
    tree: Any,
    l2_bytes: int,
) -> dict[str, Any] | None:
    """Compile and time one cold-HBM micro-megakernel probe via ``compile_post_grad``."""
    import torch
    from torch._guards import tracing
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.utils._python_dispatch import _disable_current_modes

    from ..... import compiler, make_backend
    from .....plan import SearchBudget

    try:
        torch.manual_seed(0)
        probe = build_probe(spec, choice, tree, l2_bytes)
        if probe is None:
            return None

        prev_cudnn_sdp = torch.backends.cuda.cudnn_sdp_enabled()
        torch.backends.cuda.enable_cudnn_sdp(False)
        try:
            with _disable_current_modes(), tracing(None):
                gm = make_fx(probe.probe_fn, tracing_mode="fake")(*probe.example_args)
                probe_backend = make_backend(
                    mode="decode", compile_kernel=False, cache=False, autotune=False
                )
                probe_backend(gm, probe.example_args)
                prepared = probe_backend.megabake_last_prepared
                compiled_fn = compiler.compile_post_grad(
                    prepared,
                    target=target,
                    policy=probe.policy,
                    search_budget=SearchBudget(max_plans=1, max_compilations=1, timing_samples=1),
                    autotune=False,
                )
        finally:
            torch.backends.cuda.enable_cudnn_sdp(prev_cudnn_sdp)

        compiled = compiled_fn.megabake_compiled
        if compiled is None or not probe_matches_choice(spec, choice, compiled):
            return None
        res = compiled.resources
        max_local = 128 if spec.kind == "wr_attn_pair" else 64
        if res.local_memory_bytes_per_thread > max_local:
            return None
        # Warm up P0 boost clock, then record 25 isolated GPU kernel launches.
        _ = compiler._isolated_kernel_samples(
            compiled, prepared.context, prepared.example_inputs, 30, probe.reset
        )
        samples = compiler._isolated_kernel_samples(
            compiled, prepared.context, prepared.example_inputs, 25, probe.reset
        )
        per_iv_us = float(median(samples)) / max(1, probe.divisor)
        return {
            "interval_us": round(per_iv_us, 3),
            "regs": int(res.private_state_per_thread),
            "smem": int(compiled.generated.launch.scratch_bytes),
            "local_bytes": int(res.local_memory_bytes_per_thread),
        }
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).debug(
            "autotune probe failed for %s (%r): %s", spec.kind, choice, exc
        )
        return None
    finally:
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()


__all__ = [
    "PROBE_BUILDERS",
    "IntervalClassSpec",
    "ProbeSpec",
    "build_probe",
    "measure_probe",
    "probe_matches_choice",
]
