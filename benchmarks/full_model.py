"""Time a Hugging Face causal LM: Inductor against MegaBake on one post-grad FX graph.

Each (mode, attention) cell captures the unmodified Hugging Face model once
(``megabake.benchmark_harness.compile_same_post_grad``): Dynamo and AOTAutograd
run once, PyTorch's post-grad passes run once, and Inductor (max-autotune, PDL)
and MegaBake each compile a deep copy of that one graph, whose digest
(``post_grad_sha256``) the report records for both. Both replay through the
same ``cudagraph_trees`` wrapper with the same static and mutated inputs, and
``verify_apples_to_apples`` gates every cell before it is timed: a pure FX
graph, no eager fallback in Inductor's wrapper, one step of each backend
matching eager (and each other's cache writes).

- prefill (``--prompt-tokens``): one forward over the prompt.
- decode: one token per call over a Hugging Face ``StaticCache`` with
  ``--contexts`` tokens already cached; ``--argmax`` puts greedy token
  selection inside the graph. Cache contents stay zero: decode time does not
  depend on them.

Every requested attention (``--hf-attentions``: ``eager``, ``sdpa``,
``flex_attention``) runs in both modes. ``--hoist-params`` hoists
parameter-only work for both compilers alike (off by default). cuDNN SDPA
stays enabled when a startup probe shows it works (``cudnn_sdp_enabled``).

Per cell and backend: ``setup_s``, the median synchronized call
(``complete_call_us``), the mean pipelined call (back to back, one sync,
``pipelined_call_us``), its share of the speed-of-light floor
(``pct_sol_pipelined``), and the kernels of one call (``launch_count``,
``kernel_duration_us``). A cell that fails is recorded with its error.
Pass several ``--model``s for one report each under ``--out/<org>--<name>``.

    .venv/bin/python benchmarks/full_model.py
    .venv/bin/python benchmarks/full_model.py --model Qwen/Qwen2-0.5B --modes decode --contexts 16 4096
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # This checkout's sources, not whatever ``megabake`` the environment
    # installed (an editable install points at one tree only).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarks.measure import kernel_trace
from megabake.benchmark_harness import compile_same_post_grad, numeric_gate, verify_apples_to_apples
from megabake.machine import cached_machine_model
from tests.fixtures import SMOLLM_MODEL_NAME, SMOLLM_REVISION

PROMPT = [1, 504, 3458, 314]
VARIANTS = ("inductor", "megabake")
ATTENTIONS = ("eager", "sdpa", "flex_attention")


def text_config(model: torch.nn.Module):
    """The decoder's own config (multimodal models nest it as ``text_config``)."""
    config = model.config
    return getattr(config, "text_config", None) or config


def layer_types(model: torch.nn.Module) -> list[str]:
    """Each decoder layer's kind (``full_attention`` when the config names none)."""
    config = text_config(model)
    return list(
        getattr(config, "layer_types", None) or ["full_attention"] * config.num_hidden_layers
    )


@cache
def _probe_cudnn_sdp() -> tuple[bool, str | None]:
    """Whether cuDNN's SDPA runs here: one ``[1, 4, 16, 64]`` BF16 call under
    ``SDPBackend.CUDNN_ATTENTION``. It stays enabled when it works and is
    disabled (SDPA then takes flash or memory-efficient attention) when its
    sublibraries fail to load."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    try:
        query = torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            torch.nn.functional.scaled_dot_product_attention(query, query, query)
        torch.cuda.synchronize()
    except Exception as error:  # noqa: BLE001 - any failure means cuDNN SDPA is unusable
        torch.backends.cuda.enable_cudnn_sdp(False)
        return False, f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"
    torch.backends.cuda.enable_cudnn_sdp(True)
    return True, None


class _ArgmaxWrapper(torch.nn.Module):
    """Append greedy ``argmax(-1)`` inside the compiled graph so output traffic
    is one ``int64`` token per sequence (matching Hazy's megakernel)."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        logits = out.logits if hasattr(out, "logits") else out
        return logits.argmax(dim=-1)


def _sol_floor(model: torch.nn.Module, mode: str, tokens: int, context: int, batch: int) -> dict:
    """The speed-of-light floor of one call: the larger of its unavoidable HBM
    traffic (every parameter, plus the active KV cache in decode) and, in
    prefill, its dense GEMM FLOPs (2 per parameter per token) at the
    calibrated ``MachineModel`` rates (4.39 TB/s, 989 TFLOP/s H200 defaults)."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_count = sum(p.numel() for p in model.parameters())
    cfg = text_config(model)
    layers = getattr(cfg, "num_hidden_layers", 0)
    kv_heads = getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 0))
    heads = getattr(cfg, "num_attention_heads", 1)
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // heads if heads else 0)
    kinds = layer_types(model)
    attn_layers = sum(1 for k in kinds if k in {"full_attention", "sliding_attention"}) or layers
    kv_bytes = batch * (context + tokens) * attn_layers * 2 * kv_heads * head_dim * 2 if mode == "decode" else 0
    machine = cached_machine_model()
    hbm_bw = machine.hbm_read_bytes_per_s if machine is not None else 4.39e12
    peak = (machine.tensor_peak_flops.get("bfloat16") if machine is not None else None) or 989e12
    flops = 2 * param_count * tokens * batch
    floor_s = max((param_bytes + kv_bytes) / hbm_bw, flops / peak if mode == "prefill" else 0.0)
    return {
        "param_bytes": param_bytes,
        "active_kv_bytes": kv_bytes,
        "flops": flops,
        "hbm_bw_tb_s": round(hbm_bw / 1e12, 3),
        "peak_tflop_s": round(peak / 1e12, 1),
        "sol_floor_us": floor_s * 1e6,
    }


def _flex_mask_without_compile_flag() -> None:
    """transformers 5.18 passes torch's deprecated ``_compile=True`` to
    ``create_block_mask``; its DeprecationWarning breaks ``fullgraph``. Without
    the flag Dynamo traces the mask inline, as the warning recommends.
    shortcut: patches transformers; drop once it stops passing ``_compile``."""
    from torch.nn.attention.flex_attention import create_block_mask
    from transformers import masking_utils

    masking_utils.create_block_mask = lambda *args, _compile=False, **kwargs: create_block_mask(*args, **kwargs)


def _load(name: str, revision: str | None, attention: str | None = None, config=None) -> torch.nn.Module:
    """``attention`` is the Hugging Face ``attn_implementation`` (None: its default)."""
    from transformers import AutoModelForCausalLM

    # Checkpoints that ship their own modeling code run it only on request:
    # MEGABAKE_TRUST_REMOTE_CODE=1, with a pinned --revision of code you read.
    trust = os.environ.get("MEGABAKE_TRUST_REMOTE_CODE") == "1"
    if trust and revision is None:
        raise ValueError("MEGABAKE_TRUST_REMOTE_CODE=1 needs a pinned --revision")
    if attention == "flex_attention":
        _flex_mask_without_compile_flag()
    model = AutoModelForCausalLM.from_pretrained(
        name,
        revision=revision,
        **({"attn_implementation": attention} if attention is not None else {}),
        dtype=torch.bfloat16,
        trust_remote_code=trust,
        **({"config": config} if config is not None else {}),
    )
    model.config.use_cache = False
    text_config(model).use_cache = False
    return model.to("cuda").eval()


def _calls_needed(args) -> int:
    return args.warmup + 2 * args.samples + 1  # warmup, synced, pipelined, trace


def _measure(name: str, call, args, trace_dir: Path) -> dict:
    """``call(index)`` makes call ``index`` of one variant (each index once,
    so decode advances one position per call)."""
    index = iter(range(_calls_needed(args)))
    for _ in range(args.warmup):
        call(next(index))
    torch.cuda.synchronize()
    synced = []
    for _ in range(args.samples):
        torch.cuda.synchronize()
        started = time.perf_counter()
        call(next(index))
        torch.cuda.synchronize()
        synced.append((time.perf_counter() - started) * 1e6)
    # A full collection over the compilers' objects inside the window would
    # add ~15 ms to one call.
    gc.collect()
    torch.cuda.synchronize()
    # The window nsys/ncu capture with --capture-range=cudaProfilerApi /
    # --profile-from-start off; a no-op without a profiler attached.
    torch.cuda.profiler.start()
    started = time.perf_counter()
    with torch.cuda.nvtx.range(name):
        for _ in range(args.samples):
            call(next(index))
    torch.cuda.synchronize()
    pipelined = (time.perf_counter() - started) * 1e6 / args.samples
    torch.cuda.profiler.stop()
    trace = kernel_trace(lambda: call(next(index)), trace_dir / f"{name}.json")
    return {
        "complete_call_us": statistics.median(synced),
        "pipelined_call_us": pipelined,
        "launch_count": trace["launch_count"],
        "kernel_duration_us": trace["kernel_duration_us"],
        "kernel_names": sorted(set(trace["kernel_names"]))[:40],
    }


def _plan_counts(same) -> dict:
    """Phases and grid barriers of the MegaBake megakernel."""
    compiled = same.megabake_compiled
    if compiled is None:
        return {}
    phases = compiled.plan.phases
    return {"phases": len(phases), "barriers": sum(phase.barrier is not None for phase in phases)}


def _run_cell(cell: dict, model, call_kwargs, reset, step_state, args, sol: dict, kv_layers=(), counters=()) -> dict:
    """Capture, verify and time both backends of one cell.

    ``call_kwargs(index)`` are the model's keyword arguments of call
    ``index``; ``reset()`` puts the cache back to the cell's starting state;
    ``step_state`` are the tensors one step writes (the KV caches)."""
    name = f"{cell['mode']}_{cell['attention']}" + (
        f"_{cell['context']}" if cell.get("context") is not None else ""
    )
    target = _ArgmaxWrapper(model).eval() if args.argmax and cell["mode"] == "decode" else model
    torch._dynamo.reset()
    started = time.perf_counter()
    reset()
    with torch.no_grad():
        same = compile_same_post_grad(
            target,
            (),
            call_kwargs(0),
            mode=cell["mode"],
            hoist_params=args.hoist_params,
            variants=args.variants,
            dump_dir=args.out / "dumps" / name,
        )
    # One capture serves both backends: its time less their compile times.
    setup = time.perf_counter() - started
    cell["shared_setup_s"] = setup - sum(same.compile_seconds.values())
    common = {
        "post_grad_sha256": same.post_grad_sha256,
        "hoist_params": args.hoist_params,
        "cudnn_sdp_enabled": args.cudnn_sdp_enabled,
    }
    cell.update(common)
    cell["inductor_graph_sha256"] = same.inductor_graph_sha256
    cell["hoisted_nodes"] = same.hoisted_nodes
    cell["compile_errors"] = dict(same.errors)

    with torch.no_grad():
        # Structure: pure FX graph, no eager HOP in Inductor's wrapper.
        verified = verify_apples_to_apples(
            same.post_grad_graph,
            same.compiled.get("inductor"),
            same.compiled.get("megabake"),
            cell["attention"],
        )
        # Numerics: one step on the un-graphed callables over independent
        # clones of the captured inputs (cudagraph warm-ups mutate the cache).
        reset()
        verified.update(
            numeric_gate(
                same,
                kv_layers,
                integer_state=[(counter, counter.detach().clone() + 1) for counter in counters],
                argmax=args.argmax and cell["mode"] == "decode",
            )
        )
    cell["verify"] = verified
    results = {}
    for variant in args.variants:
        entry: dict = {"backend": variant, **common}
        try:
            if variant in same.errors:
                raise RuntimeError(same.errors[variant])
            reset()

            def call(index, variant=variant):
                torch.compiler.cudagraph_mark_step_begin()
                return same(variant=variant, **call_kwargs(index))

            with torch.no_grad():
                entry.update(_measure(f"{name}_{variant}", call, args, args.out / "traces"))
            entry["compile_s"] = same.compile_seconds.get(variant)
            entry["inductor_fallback_ops"] = verified.get("inductor_fallback_ops", 0) if variant == "inductor" else 0
            entry["pct_sol_pipelined"] = round(100.0 * sol["sol_floor_us"] / entry["pipelined_call_us"], 2)
            if variant == "megabake":
                entry.update(_plan_counts(same))
            if variant == "inductor" and cell["attention"] == "flex_attention":
                entry["flex_kernel_in_trace"] = any("triton_tem" in kernel for kernel in entry["kernel_names"])
        except Exception as error:  # noqa: BLE001 - keep benchmarking the other variants
            traceback.print_exc()
            entry["error"] = f"{type(error).__name__}: {error}"
        print(f"{name} {variant}: {json.dumps({k: v for k, v in entry.items() if k != 'kernel_names'})}", flush=True)
        results[variant] = entry
    reset()
    del same
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return {**cell, **sol, "backends": results}


def bench_prefill(name: str, revision: str | None, attention: str, args) -> dict:
    prompt = (PROMPT * -(-args.prompt_tokens // len(PROMPT)))[: args.prompt_tokens]
    ids = torch.tensor([prompt], device="cuda")
    model = _load(name, revision, attention)
    cell = {"mode": "prefill", "attention": attention, "attention_used": model.config._attn_implementation, "prompt_tokens": len(prompt)}
    # flex_attention's mask creation branches on a given attention_mask's
    # values (no fullgraph), so the unpadded prompt goes without one; the
    # other implementations take the all-ones mask the old benchmark passed.
    kwargs = {"input_ids": ids} if attention == "flex_attention" else {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    sol = _sol_floor(model, "prefill", len(prompt), 0, 1)
    try:
        return _run_cell(cell, model, lambda index: kwargs, lambda: None, (), args, sol)
    except Exception as error:  # noqa: BLE001 - one failed cell does not stop the sweep
        traceback.print_exc()
        return {**cell, **sol, "error": f"{type(error).__name__}: {error}"}
    finally:
        del model
        torch.cuda.empty_cache()


@dataclass
class DecodeSetup:
    """The benchmark's decode cell: the unmodified Hugging Face model over a
    ``StaticCache`` with ``context`` tokens already cached."""

    model: torch.nn.Module
    cache: Any
    capacity: int
    # The model's keyword arguments of call ``index`` (position context + index).
    call_kwargs: Callable[[int], dict]
    # The per-layer token counters StaticCache writes at and masks up to.
    counters: list[torch.Tensor]
    kv_layers: list[tuple[torch.Tensor, torch.Tensor]]
    # Every tensor one step writes: the KV caches, then the counters.
    state: list[torch.Tensor]
    filled: list[tuple[torch.Tensor, torch.Tensor]]
    context: int = 0

    def reset_counters(self) -> None:
        """Back to ``context`` cached tokens: StaticCache writes at, and masks
        up to, its own per-layer counter and ignores ``cache_position``."""
        for counter in self.counters:
            counter.fill_(self.context)

    def reset(self) -> None:
        """The counters and the cache contents as the cell starts."""
        self.reset_counters()
        for tensor, saved in self.filled:
            tensor.copy_(saved)


def decode_setup(
    name: str, revision: str | None, attention: str, context: int, capacity: int, batch: int, calls: int
) -> DecodeSetup:
    """Load ``name`` with ``attention`` and build its ``StaticCache`` of
    ``capacity`` slots, positions for ``calls`` calls from ``context``."""
    from transformers import AutoConfig, StaticCache

    config = AutoConfig.from_pretrained(name, revision=revision)
    window = getattr(config, "sliding_window", None)
    if window and capacity <= window and getattr(config, "layer_types", None):
        # A window at least as long as the cache never drops a key, so sliding
        # layers compute full attention. Hugging Face's sliding static cache
        # keeps a Python length that recompiles the graph on every call.
        config.layer_types = ["full_attention"] * len(config.layer_types)
        # sliding_window stays set: Gemma 3 builds its sliding mask whatever
        # the layer types, and raises without a window.
        if hasattr(config, "use_sliding_window"):
            config.use_sliding_window = False
    model = _load(name, revision, attention, config=config)
    cache_ = StaticCache(config=model.config, max_cache_len=capacity)
    token = torch.full((batch, 1), 504, device="cuda")
    # Made on the device ahead of time: a host copy would synchronize every call.
    positions = [torch.tensor([[context + i]], device="cuda") for i in range(calls + 1)]
    with torch.no_grad():
        # StaticCache allocates its tensors on first use; one eager call does
        # that outside the CUDA graphs, so they stay the graphs' static inputs.
        model(input_ids=token, position_ids=positions[0], cache_position=positions[0].view(-1), past_key_values=cache_, use_cache=True)
    counters = [layer.cumulative_length for layer in cache_.layers if hasattr(layer, "cumulative_length")]

    def call_kwargs(index):
        return dict(
            input_ids=token,
            position_ids=positions[index],
            cache_position=positions[index].view(-1),
            past_key_values=cache_,
            use_cache=True,
        )

    # The cached context holds deterministic random rows (randn * 0.02), the
    # rest of the cache stays zero: a mis-indexed or transposed cached key
    # changes the result, and so does a read past the context.
    generator = torch.Generator().manual_seed(0)
    for layer in cache_.layers:
        for tensor in (layer.keys, layer.values):
            tensor.zero_()
            rows = torch.randn(tensor[:, :, :context].shape, generator=generator) * 0.02
            tensor[:, :, :context].copy_(rows.to(tensor.dtype))
    filled = [(t, t.clone()) for layer in cache_.layers for t in (layer.keys, layer.values)]
    state = [tensor for layer in cache_.layers for tensor in (layer.keys, layer.values)] + counters
    kv_layers = [(layer.keys, layer.values) for layer in cache_.layers if hasattr(layer, "keys")]
    return DecodeSetup(model, cache_, capacity, call_kwargs, counters, kv_layers, state, filled, context)


def decode_capacity(context: int, calls: int) -> int:
    """A cache just long enough for ``calls`` calls from ``context``: Hugging
    Face attends over the whole static cache, and its last position trips an
    out-of-bounds assert in a cache of exactly that length, hence the margin."""
    return context + calls + 8


def bench_decode(name: str, revision: str | None, attention: str, context: int, args) -> dict:
    # Each cell's cache is just long enough for one backend's calls (the
    # counters restart at the context for each).
    capacity = decode_capacity(context, _calls_needed(args))
    setup = decode_setup(name, revision, attention, context, capacity, args.batch, _calls_needed(args))
    model = setup.model
    cell = {"mode": "decode", "attention": attention, "attention_used": model.config._attn_implementation, "context": context, "capacity": capacity, "batch": args.batch, "argmax": args.argmax}
    sol = _sol_floor(model, "decode", 1, context, args.batch)
    try:
        return _run_cell(cell, model, setup.call_kwargs, setup.reset, setup.state, args, sol, setup.kv_layers, setup.counters)
    except Exception as error:  # noqa: BLE001 - one failed cell does not stop the sweep
        traceback.print_exc()
        return {**cell, **sol, "error": f"{type(error).__name__}: {error}"}
    finally:
        del model, setup
        torch.cuda.empty_cache()


def _bench_model(name: str, revision: str | None, args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"== {name}@{revision or 'main'} -> {args.out}", flush=True)
    report: dict[str, object] = {
        "model": f"{name}@{revision or 'main'}",
        "hf_attentions": list(args.hf_attentions),
        "gpu": torch.cuda.get_device_name(),
        "samples": args.samples,
        "warmup": args.warmup,
        "hoist_params": args.hoist_params,
        "cudnn_sdp_enabled": args.cudnn_sdp_enabled,
        "cudnn_sdp_probe_error": args.cudnn_sdp_error,
        "comparison": (
            "one Dynamo/AOT capture and one post-grad canonicalization per cell; "
            "Inductor (max-autotune, PDL) and MegaBake compile deep copies of that graph "
            "(post_grad_sha256) and replay through the same cudagraph_trees wrapper"
        ),
    }
    cells = []
    for attention in args.hf_attentions:
        if "prefill" in args.modes:
            cells.append(bench_prefill(name, revision, attention, args))
        if "decode" in args.modes:
            cells.extend(bench_decode(name, revision, attention, context, args) for context in args.contexts)
    report["cells"] = cells
    # One row per (mode, attention, backend), the summary the cells hold.
    report["summary"] = [
        {
            "mode": cell["mode"],
            "attention": cell["attention"],
            **({"context": cell["context"]} if "context" in cell else {}),
            "backend": backend,
            **{
                key: entry.get(key)
                for key in (
                    "post_grad_sha256",
                    "hoist_params",
                    "cudnn_sdp_enabled",
                    "inductor_fallback_ops",
                    "launch_count",
                    "complete_call_us",
                    "pipelined_call_us",
                    "pct_sol_pipelined",
                    "error",
                )
                if key in entry
            },
        }
        for cell in cells
        for backend, entry in cell.get("backends", {}).items()
    ]
    shas = {}
    for row in report["summary"]:
        key = (row["mode"], row["attention"], row.get("context"))
        shas.setdefault(key, set()).add(row.get("post_grad_sha256"))
    report["identical_post_grad_sha256"] = all(len(values) == 1 for values in shas.values())
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"wrote {args.out / 'report.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", nargs="+", default=[SMOLLM_MODEL_NAME], help="Hugging Face causal LM id(s)")
    parser.add_argument(
        "--revision", help=f"checkpoint revision (default: pinned for {SMOLLM_MODEL_NAME}, else main)"
    )
    parser.add_argument(
        "--hf-attentions",
        nargs="+",
        choices=ATTENTIONS,
        default=list(ATTENTIONS),
        help="Hugging Face attention implementations; every one runs in every mode",
    )
    parser.add_argument("--modes", nargs="+", choices=("prefill", "decode"), default=["prefill", "decode"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--prompt-tokens", type=int, default=len(PROMPT), help="prefill prompt length")
    parser.add_argument("--contexts", type=int, nargs="+", default=[0], help="decode: tokens already cached")
    parser.add_argument("--batch", type=int, default=1, help="decode batch size (sequences in lockstep)")
    parser.add_argument(
        "--argmax",
        action="store_true",
        help="include greedy argmax(-1) inside the timed decode graph (matches Hazy megakernel output)",
    )
    parser.add_argument(
        "--hoist-params",
        action="store_true",
        help="hoist parameter-only work before the graph is copied, for both compilers (default off)",
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/full_model"))
    args = parser.parse_args()
    args.cudnn_sdp_enabled, args.cudnn_sdp_error = _probe_cudnn_sdp()
    print(f"cudnn_sdp_enabled={args.cudnn_sdp_enabled} {args.cudnn_sdp_error or ''}", flush=True)
    root = args.out
    for name in args.model:
        revision = args.revision or (SMOLLM_REVISION if name == SMOLLM_MODEL_NAME else None)
        args.out = root / name.replace("/", "--") if len(args.model) > 1 else root
        _bench_model(name, revision, args)
        torch._dynamo.reset()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
