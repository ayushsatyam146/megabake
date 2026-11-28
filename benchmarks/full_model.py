"""Time a Hugging Face causal LM under torch.compile: Inductor against MegaBake.

Both backends compile the same unmodified Hugging Face model, cache and
calling loop, and both replay CUDA graphs through PyTorch's ``cudagraph_trees``:

- prefill (``--prompt-tokens``): ``AutoModelForCausalLM`` compiled directly,
  ``inductor`` with max-autotune, CUDA graphs and PDL, ``megabake`` as one
  phase megakernel.
- decode: one token per call, with ``--contexts`` tokens already in the cache.
  Both backends compile the model with a Hugging Face ``StaticCache`` and the
  attention ``--hf-attention`` names (``sdpa``, ``eager``, ``flex_attention``).
  ``--argmax`` puts greedy token selection inside the compiled graph. Cache
  contents stay zero: decode time does not depend on them.

Per variant: ``setup_s`` (load, compile, capture and first call), the median
synchronized call, the mean pipelined call (back to back, one sync), its share
of the HBM speed-of-light floor (``pct_sol_pipelined``), and the kernel count
and kernel time of one call. A variant that fails is recorded with its error.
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
from pathlib import Path

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # This checkout's sources, not whatever ``megabake`` the environment
    # installed (an editable install points at one tree only).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarks.measure import kernel_trace
from benchmarks.stateful_models import layer_types, text_config
from megabake import make_backend
from megabake.machine import cached_machine_model
from tests.fixtures import SMOLLM_MODEL_NAME, SMOLLM_REVISION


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


def _decode_sol_floor_us(model: torch.nn.Module, context: int, batch: int) -> dict[str, float]:
    """Compute exact parameter + active KV cache bytes read and the hardware
    speed-of-light floor using the calibrated ``MachineModel`` (or 4.39 TB/s H200
    default when uncalibrated)."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    cfg = text_config(model)
    layers = getattr(cfg, "num_hidden_layers", 0)
    kv_heads = getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 0))
    heads = getattr(cfg, "num_attention_heads", 1)
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // heads if heads else 0)
    kinds = layer_types(model)
    attn_layers = sum(1 for k in kinds if k in {"full_attention", "sliding_attention"}) or layers
    kv_bytes = batch * (context + 1) * attn_layers * 2 * kv_heads * head_dim * 2
    machine = cached_machine_model()
    hbm_bw = machine.hbm_read_bytes_per_s if machine is not None else 4.39e12
    total_bytes = param_bytes + kv_bytes
    return {
        "param_bytes": param_bytes,
        "active_kv_bytes": kv_bytes,
        "hbm_bw_tb_s": round(hbm_bw / 1e12, 3),
        "sol_floor_us": (total_bytes / hbm_bw) * 1e6,
    }


def _flex_mask_without_compile_flag() -> None:
    """transformers 5.18 passes torch's deprecated ``_compile=True`` to
    ``create_block_mask``; its DeprecationWarning breaks ``fullgraph``. Without
    the flag Dynamo traces the mask inline, as the warning recommends.
    shortcut: patches transformers; drop once it stops passing ``_compile``."""
    from torch.nn.attention.flex_attention import create_block_mask
    from transformers import masking_utils

    masking_utils.create_block_mask = lambda *args, _compile=False, **kwargs: create_block_mask(*args, **kwargs)


PROMPT = [1, 504, 3458, 314]
VARIANTS = ("inductor", "megabake")


def _load(name: str, revision: str | None, attention: str | None = None, config=None) -> torch.nn.Module:
    """``attention`` is the Hugging Face ``attn_implementation`` (None: its default)."""
    from transformers import AutoModelForCausalLM

    # Checkpoints that ship their own modeling code run it only on request:
    # MEGABAKE_TRUST_REMOTE_CODE=1, with a pinned --revision of code you read.
    trust = os.environ.get("MEGABAKE_TRUST_REMOTE_CODE") == "1"
    if trust and revision is None:
        raise ValueError("MEGABAKE_TRUST_REMOTE_CODE=1 needs a pinned --revision")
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


def _megabake(mode: str, out: Path):
    return make_backend(
        mode=mode,
        compile_kernel=True,
        cache=False,
        dump_dir=out / "dumps" / mode,
        scheduler="phase",
        cudagraphs=True,
    )


def _compile(module, backend: str, args) -> object:
    if backend == "inductor":
        # mode="max-autotune" plus PDL; compile takes mode or options, not both.
        options = {**torch._inductor.list_mode_options("max-autotune"), "triton.enable_pdl": True}
        return torch.compile(module, options=options, fullgraph=True, dynamic=False)
    # Kept for the report's plan counts (_plan_counts).
    args.megabake_backend = _megabake(args.mode, args.out)
    return torch.compile(
        module,
        backend=args.megabake_backend,
        fullgraph=True,
        dynamic=False,
    )


def _plan_counts(args) -> dict:
    """Phases and grid barriers of the last MegaBake megakernel, if any."""
    compiled = getattr(getattr(args, "megabake_backend", None), "megabake_last_compiled", None)
    if compiled is None:
        return {}
    phases = compiled.plan.phases
    return {"phases": len(phases), "barriers": sum(phase.barrier is not None for phase in phases)}


def _calls_needed(args) -> int:
    return 1 + args.warmup + 2 * args.samples + 1  # first, warmup, synced, pipelined, trace


def _measure(name: str, build, call, args) -> dict:
    """``build()`` returns the function; ``call(function, index)`` makes call
    ``index``, each index once, so decode advances one position per call."""
    try:
        torch._dynamo.reset()
        args.megabake_backend = None
        index = iter(range(_calls_needed(args)))
        started = time.perf_counter()
        function = build()
        call(function, next(index))
        torch.cuda.synchronize()
        setup = time.perf_counter() - started
        for _ in range(args.warmup):
            call(function, next(index))
        synced = []
        for _ in range(args.samples):
            torch.cuda.synchronize()
            started = time.perf_counter()
            call(function, next(index))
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
                call(function, next(index))
        torch.cuda.synchronize()
        pipelined = (time.perf_counter() - started) * 1e6 / args.samples
        torch.cuda.profiler.stop()
        trace = kernel_trace(lambda: call(function, next(index)), args.out / "traces" / f"{name}.json")
        entry = {
            "setup_s": setup,
            "complete_call_us": statistics.median(synced),
            "pipelined_call_us": pipelined,
            "launch_count": trace["launch_count"],
            "kernel_duration_us": trace["kernel_duration_us"],
            **_plan_counts(args),
        }
    except Exception as error:  # noqa: BLE001 - keep benchmarking the other variants
        traceback.print_exc()
        entry = {"error": f"{type(error).__name__}: {error}"}
    print(f"{name}: {json.dumps(entry)}", flush=True)
    torch.cuda.empty_cache()
    return entry


def bench_prefill(name: str, revision: str | None, args) -> dict:
    args.mode = "prefill"
    prompt = (PROMPT * -(-args.prompt_tokens // len(PROMPT)))[: args.prompt_tokens]
    ids = torch.tensor([prompt], device="cuda")
    mask = torch.ones_like(ids)
    model = _load(name, revision, args.hf_attention or "eager")

    def build(backend):
        compiled = _compile(model, backend, args)
        return lambda tokens, attention_mask: compiled(tokens, attention_mask=attention_mask)

    with torch.no_grad():
        results = {
            backend: _measure(f"prefill_{backend}", lambda: build(backend), lambda f, _: f(ids, mask), args)
            for backend in args.variants
        }
    return {"prompt_tokens": len(prompt), **results}


def _static_cache_decode(
    name: str, revision: str | None, capacity: int, context: int, backend_name: str, args
):
    """Compile the unmodified Hugging Face model + ``StaticCache`` with either
    ``backend="inductor"`` or ``backend="megabake"``—identical program, cache,
    and CUDA-graph runner."""
    from transformers import AutoConfig, StaticCache

    # cuDNN's attention fails to load its sublibrary on the test machine;
    # SDPA then takes flash or memory-efficient attention.
    torch.backends.cuda.enable_cudnn_sdp(False)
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
    if args.hf_attention == "flex_attention":
        _flex_mask_without_compile_flag()
    model = _load(name, revision, args.hf_attention, config=config)
    args.hf_attention_used = model.config._attn_implementation  # what Hugging Face resolved
    cache = StaticCache(config=model.config, max_cache_len=capacity)
    target_mod: torch.nn.Module = _ArgmaxWrapper(model).eval() if args.argmax else model

    def step(forward, token, position):
        out = forward(
            input_ids=token,
            position_ids=position,
            cache_position=position.view(-1),
            past_key_values=cache,
            use_cache=True,
        )
        return out.logits if hasattr(out, "logits") else out

    # StaticCache allocates its tensors on first use; one eager call does that
    # outside the CUDA graphs, so they stay the graphs' static inputs.
    step(target_mod, torch.full((args.batch, 1), 504, device="cuda"), torch.zeros((1, 1), dtype=torch.long, device="cuda"))
    # StaticCache writes at, and masks up to, its own per-layer token counter
    # and ignores ``cache_position``; start that counter at the context so the
    # calls attend over ``context`` cached tokens like MegaBake's.
    for layer in cache.layers:
        # Linear-attention layers (Qwen3.5) keep fixed-size state and no counter.
        if hasattr(layer, "cumulative_length"):
            layer.cumulative_length.fill_(context)
    compiled = _compile(target_mod, backend_name, args)
    return lambda token, position: step(compiled, token, position)


def bench_decode(name: str, revision: str | None, context: int, args) -> dict:
    args.mode = "decode"
    # Each variant gets a cache just long enough for its calls: Hugging Face
    # attends over the whole static cache. Its last position trips an
    # out-of-bounds assert in a cache of exactly that length, hence the margin.
    capacity = context + _calls_needed(args) + 8
    token = torch.full((args.batch, 1), 504, device="cuda")
    # Made on the device ahead of time: a host copy would synchronize every call.
    positions = [torch.tensor([[context + i]], device="cuda") for i in range(_calls_needed(args))]
    ref_model = _load(name, revision, "eager")
    sol = _decode_sol_floor_us(ref_model, context, args.batch)
    del ref_model
    torch.cuda.empty_cache()
    builds = {
        backend: (lambda b=backend: _static_cache_decode(name, revision, capacity, context, b, args))
        for backend in args.variants
    }
    with torch.no_grad():
        results = {
            backend: _measure(
                f"decode_{context}_{backend}", builds[backend], lambda f, i: f(token, positions[i]), args
            )
            for backend in args.variants
        }
    for backend_res in results.values():
        if isinstance(backend_res, dict) and "pipelined_call_us" in backend_res:
            backend_res["pct_sol_pipelined"] = round(
                100.0 * sol["sol_floor_us"] / backend_res["pipelined_call_us"], 2
            )
    attention = getattr(args, "hf_attention_used", None)
    return {"capacity": capacity, "batch": args.batch, "argmax": args.argmax, **sol, "attention_used": attention, **results}


def _bench_model(name: str, revision: str | None, args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"== {name}@{revision or 'main'} -> {args.out}", flush=True)
    report: dict[str, object] = {
        "model": f"{name}@{revision or 'main'}",
        "hf_attention": args.hf_attention,
        "gpu": torch.cuda.get_device_name(),
        "samples": args.samples,
        "warmup": args.warmup,
    }
    if "prefill" in args.modes:
        report["prefill"] = bench_prefill(name, revision, args)
    if "decode" in args.modes:
        report["decode"] = {str(c): bench_decode(name, revision, c, args) for c in args.contexts}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out / 'report.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", nargs="+", default=[SMOLLM_MODEL_NAME], help="Hugging Face causal LM id(s)")
    parser.add_argument(
        "--revision", help=f"checkpoint revision (default: pinned for {SMOLLM_MODEL_NAME}, else main)"
    )
    parser.add_argument(
        "--hf-attention",
        default=None,
        help="Hugging Face attention of both backends' model (decode default: Hugging Face's choice; "
        "prefill default: eager; sdpa, eager, flex_attention, ...)",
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
        help="include greedy argmax(-1) inside the timed graph (matches Hazy megakernel output)",
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/full_model"))
    args = parser.parse_args()
    root = args.out
    for name in args.model:
        revision = args.revision or (SMOLLM_REVISION if name == SMOLLM_MODEL_NAME else None)
        args.out = root / name.replace("/", "--") if len(args.model) > 1 else root
        _bench_model(name, revision, args)
        torch._dynamo.reset()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
