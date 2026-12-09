"""torch.compile(backend="inductor") against torch.compile(backend="megabake") on a Hugging Face causal LM.

The plainest comparison: each backend gets its own freshly loaded model (and,
in decode, its own ``StaticCache``) and one ordinary ``torch.compile`` call,
with every optimization it offers turned on:

- inductor: ``fullgraph=True, dynamic=False`` with max-autotune's options
  (its CUDA graphs, GEMM autotuning, coordinate-descent tuning) plus PDL
  (``triton.enable_pdl``). ``torch.compile`` takes a ``mode`` or
  ``options``, not both, so the mode is spelled as its options. Freezing
  stays off: with it (PyTorch 2.14) the StaticCache tensors lose their
  static-input marks and Inductor skips its CUDA graphs over the cache
  writes ("mutated inputs"), which costs decode far more than freezing
  saves (Llama-3.2-1B at 16 keys: ~2,250 against ~990 us per call);
- megabake: ``backend="megabake", mode="max-autotune"``, as a user writes
  it: its CUDA graphs, its default parameter hoisting (the counterpart of
  freezing), strict (an unsupported graph is an error, never a silent
  Inductor fallback), prefill or decode inferred from the graph.

Per (mode, attention) cell and backend it reports the compile time, the
median synchronized call, the mean pipelined call (back to back, one sync),
the share of the speed-of-light floor, the kernels per call and their GPU
time (torch.profiler), and a sanity check of the first call against the
same model run eagerly (relative L2 of the logits, greedy token). Inductor
skipping its CUDA graphs is reported (``cudagraph_skips``), and so is the
number of kernels MegaBake ran (one megakernel per call).

Decode cells also get a multi-step check of what each backend writes into the
``StaticCache`` (``decode_check``). The truth is the same model and starting
cache in fp32, which greedy-decodes ``--check-steps`` tokens; bf16 eager is
not the truth (it lands up to ~0.3 relative L2 from fp32 on Llama-3.2-1B, and
picks different near-tie tokens), only the noise floor. The bf16 eager model
and the compiled one are then fed exactly fp32's tokens (teacher-forced, so a
near-tie flip cannot derail the rest) through a fresh ``input_ids`` tensor
every step, as ``generate()`` passes them. The compiled backend passes if:
every key and value slot it wrote, and every step's logits, are at most
``NOISE_FACTOR`` times as far from fp32 as bf16 eager's (a skipped, misplaced
or wrong-layer write reads as relative L2 ~1); the cached context before them
and the empty slots after them are bit-for-bit untouched; and any greedy token
that differs from fp32's is a near-tie by fp32's own logits (no wider a margin
than bf16 eager's own flips, or its logit noise, allow). A backend that
fails the check is left out of the headline, as is one that skipped its CUDA
graphs.

Every attention runs by default, and the headline compares each backend's
fastest attention per mode and context (``headline`` in the report): the
strongest Inductor, whichever attention gives it. Hugging Face's default,
sdpa, is Inductor's slowest decode path, so a single-attention comparison
can overstate MegaBake by up to 2x.

    .venv/bin/python benchmarks/backend_compare.py --model meta-llama/Llama-3.2-1B
    .venv/bin/python benchmarks/backend_compare.py --modes prefill decode --contexts 16 1024 \\
        --attentions eager sdpa flex_attention
"""

from __future__ import annotations

import argparse
import collections
import copy
import gc
import hashlib
import json
import os
import re
import statistics
import subprocess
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
    # This checkout's sources, not whatever ``megabake`` the environment installed.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from megabake.machine import cached_machine_model

PROMPT = [1, 504, 3458, 314]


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


# cuDNN's sublibraries in dependency order: graph first, ops before cnn/adv.
_CUDNN_SUBLIBRARIES = (
    "graph", "ops", "engines_precompiled", "engines_runtime_compiled",
    "engines_tensor_ir", "heuristic", "cnn", "adv", "ext",
)


def _pin_wheel_cudnn() -> list[str]:
    """Load every cuDNN sublibrary from the directory PyTorch's own
    ``libcudnn.so.9`` came from, by absolute path, before cuDNN first runs.

    cuDNN dlopens its sublibraries by soname, and ``LD_LIBRARY_PATH`` wins
    over the wheel's RUNPATH. A system toolkit on that path (a CUDA 12.8 image
    puts ``/usr/local/cuda/lib64``, with cuDNN 9.25 for CUDA 12, there) then
    supplies sublibraries of another cuDNN build, and every cuDNN SDPA call
    fails with ``CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED``. A soname already
    loaded is reused, so loading the wheel's copies first keeps the set whole.
    Returns the libraries loaded; empty when PyTorch's cuDNN is not a wheel's."""
    import ctypes

    torch.backends.cudnn.version()  # loads PyTorch's libcudnn.so.9
    with open("/proc/self/maps") as maps:
        paths = {line.split()[-1] for line in maps if line.rstrip().endswith("/libcudnn.so.9")}
    if len(paths) != 1:
        return []
    directory = Path(paths.pop()).parent
    loaded = []
    for name in _CUDNN_SUBLIBRARIES:
        library = directory / f"libcudnn_{name}.so.9"
        if library.exists():
            ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
            loaded.append(library.name)
    return loaded


@cache
def _probe_cudnn_sdp() -> tuple[bool, str | None]:
    """Whether cuDNN's SDPA runs here: one ``[1, 4, 16, 64]`` BF16 call under
    ``SDPBackend.CUDNN_ATTENTION``, after ``_pin_wheel_cudnn``. It stays
    enabled when it works and is disabled (SDPA then takes flash or
    memory-efficient attention) when its sublibraries fail to load."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if sys.platform == "linux" and torch.backends.cudnn.is_available():
        _pin_wheel_cudnn()
    try:
        query = torch.randn(1, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            torch.nn.functional.scaled_dot_product_attention(query, query, query)
        torch.cuda.synchronize()
    except Exception as error:  # noqa: BLE001 - any failure means cuDNN SDPA is unusable
        torch.backends.cuda.enable_cudnn_sdp(False)
        # Inductor's FX-graph and AOTAutograd cache keys omit the SDPA backend
        # flags, so a graph traced without cuDNN (memory-efficient attention)
        # would be served to later runs that have it. Neither read nor write.
        from torch._functorch import config as functorch_config
        from torch._inductor import config as inductor_config

        inductor_config.fx_graph_cache = False
        functorch_config.enable_autograd_cache = False
        return False, f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"
    torch.backends.cuda.enable_cudnn_sdp(True)
    return True, None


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
    if machine is not None:
        hbm_bw = machine.hbm_read_bytes_per_s
        peak = machine.tensor_peak_flops.get("bfloat16") or 989e12
    else:
        try:
            from megabake.bodies.catalog import backend_for_device
            from megabake.device import device_tree

            dev = torch.device("cuda", torch.cuda.current_device())
            tree = device_tree(backend_for_device(dev).probe_target(dev))
            hbm_bw = tree.read_bandwidth()
            peak = tree.flops_per_s("bfloat16") * tree.workers
        except Exception:  # noqa: BLE001
            hbm_bw = 4.39e12
            peak = 989e12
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
        return {
            "input_ids": token,
            "position_ids": positions[index],
            "cache_position": positions[index].view(-1),
            "past_key_values": cache_,
            "use_cache": True,
        }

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

BACKENDS = ("inductor", "megabake")
ATTENTIONS = ("eager", "sdpa", "flex_attention")


def compile_with(model: torch.nn.Module, backend: str):
    """One ordinary torch.compile of ``model`` with ``backend``'s optimizations."""
    if backend == "inductor":
        from torch._inductor import list_mode_options

        options = {**list_mode_options("max-autotune"), "triton.enable_pdl": True}
        return torch.compile(model, backend="inductor", fullgraph=True, dynamic=False, options=options)
    import megabake  # noqa: F401 - registers backend="megabake"

    return torch.compile(model, backend="megabake", fullgraph=True, dynamic=False, mode="max-autotune")


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    expected = expected.float()
    scale = expected.norm().item()
    difference = (actual.float() - expected).norm().item()
    return difference / scale if scale else difference


def logits_of(output) -> torch.Tensor:
    return output.logits if hasattr(output, "logits") else output


def profile_calls(call, first: int, count: int) -> dict:
    """Kernels per call and their summed GPU time over ``count`` calls."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for index in range(first, first + count):
            call(index)
        torch.cuda.synchronize()
    kernels = [
        event
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA and "Memcpy" not in event.name and "Memset" not in event.name
    ]
    return {
        "kernels_per_call": round(len(kernels) / count, 1),
        "kernel_time_us": round(sum(event.device_time_total for event in kernels) / count, 1),
        "top_kernels": sorted({event.name[:80] for event in kernels})[:12],
    }


def calls_needed(warmup: int = 5, samples: int = 40, profile_calls: int = 5) -> int:
    """Calls one arm makes: the first (compiling) call, warmup, the synced and
    pipelined samples, and the profiled calls."""
    return 1 + warmup + 2 * samples + profile_calls


def decode_capacity(context: int, calls: int) -> int:
    """StaticCache slots for ``calls`` decode steps from ``context``."""
    return context + calls + 8


# decode_check limits. The reference is the model in fp32; bf16 eager
# measures how far an honest bf16 run lands from it. A backend may be at most
# NOISE_FACTOR times as far (and always NOISE_FLOOR), and a greedy token may
# differ from fp32's only where fp32's own margin between the two is within
# NEAR_TIE_RMS times bf16 eager's RMS logit noise at that step. A skipped or
# misplaced cache write reads as relative L2 ~1 and fails. A token bf16 eager
# itself flips is a near-tie by definition, so the near-tie margin is also at
# least the largest fp32 margin among eager's own flips in the cell: with many
# rows (batch 32: 512 tokens) a fixed RMS multiple alone trips on honest noise.
NOISE_FACTOR = 2.0
NOISE_FLOOR = 0.02
NEAR_TIE_RMS = 3.0


def decode_replay(step: Callable[[dict], Any], setup: DecodeSetup, tokens: list[torch.Tensor]) -> dict:
    """From the cell's starting cache, run one decode step per token in
    ``tokens`` (positions ``context``, ``context + 1``, ...); return each step's
    last-position logits and the cache tensors afterwards."""
    setup.reset()
    logits = []
    for index, token in enumerate(tokens):
        # A fresh tensor every step, as generate() passes its next token.
        output = step({**setup.call_kwargs(index), "input_ids": token.clone()})
        logits.append(logits_of(output)[:, -1, :].float())
    torch.cuda.synchronize()
    cache = [tensor.clone() for tensor, _ in setup.filled]
    setup.reset()
    return {"logits": logits, "cache": cache}


def fp32_reference(model: torch.nn.Module, setup: DecodeSetup, steps: int) -> dict:
    """The decode check's ground truth: a copy of ``model`` in fp32 over the
    cell's starting cache upcast to fp32 greedy-decodes ``steps`` tokens.
    Returns each step's input token, its last-position logits, and the cache
    afterwards; the cell's own bf16 cache is restored."""
    reference = copy.deepcopy(model).float()
    layers = list(setup.cache.layers)
    originals = [(layer.keys, layer.values) for layer in layers]
    saved = iter(start for _, start in setup.filled)
    try:
        for layer in layers:
            layer.keys = next(saved).float()
            layer.values = next(saved).float()
        setup.reset_counters()
        tokens = [setup.call_kwargs(0)["input_ids"].clone()]
        logits = []
        for index in range(steps):
            output = reference(**{**setup.call_kwargs(index), "input_ids": tokens[index].clone()})
            logits.append(logits_of(output)[:, -1, :].float())
            if index + 1 < steps:
                tokens.append(logits[-1].argmax(-1, keepdim=True))
        torch.cuda.synchronize()
        cache = [tensor.clone() for layer in layers for tensor in (layer.keys, layer.values)]
    finally:
        for layer, (keys, values) in zip(layers, originals, strict=True):
            layer.keys, layer.values = keys, values
        setup.reset()
        del reference
        torch.cuda.empty_cache()
    return {"tokens": tokens, "logits": logits, "cache": cache}


def _worst_slot(run: dict, reference: dict, context: int, steps: int) -> tuple[float, int | None, int | None]:
    """The written cache slot (slot dimension 2, StaticCache's
    ``[batch, kv_heads, capacity, head_dim]``) farthest from the reference."""
    worst: tuple[float, int | None, int | None] = (0.0, None, None)
    for index, (actual, expected) in enumerate(zip(run["cache"], reference["cache"], strict=True)):
        for slot in range(context, context + steps):
            error = relative_l2(actual[:, :, slot], expected[:, :, slot])
            if error > worst[0]:
                worst = (error, index, slot)
    return worst


def compare_decode(reference: dict, eager: dict, compiled: dict, initial: list[torch.Tensor], context: int) -> dict:
    """Judge a compiled decode replay against the fp32 ``reference``, with
    the bf16 ``eager`` replay of the same tokens as the noise floor.

    ``initial`` holds the bf16 cache tensors as the cell starts; the replay
    wrote slots ``context`` up to ``context + steps`` and nothing else."""
    steps = len(reference["logits"])
    slot_error, slot_tensor, slot = _worst_slot(compiled, reference, context, steps)
    eager_slot_error = _worst_slot(eager, reference, context, steps)[0]
    slot_limit = max(NOISE_FACTOR * eager_slot_error, NOISE_FLOOR)
    context_intact = all(
        torch.equal(actual[:, :, :context], start[:, :, :context])
        for actual, start in zip(compiled["cache"], initial, strict=True)
    )
    empty_untouched = all(
        torch.equal(actual[:, :, context + steps :], start[:, :, context + steps :])
        for actual, start in zip(compiled["cache"], initial, strict=True)
    )
    logits_error = max(relative_l2(a, r) for a, r in zip(compiled["logits"], reference["logits"], strict=True))
    eager_logits_error = max(relative_l2(e, r) for e, r in zip(eager["logits"], reference["logits"], strict=True))
    logits_limit = max(NOISE_FACTOR * eager_logits_error, NOISE_FLOOR)
    eager_flip_gaps = [
        float(expected[row, expected[row].argmax()] - expected[row, noisy[row].argmax()])
        for noisy, expected in zip(eager["logits"], reference["logits"], strict=True)
        for row in torch.nonzero(noisy.argmax(-1) != expected.argmax(-1)).flatten().tolist()
    ]
    eager_flip_gap = max(eager_flip_gaps, default=0.0)
    near_ties, wrong = [], []
    for step, (actual, expected, noisy) in enumerate(
        zip(compiled["logits"], reference["logits"], eager["logits"], strict=True)
    ):
        chosen, best = actual.argmax(-1), expected.argmax(-1)
        for row in torch.nonzero(chosen != best).flatten().tolist():
            gap = float(expected[row, best[row]] - expected[row, chosen[row]])
            limit = max(NEAR_TIE_RMS * float((noisy[row] - expected[row]).square().mean().sqrt()), eager_flip_gap)
            detail = {"step": step, "row": row, "fp32_gap": round(gap, 4), "limit": round(limit, 4)}
            (near_ties if gap <= limit else wrong).append(detail)
    report = {
        "steps": steps,
        "reference": "fp32",
        "max_slot_rel_l2": round(slot_error, 5),
        "slot_limit": round(slot_limit, 5),
        "worst_slot": {"cache_tensor": slot_tensor, "slot": slot},
        "context_intact": context_intact,
        "empty_slots_untouched": empty_untouched,
        "max_logits_rel_l2": round(logits_error, 5),
        "logits_limit": round(logits_limit, 5),
        "near_tie_tokens": near_ties,
        "wrong_tokens": wrong,
        "eager_bf16": {
            "max_slot_rel_l2": round(eager_slot_error, 5),
            "max_logits_rel_l2": round(eager_logits_error, 5),
            "tokens_differing": len(eager_flip_gaps),
            "max_flip_fp32_gap": round(eager_flip_gap, 4),
        },
    }
    failures = []
    if slot_error > slot_limit:
        failures.append(f"cache slot {slot} of tensor {slot_tensor} is {slot_error:.3f} from fp32 (limit {slot_limit:.3f})")
    if not context_intact:
        failures.append("the cached context changed")
    if not empty_untouched:
        failures.append("a slot past the written ones changed")
    if logits_error > logits_limit:
        failures.append(f"logits are {logits_error:.3f} from fp32 (limit {logits_limit:.3f})")
    if wrong:
        failures.append(f"{len(wrong)} greedy tokens differ from fp32 beyond a near-tie")
    report["passed"] = not failures
    if failures:
        report["failures"] = failures
    return report


def _warn_gpu_contention() -> list[str]:
    """Warn when other compute processes are active on the GPU."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:  # noqa: BLE001
        return []
    me = str(os.getpid())
    others = [
        line.strip()
        for line in out.splitlines()
        if line.strip()
        and line.split(",")[0].strip() != me
        and "Insufficient Permissions" not in line
    ]
    if others:
        print(f"WARNING: concurrent GPU compute processes detected: {others}", file=sys.stderr, flush=True)
    return others


def graph_fingerprint(model: torch.nn.Module, kwargs_of: Callable[[int], dict], reset: Callable[[], Any]) -> dict:
    """Capture the Dynamo FX graph once and return its normalized SHA-256 and op histogram."""
    captured: list[dict] = []

    def recorder(gm: torch.fx.GraphModule, example_inputs):
        # Normalize placeholder/arg local numbers so identical graphs hash identically.
        norm_code = re.sub(r"\b(l_[a-zA-Z0-9_]+|arg\d+_\d+)\b", lambda m: re.sub(r"\d+$", "N", m.group(0)), gm.code)
        op_counts = collections.Counter(
            str(n.target) for n in gm.graph.nodes if n.op == "call_function"
        )
        captured.append({
            "sha256": hashlib.sha256(norm_code.encode()).hexdigest(),
            "nodes": len(gm.graph.nodes),
            "ops": dict(sorted(op_counts.items())),
        })
        return gm.forward

    torch._dynamo.reset()
    try:
        compiled = torch.compile(model, backend=recorder, fullgraph=True, dynamic=False)
        with torch.no_grad():
            compiled(**kwargs_of(0))
        torch.cuda.synchronize()
    finally:
        reset()
        torch._dynamo.reset()
    return captured[0] if len(captured) == 1 else {"graphs": captured}


def _cell_graph_fingerprint(cell: dict, args) -> dict:
    calls = calls_needed(args.warmup, args.samples, args.profile_calls)
    if cell["mode"] == "decode":
        capacity = decode_capacity(cell["context"], calls)
        setup = decode_setup(args.model, args.revision, cell["attention"], cell["context"], capacity, args.batch, calls)
        try:
            return graph_fingerprint(setup.model, setup.call_kwargs, setup.reset)
        finally:
            del setup
            gc.collect()
            torch.cuda.empty_cache()
    model = _load(args.model, args.revision, cell["attention"])
    prompt = (PROMPT * -(-args.prompt_tokens // len(PROMPT)))[: args.prompt_tokens]
    ids = torch.tensor([prompt] * args.batch, device="cuda")
    fixed = {"input_ids": ids} if cell["attention"] == "flex_attention" else {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    try:
        return graph_fingerprint(model, lambda _i: fixed, lambda: None)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_backend(backend: str, cell: dict, args) -> dict:
    """Load a fresh model for ``backend``, compile it, check it, time it."""
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    calls = calls_needed(args.warmup, args.samples, args.profile_calls)
    if cell["mode"] == "decode":
        capacity = decode_capacity(cell["context"], calls)
        setup = decode_setup(args.model, args.revision, cell["attention"], cell["context"], capacity, args.batch, calls)
        model, reset = setup.model, setup.reset

        def kwargs_of(index):
            return setup.call_kwargs(index)

        sol = _sol_floor(model, "decode", 1, cell["context"], args.batch)
    else:
        model = _load(args.model, args.revision, cell["attention"])
        prompt = (PROMPT * -(-args.prompt_tokens // len(PROMPT)))[: args.prompt_tokens]
        ids = torch.tensor([prompt] * args.batch, device="cuda")
        # flex_attention's mask creation branches on a given mask's values,
        # so the unpadded prompt goes without one.
        fixed = {"input_ids": ids} if cell["attention"] == "flex_attention" else {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def reset():
            return None

        def kwargs_of(index):
            return fixed

        sol = _sol_floor(model, "prefill", len(prompt), 0, args.batch)
    entry: dict = {"backend": backend}
    try:
        with torch.no_grad():
            reset()
            eager = logits_of(model(**kwargs_of(0))).detach().clone()
            reset()
            if cell["mode"] == "decode" and args.check_steps:
                # The decode check's fp32 truth and bf16 noise floor, eager and
                # before compiling.
                reference = fp32_reference(model, setup, args.check_steps)
                eager_run = decode_replay(lambda kwargs, eager=model: eager(**kwargs), setup, reference["tokens"])
            compiled = compile_with(model, backend)

            def call(index):
                torch.compiler.cudagraph_mark_step_begin()
                return compiled(**kwargs_of(index))

            skips = counters["inductor"]["cudagraph_skips"]
            started = time.perf_counter()
            first = logits_of(call(0)).detach().clone()
            torch.cuda.synchronize()
            entry["compile_s"] = round(time.perf_counter() - started, 1)
            entry["vs_eager_rel_l2"] = round(relative_l2(first, eager), 5)
            entry["greedy_token_matches_eager"] = bool(torch.equal(first[..., -1, :].argmax(-1), eager[..., -1, :].argmax(-1)))
            reset()
            index = iter(range(1, calls))
            for _ in range(args.warmup):
                call(next(index))
            torch.cuda.synchronize()
            entry["cudagraph_skips"] = counters["inductor"]["cudagraph_skips"] - skips
            synced = []
            for _ in range(args.samples):
                torch.cuda.synchronize()
                started = time.perf_counter()
                call(next(index))
                torch.cuda.synchronize()
                synced.append((time.perf_counter() - started) * 1e6)
            gc.collect()
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(args.samples):
                call(next(index))
            torch.cuda.synchronize()
            pipelined = (time.perf_counter() - started) * 1e6 / args.samples
            entry["synced_call_us"] = round(statistics.median(synced), 1)
            entry["pipelined_call_us"] = round(pipelined, 1)
            entry["pct_sol_pipelined"] = round(100.0 * sol["sol_floor_us"] / pipelined, 1)
            entry.update(profile_calls(call, next(index), args.profile_calls))
            if cell["mode"] == "decode" and args.check_steps:

                def compiled_step(kwargs):
                    torch.compiler.cudagraph_mark_step_begin()
                    return compiled(**kwargs)

                compiled_run = decode_replay(compiled_step, setup, reference["tokens"])
                initial = [start for _, start in setup.filled]
                entry["decode_check"] = compare_decode(reference, eager_run, compiled_run, initial, cell["context"])
    except Exception as error:  # noqa: BLE001 - report it, keep going
        traceback.print_exc()
        entry["error"] = f"{type(error).__name__}: {str(error)[:2000]}"
    finally:
        del model
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
    entry["sol_floor_us"] = round(sol["sol_floor_us"], 1)
    return entry


def headline(cells: list[dict]) -> list[dict]:
    """Per (mode, context), each backend's fastest attention: the
    comparison that cannot rest on a weak Inductor path. A run that failed,
    that failed its decode check, or in which Inductor skipped its CUDA
    graphs does not count."""
    groups: dict[tuple, list[dict]] = {}
    for cell in cells:
        groups.setdefault((cell["mode"], cell.get("context")), []).append(cell)
    rows = []
    for (mode, context), group in groups.items():
        row: dict = {"mode": mode, **({"context": context} if context is not None else {})}
        for backend in BACKENDS:
            runs = [
                (cell["backends"][backend]["pipelined_call_us"], cell["attention"])
                for cell in group
                if backend in cell["backends"]
                and "error" not in cell["backends"][backend]
                and not cell["backends"][backend].get("cudagraph_skips")
                and cell["backends"][backend].get("decode_check", {}).get("passed", True)
            ]
            if runs:
                best_us, attention = min(runs)
                row[f"{backend}_us"] = best_us
                row[f"{backend}_attention"] = attention
        if "inductor_us" in row and "megabake_us" in row:
            row["megabake_over_inductor"] = round(row["inductor_us"] / row["megabake_us"], 3)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    parser.add_argument("--revision")
    parser.add_argument("--modes", nargs="+", choices=("prefill", "decode"), default=["decode"])
    parser.add_argument("--attentions", nargs="+", choices=ATTENTIONS, default=list(ATTENTIONS))
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    parser.add_argument("--contexts", type=int, nargs="+", default=[16], help="decode: tokens already cached")
    parser.add_argument("--prompt-tokens", type=int, default=len(PROMPT), help="prefill prompt length")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--profile-calls", type=int, default=5)
    parser.add_argument(
        "--check-steps", type=int, default=16, help="decode: teacher-forced steps of the cache-write check (0: off)"
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/backend_compare/report.json"))
    args = parser.parse_args()
    if not 0 <= args.check_steps <= calls_needed(args.warmup, args.samples, args.profile_calls):
        parser.error("--check-steps must fit in the cache: at most the timed calls")
    cudnn, cudnn_error = _probe_cudnn_sdp()
    _warn_gpu_contention()
    cells = []
    for attention in args.attentions:
        for mode in args.modes:
            for context in args.contexts if mode == "decode" else [None]:
                cell = {"mode": mode, "attention": attention, **({"context": context} if context is not None else {})}
                cell["graph_fingerprint"] = _cell_graph_fingerprint(cell, args)
                cell["backends"] = {}
                for backend in args.backends:
                    entry = run_backend(backend, cell, args)
                    cell["backends"][backend] = entry
                    print(json.dumps({**{k: v for k, v in cell.items() if k != "backends"}, **{k: v for k, v in entry.items() if k != "top_kernels"}}), flush=True)
                cells.append(cell)
    report = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "batch": args.batch,
        "samples": args.samples,
        "warmup": args.warmup,
        "cudnn_sdp_enabled": cudnn,
        "cudnn_sdp_probe_error": cudnn_error,
        "inductor": 'torch.compile(backend="inductor", fullgraph=True, dynamic=False, options=max-autotune + triton.enable_pdl)',
        "megabake": 'torch.compile(backend="megabake", fullgraph=True, dynamic=False, mode="max-autotune")',
        "headline": headline(cells),
        "cells": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print()
    print("Best against best (each backend's fastest attention, pipelined calls):")
    for row in report["headline"]:
        where = f"{row['mode']}" + (f" @{row['context']}" if "context" in row else "")
        if "megabake_over_inductor" not in row:
            print(f"  {where:<14} incomplete: {row}")
            continue
        print(
            f"  {where:<14} inductor {row['inductor_us']:>7.0f} us ({row['inductor_attention']})"
            f"   megabake {row['megabake_us']:>7.0f} us ({row['megabake_attention']})"
            f"   megabake speedup {row['megabake_over_inductor']:.2f}x"
        )
    print()
    print(
        f"{'cell':<28}{'backend':<10}{'synced us':>11}{'pipelined us':>14}{'% SOL':>8}{'kernels':>9}"
        f"{'vs eager':>10}{'cache':>9}  note"
    )
    for cell in cells:
        name = f"{cell['mode']} {cell['attention']}" + (f" @{cell['context']}" if "context" in cell else "")
        for backend, entry in cell["backends"].items():
            if "error" in entry:
                print(f"{name:<28}{backend:<10}  error: {entry['error'][:90]}")
                continue
            check = entry.get("decode_check")
            notes = []
            if entry.get("cudagraph_skips"):
                notes.append("CUDA GRAPHS SKIPPED")
            if check is not None and not check["passed"]:
                notes.append("DECODE CHECK FAILED: " + "; ".join(check["failures"]))
            print(
                f"{name:<28}{backend:<10}{entry['synced_call_us']:>11.0f}{entry['pipelined_call_us']:>14.0f}"
                f"{entry['pct_sol_pipelined']:>8.1f}{entry['kernels_per_call']:>9.0f}{entry['vs_eager_rel_l2']:>10.4f}"
                + (f"{('ok' if check['passed'] else 'FAIL'):>9}" if check is not None else f"{'-':>9}")
                + ("  " + "; ".join(notes) if notes else "")
            )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
