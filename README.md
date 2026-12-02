<p align="center">
  <img src="assets/megabake.png" width="200" />
</p>

# MegaBake

MegaBake turns a captured PyTorch inference workload into a planned, composable CUDA megakernel. PyTorch and Hugging Face keep the model and runtime interface. MegaBake owns region fusion, CuTe DSL device bodies, scheduling, and execution planning.

- **Website:** [megabake.github.io](https://megabake.github.io)
- **Megakernels:** [megabake/megakernels](https://github.com/megabake/megakernels)

## Documents

| Document | What it holds |
| --- | --- |
| [docs/north-star.md](docs/north-star.md) | The fixed scope |
| [docs/architecture.md](docs/architecture.md) | The compiler as built and its target design |
| [docs/roadmap.md](docs/roadmap.md) | **What to do next**, what is missing, and the measured state |

The compilation path is:

1. Capture the invocation with Dynamo and preserve the PyTorch runtime contract.
2. Receive live FX after the pinned AOT/Inductor preparation and post-grad passes, before lowering and scheduling.
3. Recover tensor semantics and regions with explicit layouts, dependencies, effects, and numerical requirements.
4. Select CuTe device bodies (tuned where available, generated otherwise) and plan their execution in one persistent kernel.
5. Check the complete invocation and measure it against the strongest equivalent baseline.

`mode=prefill|decode` selects policy defaults and validates the captured state contract; actual dimensions select the bodies. Strict megakernel compilation is the default (`fallback=error`); `fallback=inductor` delegates the whole invocation to Inductor and labels the result `inductor_fallback`. Pass `compile_kernel=False` to keep the FX reference path for CPU-only capture work.

## Current status

Complete Hugging Face decoders compile into one cooperative CuTe kernel, in prefill and stateful decode: SmolLM-135M and 1.7B, Qwen2-0.5B, the DeepSeek-V3 0.6B draft, the Beam DFlash2 draft, gemma-2b, Gemma-3-270M, and Qwen3.5-0.8B (decode only; its prefill needs `cumsum`). The kernel covers the embedding, every layer, the final norm, the vocabulary projection, and the KV-cache updates.

- **Projections:** the Hopper TMA/WGMMA GEMM. Launches whose GEMMs have at most 64 rows use swapAB; `addmm` biases are added in the epilogue.
- **Attention:** recognized in the captured post-grad FX graph: ATen SDPA, `flex_attention` (arbitrary `score_mod`/`mask_mod` translated to scalar IR) and eager `bmm -> softmax -> bmm`; no custom ops. Prefill walks keys in 128-key tiles (constant scratch); in-place KV scatters (`StaticCache`'s `index_copy_`) fold into decode attention. Decode is flash decoding: each row's context splits across CTAs, and at long contexts a row packs the query heads that share a KV head, so each cached key and value is read once.
- **Small operators** (norms, RoPE, residual adds, gated activations) run generated bodies and, at decode sizes, fold into their consumer's barrier interval.
- **Synchronization:** a counting grid barrier (~0.7 µs at 60 CTAs). Full models do not use events yet.

Limits: SM90 and bf16 only; static shapes; prefill is slow above ~64 tokens; the compiler is still tuned to Llama-shaped models (see [docs/roadmap.md](docs/roadmap.md)).

## Current performance

The benchmark is [benchmarks/backend_compare.py](benchmarks/backend_compare.py). It loads the unmodified Hugging Face model with a `StaticCache` once per arm and compiles it two ways:

- `torch.compile(model, backend="inductor")` with max-autotune, CUDA graphs and PDL.
- `torch.compile(model, backend="megabake", mode="max-autotune")`.

Both arms get the same Dynamo graph, and neither runs a custom op. In decode, each arm is also checked over 16 steps against the same model run in fp32. It must write every new key and value into the right cache slot, leave the rest of the cache untouched, and stay within 2× of bf16 eager's distance from fp32. Any greedy token that differs from fp32's must be a near-tie. The headline compares each backend's fastest attention implementation (eager, sdpa or flex), because a single attention can overstate the gap.

Llama-3.2-1B decode, batch 1, full H200, bf16 (2026-12-02, [artifacts/backend_compare_2026-12-02](artifacts/backend_compare_2026-12-02/summary.txt); both backends pass the cache check in every cell):

| Cached tokens | Inductor (best) | MegaBake (best) | Speedup |
|---|---|---|---|
| 16 | 931 µs (eager) | 954 µs (eager) | 0.98x |
| 1,024 | 1,178 µs (flex) | 1,096 µs (flex) | 1.07x |

Run to run, Inductor's times move by up to 7%: an earlier run of the same cells gave 1.02x and 1.14x. At 16 cached tokens the two backends tie; at 1,024 MegaBake is 7–14% faster. MegaBake launches 1 kernel per call; Inductor launches 195–259. MegaBake reaches 50–57% of the speed-of-light floor (547 µs at 16 cached tokens). The best Inductor reaches 59% at 16 cached tokens and 47% at 1,024. In the cache check, Inductor's writes land 1.6–3.7× closer to fp32 than bf16 eager's. MegaBake's land between 0.6× and 1.5× eager's distance, inside the 2× limit.

Earlier measurements, on a 60-SM H200 MIG slice with bf16 and the retired harness (full table in [docs/roadmap.md](docs/roadmap.md#measured-state-2026-10-21)):

- **Decode, pipelined calls:** 5–55% faster than a CUDA-graphed Inductor decode on 6 of 8 models; 1.3x slower on Gemma 3 and 2.2x slower on Qwen3.5.
- **Long-context decode** (2026-10-27, flash-decoding attention): 6–29% faster than before at 4,096 cached keys on the head_dim-64 models. There SmolLM-135M, Qwen2-0.5B and the DeepSeek draft run 1.8–2.1x faster than graphed Inductor; SmolLM-1.7B is still 1.5x slower ([docs/roadmap.md](docs/roadmap.md#done-part-of-step-11-flash-decoding-attention-2026-10-27)).
- **Decode, synchronized calls:** roughly ties graphed Inductor; ~600 µs of host work per call loses four models.
- **Prefill** is slower than Inductor + CUDA graphs on every model, and 3–21x slower at 128–300 tokens.

Against hand-tuned baselines on a full H100 (external run, Llama-3.2-1B decode), MegaBake takes 1,784 µs/token. Hand-written CUDA graphs + PDL take 980 and HazyResearch's megakernel 966. Both are hand-written for this one model. With the real checkpoint on the 60-SM slice, the kernel reaches ~58% of read bandwidth. It loses most to decode attention that splits short contexts across CTAs, GEMMs that leave SMs idle, RoPE in its own barrier interval, and ~630 µs of host time per call; the LM head runs near peak. [docs/roadmap.md](docs/roadmap.md#done-external-baseline-llama-321b-2026-10-23) has the breakdown.

Reproduce on an SM90 device:

```bash
.venv/bin/python benchmarks/backend_compare.py                                            # Llama-3.2-1B decode, every attention
.venv/bin/python benchmarks/backend_compare.py --contexts 16 1024 --attentions flex_attention
.venv/bin/python benchmarks/backend_compare.py --model HuggingFaceTB/SmolLM-1.7B --modes prefill decode
MEGABAKE_PHASE_TIMER=1 .venv/bin/python tools/phase_profile.py --mode decode            # time per barrier interval
.venv/bin/python tools/dump_megakernels.py --checkpoint                                   # correctness check plus generated source
```

## Current frontend

The Dynamo backend runs the pinned AOT, pre-grad, and post-grad FX transformations, retains the result as an FX `GraphModule`, and compiles it on SM90 when the complete plan is supported. It does not invoke Inductor lowering or code generation. It preserves the PyTorch wrappers around arguments, outputs, aliases, and mutations, and separates its capture cache from compiled-plan reuse.

```python
import torch
import megabake

model = model.eval()
compiled = torch.compile(model, backend=megabake.make_backend(), fullgraph=True)
with torch.no_grad():
    output = compiled(example_input)
```

The development CLI also exercises the capture path. CPU commands use the reference forward; CUDA commands follow the same backend policy and require a supported graph:

```bash
python src/main.py demo --device cpu
python src/main.py transformers --model-name HuggingFaceTB/SmolLM-135M
python src/main.py export --callable module:callable --arg '[[1.0, 2.0]]'
```

## Environment setup

Use Python 3.12–3.14. CPU-only development and tests work on macOS; GPU execution requires an NVIDIA GPU and driver compatible with PyTorch's CUDA 13.0 build plus the CUDA 13.0 development toolkit. Python dependencies do not install `nvcc`; the CUDA version shown by `nvidia-smi` describes driver support, not the installed toolkit.

For development, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from your checkout:

```bash
uv sync --locked --extra dev --python 3.13
source .venv/bin/activate
megabake demo --device cpu
python -m pytest tests/unit
```

This installs the project in editable mode with development dependencies. `pyproject.toml` defines dependencies; `uv.lock` pins their versions. After changing dependencies, run `uv lock` and commit both files.

For CUDA development, install the optional compiler toolchain as well:

```bash
uv sync --locked --extra dev --extra cuda --python 3.13
```

To install with pip in an active Python environment, then check the result:

```bash
python -m pip install 'megabake @ git+https://github.com/megabake/megabake.git'
megabake doctor --cuda
```

This installs PyTorch 2.14, Transformers, NumPy and, on Linux, the CUTLASS DSL. The package exposes `import megabake` and the `megabake` CLI. From a checkout, use `python -m pip install .`, or `-e '.[dev]'` for development. Pip does not read UV's CUDA index configuration, so it takes PyTorch from PyPI. On Linux aarch64 (for example DGX Spark), that is the CUDA 13.0 build. If `megabake doctor` reports another CUDA build, install PyTorch from the CUDA 13.0 index first:

```bash
python -m pip install 'torch>=2.14,<2.15' --index-url https://download.pytorch.org/whl/cu130
```

Point `CUDA_HOME` at the CUDA 13.0 toolkit before compiling kernels, especially if `/usr/local/cuda` selects another version:

```bash
export CUDA_HOME=/path/to/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
```

Check the selected Python, PyTorch CUDA build, GPU visibility, and CUDA compiler:

```bash
python --version
python -c 'import torch; print("torch:", torch.__version__); print("CUDA runtime:", torch.version.cuda); print("GPU available:", torch.cuda.is_available())'
nvcc --version  # should report release 13.0
```

Or run all of these checks at once; add `--cuda` to fail instead of warn when a GPU piece is missing:

```bash
megabake doctor --cuda
```

Activate the environment again in new shells with `source .venv/bin/activate`.

```bash
.venv/bin/python -m megabake.main transformers \
  --model-name HuggingFaceTB/SmolLM-135M \
  --device cuda \
  --dump-dir fx_traces/smollm \
  --dump-compute-graph \
  --dump-lowering-graph
```
