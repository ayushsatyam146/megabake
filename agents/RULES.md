# MegaBake Architecture & Engineering Rules (`agents/RULES.md`)

**Mandatory rules for all contributors and coding agents working in `/workspace/megabake`.**
Every rule below exists to preserve MegaBake's clean target-agnostic compiler architecture (see [docs/architecture.md](../docs/architecture.md)), prevent dead-code/multi-path sprawl, guarantee memory safety, and keep high-SOL performance generalizable across models and accelerators.

---

## 1. Strict Hardware Isolation ("The TPU Test")

MegaBake's core compiler must remain versatile enough that adding a radically different accelerator (e.g., a TPU with systolic MXUs, persistent 2D-tiled VMEM, and async DMA semaphores under `src/megabake/bodies/tpu/`) requires **zero changes** outside `src/megabake/bodies/`.

1. **100% of hardware-specific code lives under `src/megabake/bodies/<target>/`.**
   - Vendor toolchains (`cuda`, `cutlass`, `triton`, `quack`, `flash_attn`, `jax`, `pallas`), `torch.cuda`, SM/chip architecture strings (`sm80`, `sm90a`, `sm100`, etc.), provider names (`quack_sm90`, `g0_range`, `flash_decode`), hardware YAML specs (`bodies/cuda/devices/*.yaml`), calibration microbenchmarks, cost models, autotuners, and device runtimes (CUDA Graphs, ready buffers, stall timers) are **strictly forbidden** outside `src/megabake/bodies/<target>/`.
   - `src/megabake/bodies/__init__.py`, `bodies/interface.py`, and `bodies/backend.py` are **target-agnostic contract modules** and follow the exact same zero-hardware-leak rule.
   - `src/megabake/bodies/catalog.py` is a pure dynamic registry (`register_backend` / `unregister_backend`); never add top-level imports of target backends or generation modules to `catalog.py`.
2. **Program against `TargetDescriptor`, `MemorySpace`, `SyncEdge`, and `TargetBackend`—never GPU concepts.**
   - Outside `bodies/cuda/`, never read GPU-specific `TargetFacts` attributes (`multiprocessor_count`, `max_shared_memory_per_cta`, `max_threads_per_cta`, `max_registers_per_thread`, `threads_per_warp`). Always use target-neutral properties (`worker_count` / `parallel_units`, `leaf_capacity_bytes`, `max_threads_per_worker`, `memory_spaces`, `persistent_on_chip_spaces()`, `capabilities`).
   - Any target-specific behavior needed by a core stage (FX device context, FX graph pruning like CUDA's `BlockMask` detachment, autotune triggering, plan cost mapping, on-chip memory projection, execution wrapping) **must** be added as a clean method on `TargetBackend` in `bodies/backend.py` and dispatched via `bodies/catalog.py`.
3. **Preserve multi-space memory semantics in `memory.py`.**
   - Never assume all inter-op intermediates live in flat HBM. Respect `MemoryContract.preferred_output_space` and `TargetDescriptor.persistent_on_chip_spaces()` (e.g. persistent TPU `vmem` with automatic spill to `hbm`).

---

## 2. Zero `os.environ` & Zero Magic Constants in Core

1. **No `os.environ` or `os.getenv` in core compiler modules.**
   - Everything outside `src/megabake/bodies/<target>/` is forbidden from reading environment variables. This is enforced automatically by `test_no_os_environ_in_core_compiler` in `tests/unit/test_hardware_isolation.py`.
   - User-facing knobs belong as validated explicit options on `make_backend(...)` / `SelectionPolicy` (e.g. `mode`, `autotune`, `cudagraphs`, `hoist_params`, `fallback`).
2. **No hardcoded hardware or model-specific numbers in core.**
   - Never hardcode CUDA parameter limits (`24_000`), Hopper warpgroup thread counts (`+ 128`), SM counts (`60`, `132`), or single-model hidden sizes (`2048`) in core modules.
   - Decisions must derive from `TargetDescriptor`, `MemorySpace`, calibrated device profiles, and target-owned autotuning or cost modeling.
3. **Backend debug flags must never silently poison `PlanCache`.**
   - Inside `bodies/<target>/`, prefer autotuning and hardware-derived formulas over environment toggles.
   - Any backend toggle that alters body selection, scheduling, or generated kernel code **must** be included with its **exact actual default** in `TargetBackend.cache_key_data()`.

---

## 3. Single Canonical Path — No Parallel Stacks or Dead Code

1. **No parallel superseded engines.**
   - Before introducing a new kernel body, matcher, or tuning layer that supersedes an older one, either parameterize the existing implementation or delete the superseded path in the same change.
   - Never copy-paste 200+ line emitters or loop bodies for slight variants (e.g., split vs. unsplit, grouped vs. single, persistent vs. non-persistent); factor shared mechanics into parameterized helpers.
2. **No dead code, dead fields, or ghost directories.**
   - Do not leave unused vendored upstream files, dead dataclass fields computed everywhere and read nowhere, unreachable branches, or empty `__pycache__`-only directories after deletions.
   - Keep `tools/` (`dump_megakernels.py`, `diff_intermediates.py`, `phase_profile.py`, `plan_report.py`, `calibrate.py`) working whenever core plan/storage dataclasses change.
3. **Avoid fragile string/AST surgery in codegen.**
   - New device bodies should be structured, importable callables (`@cute.jit` on CUDA) rather than text-sliced functions patched with magic comments or placeholder regexes.
   - When a backend pass transforms a schedule (retiling, sibling grouping, norm folding, turnstiles), isolate it as a clean, testable pass function rather than burying it inside a monolithic code emitter.

---

## 4. Memory Safety & Synchronization Invariants

1. **Never delete a barrier without checking physical workspace overlap.**
   - `memory.py` reuses physical byte ranges `[offset_bytes, offset_bytes + size_bytes)` at `lifetime.end_phase`.
   - Any target-level optimization that replaces or elides a barrier (such as L0 atomic turnstiles or counted hand-offs in `bodies/cuda/codegen.py`) **must** verify physical byte-range non-overlap (`_has_physical_war_hazard`) for every non-waiting post-barrier phase—never check only logical `Value.storage_relation.storage_id`s.
2. **Never silently alias returned outputs across calls.**
   - Any fast-path execution wrapper (e.g. CUDA Graph replay) must guarantee input/output buffer safety and respect PyTorch's mutation and alias contracts.
3. **Preserve exact numerics and explicit casts.**
   - Explicit source casts in the FX graph are rounding points and must be preserved. Never silently downgrade accumulation or probability dtypes (e.g. hardcoding `bfloat16` for `float16`/`float32` inputs, or leaving `int8` contraction accumulators unpromoted).
   - Profiling instrumentation (`MEGABAKE_PHASE_TIMER`) should be clearly documented whenever it alters scheduling so profiling artifacts are never mistaken for production timings.

---

## 5. Frontend, IR & Semantic Matcher Rules

1. **Unmodified models only.**
   - Never monkeypatch Hugging Face or user model classes. Capture unmodified `nn.Module`s via `torch.compile(..., backend="megabake")`.
2. **Generic lowering is the correctness foundation.**
   - Every core ATen op should lower into `TensorProgram` IR cleanly. Keep `online_softmax=False` in AOT/Inductor post-grad capture so standalone `F.softmax` always lowers through standard reductions.
   - IR semantics must be **target-independent**: never rely on implicit GPU hardware behavior (such as unpredicated negative/out-of-bounds loads returning `0`); express padding or masking explicitly with `Where` in the IR.
3. **Semantic matchers (`ops/*`) must be general, not spelling-brittle.**
   - Match by mathematical/structural form (e.g. recognize both `scores * scale` and `scores / sqrt(d)`, both `scores + mask` and `mask + scores`, both `pow(x, 2)` and `x * x`), and share one canonical view-unwrapper and one linear-bound solver rather than duplicating analyzers per frontend entry point.
   - Target-specific FX graph rewrites (like detaching Triton `BlockMask` index tables on CUDA) belong in `TargetBackend.prepare_fx_graph()`, never unconditionally in `frontend.py`.

---

## 6. Performance Generalization Rules

1. **No single-model sweet spots.**
   - Any fast path (activation staging chunks, GQA group packing, short-context attention overlap, tile/split selection) must be sized dynamically from problem shape + `TargetDescriptor` / `DeviceTree` capacity so performance translates cleanly across model scales (1B, 3B, 7B, 8B, 14B, 32B, 70B) and model families (Llama, Qwen, Gemma, OLMo).
   - Never hardcode a threshold in an autotuner that disagrees with the body's actual eligibility check (e.g., `fast_short` max keys for `head_dim = 64` vs. `128`).
2. **Measure cold-L2 and full-model end-to-end.**
   - Benchmark full models with `benchmarks/backend_compare.py` (including multi-step FP32 `decode_check`), not just isolated L2-hot microbenchmarks.
   - Any performance claim must state: model, batch size, context length, dtype, GPU/accelerator, `kernel_time_us`, `pipelined_call_us`, `% SOL`, and `decode_check.passed == true`.

---

## 7. Mandatory Verification Checklist Before Finishing Any Change

Run these checks before considering any PR or agent task complete:

1. **Hardware Isolation & TPU Contract Gate (Required on every change):**
   ```bash
   .venv/bin/pytest tests/unit/test_hardware_isolation.py tests/unit/test_tpu_backend_isolation.py -q
   ```
2. **Full Unit Test Suite (Required on every change — 0 failures allowed):**
   ```bash
   .venv/bin/pytest tests/unit -q
   ```
3. **Lint Gate (Required on every modified/added file — 0 errors):**
   ```bash
   .venv/bin/ruff check <modified files>
   ```
4. **Live GPU Verification (Required for any change touching `bodies/cuda/`, `schedule.py`, `memory.py`, `ops/`, or `lowering.py`):**
   - Run relevant tests in `tests/gpu/`.
   - Run `benchmarks/backend_compare.py` on `meta-llama/Llama-3.2-1B-Instruct` (`--modes decode --attentions sdpa --batch 1 --contexts 1024 --backends megabake`) and verify **`decode_check.passed == true`** and **zero SOL regression**.
5. **Documentation Sync:**
   - Update [docs/architecture.md](../docs/architecture.md) whenever a pipeline stage, `TargetBackend` contract method, or major body architecture changes.
