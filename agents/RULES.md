# MegaBake Architecture & Engineering Rules (`agents/RULES.md`)

**Mandatory rules for all contributors and coding agents working in `/workspace/megabake`.**
Every rule below exists to preserve MegaBake's clean target-agnostic compiler architecture (see [docs/architecture.md](../docs/architecture.md)), prevent dead-code/multi-path sprawl, eliminate hollow-core inversions, guarantee memory safety, and keep high-SOL performance generalizable across models and accelerators.

---

## 1. Strict Hardware Isolation ("The TPU Test")

MegaBake's core compiler must remain versatile enough that adding a radically different accelerator (e.g., a TPU with systolic MXUs, persistent 2D-tiled VMEM, and async DMA semaphores under `backends/tpu/`) requires **zero changes** outside `backends/<target>/`.

1. **100% of hardware-specific code lives under `backends/<target>/`.**
   - Vendor toolchains (`cuda`, `cutlass`, `triton`, `quack`, `flash_attn`, `jax`, `pallas`), `torch.cuda`, SM/chip architecture strings (`sm80`, `sm90a`, `sm100`, etc.), provider names (`quack_sm90`, `g0_range`, `flash_decode`), hardware YAML specs (`backends/cuda/hardware/devices/*.yaml`), calibration microbenchmarks, cost models, autotuners, target-specific execution schedulers (e.g. CUDA persistent-CTA turnstiles, warp-row norm/argmax folding, sibling wave grouping, CTA rotations), codegen, and device runtimes (CUDAGraphs, ready buffers, stall timers) are **strictly forbidden** outside `backends/<target>/`.
   - Inside each target backend, **pure DSL kernel bodies live under `backends/<target>/bodies/`** (with arch-specific subfolders such as `bodies/sm80/`, `bodies/sm90/`, `bodies/sm100/`). Backend infrastructure (`backend.py`, `hardware/`, `planning/`, `codegen/`, `runtime/`) communicates with arch-specific bodies **exclusively** through typed protocols (`BodyCodegenHooks`, `TableGemmAdapter`, `BodyPlan`)—never by hard-importing `bodies/sm90/*` or branching on provider string literals.
   - `backends/__init__.py`, `backends/interface.py`, `backends/base.py`, and `backends/registry.py` are **target-agnostic contract modules** and follow the exact same zero-hardware-leak rule.
   - `backends/registry.py` is a pure lazy dynamic registry (`register_backend` / `unregister_backend`); never eagerly import CUDA, `cutlass`, or `quack` when compiling for CPU, TPU, or another non-CUDA backend.
2. **Program against target-neutral contracts—never GPU concepts or "hollow-core" inversions.**
   - Core modules and `backends/{interface,base}.py` must use target-neutral primary field names (`worker_count`, `threads_per_worker`, `worker_tile_shape`, `group_shape`, `accelerator_op_family`, `participant_roles`, `private_state_per_thread`, `dynamic_scratch_bytes`, `max_active_workers_per_unit`, `recurring_device_operations`)—never GPU names (`grid_size`, `threads_per_block`, `cta_shape`, `mma_family`, `warp_roles`, `registers_per_thread`, `dynamic_shared_memory_bytes`, `active_blocks_per_sm`, `cudagraphs`).
   - **No hollow-core inversions:** Never smuggle a target's multi-pass scheduler into core behind a 10+ hook protocol communicating through untyped `dict[str, Any]` bags (`phase_decisions`, `metadata`) or secret target keys (`free_attn_rotation`, `recompute_fence_indices`). Core owns only genuinely target-agnostic scheduling and safety primitives (`BarrierInterval`, `PhysicalWorkspaceAnalyzer`, `verify_barrier_elisions`); target backends own their own typed execution schedulers and submit a `BarrierElisionSpec` to core for verification.
3. **Preserve multi-space memory semantics in `memory.py`.**
   - Never assume all inter-op intermediates live in flat HBM. Respect `MemoryContract.preferred_output_space` and `TargetDescriptor.persistent_on_chip_spaces()` (e.g. persistent TPU `vmem` with automatic spill to `hbm`).

---

## 2. Zero `os.environ` & Zero Magic Constants in Core

1. **No `os.environ` or `os.getenv` in core compiler modules.**
   - Everything outside `backends/<target>/` is forbidden from reading environment variables. Enforced automatically by `test_hardware_isolation.py`.
   - Inside `backends/<target>/`, **all** environment reads must go through `backends/<target>/config.py`.
   - User-facing knobs belong as validated explicit options on `make_backend(...)` / `SelectionPolicy` (e.g. `mode`, `autotune`, `capture_graph`, `hoist_params`, `fallback`).
2. **No hardcoded hardware or model-specific numbers in core.**
   - Never hardcode CUDA parameter limits (`24_000`), Hopper warpgroup thread counts (`+ 128`), SM counts (`60`, `132`), or small-batch/tile thresholds (`M <= 16`, `cta_shape <= 64`) in core modules.
   - Decisions must derive from `TargetDescriptor`, `MemorySpace`, calibrated device profiles, and target-owned cost models / autotuning / `rank_body_config`.
3. **Backend debug flags must never silently poison `PlanCache`.**
   - Inside `backends/<target>/`, prefer autotuning and hardware-derived formulas over environment toggles.
   - Any backend toggle that alters body selection, scheduling, or generated kernel code **must** be included with its **exact actual default** in `TargetBackend.cache_key_data()`. Non-semantic filesystem paths (such as autotune cache directory paths) must **not** bust `PlanCache`.

---

## 3. Single Canonical Path — No Parallel Stacks, Shadow Predictors, or Dead Code

1. **No parallel superseded engines or divergent shadow predictors.**
   - Before introducing a new kernel body, matcher, or tuning layer that supersedes an older one, either parameterize the existing implementation or delete the superseded path in the same change.
   - Never copy-paste 200+ line emitters or loop bodies for slight variants (e.g., 1-wave vs. multi-pass vs. generic warp-row, split vs. unsplit attention, multiple RoPE/norm prepasses); factor shared mechanics into parameterized helpers.
   - **Single source of truth for body geometry (`BodyPlan`):** Never maintain separate shadow `predict_*` functions that duplicate emitter tiling/staging logic. Every `BodyProvider` exposes a pure `plan_body(...) -> BodyPlan` consumed by both planning/costing and emission.
2. **No dead code, dead fields, typed-bag tunnels, or ghost directories.**
   - Never leave unused dataclass fields, single-value dead options (e.g. `scheduler="phase"`), write-only descriptors, or untyped `dict[str, Any]` side-channels where a frozen dataclass belongs.
   - Keep `tools/` (`dump_megakernels.py`, `diff_intermediates.py`, `phase_profile.py`, `plan_report.py`, `calibrate.py`) working whenever core plan/storage dataclasses change.
   - Organize unit tests strictly by compiler domain (`tests/unit/test_<domain>.py`); never create session- or milestone-named test dump files (`test_bucket_*`, `test_wave*`, `test_fixes*`).
3. **Clean structured codegen — zero string/AST surgery or hidden global state.**
   - Prefer parameterized `@cute.jit` callables (`cutlass.Constexpr` traits) for fixed-structure kernels. Where dynamic expression/dispatch emission is required, use a structured `CodeWriter` with explicit `load_exprs` parameters (never global `ContextVar` mutation like `_HOISTED_LOADS`, manual whitespace counting, or post-hoc `ast.parse` source-map recovery).
   - Keep functions focused and self-documenting; avoid monolithic 300+ LOC god functions and 50+ field mutable context objects.

---

## 4. Memory Safety & Synchronization Invariants

1. **Never delete a barrier without core physical workspace verification.**
   - `memory.py` reuses physical byte ranges `[offset_bytes, offset_bytes + size_bytes)` at `lifetime.end_phase`.
   - Any target-level optimization that replaces or elides a barrier (such as L0 atomic turnstiles or async DMA semaphores) **must** submit a `BarrierElisionSpec` to core `safety.verify_barrier_elisions(plan, spec)` (backed by `PhysicalWorkspaceAnalyzer`), verifying physical byte-range non-overlap and in-place / absorbed-scatter mutation safety across every open elided barrier—never checking only logical `storage_id`s.
2. **Never silently alias returned outputs across calls.**
   - Any fast-path execution wrapper (e.g. direct-ring CUDAGraph replay) must guarantee input/output buffer safety and respect PyTorch's mutation and alias contracts.
3. **Preserve exact numerics and explicit casts.**
   - Explicit source casts in the FX graph are rounding points and must be preserved. Never silently downgrade accumulation or probability dtypes (e.g. hardcoding `bfloat16` for `float16`/`float32` inputs, fabricating casts in RoPE/norm matchers, or leaving `int8` contraction accumulators unpromoted).
   - Profiling instrumentation (`MEGABAKE_PHASE_TIMER`) must never silently corrupt phase-table indexing or masquerade as production timings.

---

## 5. Frontend, IR, Canonicalization & Semantic Matcher Rules

1. **Unmodified models only.**
   - Never monkeypatch Hugging Face or user model classes. Capture unmodified `nn.Module`s via `torch.compile(..., backend="megabake")`.
2. **Generic lowering + real IR canonicalization are the correctness & simplicity foundation.**
   - Every core ATen op lowers cleanly into `TensorProgram` IR (`online_softmax=False` in post-grad capture).
   - Run a target-agnostic **IR canonicalization pass (`canonicalize.py`)** between `lowering.py` and `regions.py` (folding size-1 `select_scatter` → `unsqueeze`, dead constant fills, `pow(x, 2)` → `x * x`, `arange` → `AxisIndex`, commutative/comparison normal forms, identity views) rather than duplicating spelling workarounds inside every matcher.
   - IR semantics must be **target-independent**: express padding/masking explicitly with `Where` in the IR, and keep cost-model accounting (`compulsory_bytes`, `saved_bytes`) out of IR nodes.
3. **Semantic matchers (`ops/*`) must be general, mutation-safe, and deduplicated.**
   - Match on canonicalized IR forms—never brittle raw ATen/FX arg positions.
   - Share **one** canonical view/slice/cast module (`ops/views.py`), **one** canonical `ScalarExpression` linear-bound solver (`ops/bounds.py`), and **one** canonical mutation/storage-root analyzer (`graph.py`: `OpEffects` including `may_mutate_inputs`, `storage_roots`, `op_written_storages`).
   - Every matcher that absorbs in-place mutations must verify DAG convexity and absence of intervening external reads/writes.
   - Target-specific FX graph rewrites (like detaching Triton `BlockMask` index tables on CUDA) belong in `TargetBackend.prepare_fx_graph()`, never unconditionally in `frontend.py`.

---

## 6. Performance Generalization Rules

1. **No single-model sweet spots.**
   - Any fast path (activation staging chunks, GQA group packing, short-context attention overlap, tile/split selection, thread count sizing) must be derived dynamically from problem shape + `TargetDescriptor` / `DeviceTree` capacity so performance translates cleanly across model scales (135M, 1B, 4B, 8B, 14B, 27B, 30B, 70B) and model families (Llama, Qwen, Gemma, OLMo, SmolLM, hybrid linear-attention/SSM).
   - Never hardcode a threshold in an autotuner that disagrees with the body's `BodyPlan` eligibility check.
2. **Measure cold-L2 and full-model end-to-end.**
   - Benchmark full models with `benchmarks/backend_compare.py` (including multi-step FP32 `decode_check`), not just isolated L2-hot microbenchmarks.
   - Any performance claim must state: model, batch size, context length, dtype, GPU/accelerator, `kernel_time_us`, `pipelined_call_us`, `% SOL`, and `decode_check.passed == true`.

---

## 7. Mandatory Verification Checklist Before Finishing Any Change

Run these checks before considering any PR or agent task complete:

1. **Hardware Isolation & Strict Zero-CUDA TPU Gate (Required on every change):**
   ```bash
   OMP_NUM_THREADS=1 .venv/bin/pytest tests/unit/test_hardware_isolation.py tests/unit/test_tpu_backend_isolation.py -q
   ```
2. **Full Unit Test Suite (Required on every change — 0 failures allowed):**
   ```bash
   OMP_NUM_THREADS=1 .venv/bin/pytest tests/unit -q
   ```
3. **Lint Gate (Required on every modified/added file — 0 errors):**
   ```bash
   RAYON_NUM_THREADS=2 .venv/bin/ruff check src/ tests/ tools/
   ```
4. **Live GPU Verification (Required for any change touching `backends/cuda/`, `schedule.py`, `memory.py`, `safety.py`, `ops/`, `canonicalize.py`, or `lowering.py`):**
   - Run relevant tests in `tests/gpu/`.
   - Run `benchmarks/backend_compare.py` on `meta-llama/Llama-3.2-1B-Instruct` (`--modes decode --attentions sdpa --batch 1 --contexts 1024 --backends megabake`) and verify **`decode_check.passed == true`** and **zero SOL regression**.
5. **Documentation Sync:**
   - Update [docs/architecture.md](../docs/architecture.md) whenever a pipeline stage, `TargetBackend` contract method, or major body architecture changes.
