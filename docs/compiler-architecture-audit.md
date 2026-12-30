# MegaBake Compiler Theory & ML Compiler Architecture Audit

This document tracks the core compiler-theory invariants in MegaBake, separates what has already been fixed from remaining structural debt, highlights subtle compiler landmines to watch out for, and lays out the target architecture and execution order for eliminating each shortcoming **without regressing H200 Speed-of-Light (SOL) performance**.

Modern ML compilers (MLIR `linalg -> scf/vector -> nvgpu`, TVM/TIR, Triton, Hidet, Graphene, Mirage) succeed or rot on five foundational invariants:

1. **Progressive, verified IR lowering** (no unverified shadow passes during emission).
2. **Canonical algebraic normal forms & optimal graph covering** (no ad-hoc ATen string matching or greedy-only hacks).
3. **Structural memoization over repeated blocks** (compile time scales with unique layer types, not $O(L^2)$ in layer count).
4. **Structured code generation** (typed IR & compile-time metaprogramming instead of string/AST surgery).
5. **Sound static vs. dynamic specialization** (never silently baking a runtime tensor value into a static-shape plan without guarding or runtime dispatch).

---

## 1. Current Status Scorecard

| Area | Status | Already Fixed | Remaining Structural Debt |
| --- | --- | --- | --- |
| **1.1 Shadow Compiler (`_emit_table_module`)** | **Fixed & H200-verified (Milestone B)** | Replaced the 4,817-line monolithic `bodies/cuda/codegen.py` (+ `codegen_scratch.py`) with a four-stage typed package `bodies/cuda/codegen/` (`ir.py`, `passes.py`, `verify.py`, `emitter.py`, `scratch.py`, `__init__.py`). Added immutable `CudaTableSchedule` & `PhaseTableSchema` IR, post-lowering `verify_cuda_schedule` (verifying SMEM budget, widened `_attention_staging` non-overlap, physical WAR-hazard freedom across elided barriers, turnstile monotonicity, and phase-table/slot bounds before emission), shared horizontal sibling detection with `sm90/autotune.py`, automatic glob hashing of `bodies/cuda/codegen/*.py` in `implementation_digest()`, and `costmodel.plan_intervals(..., schedule=schedule)` + `tools/plan_report.py` integration. Deleted all 7 `__PLACEHOLDER__` string tokens and `# MEGABAKE_ROLE_SPLIT` source slicing. Verified 100% AST-identical `module.py` + `LaunchMetadata` against pre-refactor snapshots and zero H200 SOL regressions across `Llama-3.2-1B` (`B=1`/`B=32`), `Qwen3.5-0.8B`, and `Qwen3-4B`. | None. |
| **1.2 Ad-Hoc Matchers & Greedy Covering** | **Fixed & H200-verified (Milestone C)** | Unified `ScalarExpression` walkers (`ir.py`) and `cast_rounding`. Added canonical view/storage/scalar unwrapper (`ops/views.py`) and canonical linear-inequality & key-bound solver (`ops/bounds.py`), eliminating ~400 lines of duplicated view walkers and bound solvers across `ops/attention.py`, `ops/flex_mod.py`, `ops/norm.py`, and `ops/tile_block.py`. Removed the circular `norm_candidates` back-channel between `regions.py` and `ops/tile_block.py`. Replaced greedy op-count + bounded Cartesian-product covering in `planner.py` with $O(|R| + |C|)$ connected-component exact weighted DAG covering (MRV branch-and-bound optimizing additive structured-fusion + eliminated HBM bytes). Verified on H200: `Qwen3.5-0.8B` sped up by an additional **`-84.5 µs` (`1,183.4 -> 1,098.9 µs`, `30.3%` SOL)** with zero regressions across `Llama-3.2-1B` (`B=1`/`B=32`) and `Qwen3-4B`. | None. |
| **1.3 Flat-Graph $O(L)$ / $O(L^2)$ Compile Time** | **Fixed & H200-verified (Milestone E)** | Fixed `reduction_witnesses` fast-path + precomputed stage tables (`ops/attention.py`), single-pass `_function_line_index` + `_ScratchVariant` union dedup (`codegen/scratch.py`), streaming SHA-256 (`cache.py`), and $O(N)$ `accounting.py`. Added value-ID-agnostic structural region memoization in `planner.py` (canonicalizing `op:`/`value:`/`region:` IDs across programs and semantics, cutting `get_candidates` calls on a 48-layer `4,330`-region model from `3,654` to **`56` — 98.5% hit rate**). Eliminated all remaining $O(R^2)$ / $O(W^2)$ loops: cached `op_positions` + $O(k \log k)$ `ordered_operations` (`ops/matching.py`, `ops/norm.py`, `ops/gemm.py`), inverted-index maximal chain pruning (`ops/elementwise.py`), $O(1)$ `_tensor_arg_tables` (`codegen/passes.py`), $O(1)$ `prerequisites_for` + inverted-index `_storage_order_dependencies` + indexed `_counted_source` (`schedule.py`), and $O(W \log W)$ `bisect` workspace allocator + sweep-line `_verify_workspace_non_overlap` & `peak_live_workspace_bytes` (`memory.py`). On 48 layers (`4,330` ops, `527` phases), `derive_deps + phase_sched + assign_storage + verify_plan` combined takes **`0.046 s`**. End-to-end compile times dropped: `Llama-3.2-1B B=32` `172 s -> 61.0 s`, `Qwen3-4B` `173.7 s -> 97.7 s`, `Qwen3.5-0.8B` `57.4 s -> 41.8 s`, with 100% AST-identical golden snapshots and zero H200 SOL regressions. | None. |
| **1.4 String Surgery vs. `@cute.jit`** | **Fixed & H200-verified (Milestone D)** | Added canonical cooperative device-body helper `bodies/cuda/jit_body.py` (`format_jit_body` / `embed_jit_body`) and converted all six CUDA body emitters (`generic.py`, `contraction.py`, `tile_block.py`, `attention_common.py`, `sm90/flash_attention.py`, `sm100/gemm.py`) to emit direct `@cute.jit` cooperative functions `(block, thread, workers, tensor_bindings, scratch, epilogue)` with direct tile counts and 1D per-CTA `scratch[...]`. Deleted `_nested_body_source`, `_affine_work_iterator`, and `import ast` from `bodies/cuda/codegen/passes.py` (following Milestone B's removal of all 7 `__PLACEHOLDER__` tokens and `# MEGABAKE_ROLE_SPLIT` slicing). Added `jit_body.py` to `implementation_digest()`. Verified 100% AST-identical `module.py` against golden snapshots (`b1`/`b32`), bit-identical `max_slot_rel_l2`, and zero H200 SOL regressions across `Llama-3.2-1B` (`B=1`/`B=32`), `Qwen3.5-0.8B`, and `Qwen3-4B`. | None. |
| **1.5 Static `kv_valid_length` Lock-In** | **Fixed & H200-verified (Milestone A)** | Added trajectory-horizon planning (`planning_kv_length` in `compiler.py`, `sm90/flash_attention.py`, `sm90/autotune.py`): static caches with `capacity > 256` lift small trace-time lengths (`< 1024`) to `min(capacity, 1024)` so `FlashDecodeSm90(swap_qk=True, s_uniform=4)` is selected (which dynamically scales `actual_s = min(s_uniform, max(1, n_blocks))` at runtime across `ctx=16 -> 4096`), while small static caches (`capacity <= 256`) still fast-path to `fast_short`. Added `codegen_scratch.py`, `tma_table.py`, `metadata.py`, `tile_block.py`, and `generic.py` to `implementation_digest()`, and fixed a widened-attention SMEM overrun (`NaN` at `ctx=4096` when `MEGABAKE_FLASH_DECODE=0` + `STAGED=1`) in `bodies/cuda/codegen.py`. Verified on H200: `ctx=16`-compiled `Llama-3.2-1B-Instruct` (`cap=4200`) selects `attention_flash_decode` and stays finite across `ctx=16 -> 4096`; non-flash staged `ctx=4096` is finite (`rel_l2=0.01454`); zero SOL regressions across `Llama-3.2-1B` (`B=1`/`B=32`), `Qwen3.5-0.8B`, and `Qwen3-4B`. | None for static-cache decode. (If future dynamic-shape prefill/decode graphs need multi-bucket dispatch, add explicit Dynamo guards rather than unguarded `.item()` reads.) |

---

## 2. Detailed Analysis & Target Designs

### 2.1 The "Shadow Compiler" Anti-Pattern (`bodies/cuda/codegen.py`)

#### Problem
In a sound compiler, every semantic or structural schedule transformation occurs on an IR **before** verification and cost estimation, and code emission is a straightforward 1-to-1 syntax printer. Today, `emit_cute` calls `verify_plan(plan)` and then invokes `_emit_table_module(plan)` (~3,800 lines in one function with ~150 mutable local dicts/sets), which executes ~14 unverified passes behind `verify_plan` and `costmodel.py`'s backs:

1. CTA thread-count widening (`_widened_selection`, changing scratch footprints after `memory.py` verified SMEM).
2. Interval warp-row column retiling (`_interval_row_columns`).
3. Producer/consumer CTA partitioning (`_partition_counted_intervals`).
4. Counted-wait to L0-turnstile MLP demotion (`wr_turnstile_mlp_pairs`, undoing `schedule.py`'s `phase.counted`).
5. Recomputed RMSNorm folding into consumer SMEM staging (`_warp_row_norm_folds`, deleting phases).
6. Horizontal `[Q, K, V]` sibling contraction grouping (implemented three times: warp-row in `codegen.py`, Quack GEMM in `codegen.py`, and re-detected in `sm90/autotune.py`).
7. Terminal `lm_head -> argmax` epilogue folding (`_warp_row_argmax_folds`, deleting phases and eliding HBM stores).
8. Free-CTA `o_proj` resize and light/heavy CTA tail-wave balancing alongside Attention / `TileBlock`.
9. `epilogue_only_turnstile` operand vs. epilogue readiness splitting.
10. L0 atomic turnstile barrier elision (deleting `PhaseBarrier`s that `memory.py` used to bound `StorageLifetime.end_phase`, forcing `codegen.py` to re-implement physical WAR-hazard analysis inline).
11. Dead zero-unit phase pruning and `u=1` scalar counter batching at kernel exit.

**Consequence**: `verify_plan(plan)` never verifies the schedule that runs on silicon, `costmodel.py` prices a pre-transform schedule, and `tools/plan_report.py` / `tools/diff_intermediates.py` drift from production execution.

#### Target Design
Split `bodies/cuda/codegen.py` into a four-stage typed pipeline under `bodies/cuda/codegen/`:

1. **`ir.py` (`CudaTableSchedule`, `PhaseTableSchema`, `IntervalSpec`, `TurnstileEdge`, `SiblingGroup`)**: Immutable, typed post-lowering CUDA schedule IR with named column indices (zero magic integer column numbers, zero `__PLACEHOLDER__` string tokens).
2. **`passes.py` (`lower_to_cuda_schedule(plan) -> CudaTableSchedule`)**: Each of the 14 transformations becomes a small, pure, unit-testable `CudaTableSchedule -> CudaTableSchedule` pass. Sibling grouping is detected **once** and shared with `sm90/autotune.py`.
3. **`verify.py` (`verify_cuda_schedule(schedule)`)**: Formally verifies SMEM union bounds, physical workspace byte-range non-overlap across every elided barrier (including grouped followers, aliased residual writes, and `TileBlock` in-place targets), turnstile epoch monotonicity, and phase-table slot bounds **before** emitting any source text.
4. **`emitter.py` (`emit_cuda_module(schedule)`)**: Pure 1-to-1 syntax printer reading `CudaTableSchedule` and `PhaseTableSchema` directly (no schedule mutations, no `# MEGABAKE_ROLE_SPLIT` slicing). `costmodel.py` and `tools/plan_report.py` inspect `CudaTableSchedule` directly so predicted timings and reports match silicon 1:1.

---

### 2.2 Ad-Hoc Pattern Matching & Greedy Covering (`ops/*`, `regions.py`, `planner.py`)

#### Problem
`TensorProgram` (`ir.py`) is a clean, closed loop/index calculus close to Halide / MLIR `linalg.generic`, yet `ops/*` (~6,800 lines) still drops back down to raw ATen string names (`"aten.unsqueeze.default"`, `"prims.convert_element_type.default"`, `node.args`) in multiple places:

- Multiple independent view/storage unwrappers across `ops/attention.py`, `ops/tile_block.py`, `ops/norm.py`, and `ops/rope.py`.
- Multiple independent linear-inequality / causal-window bound solvers across `ops/flex_mod.py` and `ops/attention.py`.
- `regions.py` arbitrates overlap between matchers via imperative `reserved` sets, forcing `regions.py` to reserve `norm_candidates` away from `tile_block` and then pass `norm_candidates` back into `tile_block.candidates(..., norm_candidates=norm_candidates)` so `_grow_cluster` can un-reserve per-head `vec_v` norms.
- `planner.py` sorts candidates greedily by raw op count (`len(source_op_ids)`) and falls back to `itertools.product(*options_by_region)` capped at `max_plans * 16 = 128`. On every real multi-layer LLM (300–1,000+ regions), `combination_count` overflows `128` inside Layer 0 and silently collapses to a single greedy seed (`seed = (tuple(first_combination),)`).

#### Target Design
1. **`ops/views.py`**: One canonical affine view/storage unwrapper operating over `StorageRelation` and `IndexedLoad` strides/offsets.
2. **`ops/bounds.py`**: One canonical linear-inequality solver shared by `flex_mod.py`, `attention.py`, and `lowering.py`.
3. **Weighted DAG Covering in `regions.py` / `planner.py`**: Give every `RegionCandidate` an explicit target-agnostic `saved_bytes` / covering score, remove the `norm_candidates` back-channel (each matcher emits all valid local candidates independently), and solve non-overlapping covering cleanly via topological weighted DP in $O(|R| + |C|)$ time instead of bounded Cartesian product overflow.

---

### 2.3 Flat-Graph $O(L)$ and $O(L^2)$ Compilation (`schedule.py`, `memory.py`, `planner.py`, `ops/*`)

#### Problem
A 60-layer model (`llama-30b`, `Qwen3.8-27B`) repeats 1–2 unique transformer block structures 60 times, differing only in parameter/cache `Value` bindings. Flattening all 60 layers into ~1,500 ops causes:

- Redundant semantic matching, candidate generation, and layout validation across all $L$ identical layers.
- Remaining $O(R^2)$ / $O(W^2)$ loops in `schedule.py` (dependency/folding passes) and `memory.py` (workspace interval conflict scanning).
- Repeated CuTe/MLIR tracing overhead proportional to flattened graph size.

*(Phase 1 & Phase 3 already cut compile times sharply—e.g. `Llama-3.2-1B B=32` `172 s -> 59.4 s` and `Qwen3-4B` `173.7 s -> 94.8 s`—by fixing `reduction_witnesses`, `_source_map`, `_ScratchVariant` dedup, `cache.py`, and `accounting.py`.)*

#### Target Design
1. **Structural Region/Block Memoization**: Hash each region's normalized `TensorProgram` signature (shapes, dtypes, strides, combine/post AST, semantics — excluding value IDs) once per compile, and reuse `get_candidates`, layout validation, and tile-count derivations across all $L$ structurally identical layers.
2. **$O(R \log R)$ Memory Coloring & $O(R + E)$ Scheduling**: Replace pairwise workspace overlap checks in `memory.py` with a sweep-line interval allocator (sorted by `(start_phase, end_phase)` with a min-heap of released slices) and index `schedule.py` producer/consumer lookups by `region_id` / `storage_id`.

---

### 2.4 String-Concatenated `@cute.kernel` Text Surgery vs. Structured `@cute.jit`

#### Problem
Every non-GEMM CUDA body (`generic.py`, `contraction.py`, `tile_block.py`, `attention_common.py`) builds Python source strings for a synthetic standalone `@cute.kernel def run(work_iterator: cute.Tensor, ...)` and relies on `bodies/cuda/codegen.py` (`_nested_body_source` + `_affine_work_iterator`) to `ast.parse` the generated string and run 10 fragile `.replace(...)` rewrites (`@cute.kernel -> @cute.jit`, `scratch[block, -> scratch[`, `work_iterator[tile] -> (Int64(tile) * step)`), plus `# MEGABAKE_ROLE_SPLIT` string slicing and `__PLACEHOLDER__` column substitutions.

#### Target Design
- Emit device bodies directly with their canonical `@cute.jit` cooperative signature `(block, thread, workers, ...)` (taking `tile_count` and `work_step` as `cutlass.Constexpr` parameters), eliminating `_nested_body_source` and `_affine_work_iterator` completely.
- Parameterize `contraction.py`'s duplicated string GEMV emitters and `tile_block.py`'s `thread_1d` / `cta_wide` / `warp_autonomous` emitters through shared `@cute.jit` helpers and `cutlass.Constexpr` traits (matching `QuackGemmSm90` and `FlashDecodeSm90.run_swap_qk`), while verifying identical SASS/SOL on H200.

---

### 2.5 Static-Shape Specialization Bug: Runtime `kv_valid_length` Baked Into Static Plans

#### Problem
`_infer_kv_valid_length` (`compiler.py`) performs a device-to-host `.cpu().item()` sync on `cache_position` during `torch.compile`, rounds it to a power-of-two `kv_bucket`, and bakes that bucket into `SelectionPolicy` and `make_plan_key`. Because `StaticCache` tensor shapes are static (`dynamic=False`), TorchDynamo **does not guard on tensor values inside `cache_position`**.

As autoregressive generation advances from token `16 -> 1024 -> 4096`:
- Benchmarks (`backend_compare.py`) compile fresh at each context length, masking the issue.
- Real serving compiles once at the initial prompt length (e.g. `ctx=16`), locks the megakernel into `fast_short` / unsplit attention, and continues executing `fast_short` at `ctx=4096`—causing a `3–5×` attention latency cliff.

#### Target Design
Prefer **device-side runtime regime dispatch inside the single megakernel** over host-side recompilation:
- In decode attention phases, branch directly on the live device `valid_length` scalar inside the cooperative megakernel:
  - `valid_length <= fast_short_threshold` → run `fast_short` (zero Split-KV reduction overhead, maximum free CTAs).
  - `valid_length > fast_short_threshold` → run `FlashDecodeSm90` Split-KV with dynamic split count derived from `valid_length` (or two pre-sized split regimes, e.g. `<= 2048` and `> 2048`).
- **Benefits**: Zero host syncs, zero recompiles, 100% CUDAGraph-capturable across the entire `1 -> max_capacity` decode trajectory, and single-kernel execution preserved at every step.

---

## 3. Second-Pass Soundness, Hygiene & Isolation Audit (Milestones F–K)

Following Milestones A–E, a second full-codebase audit resolved remaining P0 soundness edge cases, hardware isolation leaks, code duplication, and dead abstractions (Milestones F–K):

- **Milestone F (P0 Soundness, Precision & Cache Correctness)**:
  - Hardened `_residual_alias_pairs` (`memory.py`) with strict interval-ordering, unique residual claim, and dense-footprint checks; upgraded `eliminate_common_subexpressions` (`frontend.py`) to $O(N)$ SSA memory-versioned keys over mutated buffers; included `TileBlockProgram.inplace_targets` and `mutated_operands` in `_fold_small_intervals` (`schedule.py`) and `PhysicalWorkspaceAnalyzer.has_physical_war_hazard` (`codegen/passes.py`, `codegen/verify.py`).
  - Added explicit `Where` spatial-padding bounds guard in `_convolution_program` (`lowering.py`), FP32 reduction accumulation + output cast in `_reduction_program` (`lowering.py`), two-pass variance in `_decompose_var_mean` (`graph.py`), and preserved source `Cast` in `RMSNorm` `post_expressions` (`ops/norm.py`).
  - Fixed `_graph_ordered_inputs` (`binding.py`), `_producer_source` strided rotation (`codegen/emitter.py`), `union_shared_storage` (`codegen/scratch.py`), `compute_capability` architecture matching (`bodies/cuda/device.py`), `m_tok` batch tier (`sm90/autotune.py`), and added per-key locking + `autotune`/`search_budget` to `PlanCache` (`cache.py`, `compiler.py`).
- **Milestone G (CUDA Config Registry & Per-Kind Autotune Digests)**:
  - Centralized CUDA environment knobs into `bodies/cuda/config.py` (`CUDA_KNOBS` + `cuda_cache_key_data`), threaded `wg_setmaxnreg`/`stall_timeout_ns`/`stall_inject_phase` through `CudaTableSchedule` so `codegen/emitter.py` has zero `os.environ` reads, made `implementation_digest(kind=...)` per-`spec.kind` with per-kind disk caches (`sm90/autotune.py`), and repaired `tools/calibrate.py`, `tools/diff_intermediates.py`, and `examples/llama_layer_trace.py`.
- **Milestone H (Codegen & Contraction Cleanup)**:
  - Purged 16 dead fields from `CudaTableSchedule`, replaced magic `phase_table[phase, 0..6]` integers in `emitter.py` with `schema.*`, parameterized `indent` in `contraction.py` (deleting all 8 `s[8:]` string slices and dead `split_k`), unified `CUTLASS_TYPES` in `jit_body.py`, and made `cg_runner` lazy in `cudagraphs.py`.
- **Milestone I (GEMM & Attention Deduplication)**:
  - Extracted shared SM90/SM100 epilogue helpers into `bodies/cuda/gemm_common.py`, parameterized `emit_blackwell_gemm(..., threads=...)` (eliminating fragile string splitting), extracted vectorized norm+RoPE pre-pass into `bodies/cuda/rope_prepass.py`, and deduplicated `_use_swap_qk` in `sm90/flash_attention.py`.
- **Milestone J (True Hardware Isolation, YAGNI & Canonical Matchers)**:
  - Added `address_table_uploads` to `RuntimeSession` (`bodies/backend.py`), removed `isinstance(target, TargetFacts)` from core `memory.py` and `bodies/interface.py`, removed global `_CONSUMERS_CACHE`, moved `kernel_w` limit out of core `ops/tile_block.py`, dispatched `codegen.py` via `backend_for_target`, unified Kahn's topological sort (`planner.py`/`schedule.py`), derived `_one_cta_per_sm_smem()` dynamically (`calibration.py`), fixed `accounting.py` integer division + attention FLOPs + canonical parameter lookup, and pruned dead IR/costmodel fields (`Constant.weak_type`, `Op.result_reconstruction`, `TileGrid.origins`, `Work.bound_bytes`, `form == "x23"`).
- **Milestone K (IR & Lowering Hygiene)**:
  - Replaced reflection in `einsum.py` with `ir.iter_expr`, added `aten.sub.Scalar` / `aten.div.Scalar` / `aten.rsub.Scalar` / `aten.clamp.default` and `rounding_mode` validation in `lowering.py`, made `_scale_value`/`_match_softcap` commutative (`ops/attention.py`), added IR-based `is_cast_op` (`ops/views.py`), and fixed `may_mutate_inputs` snapshotting (`verification.py`).

---

## 3. Additional Compiler Landmines & Cautions

1. **Autotuner Disk-Cache Invalidation (`bodies/cuda/sm90/autotune.py:implementation_digest`)**:
   - `implementation_digest()` currently hashes a fixed tuple of Hopper files (`autotune.py`, `gemm.py`, `quack_gemm.py`, `quack_table.py`, `flash_decode.py`, `flash_attention.py`, `codegen.py`, `contraction.py`, `attention_common.py`).
   - Now that `codegen_scratch.py` (and eventually `codegen/{ir,passes,verify,emitter}.py` and `tma_table.py`) exist outside `codegen.py`, any split file that affects generated code or SMEM layout **must** be added to `implementation_digest()` (or hash the whole `bodies/cuda/` source tree) so stale disk cache entries never survive codegen edits.
2. **Teacher-Forced Verification Blind Spot on Aliased/Folded Chains (`verification.py`)**:
   - `_TeacherForcedCheck` intentionally skips `folded_regions` and `aliased_values` because their intermediate HBM buffers are never written or are overwritten in place.
   - A numerical bug inside a folded norm or residual-aliased epilogue is therefore only caught at the next un-aliased consumer or end-to-end logits. Never disable the FP32 `decode_check` gate in `benchmarks/backend_compare.py` (see `agents/RULES.md` §6–7).
3. **Small-`K` Lane Underutilization (`SmolLM-135M`, small hidden dimensions)**:
   - On small projections (`K = 576`), 256-thread warp-row CTAs leave `72–86%` of lanes idle (`256 * 8 = 2048 > 576`), capping `SmolLM-135M` at `~10.4%` kernel SOL while 8B–14B models hit `88–90%` SOL.
   - A general geometry rule (`threads = min(256, max(64, round_up_32(K // 8)))`) derived strictly from `K` and 16-byte vector width fixes small-`K` efficiency without any model-specific heuristics.
4. **SMEM Union vs. Register Spill Trade-Off When Adding Runtime Branches (`1.5`)**:
   - Putting both `fast_short` and `FlashDecodeSm90` behind a runtime branch inside one persistent megakernel can raise peak registers/thread if ptxas merges live ranges across both branches. Verify `registers_per_thread`, `local_memory_bytes_per_thread <= 64`, and `max_cooperative_workers == 132` (on H200) via `compile_plan` + `backend_compare.py` across `ctx=16`, `1024`, and `4096` before landing.

---

## 4. Recommended Execution Order & Non-Regression Gates

Execute one item per PR/milestone, keeping all mandatory gates (`agents/RULES.md` §7) green after each step:

1. **Milestone A — Fix `1.5` (Runtime `kv_valid_length` Regime Dispatch) + `implementation_digest()`**:
   - Add `codegen_scratch.py` and `tma_table.py` to `implementation_digest()`.
   - Implement device-side runtime regime dispatch for decode attention (`ctx=16 -> 4096` without recompilation or CUDAGraph breaks) and add a multi-step GPU test verifying latency & FP32 accuracy when compiling at `ctx=16` and decoding past `ctx=1024`.
2. **Milestone B — Fix `1.1` (`CudaTableSchedule` IR + `verify_cuda_schedule` + `PhaseTableSchema`)**:
   - Extract the 14 shadow passes out of `_emit_table_module` into typed `CudaTableSchedule` passes + `verify_cuda_schedule`.
   - Wire `costmodel.py`, `sm90/autotune.py`, and `tools/plan_report.py` to consume `CudaTableSchedule` directly.
   - Delete all `__PLACEHOLDER__` string tokens and `# MEGABAKE_ROLE_SPLIT` slicing.
3. **Milestone C — Fix `1.2` (`ops/views.py` + `ops/bounds.py` + Weighted DAG DP Covering)**:
   - Consolidate view unwrappers and linear-bound solvers.
   - Replace `norm_candidates` back-channeling and greedy-overflow covering in `regions.py` / `planner.py` with $O(|R| + |C|)$ weighted DAG DP.
4. **Milestone D — Fix `1.4` (Direct `@cute.jit` Device Bodies)**:
   - Emit `@cute.jit` cooperative bodies directly from `generic.py`, `contraction.py`, `tile_block.py`, and `attention_common.py`; delete `_nested_body_source` and `_affine_work_iterator`.
5. **Milestone E — Fix `1.3` (Structural Block Memoization + $O(R \log R)$ Memory/Schedule)**:
   - Memoize region selection & layout validation across identical transformer layers; convert `memory.py` overlap checks to sweep-line allocation.

### Mandatory Verification Gates Per Milestone
- `RAYON_NUM_THREADS=2 .venv/bin/ruff check src/ tools/ examples/ tests/` → **0 errors**
- `OMP_NUM_THREADS=1 .venv/bin/pytest tests/unit/test_hardware_isolation.py tests/unit/test_tpu_backend_isolation.py -q` → **pass**
- `OMP_NUM_THREADS=1 .venv/bin/pytest tests/unit -q` → **0 failures**
- `MEGABAKE_RUN_GPU_TESTS=1 OMP_NUM_THREADS=1 .venv/bin/pytest tests/gpu/test_table_gemm.py -q` → **pass**
- Live H200 `benchmarks/backend_compare.py` non-regression check (`decode_check.passed == true`, `1.0` kernel/call, `0` CUDAGraph skips, zero SOL regression vs. current baselines):
  - `meta-llama/Llama-3.2-1B-Instruct` (`B=1, ctx=1024, sdpa`: `828.6 µs` kern / `858.3 µs` pipe; `B=32, ctx=1024, flex_attention`: `1,369.8 µs` kern / `1,410.2 µs` pipe)
  - `Qwen/Qwen3.5-0.8B` (`B=1, ctx=16, sdpa`: `1,136.0 µs` kern / `1,207.7 µs` pipe)
  - `Qwen/Qwen3-4B` (`B=1, ctx=1024, sdpa`: `2,573.3 µs` kern / `2,620.2 µs` pipe)
