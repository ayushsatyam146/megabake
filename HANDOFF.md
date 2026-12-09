# MegaBake (`meta-llama/Llama-3.2-1B`) Optimization Handoff

**Date**: 2026-12-08T14:33Z  
**Workspace**: `/workspace/megabake` (H200 MIG `3g.71gb`, 60 SMs, `sm_90`, `L2 = 40 MiB @ 4,159 GB/s`, `HBM read peak = 2,343 GB/s`)  
**Status**: **Early wrap-up & handoff** (user requested immediate stop at `14:20 UTC` before token limit; full verification sweep & Inductor `backend_compare.py` runs remain to complete in the next session).  
**DuoDiscover Campaign**: Finalized cleanly at `tick=17` (`2026-12-08T14:26:12Z`, `finished: true`, `optimization_minutes_used: 206.2 / 320.0`, `total_evaluations: 3`, ledger crown remained `"pristine"` at `2671.89 us` because no multi-worker combined candidate was promoted before early stop). Post-finalization, the two already-verified disjoint patches (`w16` R3 prefill fix + `w14_c001_2d1bc125`) were landed cleanly onto `/workspace/megabake`.

---

## 1. Current Workspace State (`git status` & Landed Changes)

`/workspace/megabake` currently has **15 modified files** (relative to `HEAD`, combining the pre-Teamwork baseline + `w16_r3_prefill_fix_only.patch` + `w14_c001_2d1bc125_clean.patch`), plus **3 unmodified untracked user tests** (`tests/gpu/test_norm_staging_canary.py`, `tests/unit/test_sibling_linears.py`, `tests/unit/test_sol_phases.py`), `/workspace/megabake/handoff_patches/`, and `/workspace/megabake/HANDOFF.md`:

### Landed Teamwork Changes (on top of `00_pre_teamwork_baseline_vs_HEAD.patch`)

1. **`w16` R3 16-Layer `prefill (128)` Correctness Fix** (`handoff_patches/w16_r3_prefill_fix_only.patch`):
   - `src/megabake/ops/attention.py` (`sdpa_projection_program`, `_mask`): Previously bound `aten.where.self` via `value:iota_1` (`int64`) and failed to pass `bound_mask` for `attention:mask`, inverting the causal mask (`0.0` vs `-inf`, `rel_l2=0.69065`). Now returns `bound_mask = None` for causal/window masks and validates 4D `torch.bool` condition tensors (falling back to `Mask("additive_tensor"), value_id` when needed).
   - `src/megabake/compiler.py` (`_TeacherForcedCheck.failure`): Added `(B*H, S, D) -> (B, H, S, D)` `.as_strided(...)` reshaping for BSHD non-contiguous 4D attention outputs before teacher-forced comparison.
   - **Verified on `w04`/`w16`**: 16-layer Llama-3.2-1B `prefill --prompt-tokens 128` passes across `eager` (`vs_eager_rel_l2=0.00698`, `greedy_token_matches_eager=True`, `pipelined_call_us=4258.2`), `sdpa` (`vs_eager_rel_l2=0.00899`, `pipelined_call_us=4641.3`), and `flex_attention` (`vs_eager_rel_l2=0.00831`, `pipelined_call_us=4241.1`), `kernels_per_call=1.0`, `cudagraph_skips=0`.

2. **`w14` Cleanroom-Verified Decode Kernel Win `w14_c001_2d1bc125`** (`handoff_patches/w14_c001_2d1bc125_clean.patch`):
   - `src/megabake/bodies/cuda/sm90/gemm.py`, `quack_gemm.py`, `quack_table.py`, `bodies/cuda/codegen.py`, `bodies/interface.py`, `schedule.py`:
     - Auto-enables `quack_sm90` for batched `swap_ab` decode (`policy.mode == "decode"` and `options.swap_ab_rows >= 32`, unless `MEGABAKE_QUACK_GEMM=0`). (`b=1` stays on `contraction`.)
     - Defaults `MEGABAKE_QUACK_PREFETCH=0` (disabling stalling cross-phase L2 prefetch) and `MEGABAKE_ADD_RESIDUAL="1"` in `QuackGemmBodyProvider`.
     - Implements barrier-free `"table"` `counted` tile-counter publish/acquire-wait (`GateUp -> Down+res` when `quack_splits == 1`, `RUN_TABLE_COUNTED=True`), saving barrier overhead and cutting `GateUp+Down` to `54.0 us/layer` (~80% HBM peak).
   - `src/megabake/bodies/cuda/contraction.py`: Raises `WARP_ROW_MAX_ROWS` `3 -> 7` (keeping `WARP_ROW_PAIRED_MAX_ROWS=2`, `X_CHUNK=2048`), `WARP_ROW_MAX_STAGES` `3 -> 4`, and SMEM cap `68/72 -> 76 * 1024` (`WARP_ROW_MAX_SHARED_BYTES`, `WARP_ROW_COUNTED_BYTES`), upgrading `b=1` `QKV=r56`, `O/Down=r40` while keeping `GateUp` out of `s1` fallback / SMEM overflow (`238592 > 232448` at `88 KiB`).
   - **Verified on `w14_c001_2d1bc125` (`EVAL_LEDGER.jsonl`)**: `test_passed=true`, `decode_check.passed=True`, `cudagraph_skips=0`, `kernels_per_call=1.0`; kernel times improved across all 3 decode cases (`b1_ctx16: 1454.8 -> 1424.8-1427.1 us`, `b1_ctx1024: 1537.8 -> 1518.4-1521.6 us`, `b32_ctx1024: 2389.5 -> 2285.8-2336.0 us`).

---

## 2. Verification Status on `/workspace/megabake` (at Handoff)

- **Unit Suite (`.venv/bin/pytest tests/unit -q`)**: **395 passed, 0 failed** in `64.09s` (verified *after* landing both `w16_r3` and `w14_c001`, including `test_hardware_isolation.py`, `test_sibling_linears.py`, `test_sol_phases.py`, `test_flash_numerics.py`, `test_contraction_emit.py`).
- **Untracked User Tests**: `tests/gpu/test_norm_staging_canary.py`, `tests/unit/test_sibling_linears.py`, `tests/unit/test_sol_phases.py` — **all unmodified**.
- **WGMMA Serialization (`.venv/bin/python tools/wgmma_serialization.py`)**: Exited `1` with `ModuleNotFoundError: No module named 'benchmarks.full_model'` (pre-existing broken import inside `tools/wgmma_serialization.py`). `w14_c001` individually verified `0` `ptxas C7519` remarks during kernel compilation.
- **Fast GPU Suite (`MEGABAKE_RUN_GPU_TESTS=1 .venv/bin/pytest tests/gpu/{test_flash_decode,test_static_cache_decode,test_norm_staging_canary,test_quack_gemm}.py -q`)**: Reached `16/26` passing on the merged workspace before being cancelled at `14:31Z` to meet the urgent 14:38Z handoff cutoff (both `w16_r3` and `w14_c001` passed 26/26 GPU tests + `decode_check` individually prior to merge). **Re-run full GPU tests & `backend_compare.py` first on resume.**

---

## 3. Inventory of `/workspace/megabake/handoff_patches/`

All patches below (except `00_pre_teamwork_baseline_vs_HEAD.patch` and `recovery_diffs/`) diff against the **pre-Teamwork baseline** (`00_pre_teamwork_baseline_vs_HEAD.patch`). See `handoff_patches/README.md` for details.

| Patch | Source / Status | Measured Effect | Files | Apply Command (from baseline; see conflicts below) |
| ----- | --------------- | --------------- | ----- | ------------------------------------------------- |
| `00_pre_teamwork_baseline_vs_HEAD.patch` | Pre-Teamwork baseline vs `HEAD` | Baseline `2671.89 us` | 12 files | Already in `/workspace/megabake` |
| `w16_r3_prefill_fix_only.patch` | **LANDED** (`w16` `r3_prefill_fix`) | Fixes 16L `prefill(128)` (`eager/sdpa/flex_attention` L2 <= `0.009`) | `ops/attention.py`, `compiler.py` | Already applied |
| `w14_c001_2d1bc125_clean.patch` | **LANDED** (`w14` `c001`) | `b32` kernel `2389.5->2285.8 us`, `b1` `1455->1425 / 1538->1518 us`; `test_passed=true` | `codegen.py`, `contraction.py`, `gemm.py`, `quack_gemm.py`, `quack_table.py`, `interface.py`, `schedule.py` | Already applied |
| `w15_w03_fixed_clean.patch` | `w15` (`w03_fixed`, `w15_c001_88fd30df`) | `flash_attention.py` split-KV `tile_n=64` + fixed `short_fast_source` `shuffle_sync_bfly` warp deadlock at `keys=17`; `test_passed=true`, `decode_check=True` | `sm90/flash_attention.py` | **Zero file overlap** with landed patches: `git apply handoff_patches/w15_w03_fixed_clean.patch` |
| `w13_c002_clean.patch` | `w13` (`c002_clean`) | Direct `CUDAGraph` replay (`-70 us` host) + `poll_at_least` `globaltimer()` 128-iter throttle + branchless `_rotated` + `_wrap_call_limit` precompute; `b1_ctx16` piped `2153.8->2098.64 us`, `395` unit + `29` GPU pass | `backend.py`, `codegen.py`, `cudagraphs.py`, `runtime_ops.py`, `session.py` | Overlaps only `codegen.py` (separate hunks vs `w14`): `git apply --3way handoff_patches/w13_c002_clean.patch` |
| `w16_pass3a_sc_residual_vs_baseline.patch` | `w16` (`pass3a_sc_residual`) | Includes R3 + FlashDecode K/V TMA hoisting + `sC` coalesced 128-bit `cp.async` residual prefetch + `store_bf16_if`: **solo `b32` kernel `2394.7->2296.6 us` (`-98.1 us`)**, `decode_check=True` (`rel_l2=0.03664`) | `codegen.py`, `cutlass_gemm.py`, `flash_attention.py`, `flash_decode.py`, `gemm.py`, `compiler.py`, `ops/attention.py` | **Inspect & port selectively** onto landed `w14+w16` (note: contains `mode` headers; port `cutlass_gemm.py`/`gemm.py` `sC` residual prefetch for non-quack G0/paired tiles + `flash_decode.py` TMA hoisting) |
| `w16_pass3b_clean.patch` | `w16` (`pass3b_paired_prefetch`) | Adds `_store_paired_tile` `store_bf16_if`, 2nd-cacheline `prefetch_l1`, drops redundant `sync_threads()` in `FlashDecodeSm90.run`; `395` unit + `decode_check=True` (unbenchmarked solo) | Same 7 files as `pass3a` | Inspect & combine selectively |
| `w13..w16_live_vs_baseline.patch` | Final worktrees at stop | Exact snapshots of final `w13`–`w16` branches | — | Reference backups |
| `recovery_diffs/w01..w04.patch` | Pre-restart `w01`–`w04` | Earlier diffs before platform restart at `11:38Z` | — | Reference backups |

---

## 4. Benchmark Comparison Table (`meta-llama/Llama-3.2-1B`, 16L, H200 MIG 3g.71gb)

| Configuration / Candidate | `b1_ctx16` Kernel / Pipelined | `b1_ctx1024` Kernel / Pipelined | `b32_ctx1024` Kernel / Pipelined | Geomean Pipelined (`us`) | Verification / Notes |
| ------------------------- | ----------------------------- | ------------------------------- | -------------------------------- | ------------------------ | -------------------- |
| Pre-Teamwork Baseline (`pristine`, `flex_attention`) | `1454.8 us` / **`2153.8 us`** (`49.0%` SoL) | `1537.8 us` / **`2153.5 us`** (`49.7%` SoL) | `2389.5 us` / **`4112.5 us`** (`36.8%` SoL) | **`2671.89 us`** | `SoL` (`w02` CTA): `b1_c1024 = 1070.1 us`, `b32_c1024 = 1538.6 us` |
| `w14_c001_2d1bc125` (**LANDED**; cleanroom `EVAL_LEDGER.jsonl`) | **`1424.8-1427.1 us`** / `~2171-2202` | **`1518.4-1521.6 us`** / `~2171` | **`2285.8-2336.0 us`** / `~4076-4256` | `2711.72` (contended `[2690.07, 3249.35, 2711.72]`) | `test_passed=true`, `decode_check=True`, `cudagraph_skips=0`, `kernels_per_call=1.0`, `prefill(128)` pass. `b=32` sits `~189 us` above `2097.15 us` MIG cutoff |
| `w16` `pass3a_sc_residual` (solo vs baseline) | — | — | **`2296.6 us`** (`-98.1 us` vs `2394.7 us` `pass1`) | — | `decode_check=True`, `max_logits_rel_l2=0.03664 < 0.03805`, `wrong_tokens=[]` |
| `w13` `c002_clean` (solo 16L `diag_split_ab.py`) | `1453.33 us` / **`2098.64 us`** (`-55 us` vs `2153.8`) | `~2111 us` | `2401.78 us` (`min 2398.65`) / `4195.99 us` | `2672.54` (`c002` yardstick) | `395` unit + `29` GPU pass (`c001` `2703.05 us` ND) |
| `w15` `w03_fixed` (`w15_c001_88fd30df`) | `2172.5` (cleanest sample) | `2156.8` (`w03` yardstick `2077.65`) | `4101.2` | `2958.1` (contended `[2958.1, 2678.51, 3127.93]`) | `test_passed=true`, `decode_check=True`, warp deadlock fixed |
| `w04` / `w16` `r3_prefill_fix` (`prefill 128`, 16L) | `eager`: `4258.2 us` (`rel_l2=0.00698`) | `sdpa`: `4641.3 us` (`rel_l2=0.00899`) | `flex_attention`: `4241.1 us` (`rel_l2=0.00831`) | — | All 3 pass `greedy_token_matches_eager=True`, `kernels_per_call=1.0` |
| **TorchInductor (`backend_compare.py`)** | *Pending* | *Pending* | *Pending* | *Pending* | Not yet run before early stop; run full sweep in next session |

---

## 5. Key Root-Cause Discoveries & Optimization Roadmap

1. **H200 MIG `3g.71gb` `4194.3 us` (`2^22 ns`) Scheduling Epoch / `2097.15 us` (`2^21 ns`) Cutoff Cliff**:
   - Every GPU scheduling epoch is `4194.3 us` (`T_cutoff = 2097.15 us`).
   - On `b=32 ctx=1024`, baseline `2389.5 us` sits `292 us` above `2097.15 us`, quantizing `pipelined_call_us` to **`4112.5 us`**.
   - **`w14_c001` (`2285.8 us`) ALREADY cuts `104 us`, leaving only `~189 us` (`~11.8 us/layer`) to cross `< 2097.15 us`!** Crossing `2097.15 us` snaps `b=32` pipelined from `~4112 us` down to **`~2150 us`**, dropping the campaign geomean from `2671.89` to **`~2115–2150 us`**.
   - **Immediate combiner path to break `2097.15 us` on `b=32`**:
     - `w14_c001` (**landed**: `-104 us`, `2285.8 us`, leaves `>100 KiB` free SMEM when `quack_sm90` uses `76 KiB`).
     - + `w16` `pass3a` `sC` coalesced 128-bit `cp.async` residual prefetch (`-98.1 us` on `HopperWgmmaGemmPersistentKernel._store_tile` for non-quack/paired tiles, if applicable alongside `quack_sm90` — note `b=32` `GateUp/Down/O` use `quack_sm90` when `w14_c001` is on, while `QKV` or `lm_head` / `b=1` may use `G0`; test exact interaction!) + `w16` FlashDecode K/V TMA descriptor hoisting + `wait_counters` zeroing parallelization.
     - + `w15` `ncu`-verified wins not yet coded on `b=32`: vectorized SMEM-hoisted RoPE `prepass` (`k_vec`, `5.70 -> 3.46 us`, **`-2.24 us/L = -35.8 us`** across 16L) and `FlashDecodeSm90` `(128, 3)` split-SMEM K/V staging (`45.89 -> 44.19 us`, **`-1.76 us/L = -28.2 us`**, enabled by `w14`'s `>100 KiB` free SMEM!) plus fixing the Wave-5 idle tail (`16/60` CTAs, `~9.4 us/L`).
     - + `w13` `c002_clean`: `poll_at_least` 128-iter `globaltimer()` throttle (saved `18.4 us` in `b=32` `stall0` A/B!) + Direct `CUDAGraph` replay (`-70 us` host -> `b1_c16` pipelined `2098.64 us`).
2. **Contraction SoL Breakdown (`w02`)**:
   - `b=1 ctx=1024` (`1612.2 us` CTA-timed / `1537.8 us` kernel vs `1070.1 us` SoL): `norm+gate_up` `841.6 us` (`81.7%` SoL), `qkv+o` **`304.4 us` (`47.1%` SoL)** — biggest headroom!, `final_gemm` `261.1 us` (`85.9%` SoL).
   - `b=32 ctx=1024` (`3001.8 us` CTA-timed / `2389.5 us` kernel vs `1538.6 us` SoL): `norm+gate_up` `1220.1 us` (`57.2%` SoL -> cut to `~54 us/L` by `w14_c001`), `qkv+o` **`467.5 us` (`31.7%` SoL)** — biggest remaining contraction headroom!, `rms_norm` `103.6 us`, `final_gemm` `282.2 us` (`80.7%` SoL), `OpArgmax(32, 128256)` `20.48 us`.
3. **Never Run Concurrent GPU Benchmarks During Measurement**: Concurrent GPU processes cause `+200–500 us` MIG scheduling jitter (`w14_c001` `real_runs=[2690.07, 3249.35, 2711.72]`). Always run `backend_compare.py` solo on an idle GPU.

---

## 6. Rejected / Ruled-Out Ideas (Do NOT Re-try)

- **Prompt-excluded approaches**: `MEGABAKE_ABSORB_RMSNORM`, `schedule._fold_norms`, dynamic `claim_item` work queue, `MEGABAKE_L2_PREFETCH`, `MEGABAKE_FLASH_PUBLISH_HEADS=1`, `MEGABAKE_WARP_ROW_BALANCED`, `MEGABAKE_NORM_STAGING=1` default, `MEGABAKE_QUACK_GEMM=1` default (regresses `b=1`; only batched decode `swap_ab_rows >= 32` helps).
- **`split_k > 1` on 32-tile `b=32` `O+res` / `Down+res`**: Regressed 4L cold-HBM `656.5 -> 755.1 / 821.3 us` (`64 > 60` CTAs causes 2-wave stall and loses barrier-free `counted` / `add_to_output`).
- **`cache_prologue` (`_skip_prologue`) and `split_barrier_prefetch`** (`w13`): 16L A/B regressed `b=32` by `+16.3 us` and `+13.4 us` respectively.
- **`MEGABAKE_STALL_TIMEOUT_S=0`** (`counting_grid_barrier`), **`MEGABAKE_FLASH_SPLITS=2/3`** (`188.8/207.2 us`), and **CUDA-core `tail_splits`** (`14.94 us` `1L`) (`w15`).
- **`MEGABAKE_FLASH_TILE_N=128 + MEGABAKE_QUACK_PRODUCER=0`**: Triggered `CUDA_ERROR_ILLEGAL_ADDRESS` on 16L (`w14`).

---

## 7. Prioritized Next Steps & Copy-Paste Resume Commands

```bash
cd /workspace/megabake
export PYTORCH_NVML_BASED_CUDA_CHECK=1

# 1. Verify current landed state (w16_r3 + w14_c001) on idle GPU:
.venv/bin/pytest tests/unit -q
MEGABAKE_RUN_GPU_TESTS=1 .venv/bin/pytest \
  tests/gpu/test_flash_decode.py \
  tests/gpu/test_static_cache_decode.py \
  tests/gpu/test_norm_staging_canary.py \
  tests/gpu/test_contraction_warp_row.py \
  tests/gpu/test_quack_gemm.py -q

# 2. Verify R3 16-layer prefill(128) & w14_c001 solo decode baseline (vs Inductor):
.venv/bin/python benchmarks/backend_compare.py --model meta-llama/Llama-3.2-1B \
  --mode prefill --prompt-tokens 128 --attentions eager sdpa flex_attention
.venv/bin/python benchmarks/backend_compare.py --model meta-llama/Llama-3.2-1B \
  --mode decode --batch-size 1 --contexts 16 1024 --attentions eager sdpa flex_attention
.venv/bin/python benchmarks/backend_compare.py --model meta-llama/Llama-3.2-1B \
  --mode decode --batch-size 32 --contexts 1024 --attentions sdpa flex_attention

# 3. Stack next high-leverage wins onto landed w16_r3 + w14_c001:
#    a) Direct CUDAGraph + poll_at_least timer throttle + branchless _rotated:
git apply --3way handoff_patches/w13_c002_clean.patch
#    b) split-KV tile_n=64 + warp-divergence fix in flash_attention.py:
git apply --check handoff_patches/w15_w03_fixed_clean.patch && git apply handoff_patches/w15_w03_fixed_clean.patch
#    c) Selectively port from w16_pass3a_sc_residual_vs_baseline.patch:
#       - FlashDecode K/V TMA descriptor hoisting + parallel wait_counters zeroing (flash_decode.py, codegen.py)
#       - sC coalesced 128-bit cp.async residual prefetch + store_bf16_if (cutlass_gemm.py, gemm.py)
#    d) Implement w15's ncu-proven RoPE prepass vectorization (-2.24 us/L) + FlashDecodeSm90 (128, 3) split-SMEM (-1.76 us/L)
#       to push b=32 kernel cleanly < 2097.15 us (snapping pipelined ~4112 -> ~2150 us)!
#    e) Attack b=1 & b=32 qkv+o (47.1% / 31.7% SoL), standalone rms_norm barrier merges, and OpArgmax(32, 128256).
```

Also note: fix `tools/wgmma_serialization.py` line 32 (`from benchmarks.full_model import ...` -> match current benchmark module) or verify `ptxas` emits `0` `C7519` remarks before final sign-off.
