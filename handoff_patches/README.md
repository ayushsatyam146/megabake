# MegaBake Handoff Patches

All worker patches below (except `00_pre_teamwork_baseline_vs_HEAD.patch` and `recovery_diffs/`) are clean `git diff` patches **relative to the pre-Teamwork campaign baseline** (`00_pre_teamwork_baseline_vs_HEAD.patch`).

## Currently Landed in `/workspace/megabake`
Both verified, completely disjoint patches below are **already applied** on `/workspace/megabake`:
1. `w16_r3_prefill_fix_only.patch` — **R3 16-layer `prefill (128)` correctness fix** (`src/megabake/ops/attention.py`, `src/megabake/compiler.py`).
2. `w14_c001_2d1bc125_clean.patch` — **Cleanroom-verified `w14_c001_2d1bc125` decode contraction & counted `quack_sm90` schedule** (`codegen.py`, `contraction.py`, `gemm.py`, `quack_gemm.py`, `quack_table.py`, `interface.py`, `schedule.py`).

## Patch Inventory

| Patch File | Worker / Snapshot | Base | Measured Impact | Files Touched |
| ---------- | ----------------- | ---- | --------------- | ------------- |
| `00_pre_teamwork_baseline_vs_HEAD.patch` | Pre-Teamwork baseline | `HEAD` | Baseline `2671.89 us` geomean (`b1_c16=2153.8`, `b1_c1024=2153.5`, `b32_c1024=4112.5`) | 12 files (`bodies/`, `compiler.py`, `frontend.py`, `plan.py`, `prepare.py`, `schedule.py`, etc.) |
| `w16_r3_prefill_fix_only.patch` (**LANDED**) | `w16` (`r3_prefill_fix`) | Baseline | Fixes 16L `prefill (128)` (`eager`, `sdpa`, `flex_attention`, L2 <= 0.01 vs eager) | `ops/attention.py`, `compiler.py` |
| `w14_c001_2d1bc125_clean.patch` (**LANDED**) | `w14` (`w14_c001_2d1bc125`) | Baseline | Cleanroom `test_passed=true`, `decode_check=True`; kernel `b32: 2389.5->2285.8 us (-103.7 us)`, `b1_c16: 1454.8->1424.8 us`, `b1_c1024: 1537.8->1518.4 us` | `bodies/cuda/codegen.py`, `contraction.py`, `sm90/{gemm,quack_gemm,quack_table}.py`, `bodies/interface.py`, `schedule.py` |
| `w13_c002_clean.patch` | `w13` (`c002_clean`) | Baseline | Direct `CUDAGraph` replay + `poll_at_least` timer throttle + branchless `_rotated`; `b1_c16` pipelined `2153.8->2098.64 us` (`host_us` `-70 us`); `395` unit + `29` GPU pass | `bodies/cuda/{backend,codegen,cudagraphs,runtime_ops,session}.py` |
| `w15_w03_fixed_clean.patch` | `w15` (`w03_fixed` / `w15_c001_88fd30df`) | Baseline | `w03` `flash_attention.py` split-KV `tile_n=64` + warp-divergence fix (`keys=17` deadlock fixed); `test_passed=true`, `decode_check=True`; clean sample `b1_c1024` `~2077-2156 us` | `bodies/cuda/sm90/flash_attention.py` |
| `w16_pass3a_sc_residual_vs_baseline.patch` | `w16` (`pass3a_sc_residual`) | Baseline | Includes R3 + FlashDecode K/V TMA descriptor hoisting + coalesced 128-bit `cp.async` residual prefetch into unused `sC` + `store_bf16_if` in `gemm.py`: **solo `b=32 ctx=1024` kernel `2394.7 -> 2296.6 us` (`-98.1 us`)**, `decode_check=True` (`max_logits_rel_l2=0.03664`) | `codegen.py`, `cutlass_gemm.py`, `flash_attention.py`, `flash_decode.py`, `gemm.py`, `compiler.py`, `ops/attention.py` |
| `w16_pass3b_clean.patch` | `w16` (`pass3b_paired_prefetch`) | Baseline | Adds `store_bf16_if` in `_store_paired_tile`, 2nd-cacheline `prefetch_l1`, removes redundant `sync_threads()`; `395` unit + `decode_check=True` (unbenchmarked solo) | Same 7 files as `pass3a` |
| `w13_live_vs_baseline.patch` .. `w16_live_vs_baseline.patch` | Final live worktrees (`w13`–`w16`) | Baseline | Exact copies of final worker worktrees at stop time (`w13==c002_clean`, `w14==w14_c001`, `w15==w03_fixed`, `w16==pass3b`) | — |
| `recovery_diffs/w01..w04.patch` | Pre-restart workers `w01`–`w04` | `HEAD` | Saved diffs from crashed `optimizer_1` (for historical reference) | — |

## Applying Additional Patches in the Next Session

Because `/workspace/megabake` already has `w16_r3_prefill_fix_only.patch` + `w14_c001_2d1bc125_clean.patch` landed:
- **`w15_w03_fixed_clean.patch`** (`flash_attention.py` only) is **completely file-disjoint** from `w14_c001` and `w16_r3` and can be checked/applied immediately:
  ```bash
  git apply --check handoff_patches/w15_w03_fixed_clean.patch
  git apply handoff_patches/w15_w03_fixed_clean.patch
  ```
- **`w13_c002_clean.patch`** overlaps only `bodies/cuda/codegen.py` (with `w14_c001` in completely separate functions: `w13` touches `_rotated`/runtime dispatch, `w14` touches `gemm_wait_bases` counted-GEMM validation) — apply with `git apply --3way` or extract `cudagraphs.py`/`runtime_ops.py`/`session.py`/`backend.py` + `codegen.py`.
- **`w16_pass3a_sc_residual_vs_baseline.patch`** overlaps `w14_c001` in `bodies/cuda/codegen.py` and `bodies/cuda/sm90/gemm.py` (NOTE: strip mode-only headers or apply `cutlass_gemm.py`/`gemm.py` `_store_tile` `sC` residual prefetch hunk manually onto `w14_c001`, which already gives `-103.7 us` on `b=32` via `quack_sm90`, while `sC` residual prefetch speeds up non-quack `G0`/paired `gemm.py`!).
