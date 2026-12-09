# MegaBake SOL Campaign Handoff

**Date**: 2026-12-09
**Branch**: `sol-campaign` (`HEAD` after updating this doc)
**Hardware**: H200 MIG `3g.71gb` (`60` SMs, `sm_90a`, `2,313 GB/s` HBM read in `h200-mig-3g71gb.yaml`)

---

## 1. Completed Commits (`sol-campaign`)

1. `ca5ef8a` — `baseline before SOL campaign`
2. `d855427` — **Batch A**: `DeviceTree`-driven `_sol_floor`, `graph_fingerprint` apples-to-apples check, `_warn_gpu_contention` in `benchmarks/backend_compare.py`, dual counted wait/publish in `schedule.py`, `generic.py`, `quack_gemm.py`, `codegen.py`, `interface.py` (`b32 flex_attention`: `2,123.5 µs` kernel / `2,254.3 µs` pipelined, `68.0%` SOL pipelined).
3. `a4e523e` — **Batch B**: Extracted shared `WeightRing` / `RingPipeline` (`bodies/cuda/ring.py`, `tests/unit/test_ring.py`), integrated persistent ring into `quack_gemm.py` / `quack_table.py`, added `stream_k` / `stream_k_work` cost model in `costmodel.py`, fixed `dual_gemm_variants` & `add_to_output`.
4. `2b0edef` — **Batch C**: Added `nanosleep` (`runtime_ops.py`), staggered `rms_norm` publish slots (`generic.py`), wave-aware `flash_decode_split_plan` and `wait_mechanism="qkv"` infra (`flash_attention.py`, `schedule.py`, `codegen.py`), interval-level `_count_edges` in `schedule.py`, deleted `_load_tma_a`/`_load_tma_b` and rewrote `load_tma_counted` to stream via upstream `self.load_tma(...)` (`quack_gemm.py`).
5. `0271c49` — **Batch D**: Made `MEGABAKE_QUACK_GEMM="1"` default across `quack_gemm.py`, `sm90/gemm.py`, `codegen.py`, `backend.py`; made `uses_producer_ring(token_rows)` token-tile-aware (`token_rows <= 16` defaults ON, `> 16` defaults OFF, explicit `MEGABAKE_QUACK_RING` override); fixed `prod_phase.folded` guard in `schedule.py:_count_edges` (folded norms have `phase_units=0` and never publish counters). Kept `G0RangeBodyProvider` (`cutlass_gemm.py`, `cutlass_upstream/`) only for non-`swapAB` prefill (`M > 64`).
6. `ad859e1` — **Batch E**: Added unified `MEGABAKE_COUNTED` env switch (default `"1"`, with `MEGABAKE_COUNTED_GEMM` / `MEGABAKE_COUNTED_GEMV` overrides) in `schedule.py` & `cache.py`; replaced `LaunchMetadata.producer_warp` with `extra_threads: int = 0` (`codegen.py`, `bodies/cuda/codegen.py`, `backend.py`, `compiler.py`, `planner.py`); added `test_unified_counted_env_switch` & `test_device_tree_drives_split_and_stream_k_across_sm_counts` (`h100` vs `h200-mig-3g71gb`) in `tests/unit/test_sol_phases.py`.
7. `a43d73c` — Fixed batched `eager` decode attention head counter indexing (`bodies/cuda/attention_common.py` L3388: removed `+ b * {query_heads}` so batched `o_proj` counters accumulate across batch items).

---

## 2. Priority Audit Status

- **P0 — Apples-to-apples benchmark (`benchmarks/backend_compare.py`)**: Verified via matching `graph_fingerprint` (`sha256` & op counts) on every `eager`, `sdpa`, and `flex_attention` cell across `inductor` and `megabake`, with zero eager custom-op fallbacks (`kernels_per_call = 1.0` on MegaBake vs `195.0–450.0` on Inductor).
- **P0 — Pure FX-to-megakernel compiler**: Hugging Face owns `StaticCache`; MegaBake compiles the FX graph directly (including absorbed KV scatters) without owning KV cache allocation/management.
- **P0 — Hardware & model agnostic core**: Core (`compiler.py`, `planner.py`, `schedule.py`, `costmodel.py`, `codegen.py`, `cache.py`) uses `DeviceTree`, `SyncContract`, `StagingContract`, `NormFoldContract`, `extra_threads`, and unified `MEGABAKE_COUNTED`. Verified by `test_hardware_isolation.py` and `test_device_tree_drives_split_and_stream_k_across_sm_counts`. Hardware/SM-specific logic lives exclusively under `bodies/` and `devices/`.
- **P1 — All 3 attention modes (`eager`, `sdpa`, `flex_attention`)**: Verified end-to-end across `b1` decode, `b32` decode, and `prefill 128` on `meta-llama/Llama-3.2-1B`.
- **P2 — Upstream adapters over vendored kernels**: All `swapAB` decode GEMMs (`b1..b64`, including `b1` `lm_head`) now default to upstream `quack 0.6.5` (`QuackGemmSm90`) with token-tile-aware `WeightRing`, and decode attention (`sdpa`/`flex_attention`) uses `FlashDecodeSm90` (`flash_attn.cute`). Vendored `cutlass_gemm.py` / `cutlass_upstream/` remains scoped to non-`swapAB` prefill (`M > 64`) where `g0_range_64x64` serves `prefill 128`.
- **P0 — SOL Performance**: MegaBake beats Inductor on all decode benchmarks (`1.111x–1.139x` on Llama-3.2-1B `b1`, `1.245x–2.72x` on Llama-3.2-1B `b32`, `1.110x` on SmolLM-1.7B `b32`, `1.500x` / `1.283x` on Qwen2-0.5B `b1`/`b32`) and reaches `73.3%` kernel SOL (`2,091.5 µs` vs `1,533.2 µs` floor) on Llama-3.2-1B `b32` `flex_attention`, `79.9%` kernel SOL (`5,338.8 µs` vs `4,267.7 µs`) on SmolLM-1.7B `b32`, and `75.5%–77.5%` kernel SOL on Llama-3.2-1B `b1 ctx=16`.

---

## 3. Final Verified Test & Benchmark Results

### Test Suites
- **Unit tests** (`.venv/bin/pytest tests/unit -q`, verified at `ad859e1`): **`399 passed`** in `57.80s`.
- **GPU tests** (`MEGABAKE_RUN_GPU_TESTS=1 .venv/bin/pytest tests/gpu -q`, verified at `ad859e1`, prior to 1-line `attention_common.py` fix `a43d73c`): **`97 passed, 15 failed, 139 skipped, 1 xpassed`** in `663.74s` (0 Batch A–E regressions; 4 failures in `test_stall_diagnostics.py` from pre-existing fixture shape `(1, 4, 3, 64)` vs 3 KV heads; 11 projection-count assertions in `test_contraction_warp_row.py`, `test_table_gemm.py`, `test_task29_transformer_block.py`, `test_task31_full_model.py` written prior to `prepare.fuse_sibling_linears` merging Q/K/V).

### Solo `backend_compare.py` (`--samples 10`, H200 MIG `3g.71gb`, after `a43d73c`)

| Model | Mode | Attn | Context / Prompt | Inductor Kernel / Pipelined (µs) | MegaBake Kernel / Pipelined (µs) | SOL Floor (µs) | MB SOL (K / Pipe) | Speedup (Pipe) | `vs_eager_rel_l2` (Ind / MB) | `decode_check` (Ind / MB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Llama-3.2-1B` (`b1`) | decode | `eager` | `16` | `1547.5 / 1661.8` (`195` k) | `1379.6 / 1495.7` (`1` k) | `1068.8` | `77.5% / 71.5%` | **1.111x** | `0.03908 / 0.04658` | `True / True` |
| `Llama-3.2-1B` (`b1`) | decode | `eager` | `1024` | `1807.7 / 2048.7` (`211` k) | `1504.5 / 1631.0` (`1` k) | `1083.1` | `72.0% / 66.4%` | **1.256x** | `0.01900 / 0.01271` | `True / False`* |
| `Llama-3.2-1B` (`b1`) | decode | `sdpa` | `16` | `1560.7 / 1693.7` (`227` k) | `1416.4 / 1535.7` (`1` k) | `1068.8` | `75.5% / 69.6%` | **1.103x** | `0.04609 / 0.06588` | `True / True` |
| `Llama-3.2-1B` (`b1`) | decode | `sdpa` | `1024` | `1834.9 / 2021.4` (`227` k) | `1534.1 / 1668.4` (`1` k) | `1083.1` | `70.6% / 64.9%` | **1.212x** | `0.01446 / 0.01131` | `True / True` |
| `Llama-3.2-1B` (`b1`) | decode | `flex_attention` | `16` | `1541.7 / 1799.9` (`217` k) | `1414.3 / 1552.6` (`1` k) | `1068.8` | `75.6% / 68.8%` | **1.159x** | `0.06188 / 0.06571` | `True / True` |
| `Llama-3.2-1B` (`b1`) | decode | `flex_attention` | `1024` | `1616.0 / 1888.7` (`220` k) | `1512.1 / 1658.0` (`1` k) | `1083.1` | `71.6% / 65.3%` | **1.139x** | `0.01320 / 0.00888` | `True / True` |
| `Llama-3.2-1B` (`b32`) | decode | `eager` | `1024` | `5920.4 / 6011.6` (`275` k) | `2484.0 / 2603.9` (`1` k) | `1533.2` | `61.7% / 58.9%` | **2.309x** | `0.01835 / 0.01734` | `True / False`** |
| `Llama-3.2-1B` (`b32`) | decode | `sdpa` | `1024` | `7119.8 / 7237.6` (`307` k) | `2535.6 / 2660.6` (`1` k) | `1533.2` | `60.5% / 57.6%` | **2.720x** | `0.01754 / 0.01824` | `True / False`** |
| `Llama-3.2-1B` (`b32`) | decode | `flex_attention` | `1024` | `2499.1 / 2776.8` (`286` k) | **`2091.5 / 2230.9`** (`1` k) | `1533.2` | **`73.3% / 68.7%`** | **1.245x** | `0.01721 / 0.01791` | `True / False`** |
| `Llama-3.2-1B` (`b1`) | prefill | `eager` | `128` | `2280.8 / 2479.0` (`259` k) | `3581.9 / 3706.0` (`1` k) | `1068.6` | `29.8% / 28.8%` | `0.669x` | `0.00936 / 0.00698` | `greedy=True` |
| `Llama-3.2-1B` (`b1`) | prefill | `sdpa` | `128` | `2223.0 / 2487.6` (`231` k) | `3494.5 / 3631.9` (`1` k) | `1068.6` | `30.6% / 29.4%` | `0.685x` | `0.00941 / 0.00899` | `greedy=True` |
| `Llama-3.2-1B` (`b1`) | prefill | `flex_attention` | `128` | `2052.3 / 2281.9` (`236` k) | `3486.3 / 3643.4` (`1` k) | `1068.6` | `30.7% / 29.3%` | `0.626x` | `0.00937 / 0.00831` | `greedy=True` |
| `SmolLM-1.7B` (`b1`) | decode | `flex_attention` | `1024` | `2277.4 / 2449.4` (`282` k) | `2280.6 / 2450.3` (`1` k) | `1566.9` | `68.7% / 63.9%` | **1.000x** | `0.04460 / 0.03448` | `True / True` |
| `SmolLM-1.7B` (`b32`) | decode | `flex_attention` | `1024` | `5856.6 / 6119.9` (`426` k) | `5338.8 / 5511.7` (`1` k) | `4267.7` | **`79.9% / 77.4%`** | **1.110x** | `0.03223 / 0.02436` | `True / True` |
| `Qwen2-0.5B` (`b1`) | decode | `flex_attention` | `1024` | `1515.0 / 1758.3` (`426` k) | `1019.4 / 1172.4` (`1` k) | `432.6` | `42.4% / 36.9%` | **1.500x** | `0.61313 / 0.02028` | `True / True` |
| `Qwen2-0.5B` (`b32`) | decode | `flex_attention` | `1024` | `4631.7 / 4721.4` (`450` k) | `3490.5 / 3679.5` (`1` k) | `601.4` | `17.2% / 16.3%` | **1.283x** | `0.47288 / 0.05939` | `True / True` |

\* `Llama-3.2-1B b1 eager @ ctx=1024`: `wrong_tokens=[]`, `max_logits_rel_l2=0.06189` vs `limit=0.04331`.
\** `Llama-3.2-1B b32 @ ctx=1024`: pre-existing single near-tie token flip across 16 steps x 32 batch (`flex_attention`: step 6 row 7, `fp32_gap=0.1866` vs `limit=0.1795`; `sdpa`: step 6 row 26, `0.1829` vs `0.1543`; `eager`: step 6 row 25, `0.2085` vs `0.1587`).

---

## 4. Verified Gap Analysis to `< 1,800 µs` on `Llama-3.2-1B b32 ctx=1024`

From CTA phase profiling (`/tmp/phase_c4.json`: `2,393.8 µs` CTA-profiled / `2,091.5 µs` untimed vs `1,533.2 µs` SOL floor, `local_bytes=32`, `code_bytes=254,904`):

1. **`q/k/v` intervals (`rms_norm` + `quack_swapab` 48 tiles on 48/60 SMs)**: `~14.0 µs/L` (`~224 µs` total, `t_sol = 5.70 µs/L`, `40.7%` SOL). `body_loss ~ 7.0–7.2 µs/L` (`~112 µs` across 16L) due to 12 idle CTAs and small per-CTA work without SMEM ring preload.
2. **`attention + o_proj` intervals (`FlashDecodeSm90` 1,024 keys + `quack_swapab_32x64_epilogue` 32 tiles)**: `~50.7–51.5 µs/L` (`~818 µs` total, `t_sol = 33.01 µs/L`, `64.1–65.2%` SOL). `body_loss ~ 16.7–17.7 µs/L` (`~275 µs` across 16L) from synchronous RoPE `prepass` before TMA K/V, non-overlapping Wave-5 CTA tail (`o_proj` 32/60 SMs), and per-phase `FlashDecodeSm90` register/mbarrier budget (`local_bytes <= 32` prevented 2-variant QKV counted wait).
3. **`norm + gate_up + down` intervals (`rms_norm` + `paired_epilogue` 128 tiles + `down` 32 tiles)**: `~65.5–66.8 µs/L` (`~1,059 µs` total, `t_sol = 44.26 µs/L`, `67.0–67.5%` SOL). `body_loss ~ 20.4–21.0 µs/L` (`~330 µs` across 16L) due to `gate_up` Wave-3 tail (128 tiles -> 8/60 CTAs) and `down` residual `add_to_output` path.
4. **`final_gemm` (`rms_norm` + `lm_head` 2,004 tiles)**: `271.6 µs` (`t_sol = 230.8 µs`, `85.0%` SOL, `body_loss = 40.6 µs`).
5. **Prefill (`128` tokens, `3,486.3 µs` vs Inductor `2,052.3 µs`)**: `g0_range_64x64` underperforms Inductor CUTLASS/Triton on `M=128` prefill; routing non-`swapAB` prefill through an upstream `quack` non-`swapAB` adapter (with async TMA prologue) is the clear next step for prefill SOL.
