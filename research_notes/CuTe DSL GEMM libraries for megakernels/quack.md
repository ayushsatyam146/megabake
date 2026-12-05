# Dao-AILab quack (quack-kernels): its CuTe DSL GEMM stack as a source for MegaBake's megakernel GEMM phases

Conventions used in these notes:
- Code is cited as `file:line` against the **locally installed quack-kernels 0.6.5** at `/workspace/megabake/.venv/lib64/python3.13/site-packages/quack/`. That copy is what I read and verified. Links point to the same file at the GitHub tag `v0.6.5`, e.g. `https://github.com/Dao-AILab/quack/blob/v0.6.5/quack/gemm_sm90.py`. I assume the wheel and the tag match line for line but did not diff them.
- "Verified in code" means I read the source. "Docs/claims" means the README, docstrings or blog posts say so and I did not confirm it in code.
- Date of research: 2026-12-04.

## 1. License, maintainers, release cadence, dependents, API stability

### Takeaway
quack is Apache-2.0 and effectively a single-maintainer project: Tri Dao wrote about 867 of the roughly 980 commits. It is very active (commits on 2026-12-04) and ships pre-1.0 releases often. The newest release, **0.6.5 (2026-09-11)**, is what is installed locally, and `main` is already 97 commits past it. There is no API-stability promise, and files and minimum dependency versions change between releases. FA4 depends on quack, but only on its utility modules, not its GEMM.

### Cited Findings
- License: Apache-2.0. The installed wheel's `licenses/` file is the Apache License 2.0, and the GitHub API reports `license.spdx_id = Apache-2.0` — [GitHub API repo](https://api.github.com/repos/Dao-AILab/quack). (CUTLASS's example, which MegaBake vendors, is BSD-3-Clause.)
- Repo stats on 2026-12-04: 1,203 stars, 180 forks, 66 open issues+PRs, created 2025-05-20, last push 2026-12-04T16:11Z, description "A Quirky Assortment of CuTe Kernels" — [GitHub API repo](https://api.github.com/repos/Dao-AILab/quack).
- Top contributors by commit count: tridao 867, GarlGuo (Han Guo) 32, thakkarV (Vijay Thakkar) 15, JackCharlesZhang 10, tzadouri 8, drisspg 7, simveit 7, lessw2020 6, anakinxc 6, alecco 5 — [GitHub API contributors](https://api.github.com/repos/Dao-AILab/quack/contributors).
- Release history on PyPI: 48 releases from 0.1.0 (2025-06-20) to 0.6.5 (2026-09-11). Selected dates: 0.2.0 2025-09-18; 0.3.0 2026-03-09; 0.4.0 2026-04-27; 0.5.0 2026-05-29; 0.6.0 2026-07-04; 0.6.2–0.6.4 2026-08-03..07; 0.6.5 2026-09-11. The 0.3.x series alone had 12 point releases in six weeks. 0.6.5 is the newest on PyPI as of 2026-12-04 — [PyPI JSON](https://pypi.org/pypi/quack-kernels/json); [GitHub releases](https://api.github.com/repos/Dao-AILab/quack/releases).
- `main` is 97 commits ahead of `v0.6.5`. Recent commits (2026-11-29..12-04) include "[DSL] Migrate deprecated CuTe DSL 4.8/4.9 APIs", "[DSL] Remove the system-ptxas patch", "[DSL] Replace TMA gather4 inline PTX with cpasync.CopyBulkTensor2DGather4G2SOp", and SM100/SM120 GEMM and epilogue changes — [GitHub compare](https://api.github.com/repos/Dao-AILab/quack/compare/v0.6.5...main); [commits](https://api.github.com/repos/Dao-AILab/quack/commits).
- Dependency floor drift: 0.6.5 requires `nvidia-cutlass-dsl>=4.7` and `apache-tvm-ffi<0.2,>=0.1.6` (installed METADATA). `main`'s pyproject requires `nvidia-cutlass-dsl[cu13]>=4.8.1` and Python >=3.11 — [main pyproject.toml](https://raw.githubusercontent.com/Dao-AILab/quack/main/pyproject.toml). The README says it supports "**CUDA 13 only**" and needs an "H100, B200/B300, or RTX 50 GPU" — [README](https://raw.githubusercontent.com/Dao-AILab/quack/main/README.md). Locally installed: nvidia-cutlass-dsl 4.8.0.
- The module set changes between versions. `quack/gemm_iface.py` exists at `v0.6.5` but is no longer in `main`'s `quack/` listing — [contents@main](https://api.github.com/repos/Dao-AILab/quack/contents/quack?ref=main) vs [contents@v0.6.5](https://api.github.com/repos/Dao-AILab/quack/contents/quack?ref=v0.6.5). Code and docstrings in 0.6.5 refer to `quack.gemm_heuristic` (`gemm_config.py:103`, `operand_transform/host.py:97`), but that module is not in the 0.6.5 wheel RECORD or in either GitHub listing (verified).
- Dependents:
  - flash-attn-4's `flash_attn/cute/pyproject.toml` declares `quack-kernels>=0.5.3` — [FA4 pyproject](https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/flash_attn/cute/pyproject.toml).
  - The locally installed flash_attn_4 4.0.0b42 imports only utilities: `quack.cute_dsl_utils.ParamsBase` (12 sites), `quack.copy_utils`, `quack.layout_utils`, `quack.sm90_utils` (`gemm_zero_init`, `gemm_w_idx`) and `quack.compile_utils`. It does not import the GEMM classes (verified by grepping site-packages).
  - MegaBake already pins `quack-kernels==0.6.5` (`/workspace/megabake/pyproject.toml:21`), and its `bodies/cuda/sm90/flash_decode.py:52-53` imports `copy_utils`, `layout_utils`, `sm90_utils` and `ParamsBase`.
- SonicMoE (Dao-AILab's MoE kernels) is built on QuACK's grouped GEMM. The post says "We also only write ~200 LoC to implement SonicMoE on top of QuACK Grouped GEMM which works automatically on both Hopper and Blackwell GPUs." It calls QuACK "our in-house CuTeDSL library that draws heavily from CUTLASS", with modular tile schedulers and customizable epilogues — [Tri Dao blog: SonicMoE on Blackwell](https://tridao.me/blog/2026/sonicmoe-blackwell/); [SonicMoE paper](https://arxiv.org/abs/2512.14080v1).
- The README's kernel list includes "Hopper gemm + epilogue", "Blackwell gemm + epilogue" and "Blackwell GeForce gemm + epilogue". The README has no GEMM API documentation and no stability statement — [README](https://raw.githubusercontent.com/Dao-AILab/quack/main/README.md).

### Inferences
- Taking quack as a runtime dependency means following a fast-moving 0.x target. Internal kernel-class signatures changed often during 0.3–0.6: gemm_sm90.py's `__call__` comments mention a "unified SM90/SM100/SM120 signature" with trailing SF slots (`gemm_sm90.py:524-529`). A megakernel that subclasses or calls `GemmSm90` internals should pin an exact version, as MegaBake already does, and treat each upgrade as a port.
- The bus factor is about 1 (Tri Dao). Both the code and the commit stream look deliberate: many docstrings record measured rationale with dates. NVIDIA CUTLASS people (thakkarV) contribute occasionally.

### Gaps
- No formal deprecation policy or changelog was found. GitHub release notes were not inspected in detail.
- I did not check whether any dependent other than FA4, SonicMoE and MegaBake embeds quack's GEMM device code inside another kernel.

## 2. Architecture coverage and dtypes (GEMM classes)

### Takeaway
There are four kernel classes: `GemmSm80`, `GemmSm90`, `GemmSm100`, and `GemmSm120` (which subclasses `GemmSm90`). They share `GemmBase`/`GemmTmaBase` for the epilogue skeleton, TMA and pipeline helpers, and split-K. Coverage is broad:
- SM90: bf16/fp16/fp8, with a weight-only-quantized RS path.
- SM100: tf32/bf16/fp16/int8/fp8 plus block-scaled MXFP8/MXFP6/MXFP4/NVFP4, 2-CTA MMA and CLC.
- SM120: warp-MMA bf16/fp16/fp8 and block-scaled formats.

### Cited Findings
- Class hierarchy (verified):
  - `GemmBase` ([gemm_base.py:73](https://github.com/Dao-AILab/quack/blob/v0.6.5/quack/gemm_base.py#L73)) and `GemmTmaBase(GemmBase)` (`gemm_base.py:1006`).
  - `GemmSm80(GemmBase)` (`gemm_sm80.py:20`, "cp.async loads and warp-level tensor-core MMA", archs 80/86/87/89).
  - `GemmSm90(GemmTmaBase)` (`gemm_sm90.py:75`), `GemmSm100(GemmTmaBase)` (`gemm_sm100.py:125`), `GemmSm120(GemmSm90)` (`gemm_sm120.py:213`).
  - Default-epilogue concrete classes: `GemmDefaultSm80/90/100/120` (`gemm_default_epi.py:155-167`).
- SM90 dtypes (`GemmSm90.is_valid_dtypes`, `gemm_sm90.py:2222+`):
  - A/B ∈ {fp16, bf16, fp8 e4m3, fp8 e5m2}; acc ∈ {fp32, fp16}; D ∈ {None, fp32, fp16, bf16, fp8}. 16-bit A and B must match. The docstring says fp8 is k-major only (`gemm_sm90.py:118-126`).
  - fp8 uses "slow accumulation" (per-k-tile promotion into a separate fp32 register accumulator) unless `fp8_fast_accum=True` (`gemm_sm90.py:211`; `mma()` at `gemm_sm90.py:1611-1676`).
  - Options: `pingpong`, `is_persistent`, `gather_A`, `use_pdl` (default True), `split_k`/`split_k_mode`, `mma_is_rs` (A from registers), and `transform_a` (operand transforms) (`gemm_sm90.py:152-168`).
- SM90 tile constraints (`gemm_sm90.py:230-262`):
  - Cooperative: tile_M ∈ {64, 128, 192, 256, 320}; tile_N divisible by 16 and ≤256, or divisible by 32 and ≤512 (192/320 have special caps).
  - Pingpong: tile_M ∈ {64, 128, 192}, tile_N ≤ 256/208/128 respectively.
  - Cluster M/N are powers of two with total ≤4 (docstring line 129).
  - Warpgroups: `mma_warp_groups = prod(atom_layout)` (×2 for pingpong), and `threads_per_cta = (mma_warp_groups + 1) * 128` (`gemm_sm90.py:281-287`). Cooperative tile_M=128 therefore gives exactly 2 MMA warpgroups plus 1 producer warpgroup = 384 threads.
- Weight-only quantized GEMM on SM90 (`gemm_w4.py:1-25`): `out = act @ dequant(W)^T`. Packed weights are the WGMMA A operand, decoded to bf16 in registers by a `TransformAW4` (RS mainloop), and activations are B. Formats per the docstring: nvfp4, int4*, int4awq, mxfp4, mxfp8, qtip*, int8/fp8. W4A8 fast-accum also runs on SM120 (docstring `gemm_sm120.py:229-233`).
- SM100 (`gemm_sm100.py:125-205` docstring and `__init__` at 209-300):
  - A/B ∈ {tf32, fp16/bf16, int8/uint8, fp8}; acc ∈ {fp32, fp16, int32}. The docstring says "A and B tensor must have the same data type".
  - Block-scaled when `sf_vec_size` is set. Format names in `blockscaled/operand.py` include MXFP8_E4M3, MXFP8_E5M2, MXFP4, MXFP4_BYTE, NVFP4, MXFP6_E2M3/E3M2 (+ _PACKED/_BYTE).
  - 2-CTA tcgen05 MMA when cluster_M is even and tile_M ∈ {128, 256} (block-scaled: {256}) (`gemm_sm100.py:253-254`).
  - `is_persistent = True` always; `use_clc_persistence=True` by default (cluster launch control); optional `use_tma_gather`.
  - The docstring says "MMA tiler M must be 64/128 (use_2cta_instrs=False) or 128/256" and "MMA tiler N must be 32-256, step 32" (`gemm_sm100.py:189-191`). The SM100 autotune list nevertheless includes tile_n=16 (`gemm_config.py` `_get_sm100_configs`), an inconsistency between docstring and config space.
- SM120 (`gemm_sm120.py:213-240` docstring):
  - Warp-level MMA (m16n8k16 bf16/fp16, m16n8k32 fp8) with ldmatrix s2r; no thread-block clusters.
  - fp8 is k-major only, with no slow-accum path because SM120's fp8 mma.sync accumulation keeps about 21–22 mantissa bits (measured on RTX 5090 per the docstring).
  - Pingpong is 2 warpgroups of (2,2,1) warps. smem budget ≈ 101,376 B (`gemm_sm120.py` StagesC comment, around lines 240-262).
  - Block-scaled default is (128,128) pingpong with CLC, "measured best across mxfp8/nvfp4/mxfp4 at 2048³ through 8192³ on RTX 5090" (`gemm_config.py` `blockscaled_default_config` docstring).
- Other GEMM-adjacent modules: `gemm_symmetric.py` (symmetric/triangular scheduler), all-gather scheduling (`AgSchedulerArguments`, `tile_scheduler.py:181`), varlen-M/K and gather_A (MoE) via `varlen_utils.VarlenManager` and `VarlenMTileScheduler` (`tile_scheduler.py:1257`).

### Inferences
- For MegaBake's targets, SM90 (`GemmSm90` cooperative, tile_M=128) has exactly the megakernel's CTA shape (2 consumer WGs + 1 producer WG). SM120 inherits the same shell. SM100 has a different warp-role layout (4 epilogue warps + 1 MMA warp + load/C-load/scheduler warps; `gemm_sm100.py:316-343`), so it does not map onto a "2 consumer WGs + 1 producer WG" phase without restructuring.

### Gaps
- I did not compile or run any quack kernel on hardware, and did not check numerical or performance claims.
- I did not exhaustively check per-dtype legality on SM100/SM120 (`is_valid_dtypes_and_scale_factor_vec_size`, `can_implement` at `gemm_sm100.py:2935-3260`).

## 3. Shape coverage and config selection (tiles, clusters, stages, raster, split-K)

### Takeaway
By default `quack.gemm_interface.gemm(..., tuned=True)` **autotunes per distinct shape key**. Each new (shape, coarsened-stride, dtype) tuple benchmarks every arch-valid config. Results are cached in memory, and on disk only if `QUACK_CACHE_AUTOTUNING=1`. With `tuned=False`, untuned shapes get either nvMatmulHeuristics' top-1 config (optional dependency, H100/B200 only, plain GEMMs only) or a fixed per-arch default. Stages always come from a smem-budget formula. Split-K is never chosen by a heuristic; only the autotuner explores it, and only when asked with `split_k=None`.

### Cited Findings
- `GemmConfig` fields (`gemm_config.py`, dataclass after `SplitKMode`): tile_m=128, tile_n=192, tile_k, num_warps, pingpong=True, is_dynamic_persistent, cluster_m=2, cluster_n=1, cluster_k, split_k=1, swap_ab=False, max_swizzle_size=8, device_capacity, use_tma_gather — [gemm_config.py](https://github.com/Dao-AILab/quack/blob/v0.6.5/quack/gemm_config.py).
- Autotune search spaces (verified, `gemm_config.py`):
  - **SM90**: coop tiles (256, {128,160,192,208}), (128,224), (128,256); pingpong (128, {128,160,192,208}), (192,128); clusters {(1,2),(2,1)}; swap_ab {F,T}; `is_dynamic_persistent=False`. No tile_n below 128 and no tile_m=64.
  - **SM100**: tile_m ∈ {128, 256}, tile_n ∈ {16,32,64,128,160,192,224,256}, clusters (1,1)…(2,2), swap_ab {F,T}, CLC {T,F}, tma_gather {T,F}.
  - **SM120**: coop {(128,128),(128,64),(64,128),(128,160),(128,192)}, pingpong {(128,128),(128,64),(64,128),(128,160)}, cluster 1×1, swap_ab {F,T}, dynamic persistent.
  - **SM80**: 8 tile/warp combos × tile_k {32,64} × swap_ab.
  - Gated/LSE epilogues drop swap_ab and some tiles.
- Fixed defaults (`_default_config_for_cap`): SM90 128×192 pingpong, cluster 2×1, static persistent; SM100 256×256, cluster 2×1, CLC; SM120 128×128 pingpong, dynamic; SM80 128×128×32, 4 warps.
- Selection logic in `gemm_tuned` (`gemm_interface.py:465-535`):
  - `gemm_tuned` is decorated with `@autotune(configs=[... get_all_configs()], key=["dynamic_scheduler","split_k","split_k_mode","bs_format_a","bs_format_b"], prune_configs_by=...)`.
  - When the caller passes no config and the autotuner is bypassed (`tuned=False` → `gemm_tuned.fn(config=None)`, `gemm_interface.py:1277`), it uses `nvmmh_config(A, B, cap)` for a "pure GEMM" (no varlen, gather, C, bias, add_to_output or quantized output), else `default_config(device)` (`gemm_interface.py:516-532`).
- Autotuner key (`autotuner.py:296-321`): the explicit keys plus, for every tensor argument, `tuple(shape)`, strides coarsened to {0,1,2}, and dtype. **Every distinct M therefore creates a new tuning entry** — for decode, every batch size. Each sweep benchmarks with `triton.testing.do_bench(warmup=5, rep=25)` (`autotuner.py:167-170`). The best config goes into `self.cache[key]` (in-memory dict, `autotuner.py:441`). Disk caching (`<fn>.autotune.json`, keyed by sha256 of VERSION + key + config list) happens only when `cache_results` or `QUACK_CACHE_AUTOTUNING=1` (`autotuner.py:126-128, 256-290`). Cache directory: `QUACK_CACHE_DIR`.
- `nvmmh_heuristic.py` (verified, 182 lines):
  - Lazily imports NVIDIA's `nvMatmulHeuristics` (pip extra `quack-kernels[heuristics]` → `nvidia-matmul-heuristics`) with backend `CUTLASS3`.
  - Hardware descriptors exist only for `{9: H100_SXM, 10: B200}`, so **there is no SM120 support** and SM120 falls back to the fixed default.
  - Queries top-1 for (M,N,K) TN_ROW_MAJOR and for swapped (N,M,K) TN_COL_MAJOR, and **picks swap_ab by the lower estimated runtime**. Takes tile_m/tile_n/cluster_m/cluster_n from the result, sets pingpong = (SM90 and tile_m ≤ 128), and `lru_cache`s by (m,n,k,dtype,cap) because "The two C-library queries cost ~50-100us per call".
  - Precision map: bf16 "TST", fp16 "HSH", fp32 "SSS". fp8 is not mapped, so it returns None and falls back.
  - It never sets split_k.
- Stage computation (`GemmSm90._compute_stages`, `gemm_sm90.py:1973-2087`): `remaining = smem_capacity // occupancy - 1024 (mbarriers) - align pads - epilogue bytes`; `ab_stage = remaining // ab_bytes_per_stage`; leftover space deepens C-load stages (up to min(5, epi_tiles)) and then epilogue-store stages. `smem_capacity` is the whole device's smem for the arch (`gemm_sm90.py:288`: `get_smem_capacity_in_bytes("sm_90")`).
- Raster order: `RasterOrderOption.Heuristic` = "Pick AlongM if tiles_n > tiles_m, else AlongN", with group/swizzle size `max_swizzle_size=8` (`tile_scheduler.py:20-24, 70-85, 226-233`).
- Persistence modes: `NONE`, `STATIC`, `DYNAMIC` (gmem atomic tile counter `tile_count_semaphore`), and `CLC` (SM100 cluster-launch-control work stealing) (`tile_scheduler.py:31-40`, `_fetch_next_work_idx` at 889-917; selection in `gemm_base.py:766-790`).
- Split-K autotuning (`_expand_split_k_configs`, `gemm_interface.py:371-396`): only when the caller passes `split_k=None`. For each surviving config it adds s ∈ {2,4,8,16} if `ntiles < sm_count and ntiles*s <= 4*sm_count and 2*s <= k_tiles`, and the autotuner then measures them.

### Inferences
- quack does **not** give an untuned shape a good config by heuristic. The nvMMH path covers only bf16/fp16/fp32 plain GEMMs on H100/B200 and never picks split-K. Everything else takes a large-tile default that fits big training GEMMs, not decode. Decode shapes in quack get good configs either by autotuning (one sweep per M, minutes of compile and benchmark) or from the W4 path's hand rules (section 4).
- For MegaBake this is a minor issue, since MegaBake already owns tile/split selection and its own timed plan search (`bodies/cuda/sm90/gemm.py:670-800`). The useful part of quack's config layer is the per-kernel legality checks and `_compute_stages`, not the selection policy.

### Gaps
- `quack.gemm_heuristic` (an "analytic heuristic" referenced in `gemm_config.py:103` and `operand_transform/host.py:97`) is not in the 0.6.5 wheel or in `main`'s listing. It may be unreleased or removed; its behavior is unknown.
- I did not measure how long a per-shape autotune sweep takes.

## 4. Skinny-M / decode support (swapAB, small tiles, split-K, stream-K, persistence, varlen, GEMV)

### Takeaway
quack provides swapAB (as a host-side operand swap), three split-K modes (serial-deterministic, parallel, separate + reduction kernel), static/dynamic/CLC persistent schedulers, and varlen-M/K grouped GEMM. It has **no stream-K and no GEMV kernel**. Its dense-GEMM autotune space on SM90 never tries tile_n below 128, so small decode N-tiles happen only via SM100/SM120 configs, explicit configs, or the W4 weight-only path, which has explicit decode rules.

### Cited Findings
- **swapAB is host-side** (`gemm_interface.py:714-720`, verified): when `config.swap_ab`, `A_d = B`, `B_d = A`, `out_d = out.mT`, and `C_d = C.mT`. The bias becomes a column-vector broadcast instead of a row vector. "out/C stay, but .mT flips their strides so the kernel auto-detects the correct non-contiguous dim." Not allowed with block-scaled, varlen, or quantized output (asserts at `gemm_interface.py:543-552`), nor with gated/LSE epilogues (config space). The kernel classes carry swap-aware hooks for packed/transposed C/D (`gemm_base.py:104-116`).
- **Small tiles**:
  - SM90 cooperative allows tile_M=64 (one consumer warpgroup) and tile_N in multiples of 16 down to 16 (`gemm_sm90.py:230-246`). After swapAB the kernel's N is the token batch, so tile_N=16/32/64 is legal for decode. The SM90 autotune list only uses tile_n ≥ 128, though (`gemm_config.py` `_get_sm90_configs`).
  - SM100 configs include tile_n 16/32/64. SM120 configs include (128,64)/(64,128).
- **Split-K** (`gemm_config.py` `SplitKMode`; `gemm_base.py:84-99, 241-248, 516-571, 642-757`):
  - `SERIAL`: a per-output-tile turnstile semaphore orders partial commits by split index and the last split finalizes. Run-to-run deterministic.
  - `PARALLEL`: arrival-order red.add into a zeroed workspace, last arrival finalizes. Not deterministic.
  - `SEPARATE`: each split stores f32 partials to its own workspace slice, and a separate kernel `SplitKReduce` (`split_k_reduce.py`, 128 threads, `threads_per_row=16`) sums them in fixed order and applies the linear epilogue.
  - In SERIAL/PARALLEL the full epilogue runs once, on the finalizing split. The finalizer resets the semaphore to 0 (`gemm_base.py:744-747`), so the buffers are reusable without a memset.
  - Workspace layout: one int32 flag per output tile plus an f32 region of `cta_tile_m*tile_N` per tile, rounded up to cluster multiples (`gemm.py:292-327`).
  - K-range ownership: "The scheduler is the sole owner of the K-dim work decomposition"; the first `k_tile_total % num_split_k` splits get an extra k-tile; empty splits still run the epilogue so the turnstile advances (`tile_scheduler.py:637-658`).
  - The split index is folded into the scheduler's L dimension (`num_split_k` in `TileSchedulerArguments`, `tile_scheduler.py:236-248`).
  - Restrictions: split-K is rejected for gather_A (`gemm_base.py:247-248`) and varlen_m (`gemm_base.py:826`). Block-scaled SM100 cannot use SEPARATE (`gemm_sm100.py:279-288`).
- **Stream-K: not implemented.** The only matches for "stream-K" in the package are comments saying the split-K finalize mirrors "CUTLASS-3.x stream-K fixup semantics" (`gemm_base.py:87`, `gemm_sm90.py:1399`, `gemm_sm100.py:1972`, `gemm_sm120.py:1458`) (verified by grep).
- **GEMV: none.** The only "GEMV" mentions are in `epilogue/library.py:896-942` docstrings about host-side GEMVs (verified by grep).
- **Persistent schedulers**: `TileScheduler` (static or dynamic-atomic or CLC), `TriangularTileScheduler`, and `VarlenMTileScheduler` (`tile_scheduler.py:250, 1067, 1257`). The default is static on SM90 and CLC on SM100 (`gemm_config.py` comment: "by default, we use dynamic persistent tile scheduler on SM100 but not on SM90").
- **Varlen/grouped**: `cu_seqlens_m` (ragged M, MoE forward) and `cu_seqlens_k` (ragged K, weight-grad), with optional `A_idx` gather (`gemm_interface.py:470-480`). The SonicMoE blog describes these as "varlen-M Grouped GEMM" and "varlen-K Grouped GEMM" — [SonicMoE blog](https://tridao.me/blog/2026/sonicmoe-blackwell/).
- **Decode heuristics exist only on the W4 path**:
  - `operand_transform/host.py:160-200` `pick_w4_cfg(m_act, n_full, k_tiles, tile_n_min=16, ...)`. It records the measured invariant (H100): "every winning config puts the grid at ~112-128 CTAs with the LARGEST tile that gets there — tile_m=128 beats 64 by 10-25% at equal CTA counts ... serial split-k makes up remaining grid coverage when each split keeps >= ~24 k-tiles (and tile_n <= 128 ...)". It also has RTX 5090 rules for m_act ≤ 64.
  - `gemm_sm90.py:866-868` notes "occupancy > 1 (e.g. W4 decode shapes)" via `min_blocks_per_mp`.

### Inferences
- For MegaBake's decode GEMMs (M = 1..64), quack's SM90 kernel can be configured like MegaBake's current swapAB setup: weights on the WGMMA M side with tile_M=128 and the token batch as tile_N ∈ {16, 32, 64}, plus serial split-K. quack would not pick that configuration by itself, so MegaBake's own selection logic has to stay.
- quack's SERIAL split-K with a self-resetting semaphore suits a persistent megakernel well: deterministic, no extra reduction kernel, no memset between steps. SEPARATE would need a second megakernel phase (the `SplitKReduce` body) and a grid-wide dependency.
- The lm_head (N up to ~128k) with M ≤ 64 is a natural swapAB case: many weight tiles and no split-K needed. q/k/v and o_proj at N ~2–8k need split-K to fill 132 SMs, and quack's tile-count-starvation formula (`gemm_interface.py:389-394`) matches the reasoning MegaBake's `split_k_count` already uses.
- quack's absence of GEMV and stream-K means it does not replace a dedicated M=1 GEMV path. For M=1..8, WGMMA with N=16 still wastes at least half the MMA, and a CUDA-core or warp-MMA GEMV could beat it. quack provides nothing there.

### Gaps
- No performance data was found comparing quack's swapAB + small-tile_N SM90 GEMM to dedicated decode kernels for M ≤ 64.
- I did not check whether quack's epilogue handles swapped tile_N=16 with every epilogue op (bias-as-colvec etc.) in all code paths; the config-space pruning suggests swap_ab is tested only for plain/linear epilogues.

## 5. Epilogue fusion

### Takeaway
quack has the richest CuTe DSL epilogue system I know of. A fixed epilogue loop skeleton in `GemmBase.epilogue` calls overridable hooks (`epi_begin`, `epi_visit_subtile`, `epi_end`, and others), and on top of it sit a composable `EpiOp` vocabulary plus an `@gemm_epilogue` decorator that turns a plain Python function over `acc` into a fused kernel. A library of ready epilogues covers bias, alpha/beta·C, activations, gated SwiGLU (paired gate/up columns), residual add, RMSNorm/LayerNorm statistics, RoPE, LSE/cross-entropy, amax and quantized (fp8/fp4 + scale factor) outputs.

### Cited Findings
- Skeleton: `GemmBase.epilogue` (`gemm_base.py:250-516`).
  - Per tile: `epi_setup_aux_out` and `epi_begin`, an optional accumulator prepass (`epi_needs_acc_prepass`, for row statistics such as RMS), then C/aux TMA loads into an `epi_c_stage`-deep pipeline.
  - Per subtile: `load_acc_subtile` → `epi_begin_loop` → `epi_visit_subtile` (the math hook) → `epi_end_loop` → quantize/convert → r2s → TMA store issued by one warp (`is_tma_warp`) under `PipelineTmaStore`. `epi_end` runs at the end.
  - Hook stubs are at `gemm_base.py:859-998` (`epi_load_acc_subtile`, `epi_begin`, `epi_begin_loop`, `epi_visit_subtile`, `epi_visit_acc`, `epi_end_loop`, `epi_end`, `epi_to_underlying_arguments`, `epi_get_tma_atoms`, `epi_tile_load_g2s_copy_fns`, `epi_smem_bytes`, `epi_get_smem_struct`, `epi_get_smem_tensors`, `epi_setup_aux_out`).
- The SonicMoE blog describes `epi_visit_subtile` as "a no-op in the base class" and "the injection point for every activation function, every backward pass computation, every scaling operation, and every reduction". Mixins such as `GemmGatedMixin`/`GemmDGatedMixin` pair with arch base classes — [SonicMoE blog](https://tridao.me/blog/2026/sonicmoe-blackwell/).
- Layering (`epilogue/__init__.py` docstring, verified):
  - `epilogue.ops` holds the EpiOp vocabulary (`Scalar`, `RowVecLoad`/`ColVecLoad`, `TileLoad`, `TileStore`, `DStore`, `ColVecReduce`/`RowVecReduce`, `OnlineLSEReduce`, `GroupedColStats*`, `ColVecSelect` — `epilogue/ops.py:298-2837`).
  - `epilogue.mixin.ComposableEpiMixin` composes ops into the hooks (`mixin.py:60`).
  - `epilogue.frontend` provides `@gemm_epilogue` and `EpiMod`/`EpiPlan` (`frontend.py:293, 1737, 1795`); `epilogue.library` holds the ready mods.
- `@gemm_epilogue(outputs=..., ops=..., reduces=..., mode=..., prepass=..., extra_ops=..., vectorize=...)` (`frontend.py:1737-1790`). `mode='acc_pair'` lets the function `unpack(acc)` into gate/up pairs over adjacent N columns (interleaved gate/up in B), producing a half-width `postact` output. The docstring also documents a `packed_cd_b16x2` mode for dgated.
- Library examples (`epilogue/library.py`): `linear_epi(acc, c, alpha, beta, bias_n, bias_m)`, `residual_epi(acc, res)`, `swiglu_mod` (`gate, up = unpack(acc); postact = swiglu(gate, up)`, line 197), `gated_quant_mod` (SwiGLU + mxfp8/mxfp4/nvfp4 quantized output, SM100 only, line 205), `norm_swiglu_mod`, `rope_epi`, `qk_rope_epi`, `head_rmsnorm_epi`/`qknorm_epi`, `lse_epi`, `amax_epi`, and `linear_act_mod`/`norm_act_mod` factories (gated or not, with C/rowvec/colvec/stochastic rounding/alpha).
- The default linear epilogue math is shared between the in-GEMM finalizer and `SplitKReduce` (`gemm_default_epi.apply_linear_epilogue`, `gemm_default_epi.py:22`; `split_k_reduce.py` header) "so the reduction kernel and the in-GEMM finalizer apply bitwise-identical epilogues".
- `mlp.py:79-85` uses `gemm_gated` with `concat_layout=("B",)` for the fused gate_up + activation forward.

### Inferences
- MegaBake currently fuses epilogues only in swapAB table GEMMs ("fused epilogues run in swapAB table GEMMs, which store from registers", `bodies/cuda/sm90/gemm.py:234-235`). quack's hook-based epilogue would cover bias, residual and SwiGLU in both orientations, but its epilogue assumes a TMA-store path with its own smem staging (`sD`, `sC`, `epi_smem_tensors`) and the epilogue named barrier. Those smem buffers would have to come out of the megakernel's borrowed smem.
- The `@gemm_epilogue` frontend is host-heavy (minting classes, torch-facing call surfaces and a plan cache). For a megakernel, the device-side pieces worth reusing are `ComposableEpiMixin` and the `EpiOp` classes, not `EpiMod.gemm(...)`.

### Gaps
- I did not trace how `EpiOp` smem and TMA-atom creation (`epi_get_tma_atoms`, `epi_get_smem_struct`) would work with device-written descriptors. Each op that loads or stores via TMA brings its own host-created atom.

## 6. Separability for embedding as a phase inside a persistent cooperative megakernel

### Takeaway
quack is **partially separable**:
- Producer, consumer and epilogue *building blocks* are clean `@cute.jit` methods that take and return pipeline states: `load_tma`, `mma`, `mma_rs_interleaved`, `epilogue`, `epilogue_split_k`, the partition helpers and `make_*_pipeline`. The scheduler is pluggable through `get_scheduler_class`/`get_scheduler_arguments`.
- The *kernel shell* (`GemmSm90.kernel`, about 620 lines at `gemm_sm90.py:873-1497`) owns everything a megakernel must own: `SmemAllocator`, mbarrier init, a CTA-wide `bar.sync` via `pipeline_init_wait`, `setmaxnreg`, PDL, host-created TMA atoms passed as kernel parameters, fixed named-barrier IDs 1–8, and per-tile glue written inline.

An FA4-style shell replacement for SM90/SM120 is feasible. It means re-implementing the ~600-line `kernel()` body around quack's methods, roughly the same scale as MegaBake's current fork. SM100's warp-role layout does not match the megakernel's 2+1 warpgroup phase.

### Cited Findings (verified in code)
- **Host/device split**:
  - `GemmSm90.__call__` is `@cute.jit` (`gemm_sm90.py:511`). It builds TMA atoms with `cpasync.make_tiled_tma_atom` (via `make_tma_load_atoms_and_tensors`/`_make_tma_atoms_and_tensors`, `gemm_base.py:1084-1330`; SF atoms at `gemm_sm90.py:734-746`).
  - It computes scheduler params and the grid from `TileSchedulerCls.get_grid_shape` (`gemm_sm90.py:773-780`), defines a `@cute.struct SharedStorage` with sD, sC, epi, sA, sB, sAuxA, sSFA and sSFB (`gemm_sm90.py:789-826`), and then calls `self.kernel(...).launch(grid, block=[threads_per_cta], cluster, stream, min_blocks_per_mp=occupancy, use_pdl)` (`gemm_sm90.py:829-869`).
  - `kernel` is `@cute.kernel` (`gemm_sm90.py:873`). It takes `tiled_mma`, the TMA atoms and tensors, the smem layouts, `epilogue_params`, `varlen_params`, `tile_sched_params` and `TileSchedulerCls` (`gemm_sm90.py:874-903`).
- **Shared memory**: allocated inside the kernel. `smem = cutlass.utils.SmemAllocator(); storage = smem.allocate(self.shared_storage)` (`gemm_sm90.py:954-955`; SM100 `gemm_sm100.py:1172-1173`; SM120 `gemm_sm120.py:820-821`). The scheduler's mailbox is a separate `smem.allocate_tensor(Int32, (4, sched_stage), partition=SmemPartition.RESERVED)` (`gemm_sm90.py:978-984`). Stage counts are sized against the full device smem (`gemm_sm90.py:288`), and buffers are 1024-B aligned (`buffer_align_bytes = 1024`, `gemm_sm90.py:357`).
- **Barrier init and CTA-wide sync**: `pipeline_init_arrive(...)` (`gemm_sm90.py:986`) and `pipeline_init_wait(...)` (`gemm_sm90.py:1030`). In CUTLASS DSL 4.8.0, `pipeline_init_wait` runs `agent_sync(Agent.ThreadBlock)` (a CTA-wide barrier) when the cluster size is 1, and `cluster_wait` otherwise (`nvidia_cutlass_dsl/dsl_packages/cutlass/pipeline/helpers.py:1173-1188`, local install). All pipelines are created with `defer_sync=True` and fresh state: `make_ab_pipeline` (`gemm_base.py:1196-1247`), `make_epi_pipeline` (1249-1276), `make_epi_store_pipeline` (1278-1283), `make_sched_pipeline` (`gemm_sm90.py:1935-1971`). Pipeline states start at zero (`make_pipeline_state(..., self.ab_stage)`, `gemm_sm90.py:1055-1057, 1225-1232`).
- **setmaxnreg**: the producer warpgroup calls `setmaxregister_decrease(self.num_regs_load)` (`gemm_sm90.py:1033`) and the MMA warpgroups call `setmaxregister_increase(self.num_regs_mma)` (`gemm_sm90.py:1181`). Budgets are (40, 232), (24, 240) when `regs_per_thread >= 208`, or (32, 160) with 3 MMA warpgroups (`gemm_sm90.py:306-325`). SM100 uses `num_regs_other=120` and `num_regs_epi=256` (`gemm_sm100.py:329-330`) with per-role decrease/increase (`gemm_sm100.py:1292-1860`). A comment notes the epilogue's register split relies on "setmaxnreg cap" (`gemm_sm90.py:1855`).
- **Named barriers**: the fixed enum `NamedBarrierGemm` with Epilogue=1, EpilogueLoad=2, MmaWG0=3, MmaWG1=4, EpiWG0=5, EpiWG1=6, TmemPtr=7, ClcThrottle=8. The code comment says "starts from 1 as barrier 0 is reserved for sync_threads()" (`gemm_base.py:34-46`). The epilogue barrier covers `num_epi_warps*32` threads (`gemm_sm90.py:290-293`). Pingpong uses MmaWG/EpiWG + warp_group_idx (`gemm_sm90.py:1919-1933`).
- **PDL**: `use_pdl=True` by default. The producer runs `griddepcontrol WAIT` and the MMA warpgroups run `LAUNCH_DEPENDENTS` at the end (`gemm_sm90.py:1039-1040, 1491-1492`; SM100 `gemm_sm100.py:1290, 1849`). It can be turned off with `use_pdl=False`.
- **TMA descriptors**: created on the host and passed as kernel parameters; the producer warp prefetches them (`gemm_sm90.py:948-951`).
  - Per-tile copies are closures from `copy_utils.tma_get_block_copy_fn(atom, src, dst, tma_multicast, **kwargs)`, which forwards extra kwargs to the underlying copy (`copy_utils.py:1223-1262`).
  - quack ships a device-side descriptor updater, `TensorMapManagerSm90` (`tensormap_manager.py:13-106`, with `update_tensormap` and `update_tensormap_shape` via `tensormap.replace` and `cp_fence_tma_desc_release`), but **no GEMM class uses it in 0.6.5** (grep shows references only inside that file).
- **Warp roles (SM90 cooperative)**:
  - MMA warpgroups are warps 0..7. The producer warpgroup is warps 8..11. `ab_load_warp_id = mma_warp_groups*4` (`gemm_sm90.py:295`). Only warp 8 issues TMA loads, and it is also the "scheduler warp" (`gemm_sm90.py:1035-1052`); warps 9–11 just set registers and exit the branch.
  - C/aux epilogue loads and TMA stores are issued inline by MMA warp 0 (`is_tma_warp`, `gemm_sm90.py:1182-1185`; `gemm_base.py:349-361`).
  - This is the same 2+1 warpgroup structure as MegaBake's GEMM phase.
- **Mainloop (consumer)**: `GemmSm90.mma(ab_pipeline, ab_read_state, mma_fn, acc, acc_slow, k_tile_cnt, warp_group_idx) -> ab_read_state` (`gemm_sm90.py:1611-1676`). It contains `consumer_try_wait` peeking, one MMA in flight (`k_pipe_mmas = 1`), `warpgroup.wait_group`, and `consumer_release`. `mma_fn` is `partial(quack_sm90_utils.gemm_w_idx, tiled_mma, acc, tCrA, tCrB)` (`gemm_sm90.py:1206`), and the fragments come from `quack_sm90_utils.partition_fragment_ABC(thr_mma, tile, sA, sB)` (`gemm_sm90.py:1194`).
- **Mainloop (producer)**: `GemmTmaBase.load_tma(pipeline, producer_state, copy_fns, k_tile_cnt, k_tile_start=0) -> producer_state` (`gemm_base.py:1009-1037`), with `producer_try_acquire` peeking and per-stage TMA on `tma_bar_ptr`. The caller builds gA/gB with `cute.local_tile` inline in `kernel()` (`gemm_sm90.py:1077-1124`).
- **Per-tile epilogue glue is also inline in `kernel()`** (`gemm_sm90.py:1336-1440`): `epilog_gmem_copy_and_partition` for D/C, `epilog_smem_store_and_partition`, `epi_retile_acc`, `epilog_smem_load_and_partition`, `epi_visit_acc`, then `partial(self.epilogue, ...)` wrapped by `epilogue_split_k(...)`. The epilogue reads `tile_scheduler.num_tiles_executed` to rotate its smem store buffers (`gemm_base.py:317`).
- **Scheduler interface** that a replacement must implement. The device-side contract is whatever `kernel()` calls (`gemm_sm90.py:1025-1029, 1051-1166, 1233-1487`; `tile_scheduler.py:351-1010`):
  - `create(params, sched_smem, sched_pipeline)` (bound via `partial`)
  - `initial_work_tile_info()`
  - `get_current_work()` → `WorkTileInfo(tile_idx=(m, n, split_idx, l), is_valid_tile)`
  - `advance_to_next_work(is_scheduler_warp=..., advance_count=...)`
  - `get_split_k_tile_range(k_tile_total, split_idx)`
  - `get_combined_batch_idx(l, split)`
  - the `num_tiles_executed` attribute
  - `write_work_tile_to_smem(...)` (pingpong only)
  - `producer_tail()`
  - host side: `to_underlying_arguments(args)` and `get_grid_shape(params, max_active_clusters)`

  The GEMM exposes `get_scheduler_class` and `get_scheduler_arguments` with the docstring "Override in subclasses for custom schedulers" (`gemm_base.py:759-790`). In STATIC/DYNAMIC modes the load warp broadcasts each tile through a 4×Int32 smem mailbox guarded by `sched_pipeline`. In `NONE` mode the work index is `blockIdx` (`tile_scheduler.py:405-417, 670-701`).
- **Split-K device state**: SERIAL/PARALLEL read `params.split_k_semaphore` and `params.split_k_workspace` from epilogue params (`gemm_base.py:682-705`). Those are host-allocated gmem buffers (`gemm.py:292-327`).
- SM100 shell specifics: the TMEM allocator with a `TmemPtr` named barrier (`gemm_sm100.py:1194-1202`), an accumulator pipeline MMA→epilogue (`make_acc_pipeline`, `gemm_sm100.py:2560`), a CLC scheduler with multicast try_cancel and a throttle barrier, and 2-CTA MMA. Its warp-role layout is in `gemm_sm100.py:316-343`.

### What an FA4-style "kernel shell replacement" for `GemmSm90` (and `GemmSm120`) would require — concrete list
1. **Subclass** `GemmDefaultSm90` (or an epilogue-mixin class + `GemmSm90`). Keep `__init__` legality checks, `_setup_tiled_mma` (`gemm_sm90.py:367`), `_setup_attributes` (`:427`), `_make_smem_layouts` (`:2130`), `_compute_tile_shape_or_override` (`:2089`), and the methods `mma` (`:1611`), `mma_rs_interleaved` (`:1698`), `canonical_a_load` (`:1499`), `load_tma` (`gemm_base.py:1009`), `epilogue` (`gemm_base.py:250`), `epilogue_split_k` (`gemm_base.py:642`), `split_k_partial_commit` (`gemm_base.py:516`), `epilog_*_and_partition` (`gemm_sm90.py:1865-1917`, `gemm_base.py:1164`) and the `epi_*` hooks.
2. **Override `_compute_stages` inputs**: set `self.smem_capacity` (`gemm_sm90.py:288`) to the megakernel's borrowed budget. Alternatively, pin `ab_stage` to MegaBake's ring depth, because the megakernel's producer ring is shared across phases.
3. **Replace `__call__`** (`gemm_sm90.py:511-870`) with a "prepare" step that builds the smem layouts, `SharedStorage` and epilogue params without launching. TMA atoms are still needed for their layouts, but the descriptors themselves must become device-written per-layer tensormaps. MegaBake already does this (`bodies/cuda/sm90/gemm.py:54-133`, `table_descriptors`/`build_table_descriptors`). Thread the descriptor pointers through the `copy_fn` kwargs (`copy_utils.py:1223-1262` forwards `**kwargs` to the copy) — *inference: assumes the underlying `cute.copy` TMA path accepts `tma_desc_ptr`, as CuTe DSL TMA copies do; not verified in this code path*.
4. **Rewrite `kernel()`** (`gemm_sm90.py:873-1497`) as a device-side phase function. Specifically:
   - (a) Take `storage` from a caller smem pointer instead of `SmemAllocator()` (`:954-955`), and the scheduler mailbox likewise (`:978-984`).
   - (b) Do not call `make_ab_pipeline`/`pipeline_init_arrive`/`pipeline_init_wait` (`:957-1030`). Receive the megakernel's already-initialized ring pipeline plus the producer and consumer `PipelineState`s, and return the advanced states. `load_tma`/`mma` already have that signature.
   - (c) Remove `setmaxregister_decrease/increase` (`:1033, :1181`) and `griddepcontrol` (`:1039-1040, :1491-1492`, or pass `use_pdl=False`).
   - (d) Keep the inline per-tile glue (gA/gB `local_tile`, `get_split_k_tile_range`, epilogue partition setup) but drive it from MegaBake's work items.
   - (e) Remap `NamedBarrierGemm` IDs 1–8 (`gemm_base.py:34-46`) and `self.epilogue_barrier` (`gemm_sm90.py:290-293`) to IDs the megakernel reserves.
   - (f) Keep the TMA-store tail `epi_store_pipeline.producer_tail()` (`:1495-1497`) per phase, or replace it with a lighter bulk-group wait.
5. **Provide a scheduler class** implementing the interface above, mapping MegaBake work items (block, block+workers, …) to `(m, n, split, l)` tiles. Return it from `get_scheduler_class` (`gemm_base.py:759`). Each warp can compute work arithmetically, as `PersistenceMode.STATIC`'s `_fetch_next_work_idx` does (`tile_scheduler.py:895-897`), which removes the sched smem mailbox and `sched_pipeline`. That requires editing the kernel body, because the stock kernel builds `sched_pipeline` whenever `is_persistent` (`gemm_sm90.py:966-984`). `num_tiles_executed` must still advance, since the epilogue's buffer rotation uses it (`gemm_base.py:317`).
6. **Epilogue smem**: `sD`/`sC`/`epi` sub-structs and their stage counts come out of the same borrowed budget. Each extra epilogue op's TMA atoms (`epi_get_tma_atoms`, `gemm_base.py:946`) also need device-written descriptors.
7. **Split-K**: pass semaphore and workspace gmem pointers in epilogue params, as `gemm.py:292-327` sizes them. SERIAL mode self-resets, so the buffers can be persistent megakernel allocations.

### Inferences
- The amount of glue to rewrite (~600 lines of `kernel()`) is close to what MegaBake already maintains in its CUTLASS fork (`cutlass_gemm.py` is 3,118 lines vs the 1,616-line upstream example). quack does not remove the shell work, but it offers a better-factored, better-tested mainloop and a far richer epilogue to call into, plus split-K finalize logic that matches MegaBake's needs.
- Removing `setmaxnreg` matters more for quack than for FA4's forward pass. quack's default budgets assume 232–240 registers per MMA thread (`gemm_sm90.py:313-325`). Without reallocation, a 384-thread CTA gets at most about 170 registers per thread (65,536/384). For decode swapAB tiles (128×16..64, so 8–32 fp32 accumulator registers per thread) this is harmless. Large tiles like 128×256 (128 accumulator registers per thread plus epilogue) would likely spill.
- Coupling risk: the shell rewrite depends on quack-internal method signatures and the `epilogue(...)` keyword list (`gemm_base.py:251-276`), which change between 0.x releases (section 1). Vendoring a pinned snapshot is safer than a live dependency. Apache-2.0 allows vendoring with attribution and NOTICE.
- SM100: `GemmSm100.kernel` is built around TMEM allocation, an accumulator pipeline, a single MMA warp and CLC. Embedding it means the megakernel phase must adopt SM100's warp roles (4 epilogue warps + MMA warp + load warps), not 2 consumer warpgroups. This fits better if MegaBake's SM100 megakernel uses role-specialized warps rather than the SM90 2+1 shape.

### Gaps
- I did not prototype the shell replacement, so the claim that `tma_desc_ptr` can be threaded through `copy_fn` kwargs and the claim that `SharedStorage` can be constructed from a caller pointer are unverified.
- I did not check whether `VarlenManager` and `epi_*` ops assume `blockIdx`/grid-level facts beyond the scheduler.
- I did not examine the internals of SM120's kernel (`gemm_sm120.py:758-1557`) beyond confirming it mirrors SM90's shell (SmemAllocator `:820`, `pipeline_init_*` `:873/:922`, setmaxnreg `:925/:1110`, PDL `:934/:1552`).

## 7. Comparison with the CUTLASS `dense_gemm_persistent.py` example MegaBake forked

### Takeaway
The CUTLASS example is a compact single-class demonstration: about 1.6k lines, a static persistent scheduler, a plain accumulator→D TMA-store epilogue, and no split-K or swapAB. quack's SM90 GEMM is a production library built on the same lineage. It adds pingpong, three persistence modes, three split-K modes, swapAB, varlen/gather, an fp8 slow-accumulate path, RS/W4 mainloops, PDL, an extensive epilogue framework, legality checks and autotuning, spread across about 8k lines of GEMM core plus about 7.7k lines of epilogue code. MegaBake's fork has independently added swapAB, split-K, device tensormaps, a cross-phase smem ring and table launches that quack lacks.

### Cited Findings
- Upstream example (MegaBake's vendored copy `bodies/cuda/sm90/cutlass_upstream/dense_gemm_persistent.py`, 1,616 lines, from CUTLASS revision `0b55a2f6...` per `cutlass_gemm.py:4-7`):
  - One class `HopperWgmmaGemmPersistentKernel` with `__call__`, `kernel`, `_compute_stages`, `_make_smem_layouts`, `_compute_grid` and validity checks.
  - `utils.StaticPersistentTileScheduler` with swizzle size and raster-along-M options (lines 210-1190).
  - `SmemAllocator` in the kernel (line 609), `setmaxregister_decrease/increase` (723, 783), and one `epilog_sync_barrier` (324).
  - BSD-3-Clause (`cutlass_gemm.py:1-2`).
- MegaBake fork (`bodies/cuda/sm90/cutlass_gemm.py`, 3,118 lines) adds `run_table`/`preload_table`/`produce_table` and a cross-phase ring (`ring_init`, `_ring_wait`, `_ring_release`, `_ring_advance`), split reduction (`_reduce_splits`, `_reduce_spread`), paired (gate/up) tile stores, fold epilogues and NamedBarrier IDs 1/2 (`cutlass_gemm.py:426-436, 759-1104, 2047-2671`). `gemm.py` (1,074 lines) adds swapAB launch options ("Mirage's linear_swapAB_hopper", token tile 16/32/64), `split_k_count`, timed `plan_splits`, and device tensormap tables (`gemm.py:54-133, 404-800`).
- quack SM90 feature set (verified above): cooperative and pingpong; STATIC/DYNAMIC persistence (CLC on SM100); SERIAL/PARALLEL/SEPARATE split-K; host swapAB; varlen-M/K and gather_A (cp.async or TMA gather4 on SM100); fp8 slow accumulation; RS mainloop with operand transforms (W4); PDL; composable epilogue with TMA C/aux loads and multiple TMA outputs; `pipeline_checks` arrive-count validation at construction (`gemm_sm90.py:80-82`; `gemm_base.py:1202-1239`); autotuner plus nvMMH.
- Code size (local `wc -l`): gemm_sm90.py 2,277; gemm_base.py 1,326; gemm_sm100.py 3,282; gemm_sm120.py 1,818; tile_scheduler.py 1,541; pipeline.py 811; copy_utils.py 1,840; epilogue/*.py about 7,700 (ops.py alone 3,088); gemm_interface.py 3,633.
- Structural similarity: quack's SM90 kernel uses the same `_compute_stages`/`_make_smem_layouts`/`_compute_tile_shape_or_override` naming as the CUTLASS example (`gemm_sm90.py:1973, 2089, 2130`) and the same producer/consumer warpgroup split with setmaxnreg. The SonicMoE blog describes QuACK as drawing "heavily from CUTLASS" and adopting its "layered programming model" — [SonicMoE blog](https://tridao.me/blog/2026/sonicmoe-blackwell/).

### Inferences
- Moving MegaBake's SM90 GEMM phase onto quack would replace the hand-forked mainloop and epilogue with quack's better-maintained `mma`/`load_tma`/`epilogue` methods. It would gain fused bias/residual/SwiGLU epilogues in both orientations and deterministic serial split-K. MegaBake would still own the shell (ring, device tensormaps, work-item scheduler, smem budget) and the decode-specific config selection, which quack does not provide.
- quack would not remove the need for per-shape tuning decisions. Its untuned defaults target large training GEMMs, and its tuned path benchmarks per shape at runtime, which does not fit an ahead-of-time compiled megakernel. MegaBake would use quack's kernel classes with explicit configs from its own planner.
- For SM100, quack is the more complete CuTe DSL reference (2-CTA MMA, CLC, TMEM, block-scaled formats). Its warp-role layout differs from the SM90 2+1 phase shape, though, so adopting it means designing the SM100 megakernel phase around quack's roles, not dropping the kernel into the existing phase contract.
- For SM120 (RTX 50), quack is the only one of these sources I found with a maintained CuTe DSL warp-MMA GEMM plus block-scaled support. Because it reuses the SM90 shell, the same shell-replacement recipe would apply.

### Gaps
- I did not compare the current upstream CUTLASS example as of Dec 2026, which may have gained features since the vendored revision.
- I ran no head-to-head performance comparison between quack's SM90 kernel and MegaBake's fork on decode shapes.
