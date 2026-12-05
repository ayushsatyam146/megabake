# Ecosystem CuTe DSL / vendorable GEMM kernel collections (FlashInfer, vLLM, SGLang, TensorRT-LLM, PyTorch Inductor, DeepGEMM, others) as of 2026-12-04

Method note: repository facts below were verified on 2026-12-04 against the `main` branches through the GitHub REST API (`/repos/...`, `/git/trees/main?recursive=1`) and raw file downloads. Facts about PyTorch Inductor were read from the locally installed PyTorch 2.14.1+cu130 (`/workspace/megabake/.venv/lib64/python3.13/site-packages/torch/`). "Verified in source" means I read the file. Anything taken from a README, docstring, or third-party page is marked as a claim. Repo and file URLs point to `main` as of this date. Locally installed: nvidia-cutlass-dsl 4.8.0, quack-kernels 0.6.5.

## Q1. FlashInfer (flashinfer-ai/flashinfer): which CuTe DSL GEMM/GEMV kernels does it ship, how are configs chosen, and can they be reused?

### Takeaway
FlashInfer is the largest library of CuTe DSL GEMMs outside CUTLASS. Its `flashinfer/gemm/kernels/` tree has standalone CuTe DSL kernels built for low-M decode: BF16 "direct" register-prefetch GEMV-like kernels, warp split-K, cluster split-K with swap-AB, low-latency blockscaled NVFP4 GEMMs, and W8A16 FP8 on SM90 and SM100. A TensorRT-LLM-derived AutoTuner and hand-written crossover heuristics choose among them. The code is Apache-2.0 or BSD-3, but each kernel is a complete host-launched `@cute.kernel` class with its own warp roles, so it is good material to vendor and adapt, not a device-callable phase API. Its BF16 low-M path is Blackwell-only and limited to M ≤ 32.

### Cited Findings
- **License and activity:** the repo is Apache-2.0, last pushed 2026-12-04, and the latest release is v0.7.6.post1 (published 2026-12-04T01:34Z). — [GitHub API repo metadata](https://github.com/flashinfer-ai/flashinfer); [releases](https://github.com/flashinfer-ai/flashinfer/releases)
- **Dependencies:** `pyproject.toml` extras need `nvidia-cutlass-dsl>=4.8.0` (cu12) or `nvidia-cutlass-dsl[cu13]>=4.8.0` (cu13, b12x, sm107). — [pyproject.toml](https://github.com/flashinfer-ai/flashinfer/blob/main/pyproject.toml)
- **CuTe DSL GEMM kernel files (verified in tree):**
  - BF16: `flashinfer/gemm/kernels/dense_bf16_gemm_direct.py`, `dense_bf16_gemm_warp_splitk.py`, `dense_bf16_gemm_sm100_splitk.py`.
  - Blockscaled: `dense_blockscaled_gemm_sm100.py`, `dense_blockscaled_gemm_sm100_splitk.py`, `dense_blockscaled_gemm_sm103.py`, `dense_blockscaled_gemm_sm107.py`, `dense_blockscaled_gemm_sm120_b12x.py`.
  - Other dense: `dense_mxfp8_gemm_warp_splitk.py`, `dense_tf32_gemm_sm100_splitk.py`.
  - Grouped and batched: `grouped_gemm_contiguous_blackwell.py`, `grouped_gemm_masked_blackwell.py` / `_rubin.py`, `bmm_fp8_blackwell.py`, `blockwise_gemm_blackwell.py`.
  - `kernels/cute_dsl/`: `low_latency_blockscaled_gemm.py`, `w8a16_fp8_gemm_sm90.py`, `w8a16_fp8_gemm_sm100.py`, `w8a16_fp8_splitk_reduce.py`, `dense_gemm_bf16_fp4_sm100.py` / `_sm12x.py`, `gemv_bf16_fp4_sm12x.py`, `gather_gemv_bf16_fp4_sm12x.py`.
  - Also `sm12x_cute/` (SM120 blockscaled dispatch) and `native_bf16_fp4/`.
  - Outside `gemm/kernels`: `flashinfer/cute_dsl/blockscaled_gemm.py`, `flashinfer/fused_moe/cute_dsl/` (93 files), `flashinfer/experimental/b12x/gemm` (60 files, SM120), and `flashinfer/prims_ts/gemm` (fp8/fp4 linear, linear+SwiGLU, QKV+qknorm+rope).
  - Source: [flashinfer/gemm/kernels](https://github.com/flashinfer-ai/flashinfer/tree/main/flashinfer/gemm/kernels)
- **Direct BF16 kernel** (verified in source): "Register-prefetch BF16 GEMM for low-M, long-K decode shapes. The kernel keeps a complete output dot product inside one CTA and reuses each prefetched B value across several public-M rows." It is Apache-2.0, carrying both vLLM-contributor and NVIDIA 2026 copyright lines. This means vLLM's skinny-GEMM work was upstreamed into FlashInfer. — [dense_bf16_gemm_direct.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/dense_bf16_gemm_direct.py)
- **Direct-kernel heuristics** (verified in source):
  - `is_direct_bf16_gemm_candidate_sm100(m, n)` returns `m <= 3 or m * n <= 4096`. It was derived from "a cold-L2 CUPTI sweep on B200 and B300 (M in {1..32}, N = 128..8192, K = 768..40960)".
  - `prefer_direct_bf16_gemm_sm100(m, n, k)` returns `m * n <= 2048 or (m == 1 and n <= 8192 and 5120 <= k <= 16384)`.
  - `_MAX_M = 32` in all three BF16 low-M kernels.
  - Source: [dense_bf16_gemm_direct.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/dense_bf16_gemm_direct.py)
- **Cluster split-K kernel** (verified): "Blackwell low-M BF16/FP16 GEMM with an in-kernel cluster split-K reduction. Each cluster rank accumulates an exact K slice in FP32. Peers publish partials to rank 0 through DSMEM; rank 0 reduces, casts, and stores once. The public A[M,K] @ B[K,N] problem is swapped internally (kernel-M carries public N)." That is swap-AB plus DSMEM split-K. The tactic is `SplitKTactic(mma_m, mma_n, split_k, ab_stages)`, and it uses tcgen05 (SM100 family). — [dense_bf16_gemm_sm100_splitk.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py)
- **Warp split-K kernel** (verified): "cp.async-pipelined BF16 GEMM whose four compute warps hold split-K partials". The tactic is `WarpSplitKTactic(output_tile, token_tile, k_tile, stages, b_loader_warps)`. It includes "Lamport peer store" helpers that fuse the store into an all-reduce across peers. — [dense_bf16_gemm_warp_splitk.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/dense_bf16_gemm_warp_splitk.py)
- **`mm_bf16` API** (verified docstring in `gemm_base.py`):
  - The backends are `cudnn` (the default), `cutlass`, `tgv`, `cublaslt`, `tinygemm`, `cutile`, `cute-dsl`, `cake`, and `auto`.
  - `"cute-dsl"` "uses standalone Blackwell low-M kernels (direct, cluster Split-K and warp Split-K) and supports M <= 32 only". It requires K to be a multiple of 128.
  - Without autotuning, the direct kernel runs where its heuristic applies. Otherwise warp split-K runs when eligible (N%16==0, K%128==0, ≤64 K tiles, CuTe DSL ≥ 4.7), and cluster split-K runs in the remaining cases.
  - With autotuning, one call profiles every M ≤ 32 bucket. PDL is supported.
  - Source: [gemm_base.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/gemm_base.py)
- **Low-latency blockscaled GEMM** (verified docstring):
  - It is BSD-3, NVIDIA 2026. It runs TMA loads and block-scaled MMA in TMEM, with a non-TMA-store epilogue and optional bias.
  - It uses a "1x1 M/N cluster with optional cluster split-K" and supports PDL. The default config is CTA_M=128, CTA_N=8, CTA_K=256, 8 DMA stages, NVFP4 inputs → BF16 output.
  - Warp roles (384 threads, 12 warps): warp 0 DMA_A, warp 1 DMA_B, warp 2 MMA, warps 3-6 SFB staging, warp 7 unused, warps 8-11 epilogue.
  - Source: [low_latency_blockscaled_gemm.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/cute_dsl/low_latency_blockscaled_gemm.py)
- **SM90 W8A16 FP8 kernel** (verified docstring): it is a "Persistent, warp-specialized" Hopper kernel with "a producer warpgroup whose warp 0 TMA-loads the fp8 weight tile and the 16-bit activation tile … and two consumer warpgroups".
  - Two schedules: on a (128, A) tile the consumers cooperate (CUTLASS's cooperative schedule); on a (64, A) tile they alternate (ping-pong).
  - The weight is operand A, so the kernel is swap-AB. Dequantization happens in the mainloop, the epilogue applies scale and bias, and output goes out via TMA store.
  - Source: [w8a16_fp8_gemm_sm90.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/cute_dsl/w8a16_fp8_gemm_sm90.py)
- **Persistent blockscaled kernel** (verified): `dense_blockscaled_gemm_sm100.py` (BSD-3, NVIDIA 2025) defines `Sm100BlockScaledPersistentDenseGemmKernel` and uses `griddepcontrol` (PDL). It derives from the CUTLASS example lineage. — [dense_blockscaled_gemm_sm100.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/dense_blockscaled_gemm_sm100.py)
- **Autotuner** (verified): `flashinfer/autotuner/autotuner.py` contains a class docstring "AutoTuner for optimizing TensorRT-LLM operations", so it is TRT-LLM's AutoTuner design ported over. Tuned configs ship in `flashinfer/tuning_configs/` (e.g. `v0_1_trtllm_fused_moe_NVIDIA_B200.py`).
  - Precompile workers compile CuTe DSL tactics into a disk cache in parallel: "compile one kernel per tactic, so the first autotune of a shape spends most of its time in cute.compile".
  - Sources: [autotuner.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/autotuner/autotuner.py); [gemm_bf16_cute_dsl_precompile.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/gemm_bf16_cute_dsl_precompile.py)
- **Relation to quack:** the only quack-named file in the tree is `flashinfer/cute_dsl/sparse/sm100_blk64/quack_compat.py`. FlashInfer's GEMMs do not wrap quack; they descend from CUTLASS example kernels and from its own and vLLM's kernels. — [repo tree](https://github.com/flashinfer-ai/flashinfer/tree/main/flashinfer/cute_dsl)
- **Licensing is mixed per file:** Apache-2.0 for FlashInfer and vLLM-derived files, BSD-3-Clause for NVIDIA-contributed files. All are permissive. — file headers cited above

### Inferences
- For MegaBake's decode regime, the three BF16 low-M kernels plus their measured crossover rules are the most directly relevant design reference: direct for tiny M·N, warp split-K, and cluster split-K with swap-AB.
  - The tuning data comes from B200/B300 sweeps and is SM100-only.
  - There is no Hopper BF16 equivalent; the SM90 CuTe DSL kernel in this family is only W8A16.
- None of the kernels match MegaBake's phase model: an external TMA producer warpgroup, borrowed smem, and megakernel-assigned work items. Each kernel owns its own warp-role layout, TMEM allocation, and grid or cluster shape.
  - The SM90 W8A16 kernel's layout (1 producer warpgroup + 2 consumer warpgroups, cooperative or ping-pong) is the closest structural match to MegaBake.
  - Cluster split-K through DSMEM needs thread-block clusters, which a cooperative persistent megakernel may not launch with.
- The FlashInfer API surface (`mm_bf16(..., backend=...)`) is stable at the PyTorch-op level. Kernel modules under `gemm/kernels` are internal and change fast: file names change and new backends ("cake", "cutile", "b12x") keep appearing. Pinning a commit and vendoring is safer than importing internals.

### Gaps
- I did not read the full `autotune_tactics()` lists or measure performance, and found no published FlashInfer benchmark of these kernels against cuBLAS for M = 1..64 on H100/H200.
- I did not confirm whether `dense_blockscaled_gemm_sm103.py` differs materially from the SM100 version.
- SM120 b12x GEMMs (60 files) were not inspected in detail.

## Q2. vLLM (vllm-project/vllm): which CuTe DSL GEMM kernels are in-tree, and how does it choose kernels for decode shapes?

### Takeaway
vLLM has a small in-tree CuTe DSL linear-kernel package (`vllm/model_executor/kernels/linear/cute_dsl/`): a shape-dynamic "skinny GEMM" (GEMV-style, M ≤ ~8), low-latency BF16 router/dot-product GEMMs, split-K, and a GEMM+reduce-scatter/all-reduce. Selection uses hard-coded per-GPU, per-(N,K), per-token-count plan tables kept only where they beat cuBLAS under CUDA-graph replay, with `F.linear` as the fallback. Quantized and other paths delegate to FlashInfer, DeepGEMM, CUTLASS, b12x, Marlin and others. Many model-specific CuTe DSL decode kernels sit under `vllm/models/*/nvidia/specialized_decode/cutedsl/`.

### Cited Findings
- **License and activity:** Apache-2.0, last pushed 2026-12-04, latest release v0.34.0 (2026-11-16). — [GitHub API](https://github.com/vllm-project/vllm); [releases](https://github.com/vllm-project/vllm/releases)
- **In-tree CuTe DSL linear kernels** (verified tree): `_ll_bf16_dotprod.py`, `_ll_bf16_splitk.py`, `_ll_fp32w_dotprod.py`, `_ll_router_common.py`, `_skinny_gemm.py`, `gemm_rs_ar.py`, `ll_bf16.py`, `ll_fp32w.py`, `skinny_gemm.py`, `skinny_gemm_plans.py`. — [vllm/model_executor/kernels/linear/cute_dsl](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/kernels/linear/cute_dsl)
- **`CuteSkinnyGemm`** (verified source): "Shape-dynamic low-latency GEMM for small token counts. Computes C[M,N] = A[M,K] @ B[N,K].T + residual with BF16 or FP16 inputs, FP32 accumulators … N and K are runtime values unless the configuration specializes K at compile time. The tiny M dimension is fully unrolled." It also has an optional residual-add epilogue and PDL. — [_skinny_gemm.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/cute_dsl/_skinny_gemm.py)
- **Skinny-GEMM config** (verified source): `SkinnyGemmConfig(num_rows, block_size, outputs_per_block, k_unroll, vector_width, static_k)`.
  - `_config(m, n, k)` is a hand-written rule set, for example block 224 for m==1 with k ≥ 7168.
  - `skinny_gemm.py` imports `quack.compile_utils.make_fake_tensor`, so it depends on quack for compile helpers.
  - Source: [skinny_gemm.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py)
- **Plan tables** (verified source): "Plans are keyed by device capability, local (N, K) weight shape and token count … other token counts use F.linear. Entries are kept only where the skinny GEMM beats cuBLAS by more than 5% under CUDA graph replay."
  - `SM121_SKINNY_GEMM_PLANS` and `SM100_SKINNY_GEMM_PLANS` (B200/B300) cover token counts 1/2/4/8 for Qwen3 / Qwen3.5/3.6 / MLA / LM-head shapes.
  - SM100 entries are claimed to beat cuBLAS by ≥10% on B200.
  - Source: [skinny_gemm_plans.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py)
- **Low-latency BF16 GEMM** (verified source): `ll_bf16.py` uses default configs `_DEFAULT_DOTPROD_MAX_M = 4` and `_DEFAULT_SPLITK_CONFIG = (6, 4)` for "router shapes". — [ll_bf16.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/cute_dsl/ll_bf16.py)
- **Quantized-GEMM backends** (verified tree): per-format kernel directories (`mxfp4/`, `mxfp8/`, `nvfp4/`, `scaled_mm/`) have backends `flashinfer.py`, `b12x.py`, `deep_gemm.py`, `cutlass.py`, `marlin.py`, `humming.py`, `aiter.py`, and so on. For these formats vLLM consumes FlashInfer, DeepGEMM, and the b12x (SM120) CuTe DSL kernels instead of shipping its own. — [vllm/model_executor/kernels/linear](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/kernels/linear)
- **Model-specific CuTe DSL decode kernels** (verified tree): `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/gemm/{decode,projection,splitk,warp_splitk,ws_gemm}.py`, plus folders for muse_spark, glm5next, deepseek_v41 and qwen4_exp. — [vllm/models](https://github.com/vllm-project/vllm/tree/main/vllm/models)
- **Shared lineage with FlashInfer:** FlashInfer's `dense_bf16_gemm_direct.py` carries "Copyright contributors to the vLLM project", so the direct kernel moved between the projects. — [dense_bf16_gemm_direct.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/dense_bf16_gemm_direct.py)

### Inferences
- vLLM's skinny GEMM is a CUDA-core or small-MMA dot-product kernel with no TMA/WGMMA producer-consumer split. It could be adapted into a megakernel phase more easily than a warp-specialized GEMM, because it has no warp roles: it runs on "a CTA of N threads, M rows unrolled".
- It does not use 2 consumer warpgroups plus a TMA producer.
- Its selection approach is a measured plan table per (GPU, N, K, M), which is the same hand-tuning MegaBake wants to stop doing. It is evidence that production engines still do this for decode.

### Gaps
- I did not read `_ll_bf16_splitk.py` or `gemm_rs_ar.py` in detail.
- I could not confirm from source whether vLLM enables the skinny GEMM on SM90 (the plan tables found were for SM100 and SM121).
- I did not check vLLM's release notes for the date these kernels landed.

## Q3. SGLang (sgl-project/sglang): which CuTe DSL GEMM kernels does it have, and how are they selected?

### Takeaway
SGLang's `python/sglang/kernels/ops/gemm/` mixes CuTe DSL GEMMs (a TGV low-latency BF16 GEMM for SM10x, a copy of FlashInfer's warp split-K, a DSv3 fused-A GEMM, a dual GEMM, a router GEMV) with CUDA-JIT GEMVs (Hopper BF16 GEMV, FP8 block GEMV) and quack-based SM120 SwiGLU GEMM. Selection mostly uses per-(N, K, device) JSON config tables and hand-written rules. The kernels are application-embedded: Apache-2.0, with no stable library API.

### Cited Findings
- **License and activity:** Apache-2.0, last pushed 2026-12-04, latest release v0.5.23 (2026-11-02). — [GitHub API](https://github.com/sgl-project/sglang); [releases](https://github.com/sgl-project/sglang/releases)
- **GEMM files** (verified tree):
  - CuTe DSL: `cutedsl_bf16_gemm.py`, `cutedsl_dsv3_fused_a_gemm.py`, `cutedsl_dual_gemm.py`, `dense_bf16_gemm_sm100_splitk_epilogue.py`, `dense_bf16_gemm_warp_splitk.py`, `muse_spark_router_gemv_cutedsl.py`, `quack_swiglu_gemm.py`.
  - CUDA JIT: `hopper_bf16_gemv.py`, `hopper_bf16_tiny_gemv.py`, `hopper_fp8_block_gemv.py`, `sm12x_bf16_gemv.py`, `sm120_fp8_gemv.py`.
  - Many `configs/N=…,K=…,device_name=…,dtype=….json` tuning files.
  - Source: [python/sglang/kernels/ops/gemm](https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/ops/gemm)
- **`cutedsl_bf16_gemm.py`** (verified docstring):
  - "CuTe DSL TGV BF16 GEMM (low-latency SM10x GEMM)", copyright NVIDIA, FlashInfer team and SGLang Team 2026. It computes `out = x @ weight.T (+bias)`.
  - "the runner swaps A and B". With `use_2cta=False` it uses a 1x1 cluster and cta_n ∈ [8,256] step 8; with `use_2cta=True` a 2x1 cluster and cta_n ∈ [16,256] step 16.
  - Warp roles (8 warps): warp 0 DMA_A, warp 1 DMA_B with PDL wait, warp 2 tcgen05 MMA, warps 4-7 epilogue writing TMEM→RMEM→st.global.
  - Source: [cutedsl_bf16_gemm.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/cutedsl_bf16_gemm.py)
- **Warp split-K copy** (verified header): "Adapted from flashinfer-ai/flashinfer v0.7.0 (commit 4d75a33f19aa), flashinfer/gemm/kernels/dense_bf16_gemm_warp_splitk.py". SGLang vendors FlashInfer's kernel instead of depending on it. — [dense_bf16_gemm_warp_splitk.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/dense_bf16_gemm_warp_splitk.py)
- **Quack SwiGLU GEMM** (verified): "SM120 gate_up GEMM with SwiGLU fused into its epilogue (quack)". It imports `quack.epilogue.library.linear_act_mod`, pins "quack 0.6.4's SM120 tile widths", and guards against a SIGFPE on 0 rows in quack-kernels 0.6.5. — [quack_swiglu_gemm.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/quack_swiglu_gemm.py)
- **Hopper BF16 GEMV** (verified; CUDA JIT, not CuTe DSL): "Hopper single-token bf16 GEMV … Decode at bs=1 is a pure weight-streaming workload; cuBLAS leaves 5-15% DRAM bandwidth on the table … (measured on H200: 3.2-3.9 TB/s vs a 4.3 TB/s copy ceiling)."
  - One warp computes a few rows, the activation vector lives in smem, and weights stream with evict-first loads.
  - The config is chosen by a hand-written `_config(n)`, with `_MAX_K = 17408` and `_MAX_N = 65536`.
  - Source: [hopper_bf16_gemv.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/hopper_bf16_gemv.py)

### Inferences
- SGLang is a consumer and re-vendorer of FlashInfer and quack CuTe DSL kernels, not an upstream source. Every CuTe DSL GEMM it has is SM10x/SM12x. For Hopper decode it uses hand-written CUDA GEMVs, not CuTe DSL.
- Its H200 GEMV measurements (cuBLAS reaching 75-90% of copy bandwidth at bs=1) are a useful baseline target for MegaBake's M=1 phases.

### Gaps
- I did not read SGLang's dispatch logic (`srt/layers/...`) to see how these GEMM kernels are chosen at runtime per shape.
- I did not inspect `cutedsl_dsv3_fused_a_gemm.py` or `cutedsl_dual_gemm.py`.

## Q4. TensorRT-LLM (NVIDIA/TensorRT-LLM): which CuTe DSL GEMM kernels exist, under what license, and how reusable are they?

### Takeaway
TensorRT-LLM's CuTe DSL GEMMs now sit under `tensorrt_llm/_torch/kernels/blackwell/` and `.../rubin/`: a persistent dense GEMM forked from the CUTLASS example with split-K added, blockscaled persistent GEMM, GEMM+activation fusion, blockwise FP8, low-M warp-MMA GEMM, low-M FP8 MMA GEMM, router GEMM, MXFP8 argmax GEMV, GEMM+all-reduce+norm. The `_torch/cute_dsl_kernels/` directory now holds only MiniMax-M3 model kernels. Selection uses TRT-LLM's AutoTuner, which can optionally be guided by NVIDIA's nvMatmulHeuristics (nvMMH). The Python CuTe DSL files are Apache-2.0 or BSD-3. The repo-level LICENSE also covers some NVIDIA-proprietary binary directories, so per-file licensing has to be checked.

### Cited Findings
- **Activity:** latest release v1.3.0 (2026-11-20), last pushed 2026-12-04. — [GitHub API](https://github.com/NVIDIA/TensorRT-LLM); [releases](https://github.com/NVIDIA/TensorRT-LLM/releases)
- **License** (verified LICENSE): "This project is licensed under the Apache 2.0 license, unless otherwise specified". Listed directories (e.g. `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/lib`, `internal_cutlass_kernels`, `contextFusedMultiHeadAttention/cubin`) are under the NVIDIA Software License Agreement. GitHub reports the SPDX id as NOASSERTION for this reason. — [LICENSE](https://github.com/NVIDIA/TensorRT-LLM/blob/main/LICENSE)
- **CuTe DSL GEMM files** (verified tree):
  - `tensorrt_llm/_torch/kernels/blackwell/`: `dense_gemm_persistent.py`, `dense_blockscaled_gemm_persistent.py`, `dense_blockscaled_gemm_act_fusion.py`, `blockwise_gemm/blockwise_gemm.py`, `blockwise_gemm_n256.py`, `fp8_block_scale_low_m_gemm.py`, `low_m_mma_gemm.py`, `lowm_fp8_mma_gemm.py`, `resident_fp8_gemm.py`, `moe_router_gemm.py`, `mxfp8_argmax_gemv.py`, `gemm_allreduce_norm.py`, `gemm_twoshot_allreduce_norm.py`.
  - `rubin/` variants of the same; MoE CuTe DSL grouped GEMMs in `_torch/moe/fused_moe/cutedsl/`; a "cutedsl_megamoe" tree.
  - Source: [tensorrt_llm/_torch/kernels/blackwell](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/_torch/kernels/blackwell)
- **Persistent dense GEMM** (verified): "This file is copied and modified from cutlass example … examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py" (BSD-3 plus an Apache-2.0 header).
  - `PersistentDenseGemmKernel.__init__` adds `split_k_slices` and `use_direct_split_k_reduce`. The code comments say workspace split-K reduction "is not wired up; use use_direct_split_k_reduce=True" and that Rubin enables direct reduction.
  - It also supports `use_2cta_instrs` and `fp8_quantize_1x128`.
  - Source: [dense_gemm_persistent.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/kernels/blackwell/dense_gemm_persistent.py)
- **Low-M warp-MMA GEMM** (verified docstring, Apache-2.0, NVIDIA 2026): "Warp-MMA GEMM for decode-sized M (<= MAX_ROWS rows) over per-tensor FP8 (W8A8) and BF16 weights … register-prefetched weights".
  - It uses mma.sync m16n8k32 (E4M3) or m16n8k16 (BF16). "A CTA owns n_tiles 8-row weight tiles and splits K over k_warps warps (reduced in shared memory)".
  - It has a fused SwiGLU segment option and PDL.
  - Source: [low_m_mma_gemm.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/kernels/blackwell/low_m_mma_gemm.py)
- **nvMMH-guided autotuning** (verified docstring of `cutedsl_matmul_heuristics.py`): "The autotuner normally compiles and benchmarks every tactic a CuTe DSL GEMM or BMM runner enumerates. When autotuner_nvmmh_config installs an NvMMHConfig … runners instead build their tactics from the kernel configurations nvMMH's analytical model ranks highest … (CTA tile, cluster shape, split-K, rasterization order, swizzle) … runners only sweep knobs nvMMH does not model."
  - It supports nvidia-matmul-heuristics 0.2.0.x and 0.1.0.x wheels, and falls back to the full tactic space if the library is missing.
  - Source: [cutedsl_matmul_heuristics.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/custom_ops/cutedsl_matmul_heuristics.py)
- **Relation to quack:** no quack-named files were found in TRT-LLM's CuTe DSL paths. Its kernels descend from CUTLASS examples. — [repo tree](https://github.com/NVIDIA/TensorRT-LLM/tree/main/tensorrt_llm/_torch)

### Inferences
- TRT-LLM's pattern of "nvMMH proposes (tile, cluster, split-K, raster, swizzle) and the autotuner sweeps the rest" is the most reusable idea for MegaBake's tuning problem. nvMMH is a separate NVIDIA package and can be called without TRT-LLM. The TRT-LLM wrapper file is Apache-2.0 and small (389 lines).
- The dense persistent GEMM is a close cousin of the CUTLASS example MegaBake already forks, plus in-kernel split-K. Diffing it against upstream may give MegaBake a tested split-K mainloop and epilogue for SM100.
- TRT-LLM's kernels are bound to its custom-op and AutoTuner machinery and are not a library with a stable API. Vendoring individual files is feasible license-wise (Apache/BSD).
- Blackwell/Rubin is the focus. I found no Hopper CuTe DSL dense GEMM in TRT-LLM's `_torch/kernels` tree (only `blackwell/` and `rubin/` subfolders).

### Gaps
- I did not read the `cute_dsl_custom_ops.py` runner to see exactly which shapes route to `low_m_mma_gemm` versus `dense_gemm_persistent`, or what `MAX_ROWS` is.
- I did not verify whether any SM90 CuTe DSL GEMM exists elsewhere in TRT-LLM (e.g. under modeling_v2 per-model ops).

## Q5. PyTorch Inductor (local PyTorch 2.14.1+cu130): what CuTe DSL GEMM template backends exist, and where do their kernels come from?

### Takeaway
Inductor 2.14 has three CuTe DSL GEMM paths:
1. A `CUTEDSL` max-autotune backend, which as installed only templates a Blackwell grouped GEMM: a Jinja template plus a vendored copy of the CUTLASS example `grouped_gemm.py`, with a fixed config list.
2. An `NVGEMM` backend that calls NVIDIA's `cutlass.operators` library (plus vendored CUTLASS EFC and blockscaled kernels) and ranks kernels with nvMatmulHeuristics. It has opt-in swap-AB and "decode supplement" configs.
3. A new `flex_gemm` higher-order op that lowers GEMM+epilogue graphs onto a vendored, patched copy of quack (v0.5.0 at a pinned SHA) for SM100/SM110.

All are whole-kernel templates driven by Inductor codegen, not device-callable building blocks.

### Cited Findings (all verified in local source unless noted)
- **Backends list:** `torch/_inductor/config.py` says "Possible choices are combinations of: ATen, Triton, CUTLASS, CUTEDSL, NVGEMM, CK, CKTILE, CPP". It describes "CUTEDSL: CuteDSL templates for Blackwell GPUs (NVidia SM100-SM109 only)" and "NVGEMM: NVIDIA Universal GEMM via cutlass.operators (NVidia GPUs only)". — local file `torch/_inductor/config.py` lines 638-643
- **CUTEDSL backend = grouped GEMM only:**
  - `kernel/mm_grouped.py` defines `cutedsl_grouped_mm_template = CuteDSLTemplate(name="grouped_gemm_cutedsl", source=load_kernel_template("cutedsl_mm_grouped"))`, gated by `use_blackwell_cutedsl_grouped_mm`.
  - `heuristics/template/cutedsl.py` defines `CuTeGemmConfig(TILE_M, TILE_N, CLUSTER_M, CLUSTER_N, USE_2_CTA, TENSORMAP_UPDATE_MODE)`, with a default list of 22 configs and an exhaustive generator that links to the CUTLASS example `grouped_gemm.py`.
  - Its docstring: "CuTeDSL autotuning is still experimental — enabling it may trigger kernel launch failures or unstable results. By default, autotuning is disabled and we return only a single baseline config." This is controlled by the env var `CUTEDSL_ENABLE_AUTOTUNING`.
  - The vendored kernel is `kernel/vendored_templates/cutedsl/kernels/cutedsl_grouped_gemm.py` (2387 lines).
- **Vendored CUTLASS kernels:** `kernel/vendored_templates/cutedsl/` contains `dense_blockscaled_gemm_persistent.py` (2729 lines; docstring references `examples/blackwell/dense_blockscaled_gemm_persistent.py`), `dense_gemm_efc.py` (2621 lines; imports `cutlass.operators.providers.cutedsl.evt.common_efc`), and `wrappers/dense_blockscaled_gemm_kernel.py`. The header is "Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES … SPDX-License-Identifier: BSD-3-Clause".
- **NVGEMM backend:**
  - `codegen/nv_universal_gemm/` says it "provides integration with the cutlass.operators library". Kernels are `cutlass.operators.Operator` objects enumerated by `cutlass.operators.get_operators()`.
  - Variants: GEMM, GROUPED_GEMM, SCALED_GEMM.
  - `heuristics/template/nv_universal_gemm.py` ranks kernels with nvMatmulHeuristics on (tile_m, tile_n, cluster_m, cluster_n). A TODO says stages and split-K are not yet in the key (pytorch issue #177578).
  - At most `nvgemm_max_profiling_configs` configs are profiled (default 10). The comment notes that capping at 5 "lost up to ~11%" for mid-M bf16.
  - `cutlass.operators` is not in the locally installed nvidia-cutlass-dsl 4.8.0 (`import cutlass.operators` failed), so it ships separately or in a newer CUTLASS release.
- **Decode knobs in NVGEMM (both off by default):**
  - `nvgemm_supplement_configs` ("adds supplement kernel configs that nvMatmulHeuristics doesn't explore (certain tile/cluster combos that empirically beat cuBLAS on decode shapes)").
  - `nvgemm_swap_ab` ("swap A/B operands so the large N dimension goes on the M-axis. Improves tile utilization for small-M decode shapes typical in LLM inference (M << N)").
  - Source: `config.py` lines 668-679.
  - `nv_universal_gemm.py` also notes "tile_M < 128 EFC kernels are dropped due to a cutlass.operators broadcast bug" and that swap_ab disables epilogue fusion (`if not config.epilogue_fusion or swap_ab`).
- **FlexGEMM over vendored quack:**
  - `torch/_vendor/quack/__init__.py`: "Vendored subset of the quack library (https://github.com/Dao-AILab/quack). The pinned upstream commit is … PINNED_SHA … before applying the local FlexGEMM patchset". It has `__version__ = "0.5.0"` and `__upstream_sha__ = "99bd7973bf3dc6db40961e413d4bdfea6c6fee3e"`, and renames custom-op namespaces to `torch_vendor_quack::`. License: Apache-2.0 (`torch/_vendor/quack/LICENSE`).
  - It also works around two CUTLASS DSL bugs, cutlass#3161 (ELF .text flags breaking MCJIT) and cutlass#3062 (LLVM thread-pool leaks).
  - `kernel/flex_gemm/lowering.py` lowers `torch.ops.higher_order.flex_gemm` bodies. `heuristics/template/flex_gemm.py` ranks quack `GemmConfig`s with a measured priority list, e.g. (128×256, cluster_m=2, dynamic persistent), SM100 first.
  - `kernel/flex_gemm/constraints.py` validates output contractions only on SM100/SM110 and raises "not yet supported on SM120".

### Inferences
- Inductor is not a source of new GEMM kernels: it wraps CUTLASS examples, cutlass.operators, and quack. For MegaBake its value is (a) evidence that `cutlass.operators` plus nvMatmulHeuristics is becoming NVIDIA's supported "pick a CuTe DSL GEMM for (M,N,K)" path, and (b) the FlexGEMM epilogue-fusion codegen on top of quack. MegaBake already uses quack, so (b) is relevant.
- The CUTEDSL backend is experimental and Blackwell-grouped-GEMM-only, so it is not useful for MegaBake's dense decode GEMMs on SM90.

### Gaps
- I could not inspect `cutlass.operators` itself because it is not installed locally. Its arch coverage (SM90?) and whether it exposes device-level building blocks are unknown. The parallel CUTLASS researcher should cover it.
- I did not check upstream PyTorch main (post-2.14) for changes.

## Q6. DeepGEMM (deepseek-ai/DeepGEMM): what does it cover, how does it handle small M, and is it embeddable?

### Takeaway
DeepGEMM is MIT-licensed CUDA C++ compiled at runtime through its own "DeepJIT", not CuTe DSL. It covers FP8, FP4 and BF16 dense and grouped GEMMs (contiguous, masked, and K-grouped), MQA-logits indexer kernels, HyperConnection, and fused "Mega MoE", on SM90 and SM100 only. It is actively developed (README news through 2026-11-26), though the last GitHub release tag is from 2025-10-15. Its kernels are header-only `.cuh` device templates with C++ host-side heuristics. Embedding them in a CuTe DSL megakernel would mean porting the logic, not linking.

### Cited Findings
- **License and activity:** MIT, last pushed 2026-11-26. The latest GitHub release is v2.1.1.post3 (2025-10-15); development continues on main without release tags. — [GitHub API](https://github.com/deepseek-ai/DeepGEMM); [releases](https://github.com/deepseek-ai/DeepGEMM/releases)
- **README description:** "a unified, high-performance tensor core kernel library that brings together … GEMMs (FP8, FP4, BF16), fused MoE with overlapped communication (Mega MoE), MQA scoring for the lightning indexer, HyperConnection (HC) … All kernels are compiled at runtime through DeepJIT". It "leverages some concepts from CUTLASS and CuTe, but avoids heavy reliance on their templates or algebras". Requirements: SM90 or SM100, CUDA 12.9+, CUTLASS 4.0+. — [README](https://github.com/deepseek-ai/DeepGEMM/blob/main/README.md)
- **README news:**
  - 2026-11-26: "Mega MoE fused RMSNorm & low-latency optimizations, GEMM FP8 stochastic rounding & bias support".
  - 2026-09-10: "Sparse Indexer, Mega Gate, Mega mHC, DeepJIT".
  - 2026-04-16: "Mega MoE, FP8xFP4 GEMM, FP4 Indexer, PDL".
  - Source: [README](https://github.com/deepseek-ai/DeepGEMM/blob/main/README.md)
- **SM100 dense GEMM epilogue** (README claim): SM100 dense BF16 and FP8/FP4 GEMMs accept a `[1, N]` bias "including when M = 1". Masked grouped GEMMs target "the inference decoding phase, when CUDA graph is enabled". — [README](https://github.com/deepseek-ai/DeepGEMM/blob/main/README.md)
- **Kernel implementations** (verified tree):
  - `deep_gemm/include/deep_gemm/impls/`: `sm90_bf16_gemm.cuh`, `sm90_fp8_gemm_1d1d.cuh`, `sm90_fp8_gemm_1d2d.cuh`, `sm100_bf16_gemm.cuh`, `sm100_fp8_fp4_gemm_1d1d.cuh`, `sm100_bf16_mega_moe_inference.cuh`, `sm100_fp8_fp4_mega_moe_inference.cuh`, `sm100_bf16_mega_gate.cuh`, `sm100_mega_mhc_inference.cuh`, `sm9x/sm100_*mqa_logits.cuh`, `*_tf32_hc_prenorm_gemm.cuh`.
  - Heuristics in `csrc/jit_kernels/heuristics/{common,config,sm90,sm100,runtime,mega_moe*}.hpp`.
  - `csrc/experimental/` has shape-specialized fused kernels, e.g. `sm100_bf16_gemm_nt_with_swiglu_n5632_k1024.hpp`.
  - Source: [DeepGEMM tree](https://github.com/deepseek-ai/DeepGEMM/tree/main/deep_gemm/include/deep_gemm/impls)
- **Config selection** (verified, `heuristics/common.hpp`): a C++ heuristic enumerates `ArchSpec::get_layout_candidates(desc)` and picks the best by `ArchSpec::compare` on computed layout info. It is analytical and JIT-specialized per shape, not autotuned. `DG_PRINT_CONFIGS` prints the selection. — [common.hpp](https://github.com/deepseek-ai/DeepGEMM/blob/main/csrc/jit_kernels/heuristics/common.hpp)
- **Downstream use:**
  - FlashInfer has `flashinfer/deep_gemm.py` and `flashinfer/experimental/deepgemm_*` (fp8, fp4, batched, mega_gate, mixed) wrappers. — [FlashInfer tree](https://github.com/flashinfer-ai/flashinfer/tree/main/flashinfer/experimental)
  - vLLM has `scaled_mm/deep_gemm.py` and `mxfp8/deep_gemm.py` backends. — [vLLM tree](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/kernels/linear)

### Inferences
- DeepGEMM is not CuTe DSL and cannot be dropped into a CuTe DSL megakernel. Its device code is CUDA C++ templates with their own warp specialization and host-side JIT.
- Its value to MegaBake is as (a) a reference for analytical, non-autotuned config heuristics (sm90.hpp/sm100.hpp), and (b) a performance baseline for FP8 decode on H100/H200.
- Small-M performance relies on block-M candidates and the masked grouped layout. I found no dedicated GEMV or split-K kernel for dense M=1 in the tree (the `bmk_bnk_mn` kernel is a batched reduction).

### Gaps
- I did not read `sm90.hpp` / `sm100.hpp` to list block-M candidates or check for split-K or stream-K support in dense GEMM.
- I did not confirm whether a BF16 GEMM exists on SM90 in the public API (`sm90_bf16_gemm.cuh` exists in the tree).

## Q7. Other CuTe DSL GEMM collections (DLBlas cute_gemm, TileLang CuTe DSL backend, community repos, megakernel projects)

### Takeaway
Outside NVIDIA, Dao-AILab and the four serving engines, I found almost no maintained, reusable CuTe DSL GEMM collections.
- TileLang has an experimental CuTe DSL code-generation backend with SM90/SM100 "GEMM V2".
- "DLBlas cute_gemm" (hexxyan/DLBlas) has 0 stars and a quack-like feature list.
- Community repos such as punwai/awesome-cute are stale.
- Liger-Kernel is Triton, and ThunderKittens is CUDA C++ (MIT).

### Cited Findings
- **TileLang:**
  - README: "2025-12-18 — CuTe DSL backend: added compilation through NVIDIA CUTLASS CuTe DSL"; "2026-02-23 — CuTe DSL GEMM V2: added SM90 and SM100 GEMM V2 support to the CuTe DSL backend"; v0.1.9 (2026-04-22) "delivered CuTe DSL GEMM V2". The backend table marks `cutedsl` as "Experimental".
  - The repo was last pushed 2026-12-04, with license NOASSERTION in GitHub metadata.
  - Sources: [tilelang README](https://github.com/tile-ai/tilelang/blob/main/README.md); [GitHub API](https://github.com/tile-ai/tilelang)
- **DLBlas cute_gemm:**
  - hexxyan/DLBlas (BSD-3 at repo level; last pushed 2026-11-20; 0 stars) contains `dlblas/kernels/cute_gemm/`, which is Apache-2.0 and "High-performance CUDA kernels written in CuTe-DSL".
  - Kernels listed: RMSNorm, Softmax, Cross-entropy, LayerNorm, "Hopper GEMM + epilogue", "Blackwell GEMM + epilogue", "Blackwell GeForce GEMM + epilogue".
  - Its module names (`activation.py`, `autotuner.py`, `blockscaled/`, `cache/`, `compile_utils.py`) mirror quack's.
  - Source: [DLBlas cute_gemm README](https://github.com/hexxyan/DLBlas/blob/main/dlblas/kernels/cute_gemm/README.md)
- **punwai/awesome-cute:** "CuTe, simple kernels: GEMM, FA-3, NSA". No license, last pushed 2025-05-29. — [GitHub API](https://github.com/punwai/awesome-cute)
- **Liger-Kernel:** "Efficient Triton Kernels for LLM Training", BSD-2-Clause. This is Triton, not CuTe DSL. — [GitHub API](https://github.com/linkedin/Liger-Kernel)
- **ThunderKittens:** "Tile primitives for speedy kernels", MIT, last pushed 2026-09-12. This is CUDA C++. — [GitHub API](https://github.com/HazyResearch/ThunderKittens)
- **Megakernel research in 2026** (claims from arXiv abstracts or search snippets, not verified in depth):
  - PipeLink (arXiv 2610.37200) swaps a CuTe attention operator into ThunderKittens' Llama-1B decode megakernel.
  - "Understanding GPU Megakernels: Why Residency Can Mislead" (arXiv 2611.00495) finds that separate-kernel reconstructions can recover much of the megakernel advantage.
  - Cohere reported an open-source persistent decode megakernel (Sept 2026) claiming 1.58× vLLM on H100.
  - Sources: [PipeLink](https://arxiv.org/pdf/2610.37200); [Understanding GPU Megakernels](https://arxiv.org/pdf/2611.00495); [AlphaSignal on Cohere megakernel](https://alphasignal.ai/news/cohere-s-open-source-megakernel-beats-vllm-by-1-58x-on-h100)
- **Secondary source** (non-NVIDIA blog, unverified): CuTe DSL is "still in public beta" per the CUTLASS README, targeting graduation "by end of summer 2026". — [Spheron blog](https://www.spheron.network/blog/cutlass-cute-dsl-writing-gpu-kernels-in-python-2026/)

### Inferences
- DLBlas cute_gemm looks like a quack fork or rebrand (same feature list and module layout). It adds nothing over quack, and with 0 stars it is a maintenance risk.
- TileLang's CuTe DSL backend generates whole kernels from TileLang programs. It might serve as a GEMM generator but is experimental and not designed for embedding into a foreign persistent kernel.
- I found no Unsloth, Together AI, Colfax, Modular or Hazy Research CuTe DSL GEMM library. Colfax publishes tutorials, Modular uses Mojo/MAX, and Hazy Research uses ThunderKittens (C++).

### Gaps
- I did not search exhaustively for Together AI, Colfax, or KernelBench CuTe DSL collections. One extended web search turned up none.
- I did not read the megakernel papers to see which GEMM implementations they use (ForgeMegakernel, MonoMoE, FLEET appeared in the search but were not read).
- The TileLang license is NOASSERTION in GitHub metadata; I did not read its LICENSE file.

## Q8. Cross-cutting: can any of these run as a device-side GEMM phase inside a persistent cooperative megakernel (2 consumer warpgroups + 128-thread TMA producer warpgroup, borrowed smem, externally assigned work items)?

### Takeaway
None of the surveyed projects ship a device-callable GEMM mainloop, epilogue or scheduler API meant to be called from another CuTe DSL kernel. Every CuTe DSL GEMM is a complete kernel class: `@cute.jit` host `__call__` plus `@cute.kernel`, owning warp roles, smem/TMEM allocation, a persistent tile scheduler and the launch config. Reuse therefore means vendoring source and refactoring it into phase functions. The best structural matches are FlashInfer's SM90 W8A16 kernel (producer WG + 2 consumer WGs, cooperative or ping-pong) and the CUTLASS-derived persistent kernels in TRT-LLM and FlashInfer. The best low-M algorithm references are FlashInfer's direct, warp split-K and cluster split-K kernels; vLLM's skinny GEMM; TRT-LLM's low-M warp-MMA GEMM; and SGLang's Hopper GEMV (CUDA).

### Cited Findings
- **FlashInfer BF16 low-M kernels:** they compile per tactic via `cute.compile` and are launched as standalone kernels with PDL. "compile one kernel per tactic, so the first autotune of a shape spends most of its time in cute.compile". — [gemm_bf16_cute_dsl_precompile.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/gemm_bf16_cute_dsl_precompile.py)
- **FlashInfer SM90 W8A16 kernel:** a persistent, warp-specialized producer WG (TMA) plus two consumer warpgroups in cooperative or ping-pong mode, with a grouped (L2) tile walk. — [w8a16_fp8_gemm_sm90.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/cute_dsl/w8a16_fp8_gemm_sm90.py)
- **FlashInfer low-latency blockscaled kernel:** it uses a fixed 12-warp role map (DMA_A, DMA_B, MMA, SFB, epilogue), which does not match a 3-warpgroup megakernel layout. — [low_latency_blockscaled_gemm.py](https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/cute_dsl/low_latency_blockscaled_gemm.py)
- **SGLang TGV GEMM:** a fixed 8-warp role map (DMA_A, DMA_B, MMA, 4 epilogue warps). — [cutedsl_bf16_gemm.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/kernels/ops/gemm/cutedsl_bf16_gemm.py)
- **TRT-LLM low-M warp-MMA GEMM:** uses `dsl_user_op` helpers and mma.sync on register-prefetched weights with smem K-reduction. Its building blocks are plain warp-level code with no TMA/TMEM ownership. — [low_m_mma_gemm.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/kernels/blackwell/low_m_mma_gemm.py)
- **vLLM `CuteSkinnyGemm`:** parameterized only by (num_rows, block_size, outputs_per_block, vector_width, k_unroll, static_k), with no warp specialization. — [_skinny_gemm.py](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/cute_dsl/_skinny_gemm.py)
- **Inductor vendored kernels:** Inductor itself vendors whole CUTLASS example kernels and a patched quack instead of composing device-level pieces. — local `torch/_inductor/kernel/vendored_templates/cutedsl/`, `torch/_vendor/quack/`

### Inferences
- For MegaBake's skinny-M decode GEMMs, the most portable algorithms are the "no tensor-core pipeline" families: vLLM's skinny GEMM, FlashInfer's direct kernel, and TRT-LLM's low-M mma.sync kernel. They need only plain CTA threads and small smem, so they can be rewritten as a phase body running on the 2 consumer warpgroups. The producer warpgroup would idle or prefetch weights via TMA.
- Arch-specific limits:
  - The tcgen05/TMEM kernels are SM100-family only (FlashInfer cluster split-K, low-latency blockscaled, SGLang TGV).
  - Cluster split-K through DSMEM needs cluster launch.
  - These limits narrow their use in a cooperative-launch megakernel and on SM90.
- To stop hand-tuning tiles and split-K, the ecosystem offers three options:
  1. nvMatmulHeuristics, used by TRT-LLM's CuTe DSL autotuner and Inductor NVGEMM. It is analytical and proposes tile, cluster, split-K, raster and swizzle.
  2. Measured crossover rules: FlashInfer's `prefer_direct…` and `is_direct…_candidate`, and vLLM's per-shape plan tables.
  3. Profiling autotuners: FlashInfer and TRT-LLM AutoTuner, quack's autotuner. All profile standalone kernels, so their timings would not transfer exactly to a phase that shares the SMs.
- Maintenance as of December 2026: FlashInfer (release 2026-12-04), vLLM (v0.34.0, 2026-11-16), SGLang (v0.5.23, 2026-11-02), TRT-LLM (v1.3.0, 2026-11-20) and DeepGEMM (main 2026-11-26) are all very active. Kernel file layouts churn quickly (TRT-LLM moved GEMMs out of `cute_dsl_kernels/`, and FlashInfer adds new backend families), so pin-and-vendor is the only stable way to consume them.

### Gaps
- No project publishes CuTe DSL API-stability guarantees for kernel modules. Stability can only be inferred from churn.
- I did not benchmark any kernel, and found no independent comparison of these decode GEMMs on H100/H200 for M = 1..64.
- I did not check whether nvMatmulHeuristics models SM90 split-K for M ≤ 64 well enough to replace hand tuning.
