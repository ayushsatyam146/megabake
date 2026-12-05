# NVIDIA official CuTe DSL GEMM/GEMV kernels, heuristics and device-side GEMM building blocks (as of 2026-12-04)

Scope note: "Verified" means read from source (GitHub `main` tree/CHANGELOG fetched 2026-12-04, PyPI JSON API, NVIDIA docs, or the locally installed wheels under `/workspace/megabake/.venv/lib64/python3.13/site-packages/`). Marketing/README claims are labelled as such. The local install is nvidia-cutlass-dsl **4.8.0**; the latest on PyPI is **4.9.0 (2026-12-02)**.

## Q1. What CuTe DSL GEMM variants exist upstream, and are they examples or a versioned library? API stability?

### Takeaway
The CuTe DSL GEMM kernels in `examples/python/CuTeDSL/` are still examples (BSD-3) with no heuristics, and they are not built to cover all shapes. For Hopper they are thin: dense, persistent, two FP8 variants and grouped. There is no split-K, stream-K, swapAB or GEMV example. Since CUTLASS 4.6.0 (2026-07-01), NVIDIA also ships a separate versioned package, **CUTLASS Operator API** (`nvidia-cutlass-operators`, BSD-3, beta, v0.4.0 on 2026-12-02). It is a registry of "officially maintained" CuTe DSL kernels. It covers SM80, SM90, SM100 and SM107, but not SM120, and it is host-launched only.

### Cited Findings
**Example tree (GitHub `main`, 2026-12-04):**
- Hopper (`cute/hopper/kernel/`): `dense_gemm/dense_gemm.py`, `dense_gemm/dense_gemm_persistent.py`, `dense_gemm/dense_gemm_fp8_2xacc.py`, `dense_gemm/dense_gemm_fp8_gelu_persistent.py`, `grouped_gemm/grouped_gemm.py`. No Hopper split-K, stream-K, small-M or GEMV CuTe DSL example exists. — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1)
- Blackwell SM100/SM103 (`cute/blackwell/kernel/`):
  - Dense: `dense_gemm.py`, `dense_gemm_persistent.py`, `dense_gemm_persistent_dynamic.py` (CLC), `dense_gemm_persistent_prefetch.py`, `dense_gemm_alpha_beta_persistent.py`, `dense_gemm_software_pipeline.py`.
  - Block-scaled: `dense_blockscaled_gemm_persistent{,_amax,_prefetch}.py`, `sm103_dense_blockscaled_gemm_persistent.py`, plus grouped block-scaled (including sm103).
  - Other families: blockwise and contiguous/masked grouped GEMM, `grouped_gemm.py`, mixed-input (plain and grouped), `sparse_gemm_persistent.py`, MoE persistent scheduler, conv implicit GEMM.
  - Distributed GEMM with all-reduce, all-gather and reduce-scatter.
  - Tutorials `fp16_gemm_0..6.py` and `nvfp4_gemm_0/1.py`.
  - None of these is GEMV, stream-K or split-K. — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1)
- Blackwell GeForce SM120/121 (`cute/blackwell_geforce/kernel/`): `dense_gemm/dense_gemm.py`, block-scaled `dense_blockscaled_gemm_persistent_{cooperative,pingpong}.py` with `blockscaled_gemm_dispatch.py`, and conv. `cute_ext/blackwell/dense_gemm/sm120_dense_block_scaled_gemm_persistent_pingpong.py` is also SM120. — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1)
- "CuTe DSL extensions" (`cute_ext`, imported as `from cutlass.cute import experimental as cute_ext`) have a parallel example set under `examples/python/CuTeDSL/cute_ext/blackwell/dense_gemm/`. It includes b2b_gemm, glu_gemm, ptr_array, planar complex, input-transform, mixed input, sm103 and sm120 block-scaled, and CLC dynamic persistent kernels. There are also Rubin (sm107) sets. — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1); [CHANGELOG 4.8.0](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- The only CuTe DSL split-K example is an experimental Task Scheduling tutorial for Blackwell: `experimental/task_scheduling/blackwell/tutorial/06_gemm_split_k_fp16_ts/01_gemm_split_k_fp16.py`. Stream-K exists only in C++ (`examples/74_blackwell_gemm_streamk`, `sm90/sm100_tile_scheduler_stream_k.hpp`). The only GEMV is C++ `examples/91_fp4_gemv` (SM100 FP4). — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1); [CHANGELOG](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- The project's pinned sm90 snapshot is `examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py` at revision `0b55a2f691d6…`, BSD-3. — local `/workspace/megabake/src/megabake/bodies/cuda/sm90/cutlass_upstream/UPSTREAM`

**Operator API (new, verified from repo and PyPI):**
- CUTLASS 4.6.0 (2026-07-01) introduced "CUTLASS Operator API … a new addition to the CUTLASS Python stack, providing easy interfaces to discover CUTLASS Python DSL kernels & integrate them in your code", installed with `pip install nvidia-cutlass-operators`. — [CHANGELOG 4.6.0](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- README: "CUTLASS Operator API is currently in beta. All interfaces, names, and paths are subject to change." It provides "a kernel-agnostic interface for finding operators" and "a registry of officially maintained CUTLASS kernels". The usage pattern is `ops.get_operators(GemmArguments(A,B,out,...), target_sm="100")` followed by `operators[0].run(args)` (JIT-compiled CuTe DSL). — [operators/README.md](https://github.com/NVIDIA/cutlass/blob/main/operators/README.md)
- README marketing claim: "integrate once, not perpetually. New kernels, fixes, and optimizations land in the registry on each release … just upgrade nvidia-cutlass-operators". It also advertises bring-your-own-kernel and Python-function epilogue fusion (lowered to CuTe DSL EFC). — [operators/README.md](https://github.com/NVIDIA/cutlass/blob/main/operators/README.md)
- Claimed coverage:
  - Dense GEMMs for Rubin, Blackwell, Hopper and Ampere, with "Non-persistent, static, and dynamic scheduling".
  - Block-scaled GEMMs.
  - Grouped and MoE GEMM for Blackwell.
  - "Low-latency TGV GEMM for Blackwell".
  - "Performance controls for split-K, rasterization, Programmatic Dependent Launch".
  - "Operator ranking via nvMatmulHeuristics for dense and block-scaled SM100 GEMM".
  - Listed as upcoming: AOT compilation, JAX graph, more grouped/sparse kernels. — [operators/README.md](https://github.com/NVIDIA/cutlass/blob/main/operators/README.md)
- Actual provider files (`operators/cutlass/operators/providers/cutedsl/gemm/`): `sm80_tensorop_gemm`, `sm90_static_persistent` (one Hopper operator), and SM100 `persistent`, `persistent_preferred_cluster`, `static_persistent_efc`, `dense_gemm_universal`, `blockscaled_*`, `mixed_input` and `tgv_gemm`. There are also sm107 variants and SM100 index-pointer/MoE grouped GEMMs. **No sm120/sm121 and no sm103-specific operator** exists. — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1)
- The Hopper operator `Sm90StaticPersistentGemmOperator` docstring reads "SM90 (Hopper) Persistent GEMM Operator using WGMMA and TMA". It supports FP16/BF16, INT8 and FP8 inputs with FP32/FP16 accumulation. The source shows no split-K or swap-AB option. — [sm90_static_persistent.py](https://github.com/NVIDIA/cutlass/blob/main/operators/cutlass/operators/providers/cutedsl/gemm/sm90_static_persistent.py)
- The TGV GEMM (`sm100_tgv_gemm_impl.py`) is a "Low-latency Blackwell GEMM kernel … CUTE DSL translation of the TGV GEMM kernel (tgv_gemm.cuh)".
  - Default tile `CTA_M=64, CTA_N=8, CTA_K=128`, 8 stages, 1-SM, 1x1 cluster, no TMA-store epilogue, PDL support.
  - Fixed warp roles: "warp 0 = DMA_A, warp 1 = DMA_B, warp 2 = MMA, warps 4-7 = EPILOG".
  - Its `WorkTileInfo` carries `K_idx_start/K_idx_end`, i.e. split-K-capable work tiles.
  - This is NVIDIA's closest official CuTe DSL kernel for skinny decode GEMMs. — [sm100_tgv_gemm_impl.py](https://github.com/NVIDIA/cutlass/blob/main/operators/cutlass/operators/providers/cutedsl/gemm/implementations/sm100_tgv_gemm_impl.py)
- The Operator API has reusable tile-scheduler utilities under `operators/cutlass/kernels/utils/tile_scheduler/`:
  - work strategies: `clc.py`, `grid.py`, `static_persistent.py`;
  - reduction strategies: `splitk.py`, `cluster_splitk.py`, `splitk_reduction_impl.py`;
  - rasterization: `affine.py`.
  — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1). CHANGELOG 4.9.0 calls these "Universal tile schedulers. Supported Blackwell and Rubin GEMMs offer combinations of non-persistent, static-persistent, and dynamic-persistent scheduling; rasterization order and swizzle size; and split-K reduction." — [CHANGELOG 4.9.0](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- The `operators/cutlass/kernels/README.md` says: "Kernels written in CuTe DSL for sm107, used by Operator API. NOTE: These kernels are provided as PREVIEW ONLY. They are not expected to be API-stable and may need performance tuning." — [kernels/README.md](https://github.com/NVIDIA/cutlass/blob/main/operators/cutlass/kernels/README.md)
- CHANGELOG 4.9.0 on operator names: "As previously documented, operator names are not stable and should not be used to query or filter operators". One rename example: `PersistentDenseGemmEFCOperator` became `Sm100PersistentDenseGemmEFCOperator`. — [CHANGELOG 4.9.0](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- PyPI `nvidia-cutlass-operators` releases: 0.1.0 (2026-07-02), 0.2.0 (2026-08-06), 0.1.1 (2026-08-10), 0.3.0 (2026-09-21), 0.4.0 (2026-12-02). License `BSD-3-Clause`; "Development Status :: 4 - Beta". It requires `nvidia-cutlass-dsl>=4.9.0.dev0`, `apache-tvm-ffi`, and the optional extra `nvidia-matmul-heuristics<0.2,>=0.1.0.27`. — [PyPI JSON](https://pypi.org/pypi/nvidia-cutlass-operators/json)

**API stability (CuTe DSL):**
- FAQ: "For the initial release while the DSL is still in beta, we do not promise any portability … While we do not expect any changes to the CuTe operations, the DSL utilities, decorators, helper classes like pipelines and schedulers may change". Also: "we plan not to break users unless necessary, but we reserve the right to make limited breaking changes". — [CuTe DSL FAQ (latest)](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/faqs.html)
- CHANGELOG 4.9.0 (2026-12-01) contains the new deprecation policy: "A deprecated API is now removed no earlier than four minor releases after the release that deprecated it … Breaking changes (e.g. removing an API without an alternative) will only occur at a major version change." Deprecations escalate silent → warn once → … → removed, through `cutlass.DSLDeprecationWarning`. — [CHANGELOG 4.9.0](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- The PyPI `nvidia-cutlass-dsl` 4.9.0 classifiers are still "Development Status :: 4 - Beta" and "License :: Other/Proprietary License". — [PyPI JSON](https://pypi.org/pypi/nvidia-cutlass-dsl/json)

**What the local 4.8.0 wheel ships (verified, local paths under `.../site-packages/nvidia_cutlass_dsl/dsl_packages/cutlass/`):**
- `utils/`:
  - `hopper_helpers.py`, `blackwell_helpers.py`, `rubin_helpers.py`;
  - `static_persistent_tile_scheduler.py` (`StaticPersistentTileScheduler`, `StaticPersistentRuntimeTileScheduler`), `dynamic_persistent_tile_scheduler.py` (`ClcDynamicPersistentTileScheduler`, using a `clc_response_ptr` in smem), `grouped_gemm_persistent_tile_scheduler.py`;
  - `smem_allocator.py`, `tmem_allocator.py`, `tensormap_manager.py`, `mixed_input_helpers.py`, `blockscaled_layout.py`, `distributed.py`;
  - `utils/gemm/` contains only `sm100.py` (tcgen05 epilogue helpers `epilogue_tma_store`, `epilogue`) and `tensor_utils.py`.
  - **There is no heuristics or config-selection module in the DSL wheel**: the only "heuristic" files in site-packages are `cutlass_library/heuristics*.py` and the non-NVIDIA `quack/nvmmh_heuristic.py`.
- `cute/experimental/` (= `cute_ext`):
  - `utils.py` has `mainloop_mma(tiled_mma, a_buffer, b_buffer, acc_buffer, k_tile_start, k_tile_end, mma_inst_tile_k, a_buffer_pipeline, b_buffer_pipeline, ...)`, described as "Mainloop MMA phase: consume A/B tiles from the pipeline and compute into accumulator". It takes an explicit K-tile range, so split-K by range is possible.
  - `utils.py` also has `mainloop_mma_sm120` and `epilogue_tma_store`.
  - `accumulator_buffering.py` (TMEM plans), `cluster_mailbox.py` ("DSMEM cluster mailbox helpers"), `iket/` (in-kernel event tracing).
  - These match the 4.8.0 changelog "Added reusable `cute_ext` GEMM mainloop and TMA epilogue helpers."
  - No WGMMA (sm90) mainloop helper was found by function name.
- `experimental/task_scheduling/`: `schedule`, `domain_loop`, `work_tile_loop`, `consumer_work`, `producer_work`.
- `experimental/primitives/`: typed `wgmma` and `tcgen05` descriptors.

### Inferences
- NVIDIA does not provide a shape-general, heuristic-driven CuTe DSL GEMM/GEMV library that covers SM90 + SM100 + SM103 + SM120 that MegaBake could import. The Operator API is the closest thing, but:
  - it is beta;
  - its Hopper coverage is one static-persistent operator with no split-K or swapAB;
  - it has no SM120 operators;
  - its operators are whole kernels launched from the host (`operator.run(args)`), not device-callable phases.
- For MegaBake the useful parts are source to fork or track instead of `dense_gemm_persistent.py`:
  - the SM100 TGV GEMM (skinny-N, split-K-capable `WorkTileInfo`);
  - the Operator API tile-scheduler split-K, cluster-split-K and CLC strategies;
  - `cute_ext.mainloop_mma` with its explicit K range.
- Operator API code is BSD-3, so vendoring it is license-clean, unlike the DSL wheel itself.
- The tree shows NVIDIA moving new GEMM work into `cute_ext`, the Operator API and Rubin (sm107). Hopper CuTe DSL examples have barely grown since 4.x began.

### Gaps
- No per-shape performance data for TGV versus persistent GEMM at M=1..64 was found.
- It was not verified whether the Operator API's Hopper path gains split-K through the universal tile scheduler. The 4.9.0 changelog only says "Blackwell and Rubin".
- The docs.nvidia.com Operator API "supported kernels" page was not fetched; README only.

## Q2. Higher-level official APIs and heuristics (cutlass_api / Operator API, cutlass Python `cutlass.op.Gemm`, nvMatmulHeuristics): do they pick configs for arbitrary (M,N,K) on sm90/sm100/sm120, do they produce CuTe DSL kernels, and under what license?

### Takeaway
Only the Operator API emits CuTe DSL kernels and ranks them by shape. Its nvMatmulHeuristics ranking is limited to SM100 SKUs (B200, GB200, GB300) and SM100 dense and block-scaled GEMM. nvMatmulHeuristics itself has no CuTe DSL target. It models CUTLASS2/3, Triton and nvFuser, and its license is proprietary. The legacy CUTLASS Python interface in nvidia-cutlass 4.2.0 emits C++ CUTLASS kernels, not CuTe DSL.

### Cited Findings
- Operator API heuristics provider: "Only the devices we can actually rank today using nvmmh (SM100 dense GEMM) are mapped", with `_SUPPORTED_GPU_CC = {"B200":100, "GB200_NVL":100, "GB300_NVL":100}`. Other devices raise "currently only Blackwell GPU SKUs are supported for heuristics". — [heuristics/nvmatmul/_provider.py](https://github.com/NVIDIA/cutlass/blob/main/operators/cutlass/operators/heuristics/nvmatmul/_provider.py)
- `_mapping.py` scope: "SM100 dense and block-scaled GEMM args". It matches "operators written for the same arch as that modeled by nvMMH". — [heuristics/nvmatmul/_mapping.py](https://github.com/NVIDIA/cutlass/blob/main/operators/cutlass/operators/heuristics/nvmatmul/_mapping.py)
- CHANGELOG 4.9.0: "Added support for ranking Blackwell block-scaled GEMMs via nvMatmulHeuristics. FP6 types are not supported by the heuristic." — [CHANGELOG](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- nvMatmulHeuristics docs:
  - "provides fast, analytic heuristics for GPU tensor operations, particularly matrix multiplications".
  - "supports CUTLASS (versions 2 and 3) and powers some of the cuBLAS heuristics".
  - It outputs layout, stages, cta, warp, instr, splitK, swizzle, ctaOrder, cluster and an estimated runtime. — [nvMatmulHeuristics docs](https://docs.nvidia.com/cuda/nvidia-matmul-heuristics/)
- Target enum: `NVMMH_TARGET_GENERIC, NVFUSER, CUTLASS, TRITON, CUTLASS3, RESERVED_1..3`. No CuTe DSL target exists. There are split-K kinds (`NVMMH_SPLIT_K_NONE/IN_PLACE/OUT_OF_PLACE/...`). — [nvMMH API reference](https://docs.nvidia.com/cuda/nvidia-matmul-heuristics/api.html)
- Predefined GPUs include H100 SXM/PCIe/NVL, H200, H20, B200, GB200_NVL, GB300_NVL, RTX 5080/5090, RTX PRO 6000 and VR200_NVL. No DGX Spark/GB10 (SM121) entry was seen. — [nvMMH API reference](https://docs.nvidia.com/cuda/nvidia-matmul-heuristics/api.html)
- nvMMH 0.2.0:
  - "This release is not binary compatible with 0.1.x … Python code written for 0.1.x must be updated".
  - Python classes swapped names (`NvMatmulHeuristicsInterface` ↔ `...Ex`) and the implicit `HSS` precision was removed.
  - Adds Rubin, a result cache, and "Improved CUTLASS3 recommendations on Blackwell-class GPUs … including thread block cluster selection".
  - "GPUs with compute capability 11.0 are modelled as Blackwell-class GPUs". — [nvMMH release notes](https://docs.nvidia.com/cuda/nvidia-matmul-heuristics/relnotes.html)
- PyPI `nvidia-matmul-heuristics` releases: 0.1.0.24 (2025-08-20), 0.1.0.26 and 0.1.0.27 (2025-08-25), 0.2.0.6 (2026-11-25). License expression `LicenseRef-NVIDIA-nvMatmulHeuristics-License`; "Development Status :: 4 - Beta". — [PyPI JSON](https://pypi.org/pypi/nvidia-matmul-heuristics/json)
- The Operator API pins `nvidia-matmul-heuristics<0.2`, so it is not yet on the incompatible 0.2 API. — [PyPI JSON](https://pypi.org/pypi/nvidia-cutlass-operators/json)
- NVIDIA blog on using nvMMH with CUTLASS 4.2 to cut auto-tuning: [NVIDIA Developer Blog](https://developer.nvidia.com/blog/improving-gemm-kernel-auto-tuning-efficiency-on-nvidia-gpus-with-heuristics-and-cutlass-4-2/); [CUTLASS heuristics doc](https://docs.nvidia.com/cutlass/media/docs/cpp/heuristics.html)
- Local nvidia-cutlass 4.2.0.0 (BSD-3-Clause, per METADATA) installs:
  - `cutlass_cppgen/` (`op/`, `backend/`, `emit/`, `epilogue/`), which is the legacy CUTLASS Python interface that emits C++;
  - `cutlass_library/heuristics.py` and `heuristics_provider.py`, which do `import nvMatmulHeuristics` for C++ kernel-library generation.
  - nvMatmulHeuristics is **not installed** locally.
  — local `site-packages/cutlass_cppgen/`, `site-packages/cutlass_library/heuristics_provider.py`
- Third-party, not NVIDIA: the installed `quack-kernels 0.6.5` (Tri Dao) has `quack/nvmmh_heuristic.py`. Its docstring says it "Queries NVIDIA's analytic heuristic library to pick tile/cluster dims based on problem shape, then selects swap_ab by comparing estimated runtimes for both orientations", using `NvMatmulHeuristicsTarget.CUTLASS3` and the 0.1.x class names. — local `site-packages/quack/nvmmh_heuristic.py`

### Inferences
- Shape-general configs for SM90 and SM120 in a CuTe DSL kernel would require calling nvMMH directly with the CUTLASS3 target and mapping its CTA/cluster/split-K output onto MegaBake's own kernel. QuACK already does this, including swapAB by comparing estimated runtimes.
- nvMMH's estimates model standalone CUTLASS3 kernels (full SM count, own smem). They do not model a megakernel phase that runs on 2 consumer warpgroups with borrowed smem. Its output is therefore a prior, not ground truth.
- Licensing: depending on nvMMH adds a proprietary runtime dependency, which is already true of the CuTe DSL wheel itself.

### Gaps
- The nvMMH Software License Agreement text was not read: it is linked from the docs but not fetched. Redistribution terms are unknown.
- It is unconfirmed whether nvMMH models SM120 CUTLASS3 configs well, e.g. the RTX 5090 / RTX PRO 6000 entries.
- No "cutlass_api" package by that name was found. The official name is "CUTLASS Operator API" (`cutlass.operators`).

## Q3. cuBLASDx / MathDx: Hopper WGMMA/TMA and Blackwell tcgen05 support, callable from a user kernel (from CuTe DSL?), shapes/precisions, license

### Takeaway
cuBLASDx is NVIDIA's official device-callable GEMM library. As of 0.8.0 (in MathDx 26.10.0) it supports WGMMA, TMA, 1SM/2SM UTCMMA (tcgen05), clusters, a pipelined/persistent GEMM API, and SM103, SM120 and Rubin. It is C++ (headers plus an LTO fatbin) and proprietary, and nothing documents calling it from CuTe DSL. Wiring it in would mean compiling a C++ wrapper to LLVM bitcode and linking it through CuTe DSL's `cute.ffi`/`extern` `BitCode` mechanism. That path is unverified.

### Cited Findings
- cuBLASDx 0.8.0 adds:
  - "functional support for the Rubin architecture, including SM107";
  - BlocksPerCluster "enabling TMA multicast and 2SM UTCMMA";
  - suggested UTCMMA tile M "any multiple of 64, up to 256";
  - pipelines that accept fewer K tiles than pipeline depth;
  - a new `22_persistent_cluster_gemm` example;
  - a fix for an SM100 all-NaN bug with beta=0. — [cuBLASDx release notes](https://docs.nvidia.com/cuda/cublasdx/release_notes.html)
- 0.7.0 adds Blackwell "3-way warp specialization and TMEM multi-staging for persistent kernel construction", and returns `pipeline->get_device_handle()` to kernels. Breaking renames: `suggest_device_pipeline`→`suggest_pipeline`, `make_device_pipeline`→`make_pipeline`. — [cuBLASDx release notes](https://docs.nvidia.com/cuda/cublasdx/release_notes.html)
- 0.6.0:
  - minimum CUDA 13.0 and no Volta;
  - "SM120 now correctly emits TMA instructions";
  - SM103 integral UTCMMA removed;
  - the default `mathdx::cublasdx` target links `libcublasdx.fatbin`, so projects "must now set CUDA_SEPARABLE_COMPILATION ON" plus IPO, while a header-only `mathdx::cublasdx_no_lto` target serves GEMM-only use;
  - accumulator types restricted to `__half`, `float`, `double`, int32/int64. — [cuBLASDx release notes](https://docs.nvidia.com/cuda/cublasdx/release_notes.html)
- 0.5.0: "Initial support for WGMMA, 1SM UTCMMA, TMA features" plus an experimental pipelining API. — [cuBLASDx 0.5.0 release notes](https://docs.nvidia.com/cuda/cublasdx/0.5.0/release_notes.html); search summary of [MathDx 26.10.0 release notes](https://docs.nvidia.com/cuda/mathdx/26.10.0/release_notes.html) (MathDx 26.10.0 lists cuBLASDx 0.8.0)
- cuBLASDx scope: GEMM and TRSM device routines from inside your own CUDA kernel, part of MathDx with cuFFTDx etc. — [cuBLASDx docs](https://docs.nvidia.com/cuda/cublasdx/index.html)
- The `nvidia-mathdx` PyPI wheel is at 25.6.0 (2025-11-13), license "LICENSE AGREEMENT FOR NVIDIA MATH LIBRARIES SOFTWARE DEVELOPMENT KITS" ("Other/Proprietary License"). The PyPI wheel lags the 26.x docs releases. — [PyPI JSON](https://pypi.org/pypi/nvidia-mathdx/json)
- CuTe DSL (local 4.8.0) exposes `cute.ffi(name=..., params_types=..., return_type=..., inline=True, source=BitCode(path))` and `cute.extern`. `base_dsl/ffi.py` documents "Foreign Function Interface (FFI) for Base DSL … calling external functions from DSL code … Bitcode linking integration", and `BitCode` is "an external bitcode file to link when compiling. path: Filesystem path to the .bc (LLVM bitcode) file." — local `nvidia_cutlass_dsl/dsl_packages/cutlass/cute/ffi.py`, `.../base_dsl/ffi.py`

### Inferences
- In principle, an `extern "C" __device__` wrapper around a cuBLASDx GEMM could be compiled to NVVM-compatible LLVM bitcode and called through `cute.ffi`. In practice this conflicts with MegaBake's design:
  - cuBLASDx's pipelined API owns its smem layout, warp roles (3-way specialization) and TMA descriptors;
  - it is configured at C++ compile time;
  - the newer features need the LTO fatbin (`libcublasdx.fatbin`), not plain bitcode.
- These make it a poor fit for a phase that runs on 2 consumer warpgroups with an external 128-thread producer warpgroup and borrowed smem.
- Licensing is proprietary, unlike the BSD-3 CUTLASS examples.

### Gaps
- No NVIDIA documentation or example covers calling cuBLASDx from CuTe DSL, or producing cuBLASDx LLVM bitcode suitable for `cute.ffi`. This is unverified and likely fragile.
- Release dates for cuBLASDx 0.6.0–0.8.0 are not printed on the release notes page. MathDx 26.06.x (0.7.1) and 26.10.0 (0.8.0) imply mid- and late-2026.

## Q4. cuBLAS device API / cuBLASLt device functions; CUDA Tile (cuTile Python) and CuTe DSL interop

### Takeaway
No "cuBLAS kernels as device functions" API was found as of December 2026; NVIDIA's device-side GEMM offering remains cuBLASDx. cuTile Python is mature (`cuda-tile` 1.8.1, Apache-2.0). It explicitly does not support intra-kernel interoperability, and its docs do not mention CuTe DSL, so it cannot provide GEMM phases inside a CuTe DSL megakernel.

### Cited Findings
- cuTile Python interop: "Inter-kernel interoperability refers to all interoperability concerns that do not cross the kernel boundary". Mixing tile and SIMT code in one kernel: "Intra-kernel interoperability will be supported in the future." The page does not mention CuTe DSL or cuBLASDx. — [cuTile Python interoperability](https://docs.nvidia.com/cuda/cutile-python/interoperability.html)
- `cuda-tile` on PyPI: 1.0.0 (2025-12-04) through 1.8.1 (2026-11-12), Apache-2.0, "Production/Stable". The `tileiras` extra needs CUDA toolkit >=13.2,<13.6. — [PyPI JSON](https://pypi.org/pypi/cuda-tile/json)
- Warp 1.20 can call Warp functions from cuTile kernels (experimental; cuTile ≥1.8.1, CUDA 13.5 tileiras), which shows NVIDIA building cross-DSL bridges, but none to CuTe DSL. — [Warp cuTile interop](https://nvidia.github.io/warp/v1.20/user_guide/interoperability/cutile.html)
- A search for a cuBLAS device API or megakernel GEMM API in 2025–2026 returned only cuBLASDx pages. — [cuBLASDx docs](https://docs.nvidia.com/cuda/cublasdx/index.html)

### Inferences
- cuTile is a separate compiler stack (tileiras / Tile IR), not an MLIR dialect that CuTe DSL can inline. Any cuTile GEMM would be its own launch, which is incompatible with the one-kernel design.

### Gaps
- GTC 2026 cuTile talk content (e.g. [gtc26-s81433](https://www.nvidia.com/assets/nvod/md/gtc26-s81433.md)) was not read.
- A cuBLASLt "device function" announcement could exist behind release notes that were not searched. None was found.

## Q5. Official guidance or examples for composing CuTe DSL GEMM mainloops into persistent or fused kernels (megakernels, device tile schedulers, dynamic persistence, CLC)

### Takeaway
NVIDIA ships building blocks but no megakernel example:
- static, runtime and CLC dynamic persistent tile schedulers in `cutlass.utils`;
- `cute_ext` mainloop and epilogue helpers;
- DSMEM cluster mailboxes;
- an experimental Task Scheduling framework with `work_tile_loop` and a split-K tutorial;
- a launch option explicitly "recommended for inlined mega-kernels".

### Cited Findings
- CUTLASS 4.6.0 says launch option `smem_merge_branch_allocs` "merge[s] shared memory allocations across mutually exclusive code branches, which is recommended for inlined mega-kernels to reduce total footprint". The launch `smem` setting now defaults to auto-deduced (`None`). — [CHANGELOG 4.6.0](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- CUTLASS 4.7.0 "Introduced the Task Scheduling framework … static analysis of execution schedules for warp-specialized kernels. Compilation stops when known concurrency issues are detected." The local API exports `schedule`, `domain_loop`, `work_tile_loop` ("optional persistent work-tile loop"), `consumer_work` and `producer_work`. — [CHANGELOG 4.7.0](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md); local `cutlass/experimental/task_scheduling/__init__.py`
- Task Scheduling tutorials on GitHub `main`:
  - `03_persistent_scheduling_dynamic_domain_ts`;
  - `06_gemm_split_k_fp16_ts`;
  - `07_group_pipeline_ts/02_merge_gemm.py`, `03_merge_gemm_resadd.py`, `04_fork_load_gemm_act.py` (fusing GEMM with other stages). — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1)
- The CLC dynamic persistent scheduler ships in the wheel as `cutlass.utils.dynamic_persistent_tile_scheduler.ClcDynamicPersistentTileScheduler`. Example: `cute/blackwell/kernel/dense_gemm/dense_gemm_persistent_dynamic.py`. Older C++ docs describe Blackwell CLC tile schedulers. — local file; [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1); [CHANGELOG 3.x CLC entry](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- `cute_ext.mainloop_mma` takes `k_tile_start/k_tile_end` and producer/consumer pipeline objects as arguments, i.e. it is designed to be called from a user's kernel body. — local `cutlass/cute/experimental/utils.py`
- Rubin `cute_ext` examples include `dense_gemm_persistent_data_driven.py`, and `run_b2b_gemms_tma_report_valid.py` covers back-to-back GEMMs. The Operator API adds "data-driven synchronization (Rubin)". — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1); [operators/README.md](https://github.com/NVIDIA/cutlass/blob/main/operators/README.md)
- A search of the full `main` tree for "megakernel" found no file. — [GitHub tree API](https://api.github.com/repos/NVIDIA/cutlass/git/trees/main?recursive=1)

### Inferences
- Pieces MegaBake could adopt instead of forking whole examples:
  - `cutlass.utils` schedulers, as data-structure references (MegaBake supplies its own work items);
  - `cute_ext.mainloop_mma` with explicit K ranges, for SM100 split-K;
  - the Operator API split-K reduction strategies, as BSD-3 source.
- All of these are in "experimental" namespaces, so they carry more churn risk than core `cute.*`.
- There is no Hopper (WGMMA) equivalent of `mainloop_mma` in `cute_ext`. Hopper still requires forking `hopper/dense_gemm_persistent.py`.

### Gaps
- No NVIDIA blog post or GTC talk specifically on CuTe DSL megakernels was found or read.
- How Task Scheduling interacts with externally provided smem and work queues was not checked.

## Q6. nvidia-cutlass-dsl release cadence through 2026 and breaking changes relevant to vendoring

### Takeaway
The cadence is fast: about one minor release every 4–8 weeks, with backported patches (4.0.0 June 2025 → 4.9.0 December 2026). Each minor release has brought behavioural or API changes that affect forked kernels, though 4.9.0 introduced a formal four-minor-release deprecation window. Pinning plus a snapshot-diff tool, as MegaBake does now, remains necessary.

### Cited Findings
- PyPI `nvidia-cutlass-dsl` release dates:

  | Version | Date |
  |---|---|
  | 4.0.0 | 2025-06-06 |
  | 4.1.0 | 2025-07-21 |
  | 4.2.0 | 2025-09-15 |
  | 4.2.1 | 2025-09-23 |
  | 4.3.0 | 2025-11-21 |
  | 4.3.1–4.3.5 | 2025-11-28 to 2026-01-09 |
  | 4.4.0 | 2026-02-14 |
  | 4.4.1 | 2026-02-27 |
  | 4.4.2 | 2026-03-16 |
  | 4.5.0 | 2026-05-06 |
  | 4.5.1–4.5.3 | through 2026-07-08 |
  | 4.6.0 | 2026-07-02 |
  | 4.6.1–4.6.3 | through 2026-08-26 |
  | 4.7.0 | 2026-08-05 |
  | 4.7.1 | 2026-08-26 |
  | 4.8.0 | 2026-09-21 |
  | 4.8.1 | 2026-10-16 |
  | 4.9.0 | 2026-12-02 |

  Classifiers: "Development Status :: 4 - Beta", "Other/Proprietary License"; CUDA 12 and 13 libs. — [PyPI JSON](https://pypi.org/pypi/nvidia-cutlass-dsl/json). The CHANGELOG gives slightly different tag dates, e.g. 4.8.0 on 2026-09-17 and 4.9.0 on 2026-12-01. — [CHANGELOG](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- Breaking or behavioural changes relevant to forked GEMMs:
  - **4.6.0:**
    - `cute.copy` now auto-inserts `elect_one` for bulk copies, and "Nesting elect_one will cause functionality issues".
    - Removed `cute.core.ThrMma`, `cute.core.ThrCopy` and `cute.make_fragment` (use `cute.make_rmem_tensor`).
    - Launch `smem` now auto-deduced.
  - **4.8.0:** opt-in `cute_ext` compiler pipeline (`CUTE_DSL_USE_EXTENSION_COMPILER=1`), which "will become the default in the future, no earlier than 4.10" and under which "generated PTX/SASS may differ".
  - **4.9.0:**
    - `%` and `//` migrate to Python semantics (`--divmod-semantics=python|legacy`; legacy still default).
    - "`epilogue_tma_store` no longer drains the TMA-store pipeline on return … Callers must call `tail()`".
    - A "Breaking correctness fix" requires `cute_ext.tma_update(tensor)` for device-dynamic TMA tensors.
    - New deprecation policy (four-minor window; breaking changes only at a major version).

  — [CHANGELOG](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- Each release is "tested against" downstream packages: FlashAttention, QuACK, FlashInfer, cuDNN-Frontend and PyTorch commits are listed in 4.7.0. — [CHANGELOG 4.7.0](https://github.com/NVIDIA/cutlass/blob/main/CHANGELOG.md)
- License split (FAQ): "CuTe DSL components available on Github and via the nvidia-cutlass-dsl Python pip wheel are released under the 'NVIDIA Software End User License Agreement (EULA)'", while "CuTe DSL samples and Jupyter notebooks, released on GitHub are provided under the BSD 3-Clause License". — [CuTe DSL FAQ](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/faqs.html)
- The local wheel's `licenses/LICENSE` is the "NVIDIA Software License Agreement". It permits distributing "python files in the Software package in source format as incorporated into a software application" with "material additional functionality". Source files in `cutlass/utils/gemm/` carry `SPDX-License-Identifier: LicenseRef-NvidiaProprietary`. — local `site-packages/nvidia_cutlass_dsl-4.8.0.dist-info/licenses/LICENSE`, `.../cutlass/utils/gemm/__init__.py`

### Inferences
- Vendoring BSD-3 example and Operator API sources is clean. Vendoring helper code out of the wheel (`cutlass.utils.*`, `cute.experimental.*`) carries EULA conditions: it must stay inside a larger app and keep the NVIDIA notice.
- MegaBake is at 4.8.0, two releases behind 4.9.0 (4.8.1, 4.9.0). Upgrading to 4.9 touches:
  - the `epilogue_tma_store` `tail()` semantics, if any forked SM100 epilogue uses `cutlass.utils.gemm.sm100.epilogue_tma_store` or the `cute_ext` version;
  - divmod warnings.

  The 4.10 compiler-pipeline switch is the next known risk.

### Gaps
- It was not verified which `epilogue_tma_store` (`cutlass.utils.gemm.sm100` or `cute_ext`) the 4.9.0 `tail()` change applies to.
- The 4.9.0 wheel was not inspected locally; only the 4.8.0 install was.
