# Skinny-M decode GEMM/GEMV design and how megakernels embed GEMMs as tasks (as of 2026-12-04)

Scope: the design of decode-shaped GEMMs (M = 1..64) and megakernel precedents. Other researchers cover the quack, CUTLASS-official, FlashInfer/vLLM/SGLang/TRT-LLM/Inductor/DeepGEMM library surveys, so those are left out here.

Method:
- Web search and fetch of primary sources: blogs, arXiv, NVIDIA docs.
- Direct reads of the Megakernels and Mirage source, pulled from GitHub raw on 2026-12-04.
- Labels used throughout: "measured" means the source reports a measurement; "claim" means a statement with no shown data.

Project context, read-only:
- MegaBake's o_proj runs 32 tiles on 60 CTAs at ~16 µs per tile, against a 3.7 µs SOL.
- The per-CTA HBM share on the 60-SM H200 slice is 38.5–79 GB/s, depending on how many CTAs are busy.
- Forcing split-K regressed by +430 µs in the untimed kernel.
- Source: /workspace/megabake/docs/SOL_roadmap.md.
- The README also records an external full-H100 run of Llama-3.2-1B decode: MegaBake 1,784 µs/token, hand-written CUDA graphs + PDL 980 µs, HazyResearch megakernel 966 µs (/workspace/megabake/README.md).

---

## Q1. Decode-shaped GEMM/GEMV design: CUDA-core GEMV vs tensor-core swapAB; split-K vs stream-K vs many small split-N tiles; reported bandwidth utilization

### Takeaway
At M = 1..16 the hardware unit matters little; what matters is keeping every SM's load pipeline full and never draining it between tiles.
- The best published decode megakernel (Hazy, H100, 78% of HBM bandwidth) uses CUDA-core matvecs on Hopper. It reports tensor cores as only marginally useful on Blackwell at batch 1.
- MPK uses tensor-core swapAB (wgmma on Hopper, tcgen05 on Blackwell) for batch ≤16.
- Both cut each linear into many small output-row blocks: 16 rows (Hazy) or a 64-row atom (MPK). Each SM streams a contiguous range of blocks through one persistent multi-stage pipeline.
- Hazy also splits K and reduces with TMA `store_add` straight into the residual stream, so the split-K reduction and the residual add are one operation.
- I found no rigorous published table of "% of HBM peak versus M" for cuBLAS, TRT-LLM or other skinny GEMMs on H100, H200 or B200.

### Cited findings

**Hazy "No Bubbles" megakernel (blog 2025-05-27)**
- Fuses Llama-1B decode into one kernel.
- Measured: uses **78% of H100 memory bandwidth**, "under 1 ms" per forward pass.
- Claim: ~2.5× faster than vLLM and >1.5× faster than SGLang on H100.
- B200: <680 µs per forward pass, >3.5× vLLM.
- Their roofline: 3.35 TB/s ÷ 2.48 GB of weights ≈ 1,350 forward passes/s on H100.
- Claim: vLLM and SGLang "use at most 50%" of H100 bandwidth on this workload.
- [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)

**Hazy, tensor cores vs CUDA cores**
- Tensor cores were "marginally helpful on Blackwell" for this work; "on Hopper, CUDA cores are preferred."
- [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)

**Hazy B200 time breakdown (~600 µs total)**

| Item | Time |
|---|---|
| Storing, consistency checks and activation loads (~500 ns per load/store) | ~250 µs |
| RMSnorm + matvec (95% of it matvec) | ~200 µs |
| Waiting on weights (40% of it in the LM head) | ~30 µs |
| Warp sync (async barriers ~60 ns each) | ~40 µs |
| Setup and other | ~80 µs |

- At batch 1 on B200, fixed per-instruction costs dominate, not FLOPs.
- [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)

**Hazy matvec design, from source** (`demos/low-latency-llama/matvec_pipeline.cuh`, `matvec_adds.cu`)
- One pipeline stage is a 16-output-row × 2048-K weight block: 4 shared-memory pages of `st_bf<16,512>`, 64 KB per stage.
- `INPUT_PIPELINE_STAGES = 3` and `OUTPUT_PIPELINE_STAGES = 3`, out of 13 × 16 KiB pages.
- One loader lane issues the TMA loads.
- Each consumer warp owns a K-slice (`REDUCTION_DIM_PER_WARP = hidden_dim / NUM_CONSUMER_WARPS`) and computes partial dot products. Partials are reduced across warps through a small fp32 scratch (16 floats per warp).
- An instruction carries `(layer, start_block_idx, end_block_idx, reduction_block_idx)`. One instruction streams `iters = end - start` consecutive 16-row blocks through the same pipeline, so a CTA does not restart its pipeline per block.
- `reduction_block_idx` selects a 2048-wide K chunk: split-K, as used by the 8192-K down projection.
- The output goes out with `kittens::tma::store_add_async` (bulk reduce-add) into the residual activations.
- Completion is an `atomicAdd(&g.Bar[{layer, opcode-1, 0}], inst.iters)`.
- The code is hard-wired to hidden_dim = 2048. A comment reads "assumed to be N by 2048 (X@W.T)", and the producer `expect_bytes` is `bf16*2048*16`.
- [matvec_pipeline.cuh](https://github.com/HazyResearch/Megakernels/blob/main/demos/low-latency-llama/matvec_pipeline.cuh); [matvec_adds.cu](https://github.com/HazyResearch/Megakernels/blob/main/demos/low-latency-llama/matvec_adds.cu); [llama.cuh](https://github.com/HazyResearch/Megakernels/blob/main/demos/low-latency-llama/llama.cuh)

**MPK Hopper decode linear, from source** (`tasks/hopper/linear_swapAB_hopper.cuh`)
- The weight is the wgmma M operand and the batch is N. `MMA_ATOM_N = 8` for batch ≤8, else 16. `static_assert(BATCH_SIZE <= 16)`.
- 1 consumer warpgroup plus 1 TMA producer warpgroup.
- Output atom of 64 weight rows. K tile = TMA box width with swizzle 128B (64 cols); `Kstages` is a template parameter.
- Optional TMA residual load fused into the epilogue; optional `SplitK` flag.
- Every dimension (`BATCH_SIZE`, `OUTPUT_SIZE`, `REDUCTION_SIZE`) is a compile-time template parameter, so it is generated per shape.
- [linear_swapAB_hopper.cuh](https://github.com/mirage-project/mirage/blob/mpk/include/mirage/persistent_kernel/tasks/hopper/linear_swapAB_hopper.cuh)

**MPK Blackwell decode linear** (`tasks/blackwell/linear_sm100_mpk.cuh`)
- CuTe C++ `SM100_MMA_F16BF16_SS` (tcgen05) with TMEM accumulators.
- The weight/output dimension is MMA_M and the batch is MMA_N (swapped; the mA layout is `(OUTPUT_SIZE, REDUCTION_SIZE)`).
- `NUM_AB_STAGE = 8` by default; a `SplitK` template flag; MMA tile K = 4 × K16.
- There are also FP8 SM100 linears (`linear_fp8_sm100*.cuh`, `fp8_group_gemm_sm100.cuh`, a `linear_fp8_1d2d` blockwise-scaled variant).
- [mirage mpk branch tree](https://github.com/mirage-project/mirage/tree/mpk/include/mirage/persistent_kernel/tasks/blackwell)

**Split-K vs data-parallel at M = 1..16 (Triton W4A16 on H100, arXiv 2402.00025)**
- Claim: split-K gives an average 124% speed-up (peak 295%) over a data-parallel decomposition.
- A secondary summary page reports, at M=1 with split_k=8, 2.46 vs 1.10 TFLOPS and achieved DRAM bandwidth of 313 vs 161 GB/s. Those bandwidths are tiny next to H100's 3.35 TB/s; this is a fused-dequant kernel, so the numbers are relative evidence only.
- [arXiv 2402.00025](https://arxiv.org/pdf/2402.00025v2); [summary](https://www.emergentmind.com/topics/splitk-partial-fusion)

**Thin GEMMs, FP8 vs BF16 on H100 (arXiv 2502.01070)**
- FP8 and BF16 throughputs are "nearly identical" in thin-GEMM cases, attributed to data-movement overhead.
- Measured achievable H100 HBM bandwidth: ~2.6 TB/s, against the 3.35 TB/s spec.
- An FP8 skinny kernel therefore needs explicit design to turn its halved bytes into time.
- [arXiv 2502.01070](https://arxiv.org/html/2502.01070v2)

**Achievable HBM ceiling on H100 (UT Austin study)**
- An ERT microbenchmark reached 2,832 GB/s, 84.5% of the 3,350 GB/s spec.
- The same study's roofline shows FP16 GEMV on CUDA cores hitting the memory slope before the CUDA-core compute roof for 8K/32K GEMVs.
- So "% of spec" numbers top out around 85–90%.
- [UT Austin paper](https://lca.ece.utexas.edu/pubs/Hanindhito_AcceleratingMLWorkloads.pdf)

**Marlin (arXiv 2408.11743)**
- Tensor-core mma.sync with 4-bit weights stays memory-bound and reaches ~3.9× over FP16 up to batch 16–32 on A10.
- Rule of thumb: <25–50 tensor-core MACs per 4-bit weight keeps the near-ideal speed-up.
- It says prior GEMV-style kernels approach the optimum only at batch 1 and "degrade quickly" as batch grows.
- Evidence for tensor cores (mma.sync, not wgmma) once M ≥ ~4–8. These are A10 numbers, not H100.
- [Marlin paper](https://arxiv.org/html/2408.11743v1); [Red Hat blog](https://developers.redhat.com/articles/2024/04/17/how-marlin-pushes-boundaries-mixed-precision-llm-inference)

**AutoMegaKernel (arXiv 2606.09682, June 2026; CUDA-core warp-per-row GEMV)**
- Measured on an RTX 5090 Laptop: ~460 GB/s, 63% of measured peak (731 GB/s), 51% of spec (896 GB/s).
- cuBLAS's ceiling is ~90% of measured peak.
- On A100/H100 its int8 path trails cuBLAS.
- A simple CUDA-core GEMV is far from cuBLAS-class unless carefully pipelined.
- [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1)

**Hazy throughput megakernel (Llama-70B, TP8, H100, 2025-09-28)**
- Uses tensor-core GEMM instructions, "each instruction computes a tile of the output matrix", with a pipeline shape quoted as "(128 x 64 x 256)".
- Instruction-to-instruction pipelining cut the gap between matmul stages from ~10.2 µs to ~3.4 µs ("over 7%" runtime on those instructions).
- The dynamic global work queue was worth 14.2% (31,516 vs 27,033 decode TPS at batch 8,192).
- [Hazy TP blog](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)

### Inferences

**The per-tile fixed cost dominates, not the MMA type.**
- MegaBake's o_proj is 32 tiles of ~256 KB (8 MB / 32).
- At the measured ~58 GB/s per CTA with 32 CTAs busy, one tile would stream in ~4.4 µs; the measurement is ~16 µs. Roughly 10+ µs is fixed cost: pipeline fill, prologue, epilogue drain, tile-scheduler overhead.
- Hazy's design addresses exactly this. Many small (16-row, 64 KB) blocks are grouped into one instruction per SM, and the pipeline is filled once per instruction, not once per block. The epilogue (16 outputs) is tiny and overlaps the next block's loads, with 3 output stages.
- The MegaBake analogue is a "persistent split-N" work item: a contiguous range of narrow N-blocks streamed through one producer/consumer pipeline with no drain between blocks. This is not more CUTLASS tiles.

**Narrow N per block (16–64 weight rows) is what makes balance possible on 60 or 132 SMs.**
- 2048/16 = 128 blocks, or 2048/64 = 32 blocks.
- Under swapAB, the wgmma M dimension is the weight-row dimension and must be 64 per warpgroup. A 64-row atom with 2 consumer warpgroups gives a 128-row minimum per tile, which forces large tiles on 2048-wide projections.
- Two ways round this:
  - Use 1 consumer warpgroup per tile and run 2 tiles concurrently.
  - Have the 2 consumer warpgroups split K, not N: intra-CTA split-K with an smem reduction. This mirrors Hazy's per-warp K-slice reduction.

**Split-K across CTAs is attractive only when the reduction is free.**
- Hazy avoids a separate reduction pass and any workspace by bulk-reduce-adding into the residual stream (bf16, order-nondeterministic).
- MegaBake's forced split-K regressed, probably because of the extra workspace round-trip and the separate reduce/fixup. That cost is not inherent to splitting K.
- The trade-off: bf16 atomic accumulation changes numerics relative to cuBLAS/Inductor, which matters for MegaBake's fp32-distance decode check.

**CUDA-core vs tensor-core crossover (inference; not directly measured by any source found):**
- M = 1..~4: CUDA-core warp dot products with TMA-fed smem are competitive or preferred on Hopper (Hazy).
- M ≥ ~8: tensor-core swapAB with N_mma = 8 or 16 (MPK; Marlin's evidence for mma.sync).
- At M = 32–64 a CUDA-core GEMV would need 32–64 FMAs per weight element. Hopper's CUDA-core FP32 rate (~67 TFLOPS on H100 SXM per NVIDIA specs; not fetched here, treat as approximate) makes that compute-bound near 1 TB/s. So MegaBake's batch-32 cell should stay on tensor cores.

**FP8 weights halve bytes but not fixed costs.** The ~equal FP8/BF16 thin-GEMM throughput in 2502.01070 suggests fixed costs dominate there too. FP8 gains need the same persistent split-N structure.

### Gaps
- No primary source found reporting cuBLAS, cuBLASLt, TRT-LLM or gpt-fast skinny-GEMM bandwidth as % of HBM peak versus M = 1..64 on H100, H200 or B200. The PyTorch gpt-fast and TRT-LLM GEMV-plugin numbers were not fetched within the call budget.
- No direct head-to-head measurement of CUDA-core vs wgmma/tcgen05 GEMV at M = 1, 8, 16, 32, 64 on one GPU was found. The crossover above is inferred.
- No published stream-K vs split-K vs split-N comparison specific to M ≤ 64 decode on Hopper was found. The nvMatmulHeuristics API does enumerate stream-K and segment-K modes; see Q4.
- I did not see the exact per-layer `OUTPUT_SIZE` (task width) MPK's builder picks for Llama-style shapes. The paper says task count is proportional to SM count by default.

---

## Q2. Megakernel precedents: how GEMM/GEMV is a device task, where the code comes from, licenses

### Takeaway
Every production megakernel found writes its own GEMM/GEMV task bodies, specialized at compile time or by hand.
- **Hazy Megakernels** (MIT): hand-written ThunderKittens CUDA matvec, hard-wired to Llama-1B dims.
- **MPK** (Apache-2.0): its own TMA/wgmma swapAB for Hopper. It also has a variant that wraps a CUTLASS `CollectiveMainloop` with MPK's TMA and smem.
- **AutoMegaKernel**: its own CUDA-core GEMV.

None of them calls an unmodified library kernel. The reusable parts are CUTLASS/CuTe building blocks: collective mainloops, MMA atoms, pipelines and TMA helpers.

The common embedding contract is:
1. The runtime hands the task shared memory: pages or a fixed region.
2. The task gets a work descriptor: output block range plus K range.
3. The task waits on input counters/events before loading.
4. It signals completion by an atomic increment (or an event trigger) after its stores are visible.

### Cited findings

**Hazy Megakernels (HazyResearch/Megakernels)**
- License **MIT**; last push 2026-05-26 (GitHub API). ThunderKittens is also MIT, last push 2026-09-12. [GitHub API](https://api.github.com/repos/HazyResearch/Megakernels)
- Execution model: instruction schedules are built ahead of time in Python. Each SM runs a sequence of instructions through an interpreter derived from the ThunderMLA infrastructure.
- Llama-1B instruction set (7): fused RMSNorm+QKV+RoPE, attention, attention reduction, O-proj+residual, RMSNorm+up-gate+SiLU, down-proj+residual, RMSNorm+LM head. [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- Shared memory: on H100 the first 213 kB is 13 pages of 16 KiB. Instructions request and release pages explicitly, and released pages pass to the next instruction so its loads can start early. [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
- In source, a matvec instruction supplies a `release_lid` page-release order that depends on `iters % 3`, so pages free in the order the next instruction can use them. [matvec_pipeline.cuh](https://github.com/HazyResearch/Megakernels/blob/main/demos/low-latency-llama/matvec_pipeline.cuh)
- Synchronization: global int counters, zero-initialized. An instruction increments on completion and waits for dependency counters to reach targets.
  - The MLP intermediate is produced and consumed in 4 chunks with separate counters, so the down-projection waits only for its chunk. [Hazy blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
  - In source: a spin `while (*(volatile int*)&g.Bar[{layer, prev_opcode-1, reduction_block_idx}] < EXPECTED)`, then `atomicAdd(..., inst.iters)` after `tma::store_async_wait()`. [matvec_adds.cu](https://github.com/HazyResearch/Megakernels/blob/main/demos/low-latency-llama/matvec_adds.cu)
- Framework: separate `include/controller/{controller,instruction_fetch,page_allocator,semaphore_constructor}.cuh`, `loader.cuh`, `consumer.cuh`, `storer.cuh`, and a Python `megakernels/instructions.py` with latency and throughput demos. The GEMV/GEMM bodies are per-model demos (`demos/low-latency-llama/*.cu`), not a library. [repo tree via GitHub API](https://github.com/HazyResearch/Megakernels)
- Throughput variant (Llama-70B TP8): tensor-core GEMM tiles as instructions; loader, consumer and storer roles. Dependencies are "at the granularity of 128 output rows" for some ops, through atomic global flags. A dynamic global work queue claims instructions with an atomic counter, and instructions from different ops are interleaved.
  - Measured: 23,468 vs 19,170 tok/s total vs SGLang (>22%). [Hazy TP blog](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main)

**MPK, Mirage Persistent Kernel (CMU; arXiv 2512.22219, OSDI '26)**
- Repo license **Apache-2.0**; `mpk` is the default branch, last pushed 2026-12-04 (GitHub API). [GitHub API](https://api.github.com/repos/mirage-project/mirage); [paper](https://arxiv.org/html/2512.22219v1); [OSDI page](https://www.usenix.org/conference/osdi26/presentation/cheng)
- The compiler lowers the model to an SM-level task graph ("tGraph"): tasks on individual SMs, with fine-grained event dependencies. Optimizations: event fusion, graph normalization, graph linearization. [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- The paper says compute tasks pair a PyTorch reference with the Mirage superoptimizer, which searches a thread-block graph and emits CUDA. In the repo, however, the Hopper and Blackwell linear tasks are hand-written CUDA/CuTe templates (`linear_hopper.cuh`, `linear_swapAB_hopper.cuh`, `linear_sm100_mpk.cuh`, `linear_fp8_sm100*.cuh`, `moe_linear_swapAB_hopper.cuh`), plus older Ampere `linear_cutlass.cuh`. [repo tree](https://github.com/mirage-project/mirage/tree/mpk/include/mirage/persistent_kernel/tasks)
- `tasks/cute/hopper/gemm_ws_mpk.cuh` defines `linear_cutlass_ws_hopper<CollectiveMainloop, ...>`. It includes CUTLASS's `sm90_tile_scheduler.hpp`, `pipeline.hpp` and `reg_reconfig.h`, but feeds MPK's own TMA descriptors and smem pointers. It carries the comment "non-persistent, so we can use a union". This is the precedent for embedding a CUTLASS collective inside a megakernel task. [gemm_ws_mpk.cuh](https://github.com/mirage-project/mirage/blob/mpk/include/mirage/persistent_kernel/tasks/cute/hopper/gemm_ws_mpk.cuh)
- Shared memory: paged, 32 KB pages (5, 7 and 7 pages per SM on A100, H100 and B200). A task acquires pages and releases them; once it releases one it cannot acquire more. [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- Work: by default task count is proportional to SM count. Users can set parallelization degree per output dimension. Matmul outputs tile along rows and columns to minimize device-memory loads. [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- Runtime: SMs split into workers and schedulers, for example 128 workers + 16 schedulers on a 132-SM H100 (4 SMs reserved for schedulers). Workers dequeue tasks and trigger events; JIT and AOT task launch are combined. [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- Results (paper):

| Comparison | Result |
|---|---|
| Single-batch vs kernel-per-operator systems | 1.0–1.7× |
| Qwen3-8B on A100 | 14.5 → 12.5 ms/token (bound ~10 ms) |
| 8×H100 vs SGLang/vLLM | 1.1–1.4× |
| Cross-task pipelining of Qwen3-8B final linear on B200 | 1.2–1.3×, "even outperforms cuBLAS" (no number given) |
| Batch sizes evaluated | 1–16 |

  [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)

**AutoMegaKernel (RightNow AI, arXiv 2606.09682, 2026-06-08)**
- A cooperative-launch CUDA megakernel generated per model by an agent harness, over hand-written, frozen, per-architecture "micro-kernels".
- GEMV: CUDA-core warp-per-row, serial K loop, `cp.async`, tunables `cols_per_warp`, `N_tile`, `threads` and `cp.async` depth. No tensor cores, no split-K.
- Sync: monotonic uint32 counters with acquire spins, and `grid.sync()` only at entry and exit.
- Results: trails cuBLAS on A100/H100; bf16 1.13× slower than CUDA-graphed cuBLAS on RTX 5090.
- Code is open source at RightNow-AI/AutoMegaKernel; the code license is not stated in the paper.
- [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1)

**TileRT (tile-ai ecosystem; beta Nov 2025)**
- Secondary sources say it statically unfolds the whole decode graph into one persistent "Engine Kernel" on NVIDIA. Used in production for Zhipu GLM.
- Claim: up to 500 tok/s/user on one B200 decode server. It serves one in-flight request per decode node.
- [SemiAnalysis](https://newsletter.semianalysis.com/p/ultra-high-interactivity-on-nvidia); [ABI Research](https://www.abiresearch.com/market-research/insight/7788430-tilert-support-in-vllm-could-improve-gpu-i)
- vLLM's AMD FlyDSL "MonoKernels" (2026-11-18) are "inspired by TileRT" and use a persistent fixed grid working through stages. [vLLM blog](https://vllm.ai/blog/2026-11-18-flydsl-monokernels)
- TileLang itself (tile-ai/tilelang): GitHub reports license NOASSERTION (the API could not classify it); the repo was last pushed 2026-12-04. [GitHub API](https://api.github.com/repos/tile-ai/tilelang)

**Other megakernel papers seen in search but not read**
- MegaOps (arXiv 2611.16248, 2026-11-13, Lin/Oh/Singh): "kernel overlapping framework with PyTorch-like modularity and megakernel performance", evaluated on H100 and A100. The PDF body was not extractable.
- Mixture-of-Kittens: MoE megakernel for NVL72s (arXiv 2609.36070).
- [MegaOps](https://arxiv.org/pdf/2611.16248); [Mixture-of-Kittens](https://arxiv.org/pdf/2609.36070)

### Inferences

**What a vendored GEMM must provide to be embeddable.** Common to Hazy, MPK and MegaBake:
- (a) A device-function entry with no grid/cluster assumptions and no `setmaxnreg` or CTA-wide sync of its own. MegaBake's FlashAttention integration already had to strip these.
- (b) Smem passed in as a base pointer or page list, with a static byte budget known at compile time. Ideally it supports early release of smem (Hazy) or a fixed sub-region (MPK's union trick).
- (c) A work descriptor of `(n_block_range, k_range, batch rows)`, not a library-owned tile scheduler.
- (d) Externally owned mbarriers/pipeline state, or a pipeline that can stay alive across consecutive work items. This is what removes the per-tile fill/drain cost.
- (e) An epilogue hook for residual add, bias, activation, or reduce-add for split-K.
- (f) A completion callback so the megakernel can do the release-store or atomic counter.

**Where shape-genericity lives.** Shape-generic code in all precedents means template/constexpr specialization per shape, generated by a compiler (MPK) or a Python schedule builder (Hazy). No precedent uses runtime-shape GEMMs inside a megakernel. That matches MegaBake's static-shape compile.

**Licensing.**
- MPK (Apache-2.0) and Megakernels/ThunderKittens (MIT) are both permissive and vendorable.
- They are CUDA C++, not CuTe DSL, so MegaBake would port designs rather than vendor code.
- MPK's `gemm_ws_mpk.cuh` shows the CUTLASS-collective-wrapping approach; the CuTe DSL equivalent would wrap CUTLASS Python DSL mainloop pieces the same way.

### Gaps
Not researched within the budget, so no claims are made about them:
- ThunderKittens 2.0, ThunderMLA, Modular MAX.
- Any CuTe-DSL-native megakernel project (Tri Dao lab, Together AI). No public CuTe DSL megakernel turned up in searches.
- TileRT's GEMM implementation and license, and whether its code is public: I found only secondary coverage.
- MegaOps internals: the PDF was unreadable via fetch.

---

## Q3. GEMV collections usable as references or vendor sources (M = 1..16, BF16 and FP8)

### Takeaway
I found no standalone, high-quality, permissively licensed GEMV collection with published H100/B200 HBM-utilization numbers within this scope. The strongest concrete references are the decode-linear task bodies inside megakernels:
- Hazy `matvec_pipeline.cuh`: MIT, CUDA-core, TMA-fed, Hopper. Measured as part of a 78%-of-bandwidth end-to-end kernel.
- MPK `linear_swapAB_hopper.cuh`: Apache-2.0, wgmma, batch ≤16.
- MPK `linear_sm100_mpk.cuh`: Apache-2.0, tcgen05.
- MPK `linear_fp8_sm100*.cuh`: Apache-2.0, FP8 Blackwell.
- Marlin: Apache-2.0 per its repo, not verified here. Mixed-precision mma.sync, memory-bound up to batch 16–32.

### Cited findings
- Hazy matvec, MIT: [matvec_pipeline.cuh](https://github.com/HazyResearch/Megakernels/blob/main/demos/low-latency-llama/matvec_pipeline.cuh)
- MPK linears, Apache-2.0, the files listed above: [mirage mpk tasks](https://github.com/mirage-project/mirage/tree/mpk/include/mirage/persistent_kernel/tasks)
- Marlin's batch-1..32 memory-bound tensor-core design: [Marlin repo](https://github.com/IST-DASLab/marlin); [paper](https://arxiv.org/html/2408.11743v1)
- AutoMegaKernel's GEMV is a caution: 63% of measured peak on RTX 5090 vs ~90% for cuBLAS. [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1)

### Inferences
- For FP8 at M ≤ 16 on Hopper, the MPK Hopper tree shows no FP8 linear; the FP8 linears are SM100-only. A Hopper FP8 decode body would need adapting from library sources other researchers cover (DeepGEMM, TRT-LLM).

### Gaps
- The gpt-fast, TRT-LLM `weightOnlyBatchedGemv`, FlashInfer and quack GEMV kernels were out of scope or not fetched; other researchers cover the libraries.
- No reliable GEMV % of HBM figure for H200 or B200 was found.

---

## Q4. Published heuristics for automatically choosing tile/split configs for skinny GEMMs

### Takeaway
NVIDIA's **nvMatmulHeuristics** is the only published, reusable analytic heuristic found. It is a pip-installable module integrated with CUTLASS 4.2+. It returns a short ranked list of configurations, including tile shape, cluster shape and split-K mode (none, in-place, out-of-place, stream-K, segment-K), for a given shape, dtype and GPU. It is labelled early-access/experimental and covers dense f8/f16/f32 GEMM on Hopper and Blackwell. Megakernel projects use simpler rules: MPK sets task count proportional to SM count, Hazy uses a hand-built Python schedule.

### Cited findings
- nvMatmulHeuristics: predicts configs, then builds only those kernels and autotunes them with `cutlass_profiler`.
  - Claim: reaches 104% of an exhaustive-search baseline on a GEMM set.
  - Example output shows `splitK(4)` and `splitK(1)` with estimated runtimes.
  - [NVIDIA blog](https://developer.nvidia.com/blog/improving-gemm-kernel-auto-tuning-efficiency-on-nvidia-gpus-with-heuristics-and-cutlass-4-2/)
- API split-K kinds include none, in-place, out-of-place, stream-K and segment-K. [API reference](https://docs.nvidia.com/cuda/nvidia-matmul-heuristics/api.html)
- CUTLASS integration knobs: `CUTLASS_LIBRARY_HEURISTICS_PROBLEMS_FILE`, `..._CONFIGS_PER_PROBLEM`, and `CUTLASS_LIBRARY_HEURISTICS_GPU` (for example H100_SXM5) for offline builds. Experimental; dense GEMM only. [CUTLASS heuristics docs](https://docs.nvidia.com/cutlass/4.7.0/media/docs/cpp/heuristics.html)
- MPK: task count proportional to SM count by default, with the tiling chosen to minimize device-memory loads. [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1)
- AutoMegaKernel uses an agent "autoresearch" loop over GEMV knobs and schedule. Measured: 1.25–1.72× over its own default schedule. [arXiv 2606.09682](https://arxiv.org/html/2606.09682v1)

### Inferences
- nvMatmulHeuristics assumes a standalone kernel owning the whole GPU. A megakernel phase shares SMs and smem with a pre-set worker count.
- Its ranked list could seed MegaBake's candidates. MegaBake's own calibrated per-CTA bandwidth model, plus a per-tile fixed-cost term fitted from the measured 16 µs vs ~4.4 µs o_proj gap, is likely the better predictor inside the megakernel.
- Neither Hazy nor MPK publishes a cost model for this.

### Gaps
- Triton/Inductor decode heuristics, such as the decode split-K/GEMV templates in Inductor's mm autotune configs, were not examined here; another researcher covers Inductor.
- No published cost model was found that includes per-tile pipeline fill/epilogue cost for persistent megakernel phases.
- No independent evaluation of nvMatmulHeuristics on M ≤ 64 shapes was found.
