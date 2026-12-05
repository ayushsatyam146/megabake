# quack GEMM bodies in the megakernel: plan, evidence, and session prompt

Status (2026-12-05): the POC passed and step 1 is partly done (G0 measured at 11.56 µs against quack's 6.3 µs per o_proj phase; stages explain about 1 µs). Steps 2-4 are implemented behind `MEGABAKE_QUACK_GEMM=1` (`bodies/cuda/sm90/quack_gemm.py`, `quack_table.py`, the `quack_sm90` provider and its codegen seam). The generated table megakernel compiles for SM90 with the paired, bias and residual-C variants, and passes the GPU correctness tests. On the current 132-SM H200 the integrated Llama-3.2-1B decode cell moves from 1697.6 µs on unmodified `HEAD` to 1670.9 µs with the quack body (median of three runs, −1.6% kernel time; per-GEMM phase speedups are 1.39-2.08×; see `SOL_roadmap.md`). One-token decode needed a padded TMA atom (a static N=1 atom is degenerate), and Llama's `(tokens, 1, hidden)` residual is matched as quack's C operand. The otherwise idle body warps now prefetch the next table GEMM's first-wave
weights into L2 while a phase runs (`MEGABAKE_QUACK_PREFETCH`, default on,
512 B/row). A single-process three-way A/B gives the integrated result: the
body alone is +0.7% versus G0, the prefetch is −1.6%, and the total is
−0.9% kernel time on this 132-SM cell. Split-K and 60-SM re-measurement remain.
This file is self-contained. Paste the prompt in section 0 into a new session.

---

## 0. Prompt for a new session (copy everything in the block)

```
Read docs/quack-gemm-integration.md completely, then docs/SOL_roadmap.md and
docs/architecture.md. Then implement the plan in section 4 of
quack-gemm-integration.md, step by step, in the MegaBake repo (/workspace/megabake).

Goal: replace the tensor-core GEMM *body* (mainloop, pipeline and epilogue) of MegaBake's table-launch GEMM
phases (provider g0_range, kernel src/megabake/bodies/cuda/sm90/cutlass_gemm.py
HopperWgmmaGemmPersistentKernel, a fork of CUTLASS dense_gemm_persistent.py) with
quack 0.6.5's GemmSm90 machinery (already installed in .venv; quack/gemm_sm90.py),
which runs the same decode GEMMs about 2x faster. Keep MegaBake's shell: the
work-item ranges, gmem TMA descriptor tables (gemm.py table_descriptor /
build_table_descriptors), borrowed shared memory, grid barriers, fused epilogues
(paired SiLU*up, residual, bias, split-K reduction) and the 384-thread layout
(256 body threads + 128-thread producer warpgroup, setmaxnreg 216/64; quack with
tile_M 64 runs in the 256 body threads: 1 MMA warpgroup + its TMA warp). The pattern to copy is FlashDecodeSm90 (src/megabake/bodies/cuda/sm90/
flash_decode.py + flash_attention.py). It vendors FlashAttention's Hopper kernel
by replacing only the kernel shell (prepare / phase_descriptors / run, with gmem
tensormaps and lent smem) and calling upstream methods unchanged.

Step 1 is mostly done (see section 4): G0 config tuning cannot close the gap,
so start at step 2 (the QuackGemmSm90 shell). Re-run tools/quack_poc/g0_stack.py as the baseline.
Plug in through the existing table-GEMM hook (bodies/catalog.py table_gemm,
modelled on bodies/cuda/sm100/table.py and Sm100TmaGemm); section 4, "Step 2
seam", gives the exact interface. Copy quack's whole kernel() structure, its
TMA-store epilogue included, not only mma/load_tma: the mainloops are the same
design as G0's, so the speed is in the parts around them.

Rules:
- The GPU is a 60-SM H200 MIG slice time-shared with another tenant. Compare
  kernel_time_us / torch.profiler kernel time, never wall time.
- Check correctness with the existing GPU tests (MEGABAKE_RUN_GPU_TESTS=1):
  tests/gpu/test_table_gemm.py, test_gemm_range_body.py,
  test_static_cache_decode.py, test_task29_transformer_block.py,
  test_task31_full_model.py, plus tests/unit.
- Gate the new path behind an env flag (MEGABAKE_QUACK_GEMM=1, default off until
  it wins end to end), the way MEGABAKE_FLASH_DECODE gates flash decode.
- Don't commit unless asked. Report measured numbers in the formats of the tables
  in sections 2-3 of the doc, and update docs/SOL_roadmap.md with them.
- Keep quack unmodified, and don't monkeypatch it in production code. Monkeypatching
  is for the POC only (tools/quack_poc/). Subclass or call its methods instead.
```

---

## 1. Why: GEMMs are the SOL blocker

Llama-3.2-1B, ctx 1024, batch 32 decode, flex attention on FlashAttention decode:

| | value |
|---|---|
| MegaBake kernel | about 2,406 µs |
| SOL floor on this 60-SM slice (2.31 TB/s) | about 1,541 µs |
| GEMMs' share of the gap to SOL | 61% |

Phase profile per layer (`tools/phase_profile.py --cta --sol`). The profile is
inflated about 1.12x by timers; multiply by 0.894 for real kernel time.

| interval kind | span per interval (profiled) | SOL per interval | MB per interval |
|---|---|---|---|
| gemm (qkv, o_proj), 2 per layer | 14.6 µs | 4.7 µs | 11.0 |
| norm+gate_up (gate_up paired SiLU + down) | 75.7 µs | 43.6 µs | 102 |
| attention | 57.9 µs | 28.9 µs | 68 |
| final_gemm (lm_head) | 282 µs | 228 µs | 534 |

That is about 94 µs per layer of GEMM in real time, against about 66 µs for quack
(below).

## 2. Evidence: standalone quack vs cuBLAS (cold weights, kernel time)

`tools/quack_poc/quack_oproj.py` (calls `gemm_tuned.fn` with an explicit
`GemmConfig`, `split_k=None`, and rotates more than 512 MB of weight copies so
reads come from HBM):

| shape (M,K,N) | best quack config | quack | cuBLAS | SOL |
|---|---|---|---|---|
| o_proj 32,2048,2048 | swap_ab, tile (64,32), split_k 1 | 6.3 µs | 7.2 | 3.7 |
| qkv 32,2048,3072 | swap_ab, tile (128,32) | 8.1 | 8.5 | 5.6 |
| gate_up 32,2048,16384 | swap_ab, tile (64,32) | 35.2 | – | 29.6 |
| down 32,8192,2048 | swap_ab, tile (64,32) | 17.8 | 20.6 | 14.8 |

All configs: pingpong=False, cluster 1x1, static persistent scheduler. MegaBake's
in-kernel o_proj, measured with a light timer, is about 12.1 µs, so about 2x slower.

## 3. Evidence: quack's unmodified body inside a megakernel-like kernel

`tools/quack_poc/poc_sandbox.py` (one GEMM) and `poc_chain.py` (a layer's GEMMs).
The outer kernel is 60 CTAs x 384 threads with a 216/64 register split. Quack's
raw `GemmSm90.kernel.__wrapped__` is traced inline via `cute.jit`, with these
trace-time patches:
- `setmaxregister_*` → no-op;
- `use_pdl=False`;
- `cute.arch.block_idx`/`grid_dim` remapped x → z (quack's static scheduler uses z);
- an arena `SmemAllocator`: one smem buffer that each phase bump-allocates from
  offset 0. Without it, inlined copies get separate buffers and overflow smem;
- `_compute_stages` capacity reduced by the megakernel's own smem.

| GEMM | quack standalone | quack body in sandbox |
|---|---|---|
| o_proj | 6.33 µs | 6.34 |
| qkv | 8.34 | 8.24 |
| down | 17.97 | 17.71 |
| gate_up | 35.19 | 35.18 |

Variations on o_proj:
- 64 KB megakernel smem reserved: 6.22 µs.
- 160 KB reserved: 8.76 µs (fewer stages).
- No register split: 6.27 µs.
- 3 inlined phases (arena): correct.

Chains in ONE launch with MegaBake's `counting_grid_barrier`
(`megabake.runtime`) between phases:

| chain | one launch | separate quack launches | + L2 prefetch of next weights in barrier gap (2 KB/row) |
|---|---|---|---|
| qkv → o_proj | 14.03 µs | 14.28 | 13.92 |
| gate_up → down | 52.81 | 53.16 | 52.47 |
| o_proj → gate_up → down | 59.76 | 59.68 | 58.94 |

Conclusions:
1. **The win is the body.** It runs at standalone speed in the megakernel, so
   about 66 µs per layer against MegaBake's about 94. Projected: −440 µs, so the
   kernel goes from about 2,406 to about 1,960 µs.
2. **Barriers and cross-phase prefetch are second order.** Chaining costs nothing
   compared with separate launches, and the L2 prefetch saved only 0.3–0.8 µs per
   chain. A smem ring on top is a later, small optimisation.
3. **The pure sandbox does not scale.** All four GEMMs in one launch failed with
   `CUDA_LAUNCH_INVALID_CONFIG`, while every subset of up to three GEMMs worked.
   The likely cause is the 4 KB kernel-parameter limit, since each body carries
   its TMA descriptors by value. 64+ GEMM phases need descriptors from a gmem
   table, which MegaBake's G0 path (`table_descriptor`) and FlashDecode already
   have. Hence an owned shell, with upstream methods called underneath.
4. **The POC did not cover these fused parts:** rms_norm into the gate_up and qkv
   A operand, the residual add (quack supports C / `beta`, so `D = A@B + C`), the
   paired SiLU*up epilogue (quack has gated/act GEMM variants, see
   `quack/gemm_act.py` and the related files), and lm_head (N = 128k).

## 4. Implementation plan

### Step 1: attribute the 2x gap. PARTLY DONE (2026-12-04), results first
`tools/quack_poc/g0_stack.py` (16 distinct `Linear(2048, 2048)` at batch 32, residual
adds, table launch, so weights are cold) measures MegaBake's G0 at **11.56 µs per
o_proj phase**, barrier included. The bodies are `g0_range_swapab_32x64` and
`_epilogue`. Quack in the sandbox takes 6.3 µs at the same 32-tile count.

Capping quack's smem to emulate fewer stages (`PREFIX_KB` in `poc_sandbox.py`):

| smem reserved | quack o_proj |
|---|---|
| 100 KB | 6.55 µs |
| 120 KB (about G0's 8-stage budget) | 7.04 µs |
| 140 KB | 7.85 µs |

So **stage depth explains only about 1 µs of the 5.3 µs gap.** The rest is in
G0's structure: work split, ring/producer protocol, epilogue, and possibly the
k-tile size. A G0 retune will not close it, so go to step 2. If you want the
remaining attribution, profile both with `ncu` on the single-linear stack
(`LAYERS=1`), comparing DRAM throughput, stall reasons, and the issued TMA
bytes per CTA in flight.

More step 1 findings (later on 2026-12-04):
- **Fixed cost vs slope.** `g0_stack.py` with LAYERS=2 gives 27.0 µs and LAYERS=32
  gives 363.2 µs, so the **slope is 11.2 µs per o_proj phase.** The gap to quack's
  6.3 µs is real, not kernel-prologue overhead.
- **The stack test doesn't exercise the ring.** It launches **48 CTAs x 256
  threads, with no producer warpgroup and no ring** (ncu: Threads 12288). That is
  why `MEGABAKE_RING_PAGES` 8 or 32 changed nothing. The real Llama kernel runs 60
  CTAs with the producer. To test G0 with its ring, force the worker count or use
  the real model.
- **ncu works on the MIG slice only with `--clock-control none`**, for example:
  `ncu --clock-control none --kernel-name regex:megabake_kernel --launch-skip 4
  --launch-count 1 --section SpeedOfLight --section WarpStateStats ...`
  - G0 stack: DRAM throughput 29.7%, 112 regs, 214 KB smem, 16.9 cycles per
    issued instruction.
  - quack sandbox: DRAM throughput 49% (launch ramp included), 216 regs, 230 KB
    smem, 12.7 cycles per issued instruction.
  - Next: `--section SourceCounters` on both, to see where G0's warps stall.
- **quack's mainloop (`GemmSm90.mma`, `GemmBase.load_tma`) is the standard
  CUTLASS pipeline**, the same design as G0's (both forks of
  dense_gemm_persistent). So copying quack's mainloop alone may not buy the 2x.
  The difference is in the parts around it: stage count (about 1 µs), the
  TMA-store epilogue vs G0's per-thread `direct_store`, and the work
  split/scheduler. Copy quack's whole `kernel()` structure, epilogue included,
  not just `mma`/`load_tma`, so the shell reproduces the POC's speed.
- `tools/gemm_stages.py` (G0 per-stage stamps) is broken: it imports
  `benchmarks.full_model`, which no longer exists. Fixing that import is a cheap
  way to get G0's per-item breakdown.

Original step 1 notes:
quack's GemmSm90 and MegaBake's G0 kernel both descend from CUTLASS's
`dense_gemm_persistent.py`, so find which differences cost the time:
- **Stages:** G0 fixes `TABLE_GEMM_SHARED_BYTES` = 8 stages of 64x64x64 plus 4
  epilogue stages. quack fills smem (`_compute_stages`): for (64,32) swap_ab
  that's many more, smaller stages.
- **Tile:** G0 uses `swapab_32x64`. quack's best is (64,32) or (128,32) with
  swap_ab, meaning tile_M is over weight rows.
- **k-tile size**, the epilogue (G0's `_store_tile` / `_store_paired_tile` per-thread
  stores vs quack's TMA store), and the producer ring (`produce_table`,
  `_ring_*`) against quack's `load_tma` pipeline.
- **Work split:** G0's range split vs quack's static persistent tile order.

How: compile MegaBake on a single `nn.Linear(2048, 2048)` at batch 32 (table
launch; see `tests/gpu/test_table_gemm.py` for how to build one) and time it with
rotated weights. Then vary the G0 knobs (`MEGABAKE_SPLIT_K`,
`MEGABAKE_SWAP_AB_MAX_ROWS`, the stage count) to see how much of the 2x a config
change recovers. If most of it, the cheap path is to retune G0 and stop. Otherwise
go to step 2.

### Step 2 seam (found 2026-12-04): the pluggable table-GEMM hook
MegaBake already has a plug-in point for alternative table GEMMs, used by
Blackwell. **Use it instead of editing G0:**
- `src/megabake/bodies/catalog.py` `table_gemm(provider_name)` returns a plugin
  module (today only `sm100.table` for provider `"sm100_tma"`), and
  `is_table_gemm()` accepts it. Add `"quack_sm90"` → a new
  `bodies/cuda/sm90/quack_table.py`.
- The plugin module interface (copy `bodies/cuda/sm100/table.py`):
  - `validate_launch(event_schedule, table)`
  - `widen_selection(selection, threads)`
  - `descriptor_splits(splits)`
  - `arrange_operands(activation, weights, output)`: swap-AB form is
    `(*weights, activation, output.t())`
  - `codegen_config(body, program)` returns `(tile, splits, bias, fused, paired,
    swap_ab)`, or raises ValueError to reject
  - `table_import()`: must import `build_table_descriptors` and
    `table_descriptors` under those names
  - `table_definition(spec, tile, epilogues)`: the `_gemm_{v} = ...` line
  - `source_object()`
- Codegen uses it at `codegen.py` ~786 (selection), ~1004 (`codegen_config`),
  ~1679 (definition), ~2167 (imports), and `compiler.py` ~3035 (operands). With a
  plugin present, **every** table GEMM in the launch goes through it, because the
  definitions loop replaces all variants. So the plugin must also serve paired
  gate_up (or the region must leave the table GEMM path).
- The kernel-class contract, from `sm100/tcgen_gemm.py` `Sm100TmaGemm`:
  - `shared_storage`: a `@cute.struct`; codegen allocates
    `_gemm_scratch = SmemAllocator().allocate(_gemm_0.shared_storage)`.
  - `prepare(a, b, c, max_active_clusters)` (host jit) returns
    `((a_atom, a_tensor, b_atom, b_tensor, tiled_mma, cta_layout, a_layout,
    b_layout), (c_atom_or_None, c_tensor, epi_layout_or_None), sched_params)`.
  - `build_table_descriptors(prepared, descriptors, gemm, a_addr, b_addr, c_addr,
    mnk, c_m_major, splits[, second_a_addr])`: warp-collective. For each operand,
    `copy_tensormap` then `update_tma_descriptor` into
    `table_descriptor(descriptors, gemm, operand, gmem)`.
  - `run_table(prepared, storage, descriptors, rotated_block, split_state=None,
    c_address=None, epilogue_state=None, ...)`: `descriptors` = (A, B, C, second A)
    generic tensormap pointers. Tiles are `rotated_block, rotated_block + workers,
    ...`.
  - Fused-epilogue convention (`_finish_value` in tcgen_gemm.py):
    `epilogues[kind - 1](acc_f32, acc_1_f32, o0=token, o1=feature, tensors)`, with
    `kind, tensors = epilogue_state()`.
- Thread fit: quack with tile_M = 64 has `mma_warp_groups = 1`, so
  `threads_per_cta = 256`: MMA warps 0-3 and the TMA producer at warp 4. This
  fits MegaBake's 256 body threads exactly, and the megakernel's own producer
  warp (8) only serves G0 runner variants. Paired gate_up: run quack's mainloop
  twice per tile (gate rows via descriptor 0, up rows via descriptor 3) into two
  accumulators, then the paired epilogue.

### Step 2: `QuackGemmSm90` shell (the FlashDecode pattern)
New file `src/megabake/bodies/cuda/sm90/quack_gemm.py`:
- `class QuackGemmSm90(GemmDefaultSm90)` (from `quack.gemm_default_epi`),
  constructed host-side with `Float32` accumulation, bf16, tile, cluster (1,1,1),
  `pingpong=False`, `is_persistent=True`, and split_k.
- **`prepare(...)`** (host, inside the megakernel's jit): run the part of
  `GemmSm90.__call__` before the launch (setup attributes, smem layouts, template
  TMA atoms, epilogue params). Factor it by calling quack's helpers, or by
  capturing the kernel args the way `poc_chain.py` does with a `kernel` override
  on the subclass, which is legitimate in a subclass.
- **`phase_descriptors` / descriptor writes:** per GEMM phase, write A/B/D(/C)
  tensormaps into MegaBake's gmem descriptor table (`gemm.py`
  `build_table_descriptors`, `TABLE_DESCRIPTORS_PER_GEMM`) and make the TMA copies
  use them. quack builds copies with `copy_utils.tma_get_block_copy_fn(atom, ...)`;
  pass the descriptor pointer through (check its `tma_desc_ptr` support), or
  override `load_tma` in the subclass.
- **`run(...)`**: the device shell. It copies quack's `kernel()` body structure,
  with these differences:
  - no `SmemAllocator()`: storage comes from the smem MegaBake lends
    (`union_shared_storage` / `table_gemm_shared_bytes` in `gemm.py`; the
    producer-ring slots);
  - no setmaxnreg (MegaBake already did 216/64);
  - no PDL;
  - named barrier IDs mapped away from MegaBake's: 0 = CTA, 7 = producer start,
    8 = INIT, 1–6 = FlashAttention. quack's `NamedBarrierGemm` starts at 1, which
    is fine inside a GEMM phase if every quack barrier completes before the phase
    ends; check `quack/gemm_base.py`;
  - a work-tile scheduler over MegaBake's item range: subclass quack's static
    scheduler the way `flash_decode.py` `MegakernelItemScheduler` does
    (`first, first+stride, ...`), not blockIdx.z;
  - mbarrier init per phase, with a proxy fence and CTA barrier between phases
    (the POC's `fence_proxy("async.shared")` + sync).

  Then call quack's `load_tma`, `mma`, epilogue methods and pipelines unchanged.
  Measure register fit under 216: the POC ran fine with the 216/64 split.
- **Epilogues:** map MegaBake's fused epilogues onto quack's epilogue mixins:
  - residual: C operand, beta = 1;
  - bias: rowvec/colvec broadcast;
  - paired SiLU*up: quack's gated GEMM class, if it fits; otherwise keep
    MegaBake's `_store_paired_tile` math on quack's accumulator fragment;
  - split-K: quack SERIAL turnstile needs a semaphore and workspace in phase
    scratch (`ScratchContract`).

### Step 3: provider and codegen
- `QuackGemmBodyProvider` next to `G0RangeBodyProvider` (`gemm.py`), registered in
  `bodies/cuda/sm90/__init__.py` before G0, gated by `MEGABAKE_QUACK_GEMM`. Its
  rejection reasons cover anything not supported yet (e.g. paired, fold
  epilogues), so those regions fall back to G0.
- Config choice: per shape, pick quack's best config from a small table
  (section 2) or `quack.nvmmh_heuristic` / its autotuner offline. No hand-tuned
  per-shape kernels.
- codegen (`codegen.py` around the G0 emission, lines ~351, ~1643, ~2599): emit
  `QuackGemmSm90(...)` symbols and phase calls the way flash decode is emitted
  (`codegen.py` ~2042).

### Step 4: validate and measure
- Correctness: the GPU tests listed in the prompt, plus a new
  `tests/gpu/test_quack_gemm.py` (single linear, residual, paired, split-K, against
  torch).
- Perf, comparing kernel_time_us:

  ```
  python benchmarks/backend_compare.py --model meta-llama/Llama-3.2-1B \
    --contexts 1024 --batch 32 --attentions sdpa flex_attention --out <json>
  python tools/phase_profile.py --model meta-llama/Llama-3.2-1B --mode decode \
    --attention flex_attention --context 1024 --batch 32 --cta --sol --out <json>
  ```

  Targets:
  - "gemm" intervals: about 14.6 µs → about 7 µs (profiled);
  - norm+gate_up: 75.7 → about 57;
  - kernel: 2,406 → under 2,000 µs.

### Step 5 (later): ring and Blackwell
- Only after step 4: a smem prefetch of the next phase's first k-tiles in the
  barrier gap, an A-style edit of the producer. Expected gain is small (section 3).
- sm100: quack has `gemm_sm100.py` with the same structure, and MegaBake has
  `tests/gpu/test_blackwell_gemm.py`. Repeat the same shell there.

## 5. Pitfalls already hit
- `gemm_tuned(config=...)` raises inside the autotuner: use `gemm_tuned.fn`. Pass
  `split_k=None`, or the default `split_k=1` overrides `config.split_k`.
- With L2-hot weights o_proj looks like 4.6 µs. Always rotate weights.
- quack JIT cache: `QUACK_CACHE_ENABLED=0` for patched experiments. The in-memory
  `@jit_cache` keys on config, not shape: `_compile_gemm.__wrapped__` bypasses it,
  and `quack.gemm._gemm_plan_cache` caches plans.
- cuDNN SDPA needs `benchmarks.backend_compare._pin_wheel_cudnn` (system cuDNN on
  `LD_LIBRARY_PATH`).
- The disk is shared and fills up. Clean `/tmp/torchinductor_*` and quack's cache
  if ENOSPC.
- Running a script as `__main__` that is also imported by generated code creates
  two module copies: alias it in `sys.modules`.
