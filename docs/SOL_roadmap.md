# SOL roadmap: what is costing us decode time, and what to fix first

**Date:** 2026-12-03 · **Code:** `main` at `9157ca3` (barrierless work removed; kept on branch `barrierless-backup` and in `git stash`) · **Cell:** Llama-3.2-1B, flex attention, decode batch 32, context 1024 · **GPU:** H200 MIG 3g slice, 60 SMs, 2.31 TB/s

## Summary

The kernel takes **2,608 µs**. The SOL floor is **1,536 µs**, so we run at **59% of SOL** and lose **~1,070 µs per token**.

Grid barriers are not the problem. Their release time is ~56 µs per token, and removing them entirely (the barrierless tape runtime) saved 21 µs (0.8%). The time is lost **inside the bodies**:

- **Decode attention is half the gap.** It reads its KV at about half of each SM's fair share of HBM bandwidth, and its 256 items leave 16 SMs doing a fifth pass while 44 wait.
- **The GEMMs lose most of the rest.** Their work is cut into too few, too large pieces, and each piece pays a fixed start-up and epilogue cost. A CTA working on one tile reads 19–28 GB/s, while HBM would give it 38–58 GB/s.

Fixing the items below in order could take this cell to roughly **1,750–1,800 µs (85–88% of SOL)**. That figure is modelled from measured parts, not measured; see [the target](#what-the-fixes-add-up-to).

## Status: rank 1 landed for SDPA (2026-12-03) and flex_attention (2026-12-04)

Decode attention now runs FlashAttention's CuTe-DSL Hopper kernel inside the megakernel when the captured numerics are PyTorch SDPA's or flex_attention's (`FLASH_NUMERICS`):
- **Provider:** `flash_decode`, in `bodies/cuda/sm90/flash_attention.py`.
- **Kernel:** `bodies/cuda/sm90/flash_decode.py`, built on the upstream `flash-attn-4` release (`flash_attn.cute.flash_fwd_sm90`).

Measured on this cell with `--attention sdpa`, untimed, both builds passing the decode check:

| Build | Kernel | % of SOL | Attention per layer (light timer) |
|---|---|---|---|
| `MEGABAKE_FLASH_DECODE=0` (previous body) | 2,621 µs | 57.8% | 61.7 µs |
| FlashAttention body | **2,384 µs** | **63.4%** | **47.4 µs** |

That is **−237 µs per token**. FlashAttention alone, standalone on the same shape and slice, takes 45 µs, so the remaining overhead inside the megakernel is about 2 µs per layer.

**What it took**
- **Only the kernel shell is changed.** FlashAttention's mainloop, online softmax and PackGQA Q/O paths are unchanged. The changes are:
  - shared memory from the caller: K/V stages in the lent ring memory, 144 keys per stage at 72 KB;
  - per-layer K/V TMA descriptors, written on device;
  - a scheduler over the phase's `(batch, KV head)` items;
  - no `setmaxnreg` and no CTA-wide sync of its own.
- **Upstream O aliasing.** Upstream aliases O onto Q's shared memory and releases Q before its epilogue. That is safe with one tile per CTA, but under a persistent schedule the next Q load overwrote O, so O has its own 8 KB.
- **A one-pass pre-pass.** The RoPE'd query rows and the new K/V cache rows are written in one pass over the CTA's elements, with one fence and barrier. The first version did two CTA syncs per item and cost ~7 µs per layer (54.1 → 47.4 µs).
- **A latent register-budget hang** (`codegen.BODY_REGISTERS`, fixed):
  - The role split asked for 256 × 224 + 128 × 64 = 65,536 registers.
  - A 384-thread CTA's pool is at most 168 × 384 = 64,512.
  - ptxas had been dropping the `setmaxnreg` instructions from these kernels. Once it kept them (FlashAttention tiles of 128+ keys), the body warps waited forever at kernel entry. The budget is now 216.
- **No wgmma serialization side effect:** the GEMM intervals are unchanged within 1 µs.

**Scope**
- **SDPA and flex_attention numerics only** (`flash_attention.FLASH_NUMERICS`, an explicit set; any other policy is refused, even one field away).
  - flex_attention's uncompiled reference rounds *normalized* probabilities to BF16, FlashAttention the unnormalized `exp(s − m)` it feeds to P·V. Scores, statistics and accumulator are FP32 in both. Compiled flex (Inductor's `flex_attention`/`flex_decoding` templates, the baseline) rounds as FlashAttention does, so flex is admitted (2026-12-04).
  - HF eager rounds scores to BF16 and stays on the `attention` provider.
  - Windows, flex `score_mod`/`mask_mod` and bound masks are still refused by the other checks in `_flash_rejection`.
- The flex_attention cell this document measures (decode check passing, untimed, 2026-12-04, cuDNN SDPA on):

| Build | Kernel | vs Inductor flex (2,437 µs) | Attention interval (`--cta`, 16 layers) |
|---|---|---|---|
| Previous body (`attention_stateful_decode_rows`) | 2,611 µs | 0.93× | 1,038 µs, 44% of SOL |
| FlashAttention body | **2,387–2,406 µs** (3 runs) | **1.01–1.02×** | **927 µs, 50% of SOL** |

  The previous body also failed the decode check by one near-tie token (fp32 gap 0.1866 against a 0.1795 limit); the FlashAttention body passes.

**Still open in attention**
- Rank 2's wave tail: 256 items on 60 SMs, so 16 CTAs run a fifth item.
- FlashAttention's split-KV + combine measured slower standalone (3 splits: 108.8 µs + 2 µs), so the tail needs the key-range work list below, not upstream's split.

## Status: quack Hopper GEMM body landed behind `MEGABAKE_QUACK_GEMM` (2026-12-05)

The table-launch Hopper GEMM body is now quack 0.6.5's `GemmSm90` in a
MegaBake-owned shell (`bodies/cuda/sm90/quack_gemm.py`, provider
`quack_sm90`), off by default:
- **Kept:** the work-item ranges, gmem TMA descriptor table, lent shared
  memory, grid barriers, fused epilogues (residual as quack's C operand,
  bias, paired SiLU·up) and the 256 body + 128 producer-thread layout.
- **Changed:** quack's mainloop, pipeline, R2S + TMA-store epilogue instead
  of G0's ring/direct store; unsplit (quack split-K is not implemented).
- **One-token decode:** a static N=1 TMA atom is degenerate, so the atom is
  built one box wide (N≥16) and the descriptor is updated to the real shape.
- **Residual matching:** a `(tokens, 1, hidden)` fused operand (Llama's
  residual layout) is now loaded as quack's C operand by TMA.

Measurements below are on the current machine, which reports **132 SMs**, not
the 60-SM MIG slice used by the rest of this document. Do not compare absolute
numbers across the two without re-running on the same slice.

**Per GEMM phase, `tools/quack_poc/g0_stack.py`** (16 distinct linears, batch 32,
cold weights, kernel time, residual-add epilogue included):

| shape (M,K,N) | G0 µs/phase | quack µs/phase | speedup |
|---|---|---|---|
| o_proj 32,2048,2048 | 12.06 | 7.03 | 1.72× |
| qkv 32,2048,3072 | 12.14 | 7.38 | 1.64× |
| gate_up 32,2048,16384 | 28.95 | 20.81 | 1.39× |
| down 32,8192,2048 | 33.31 | 16.02 | 2.08× |

**Full model, `benchmarks/backend_compare.py`** (Llama-3.2-1B, decode,
batch 32, context 1024, flex_attention, cold weights per token). Median of
three runs each, with the unmodified `HEAD` tree as the true A/B baseline
(this shared GPU drifts ~1–2% between runs):

| build | kernel_time_us | pipelined_call_us | synced_call_us | % of SOL (pipelined) |
|---|---|---|---|---|
| `HEAD` (no changes) | 1697.6 | 1737.8 | 2141.1 | 46.5% |
| current tree, quack off (G0) | 1698.0 | 1740.1 | 2137.4 | 46.4% |
| current tree, quack on (before prefetch) | **1670.9** | **1713.9** | **2090.0** | **47.1%** |

So the separate-process table puts the quack body at **−26.7 µs of kernel time
(−1.6%) versus `HEAD`** (−51.1 µs, −2.4%, on the synchronized call). The default
G0 path is unchanged within noise. Individual runs ranged 1640–1673 µs for
quack and 1693–1710 µs for G0; separate processes drift ~1–2%, so the
controlled interleaved measurements below are the reliable deltas.

**Cross-phase prefetch and strided CTA mapping (2026-12-05).** The quack shell
warm the next table GEMM's first-wave weight rows into L2 from otherwise idle
body warps (`MEGABAKE_QUACK_PREFETCH`, 512 B/row). A lone table GEMM with fewer
units than half the grid can map its active CTAs as `item * stride`
(`MEGABAKE_STRIDED_PHASES`, on by default for the quack path) so they spread
over GPCs/L2 partitions. A single-process four-way A/B, rotating the build
order over five profiled rounds, gives the authoritative result:

| build (median kernel time) | µs | vs G0 |
|---|---:|---:|
| G0 | 1322.3 | — |
| prefetch only | 1327.4 | +5.0 µs (+0.4%) |
| strided only | 1319.9 | −2.4 µs (−0.2%) |
| **prefetch + strided** | **1314.0** | **−8.3 µs (−0.6%)** |

The individual knobs are not additive and sit inside run-to-run noise; only the
combined build trends positive, at about **−0.6% kernel time**. An isolated
stack still shows prefetch helping o_proj 7.05 → 6.90 µs and down 16.03 → 15.62
µs, with gate_up neutral. Larger prefetch prefixes (8–16 KB) hurt gate_up.

**Absolute-time gap is clocks, not cache position.** The 1,314 vs 1,654 µs
readings are not comparable across runs on this shared GPU. In one process at
1980 MHz SM clock: CUDA-graph build 1426.7/1426.8/1427.0 µs for fixed
position 0, fixed position 80 and advancing position; direct build
1438.0/1434.2/1436.0. Cache position changes <1 µs and CUDA graphs ~10 µs. The
GPU starts at 345 MHz idle and boosts to 1980 MHz under load, while the other
tenant changes the effective rate, so only interleaved A/B deltas are valid.
The integrated paired gate/up has **128 active output tiles** (`tiles_m =
8192/64 = 128`, `tiles_n = 1`) with a 128-row MMA tile (64 gate + 64 up),
atom `(1,1,1)`, one MMA warpgroup, not 64.

**Other 132-SM checks (same day).**
- **Attention is not the regression.** `light_132sm_quack.json` ran
  `attention_flash_decode` (not the old `attention_stateful_decode_rows`):
  486.9 µs/call = 30.4 µs/layer. Standalone `flash_attn.cute` on this GPU is
  32.9 µs/layer, so the integrated attention is already at standalone speed.
  The "15.2 µs/item / 60% slower" premise does not hold here.
- **Split-K `PARALLEL` does not help.** At `(64,32)`: o_proj 5.57/7.91/7.56/7.58
  µs for split 1/2/3/4; qkv 6.07/8.45/10.27/9.92; down 14.02/15.08/14.16/13.74.
- **TMA hardware ADD is now shipped.** `memory._residual_alias_pairs` gives the
  o_proj/down output the residual workspace's bytes when the epilogue is a pure
  `residual + acc` and the residual is dead after that phase; quack then stores
  D with `CopyReduceBulkTensorTileS2GOp(ADD)` and skips the C TMA load.
  `MEGABAKE_ADD_RESIDUAL` defaults on for the quack path. Standalone ADD is
  o_proj 5.57 → 4.69 µs and down 14.02 → 13.26 µs (split 4: 12.0). A 30-second
  fresh-process A/B at ctx1024: quack without ADD 1666.7 µs, with ADD
  **1587.2 µs** (−79.5 µs, −4.8% within quack); versus G0 the total moves
  −135.3 → **−226.9 µs (−12.5%)**. Plan output L2 is 0.01516, the decode cache
  check passes, and the quack/table GPU tests pass. Multi-split ADD was tested
  standalone only: the shell still forces split 1.
- **16×32×128 / 128-CTA tile proxy** (Triton, same cold shapes): o_proj 9.03 µs
  and down 29.54 µs vs quack 5.4/13.7. The tiny-tile hypothesis is not
  supported; a full CuTe TMA prototype was not worth writing.
- **RMSNorm fold was not enabled.** It is 85.5 µs (5.2%) in 33 standalone
  phases, but this repo already measured norm folding slower
  (`decode-dataflow-plan.md` §8.9), so it needs a new vectorized design, not a
  config flip.

The gain is much smaller than the per-GEMM table because this 132-SM machine
spends most of the decode time in attention and norms, not the GEMM phases.
The isolated stack isolates the bodies; the integrated kernel only exposes the
delta that survives overlap. Per-category timings from `phase_profile.py` move
between overlapping intervals and are not a reliable attribution here.

Correctness holds for the same cell: both builds pass eager logits and greedy
token checks, and the quack build passes the fp32 teacher-forced cache/logit
check (`decode_check.passed`) when it is enabled.

Correctness on the current H200: `tests/gpu/test_quack_gemm.py` (plain, bias,
residual, paired SiLU·up, forced split-K, tokens 8/32/40/64, plus one-token
decode), `test_table_gemm.py`, `test_gemm_range_body.py`,
`test_static_cache_decode.py`, `test_task29_transformer_block.py` and
`test_task31_full_model.py` all pass with `MEGABAKE_QUACK_GEMM=1`; `tests/unit`
passes except the pre-existing `test_task31_norm_loads_its_weight_before_the_reduction`
failure that also fails on `HEAD`.

Still open for this body:
- quack split-K (the variants are forced to one split; G0 keeps split regimes);
- re-measure on the 60-SM slice, where GEMMs are a larger share of the gap;
- the smem ring/prefetch in the barrier gap (section 3 of the integration doc
  measured it as second order).

## Priority list

Ranked by **time saved per token** on this cell. **Ease runs from 1 to 10, where 10 is easiest** (small, local, low-risk) and 1 is hardest (new body or runtime, wide blast radius). Savings overlap somewhat, so do not add them up exactly.

| Rank | What is going wrong | Est. saving | Ease (10 = easy) | Depends on |
|---|---|---|---|---|
| **1** | [Attention reads KV at ~55% of the per-SM rate](#1-attention-reads-kv-at-55-of-the-per-sm-rate) — **done for SDPA (−237 µs) and flex (−205 to −224 µs), measured** | **280–370 µs** | **3** | — |
| **2** | [Attention: 256 items on 60 SMs = 5 passes where 4.27 would do](#2-attention-wave-quantization-256-items-on-60-sms) | **~170 µs** | **4** | new chunk/merge structure (shared with rank 1) |
| **3** | [MLP work split: down is one 1 MB tile per CTA, gate_up is 2.13 waves](#3-mlp-work-split-down-unsplit-gate_up-in-213-waves) | **~150 µs** | **4** | U1 |
| **4** | [Single-tile GEMMs (o_proj, q/k/v) are dominated by fixed per-tile cost](#4-single-tile-gemms-are-dominated-by-fixed-cost) | **~130 µs** | **5** | partly U1 |
| **5** | [Each RMSNorm runs in its own barrier interval](#5-rmsnorm-in-its-own-interval) | **~60 µs** | **6** | — |
| **6** | [lm_head tail below bandwidth](#6-lm_head-tail) | **~25 µs** | **7** | — |
| **7** | [Grid barriers](#7-grid-barriers-measured-small) | **~21 µs** (measured) | **2** | — |
| U1 | [Unblocker: forcing split-K costs +430 µs in the untimed kernel](#u1-unblocker-split-k-regresses-only-in-the-untimed-kernel) | enables 3 and 4 | **7** (to diagnose) | — |

**Ranks 1 and 2 are one project.** Chunking attention with today's body made it much slower (see [rank 2](#2-attention-wave-quantization-256-items-on-60-sms)). The structure that removes the wave tail, independent chunks with a last-arriver merge, is the same structure the new mainloop needs. See [Plan for ranks 1 and 2](#plan-for-ranks-1-and-2).

**If you want quick wins first**, take them in this order:
1. U1: a diagnosis, which unblocks ranks 3 and 4.
2. Rank 4.
3. Rank 5.
4. Rank 3.

Run the attention project (ranks 1 + 2) in parallel, because it is the largest win and the longest job. Leave rank 7 for last.

---

## Where the time goes

Per-layer times from the light interval timer (`MEGABAKE_PHASE_TIMER=1`, no `--cta`). Its total matches the untimed kernel. There are 16 layers per token.

| Step | Measured per layer | SOL per layer | Gap per token | Share of gap |
|---|---|---|---|---|
| Attention | 63.1 µs | 29.3 µs | ~540 µs | ~51% |
| gate_up + down (one interval) | ~56.5 µs | 44.2 µs | ~197 µs | ~19% |
| o_proj | ~12.1 µs | 3.8 µs | ~133 µs | ~12% |
| 2 × RMSNorm | 4.8 µs | 0.24 µs | ~73 µs | ~7% |
| q/k/v | 9.0 µs | 5.7 µs | ~53 µs | ~5% |
| lm_head + tail (once per token) | ~272 µs | 231 µs | ~41 µs | ~4% |

o_proj and down share a category in the profile, so their split is apportioned by tile count and is approximate.

**HBM bandwidth available per CTA** (calibrated machine model on this slice). This explains why idle SMs are a smaller loss than they look, and why slow CTAs are a large one:

| Busy CTAs | Total GB/s | Per CTA GB/s |
|---|---|---|
| 8 | 630 | 79 |
| 32 | 1,867 | 58 |
| 48 | 2,170 | 45 |
| 60 | 2,308 | 38.5 |

**Gap split from the CTA-timer build** (`--cta --sol`). Shares hold even though that build inflates absolute times by ~17%:

| Cause | µs | Share |
|---|---|---|
| Body: CTAs busy, but below bandwidth | 848 | 56% |
| Idle: CTAs with less or no work while the slowest finishes | 579 | 38% |
| Sync: barrier release + start skew | 89 | 6% |
| …of which barrier release | 56 | 4% |

Even with zero idle and zero sync, today's bodies cap the kernel at **~65% of SOL**. The bodies must get faster; rescheduling alone cannot get us there.

---

## 1. Attention reads KV at ~55% of the per-SM rate

**Saving 280–370 µs · Ease 3**

**What is going wrong**
- Attention is the `attention_stateful_decode_rows` phase. It runs **256 items**: every GQA group is packed into one item (`decode_packed_from` = 1 at this context). The profile's `tiles=1024` counts query rows.
- Each CTA runs one item at a time (`decode_item_units` = 1).
- One item reads 262 KB of K and V (1,025 keys × 64 dims × 2 B × 2) in **~12.3 µs, i.e. ~21 GB/s per SM**. The fair share is 38.5 GB/s per SM.
- At fair-share rate and with balanced items, attention would take ~29 µs per layer instead of 63.
- Earlier Nsight Compute work (132-SM box, `SOL_bottlenecks.md` on `barrierless-backup`, rank 2) shows why:
  - Integer address arithmetic is about half the attention instructions.
  - HMMA is 2% and LDGSTS 2.6%.
  - Stalls are issue and latency, not memory.
  - The body is hand-written for cp.async staging with scalar address generation.

**Fix**
1. A TMA-fed K/V mainloop. The KV cache is contiguous, so TMA applies, and it removes the address arithmetic.
2. WGMMA over the 4 query heads of a GQA group, which turns decode attention into a small GEMM (FA3 / FlashInfer Hopper style, or Hazy's ThunderGQA).
3. Keep the K/V pipeline alive across the items one CTA runs.
4. Wrap an upstream mainloop as a device-function body rather than writing one from scratch.

**Target:** ≤35 µs per layer, from 63.

**Why ease 3:** a new attention body inside the megakernel's shared-memory budget, a new adapter, and numerics to re-validate. It is contained to one body, but it is the biggest piece of new code on this list.

**Code:** `bodies/cuda/attention_common.py` (`_split_decode_attention_body`, `decode_packed_heads`, `decode_item_units`).

## 2. Attention wave quantization: 256 items on 60 SMs

**Saving ~170 µs · Ease 4 · Same project as rank 1**

**What is going wrong**
- 256 items on 60 CTAs is **4.27 passes**. CTAs 0–15 run 5 items (63 µs) while CTAs 16–59 run 4 (50–52 µs) and then wait.
- That costs ~10.6 µs per layer.
- The split cost model already prices whole passes (`_split_seconds`: `passes = ceil(rows * chunks / workers)`). It still picks one chunk per row, and with today's body that choice is correct.

**Forcing chunks makes it much worse** (`MEGABAKE_ATTENTION_FORCE_CHUNKS`, light timer, `main`):

| Chunks | Items | Passes | Attention per layer | Kernel interval total |
|---|---|---|---|---|
| 1 (today) | 256 | 4.27 | 63 µs | 2,336 µs |
| 2 | 512 | 8.53 | 108 µs | 3,064 µs |
| 3 | 768 | 12.8 | 112 µs | 3,137 µs |

- A 2-chunk item reads half the keys but still takes ~12 µs per pass, about as long as a whole row. The per-item cost is mostly not key streaming.
- **Correction:** an earlier version of this document blamed a peer wait in the chunk exchange. The body already merges with a last-arriver. Forced chunks are slow because more items than workers give `decode_item_units` = 2, and units > 1 turn the staged (cp.async + mma.sync) path off, so chunked items fall back to the register loops.
- Each item also restarts its cp.async pipeline and its prologue.
- The model's rates are far off on this cell: it predicts 124 µs for one chunk against 63 µs measured. Its ranking of 1 < 2 < 3 chunks happens to be right.

**Fix**
- Make a chunk an independent flash-decoding partial with a last-arriver merge; no peer wait.
- Then spread equal key ranges over the CTAs (Stream-K / lean-attention style), so no SM count leaves a tail.
- See [Plan for ranks 1 and 2](#plan-for-ranks-1-and-2).

**Why ease 4:** this changes the body's item structure and merge, not just a planner number.

**Code:** `attention_common.decode_split_steps`, `_decode_split_steps`, `_split_seconds`, `DecodeRates`, `DECODE_MAX_CHUNKS`, `_FORCE_CHUNKS`.

## Plan for ranks 1 and 2

Treat ranks 1 and 2 as **one attention project in three stages**, each measured on its own.

**Stage A: item structure (removes the wave tail; the base for rank 1)**
1. An item is `(row, key range [lo, hi))`. It writes its local maximum `m`, local sum `l` and unnormalized FP32 partial output to workspace, then does a release-add on the row's counter.
2. The chunk that brings the count to `chunks` merges: it rescales each partial by `exp(m_i − M)`, stores the bf16 output and publishes the head event for o_proj. Nothing waits on a peer, which is design rule 1 from the barrierless plan.
3. A row that fits in one item skips the merge.
4. The work list gives each CTA an equal share of the total keys, `rows × keys / workers`. Ranges may cross row boundaries, so each CTA has at most two partial rows.
   - This removes the tail at every SM count, batch and context.
   - On 132 SMs, 256 whole rows are already 1.94 passes, but other cells are not.
5. Keep today's inner math.
   - Expect ~63 → ~52 µs per layer.
   - Gates: no regression at b1/c16, outputs within the teacher-forced tolerance.

**Stage B: mainloop (rank 1)**
1. A loader warp TMA-loads K and V tiles into a shared-memory ring tracked by mbarriers. Tiles are 64 keys × 64 dims, 8 KB each.
2. The ring lives for the whole phase, not one item. KV history does not depend on this step; only the new row does. So the loader can start on it during q/k/v.
3. Scores on tensor cores with the GQA group on the narrow side: `Sᵀ = K·Qᵀ` with keys on M and 4 heads on N = 8. Values as `Oᵀ = Vᵀ·Pᵀ`. Online softmax in FP32.
4. Start with **`mma.sync.m16n8k16`**, the warp-level MMA:
   - Both operands live in registers.
   - There is no warpgroup or shared-memory-descriptor constraint.
   - The prefill path already has the code pattern (`warp_mma`, `cp_async_16`).
5. Decode attention is ~4 FLOP/byte, so tensor-core throughput does not limit it. What limits it is instructions issued per byte and bytes in flight. Move to WGMMA (`m64n8k16`, swap-AB) only if profiling still shows issue-bound.
6. Target ≤35 µs per layer.

**Stage C: model.** Refit `DecodeRates` from measurements on each device, including b1/c16, so the planner chooses the chunk count and work list correctly.

**Borrowing from FlashAttention (`flash_attn/cute`) and quack**
- Both are written in the same CuTe DSL. Borrow device-level helpers (TMA layouts, online softmax, fast exp2), not their host-level kernels, which launch standalone grids.
- Check them against our pinned `nvidia-cutlass-dsl==4.8.0`.
- Keep the license notices: flash-attention is BSD-3, quack is Apache-2.0.
- On Hopper, WGMMA's B operand must come from shared memory. With swap-AB, `Pᵀ` is the B operand, so `P` has to be staged through shared memory (about 1 KB per tile); register-sourced `P·V` does not apply.

**Numerics risk:** today's body rounds scores and probabilities where eager does (`round_scores`, `round_probabilities`). An online softmax moves those rounding points, so re-run the teacher-forced and decode checks at every stage.

## 3. MLP work split: down unsplit, gate_up in 2.13 waves

**Saving ~150 µs · Ease 4 · Blocked on U1**

**What is going wrong.** Per-CTA busy time in one layer's gate_up → down interval (CTA timer):

| CTAs | Work | Busy |
|---|---|---|
| 0–7 | 3 gate_up tiles | 53 µs |
| 8–39 | 2 gate_up tiles + **1 down tile** | **73 µs** |
| 40–59 | 2 gate_up tiles | 35 µs, then idle |

- gate_up has 128 paired tiles of 512 KB, which is 2.13 waves on 60 SMs.
- down has 32 tiles, each a **whole 1 MB K=8192 column block with split_k=1**. One down tile alone takes ~37 µs on one SM (~27 GB/s).
- A balanced split of the same 102 MB at fair-share rate would take ~44 µs.

**Fix**
- Split down's K (2–4 ways) or use Stream-K, so that gate_up + down bytes are spread evenly over all 60 SMs.
- The planner keeps split_k=1 today (`gemm.plan_splits` returns no splits on this slice). Forcing a split made things slower; see U1.

**Why ease 4:** the split machinery exists (`_forced_splits`, `plan_splits`, `sibling_splits`), but the split path currently loses more than it gains. The split-K combine and epilogue also need to be cheap (rank 4) for finer splits to pay.

**Code:** `bodies/cuda/sm90/gemm.py` (`plan_splits`, `_forced_splits`, `launch_options`), `schedule._count_gemm_inputs` (the gate_up → down counted edge).

## 4. Single-tile GEMMs are dominated by fixed cost

**Saving ~130 µs · Ease 5**

**What is going wrong**
- **o_proj:** 32 CTAs each take one 256 KB tile and need **~12–14 µs** for it (~19–21 GB/s). The other 28 CTAs do nothing. With 32 CTAs busy, HBM would still give each **~58 GB/s**.
- **q/k/v:** 48 CTAs take one 256 KB tile each in ~11 µs (~23 GB/s). The other 12 idle.
- Throughout, the cost is per tile, not bandwidth:
  - dispatch and prologue ~1 µs;
  - a mainloop limited by bytes in flight;
  - a scalar epilogue: `store_bf16_if`, `_store_paired_tile`, and the residual add for o_proj.
- At 132 SMs the earlier GEMM stamps measured combine + epilogue at 3.8–5.1 µs per GEMM.

**Fix**
1. An R2S → TMA-store epilogue (`stmatrix` into swizzled shared memory, then `fence.proxy.async`, then TMA store), plus vectorized split-K combine.
2. More bytes in flight for one-tile items: a deeper ring or more stages when a CTA has only one tile.
3. Once U1 is solved, split o_proj and q/k/v so all 60 SMs share the bytes.

**Target:** o_proj ≤6 µs, q/k/v ≤7 µs per layer.

**Why ease 5:** local to `cutlass_gemm.py`, using standard CUTLASS patterns. The risk is the store → counter publish ordering with counted consumers.

**Code:** `bodies/cuda/sm90/cutlass_gemm.py` (`store_bf16_if`, `_store_paired_tile`, `_reduce_spread`, `_spread_slices`, `produce_table`).

## 5. RMSNorm in its own interval

**Saving ~60 µs · Ease 6**

**What is going wrong**
- Each layer has two norm intervals of ~2–2.4 µs each (measured) for 0.12 µs of SOL work.
- Only 32 CTAs work; there is a barrier on each side.
- They aren't folded into neighbouring intervals at b32: `_fold_small_intervals` with `_FOLD_MAX_ROUNDS_PER_PHASE`.
- The delayed-rstd fold (`norm_fold_enabled`, `MEGABAKE_NORM_FOLD=1`) is off because compiling it into every GEMM variant bloated SASS (23k → 39k lines).

**Fix**
- Fold the norm into the consuming GEMM: apply γ·rstd as the B tile lands in shared memory, or rstd in the epilogue.
- Accumulate the sum of squares in the producing epilogue (o_proj/down + residual).
- Compile the fold only into the variants that use it.

**Why ease 6:** the math and schedule hook exist (`_norms_between_gemms`); the codegen needs care to avoid the bloat.

## 6. lm_head tail

**Saving ~25 µs · Ease 7**

- The final interval moves 534 MB in ~272 µs against 231 µs at SOL (81–85%). In the CTA timer, the median CTA is at 277 µs and the slowest at 284 µs.
- **Fix:** one equal-byte partition with the deepest ring, and argmax fused into the tail.
- **Why ease 7:** a local body and partition change.

## 7. Grid barriers: measured small

**Saving ~21 µs (measured) · Ease 2**

- 98 barriers per token, ~0.55 µs release each: 56 µs in total in the timer build.
- The barrierless tape runtime (`MEGABAKE_TAPE=1` + norm staging, now in `stash@{0}`) measured **2,631 → 2,610 µs**, untimed.
- **It can't recover more.** Every decode step reads the whole output of the step before it, so an event waits for the same last producer CTA a barrier does. The idle time behind the barriers is caused by ranks 2–4, not by the barriers.
- **Revisit after ranks 1–4**, when bodies are fast enough that per-boundary costs become a visible share.

## U1. Unblocker: split-K regresses only in the untimed kernel

**Ease 7 to diagnose · Unblocks ranks 3 and 4**

Measured on the barrierless tree. The split code path is the same on `main`, but this has not been re-run there.

| Run | Untimed kernel | CTA-timer kernel |
|---|---|---|
| Baseline | 2,631 µs | 3,070 µs |
| `MEGABAKE_SPLIT_K_FORCE="32,128:2"` (down split 2) | **3,060 µs (+430)** | 3,039 µs (no worse) |
| `"32,32:2;32,128:4"` (q/o split 2, down split 4) | 3,159 µs (+530) | — |

- The split build is not slower when every CTA is timed and synchronized. It loses ~430 µs only in the production build.
- So something the fast path relies on is probably switched off once any GEMM splits. Two features the timer build also turns off are the likely suspects:
  - the L2 prefetch of the next interval's warp-row weights at barriers (`_l2_prefetch_rows`; disabled under `CTA_TIMER`);
  - the producer ring's head start (`ring_split_enabled`, `plan_splits` staged path).
- **Next step:** A/B the forced split with `MEGABAKE_L2_PREFETCH` on and off and with `MEGABAKE_PRODUCER_WARP=0`. Then compare the generated phase tables of the split and unsplit builds.

---

## What the fixes add up to

This is a model built from measured parts, per token, on this cell.

| After | Saving | Kernel | % of SOL (1,536 µs) |
|---|---|---|---|
| Today | — | 2,608 µs | 59% |
| + rank 2 via Stage A (equal key ranges, last-arriver merge) | ~170 | ~2,440 | 63% |
| + rank 1 via Stage B (TMA + tensor-core mainloop, to ~35 µs/layer) | ~280 | ~2,160 | 71% |
| + U1 + rank 3 (MLP balance) | ~150 | ~2,010 | 76% |
| + rank 4 (single-tile GEMMs) | ~130 | ~1,880 | 82% |
| + rank 5 (norm fold) | ~60 | ~1,820 | 84% |
| + rank 6 + rank 7 | ~45 | ~1,775 | **~87%** |

These savings overlap somewhat, for example balancing and per-tile cost in ranks 3 and 4. Treat the end point as 85–88% of SOL.

## Measurement notes

- **The CTA-timer build (`--cta`) is ~17% slow** (3,074 vs 2,608 µs). It makes every CTA walk every phase and synchronizes at each stamp, and it turns off L2 prefetch.
  - Use it for *shapes*: per-CTA busy patterns and the slowest CTA vs the median.
  - Use the light timer (no `--cta`) or the untimed benchmark for *absolute* per-step times.
- **SOL figures differ slightly by tool.** The benchmark's SOL floor is 1,536 µs. The profile's `--sol` accounting counts writes as well and gets 1,563 µs.
- **The decode accuracy check reports 1 greedy token past the near-tie threshold** at b32/c1024 (step 6, row 7), on `main` too. The barrierless work did not cause it. The forced-split runs passed.
- **All numbers are from a 60-SM MIG slice.** On a full 132-SM H200 the planner picks different splits and the wave arithmetic changes: for example, 256 attention items are 1.94 passes. Re-run the same commands there before committing targets.

### Reproduce

```bash
# CTA-timer build with SOL accounting (per-CTA shapes)
.venv/bin/python tools/phase_profile.py --model meta-llama/Llama-3.2-1B --mode decode \
    --attention flex_attention --batch 32 --context 1024 --cta --sol --out cta_sol.json
# Light interval timer (per-step times close to the untimed kernel)
.venv/bin/python tools/phase_profile.py --model meta-llama/Llama-3.2-1B --mode decode \
    --attention flex_attention --batch 32 --context 1024 --out light.json
# Untimed kernel
.venv/bin/python benchmarks/backend_compare.py --model meta-llama/Llama-3.2-1B \
    --attentions flex_attention --backends megabake --contexts 1024 --batch 32
```

The earlier analyses, `SOL_bottlenecks.md` (132-SM measurements, Nsight Compute evidence) and `barrierless.md` (the tape runtime and its measured outcome), are on branch `barrierless-backup`.
