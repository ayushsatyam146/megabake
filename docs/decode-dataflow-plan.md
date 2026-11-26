# Decode dataflow plan: closing the gap to Hazy and Inductor

Status: proposal, 2026-11-25; updated 2026-11-26.
- Step 0 is done (§8.2, on `main` since 34c51ff) and corrected the barrier numbers below.
- Step 1 is done (§8.5, branch `step1-ring-splitk`). Its gate is only partly met: the producer now runs at b32 and b64, but the fixed-owner split-K tail still sets max/mean work at 1.87.
- Step 2 was built, measured and reverted (§8.6). With barriers and about one item per CTA per phase, claiming cannot rebalance, and the claim path cost 47-134 µs at b32/b64. No step 2 code is in the tree.
- The owner tail is fixed (§8.7, branch `dataflow-e2e`): a spread split-K fixup, plus a register-lean decode value sum. b64 2,027/4,564 → 1,555/4,117 µs, b32 1,468/2,740 → 1,362/2,644 µs (ctx16/ctx2048); b1 unchanged.
- Step 6's attention body is built (§8.8, same branch), in a different form from §5: K/V rows staged with `cp.async` into the ring's idle B slots, scores and value sums on `mma.sync` tensor cores. ctx2048: b64 4,112 → 2,878 µs (−30%), b32 2,583 → 1,982 µs (−23%), b1 1,155 → 1,118 µs; ctx16 unchanged. Marginal KV bandwidth 1.7 → 3.2-3.4 TB/s at b32/b64 (gate: 4).
- The rest of the plan was built or probed (§8.9, same branch). b32 1,357/1,975 → 1,257/1,888 µs, b64 1,556/2,880 → 1,545/2,835 µs, b1 unchanged.
  - The b32 gain comes from sibling splits, now chosen by token tile (on at ≤ 32 rows).
  - Step 4: counted GEMM → GEMM edges at b>1, into split-K consumers (gate/up → down-proj). b64 −11/−45 µs; b32 within noise.
  - Step 3, the norm fold, is built and verified but slower: b64 ctx16 1,541 → 1,975-2,028 µs. It stays opt-in (`MEGABAKE_NORM_FOLD=1`). The fold code alone, compiled in but unused, costs +80 µs: a new coupling through code size (§7).
  - Step 5 probe: 8 ring pages, +20 µs. Step 6 item 3: the model keeps 16 chunks; forcing 32 measured +257 µs at b1 ctx2048.
  - Not built: zero barriers with a global ticket (rest of step 4), attention → O-proj counting, step 6 item 2.

Source data: `artifacts/llama1b_decode_sweep/` (Nsight Systems, Nsight Compute,
and the per-CTA timer build on an H200 with 132 SMs; Llama-3.2-1B decode,
batch 1/8/32/64, context 16 to 2048).

Every claim carries one evidence tag:

- **[ours]**: measured in this repo, either in the sweep or in a code comment that records a measurement.
- **[ext]**: measured by Hazy Research, Together, MPK or Luminal (sources at the end).
- **[math]**: follows from arithmetic on our own numbers.
- **[spec]**: speculation, stated as such.

> **Corrections from steps 0, 1 and 6 (2026-11-25, 2026-11-26).** Five things changed after the sweep.
>
> 1. **The sweep's per-CTA "done" stamps are early in GEMM phases.** `bar.sync` compiles to `BAR.SYNC.DEFER_BLOCKING`: a warp keeps issuing after it, and only its next memory instruction waits for the other warps. So the timer read right after `sync_threads()` recorded when thread 0 *arrived*, not when the CTA finished [ours: `artifacts/step0-barrier/bar_sync_timer.cu`]. Thread 0 sits in the GEMM's TMA producer warpgroup, which finishes 3-14 µs before the MMA warpgroup at b64. In `artifacts/llama1b_decode_sweep/timelines/`, GEMM work is therefore under-counted, and barrier latency and waits are over-counted by the same amount. Numbers marked *corrected* come from the fixed timer build.
> 2. **`main` moved (e50ace3).** O-proj and down-proj now split 4 ways at b≥32, and decode attention changed. At b64 ctx16 the timeline span fell from 2,739 to 1,999 µs (same tool, `mb_cta.py`), and attention's critical work from 842 to 199 µs [ours].
> 3. **Step 1's expected gain was already in `main`.** The −150 to −200 µs expected for step 1 came from the 4-way split of O-proj and down-proj, which e50ace3 had shipped. Step 1 kept the same splits and only added the producer at b32/b64, so its measured gains are small (§8.5). The remaining lever at b64 is the fixed-owner split-K tail, about 670 µs per step (P1).
> 4. **Bodies are not timed independently (2026-11-26, §8.7).** The megakernel is one function, and ptxas gives it one register count. A change in one body moves that count, and the hot loops of other bodies then keep fewer loads in flight. The spread fixup made attention at b32 ctx2048 444 µs slower with attention's source unchanged. The CTA-timer build (`MEGABAKE_PHASE_TIMER=cta`) hid it; plain step time and the light timer (`MEGABAKE_PHASE_TIMER=1`) showed it. Every body change therefore needs a step-time check at ctx2048, not only ctx16.
> 5. **Long-context attention was also instruction-bound (2026-11-26, §8.8).** P2 explains attention's 1.5-1.7 TB/s by loads in flight (Little's law). That was only half of it.
>    - A build that kept 56 KB per CTA in flight with `cp.async`, but the same CUDA-core math, measured b32 ctx2048 2,583 → 2,476 µs only.
>    - Its loops cost 221 (score) and 302 (value) SASS instructions per thread per 64 keys: about 0.4-0.5 µs per 8 KB tile at 8 warps per SM, the measured rate.
>    - Tensor-core math over the same staging measured 1,970 µs. Register coupling (correction 4) no longer reaches those loops.

---

## 1. Where we stand

### 1.1 Step time (Nsight Systems, µs per decode step)

| batch | ctx | MegaBake | Inductor | Hazy |
|---|---|---|---|---|
| 1 | 16 | 985 | 1,033 | 769 |
| 1 | 2048 | 1,150 | 1,085 | 1,674 |
| 8 | 16 | 1,265 | 1,325 | - |
| 32 | 16 | 1,913 | 1,494 | - |
| 64 | 16 | 2,748 | 1,493 | - |
| 64 | 2048 | 4,638 | 2,416 | - |

These are the sweep's numbers. On `dataflow-e2e` after §8.8, `pipelined_call_us` (a different method) gives b1 983/1,118, b32 1,359/1,982 and b64 1,555/2,878 µs at ctx16/ctx2048. Inductor has not been re-measured that way.

### 1.2 Share of the bandwidth floor reached

The floor is the time to stream weights plus KV once at the 4.8 TB/s peak.

| case | floor | Hazy | MegaBake | Inductor |
|---|---|---|---|---|
| b1 ctx16 | 515 µs | 67% | 52% | 50% |
| b64 ctx16 | 521 µs | - | 19% | 35% |
| b64 ctx2048 | 1,410 µs | - | 30% | 58% |

Inductor is not near the floor either. A design that keeps HBM busy can beat
both [math].

### 1.3 What is *not* the problem [ours]

- **Launch gaps:** GPU busy is 1.00.
- **Tensor cores:** decode is memory-bound.
- **Total bytes:** at b1 we read the same DRAM bytes as Hazy and Inductor, 2.47 GB.
- **The TMA pipeline:** lm_head streams at 4.1-4.7 TB/s, and gate/up at b1 at 4.16 TB/s, in the same kernel.

## 2. The three structural problems (all [ours])

### P1. Idle SMs

At b≥8, O-proj and down-proj run on **32 of 132 CTAs**; their output is 2,048 columns split into 32 tiles of 64. The slowest CTA does 3.4-4.1× the mean work. K and V use 8 CTAs at b8.

At b64, O-proj and down-proj take 802 µs for 671 MB (0.84 TB/s), while gate/up runs at 2.4 TB/s in the same launch.

At b64, CTAs spend **42% of the span waiting**: 1,154 of 2,739 µs on average.

*Current `main`, corrected [ours, step 0]:*
- At b8, nothing changed: the producer warp is on, so O-proj and down-proj still run on 32 CTAs (max/mean 3.7).
- At b64 they split 4 ways onto 128 CTAs, but split-K uses a **fixed owner**: the CTA holding the last K quarter waits for the other three, sums their partials and runs the epilogue. Owner CTAs take 2.1-2.5× the work of the others (12.6 against 5.2 µs for O-proj, 24.5 against 11.5 µs for down-proj), which is max/mean 1.87 and about 350 µs of tail over the 32 phases. O-proj and down-proj have 602 µs of critical work.
- Wait share at b64 is 38%.

*After step 1 [ours, b64 ctx16, corrected timer]:* the producer warp runs at b64, and the planner picks the same splits as before (q and o 4 ways, k and v 16, down 4). Median CTA work per phase:

| GEMM | owner, `main` → step 1 | non-owner, `main` → step 1 |
|---|---|---|
| O-proj and down-proj (32 phases) | 18.7 → 18.9 µs | 8.2 → 7.4 µs |
| k and v (32 phases) | 9.3 → 9.4 µs | 3.2 → 3.0 µs |
| q (16 phases) | 10.7 → 10.4 µs | 4.8 → 4.6 µs |

- Loading weights ahead made non-owners a little faster. Owners did not change, and every split phase ends when its slowest owner does, so phase time did not move.
- Owner time beyond non-owner time, summed over the step, is about 670 µs: 368 µs for O-proj and down-proj, 205 for k and v, 93 for q [math]. The 350 µs above counted only O-proj and down-proj.
- That is an upper bound on what a better fixup can save: some reduction cost is inherent.

Why an owner took 11.5 µs more than the other splits was never split into waiting and summing. The spread fixup (§8.7) removed the tail before that measurement ran. The owner read (splits − 1) partials of 16 KB each at b64: 48 KB for q, O-proj and down-proj, 240 KB for k and v. It then stored the whole tile alone. The tooling is ready: GEMM stamp field 12 holds each item's tile coordinate and field 13 the moment a split saw every other split arrive. `artifacts/dataflow-e2e/owner_stamps.py` with `MEGABAKE_SPLIT_SPREAD=0` gives the breakdown per tile.

*After the spread fixup [ours, b64 ctx16, corrected timer, §8.7]:* every split sums and stores 1/splits of its tile.

| GEMM body | max/mean, step 1 → spread | max work, step 1 → spread |
|---|---|---|
| O-proj and down-proj (`_k4_epilogue`) | 1.87 → 1.03 | 19.4 → 12.2 µs |
| q (`_k4`) | 1.78 → 1.04 | 11.1 → 7.1 µs |
| k and v (`_k16`) | 2.26 → 1.99 | 10.5 → 10.8 µs |
| gate/up (paired, unsplit) | 1.14 → 1.01 | 25.7 → 24.6 µs |

- Span 2,002 → 1,554 µs; wait share 39% → 13%.
- k and v keep max/mean 1.99. They share a barrier interval with q, so their splits start when each CTA's q item ends, and a split waits for the latest of its tile's 16 CTAs.

*Per-layer critical path after the spread fixup [ours, b64 ctx16, layer 2, corrected timer]:*

| phase | critical time | weights | rate |
|---|---|---|---|
| q, k, v (one interval) | 7.2 + 5.1 + 5.0 µs | 8 + 2 + 2 MB | k and v are latency: 2 K tiles per split, then the fixup |
| attention | 10.7 µs | - | latency at 17 keys |
| O-proj | 8.1 µs | 8 MB | 1.0 TB/s |
| RMSNorm (×2) | 2.1-2.2 µs each | - | - |
| gate/up | 24.6 µs | 64 MB | 2.6 TB/s |
| down-proj | 15.7 µs | 32 MB | 2.0 TB/s |

Gate/up and down-proj stream well below lm_head's 4.1 TB/s in the same kernel. Each of their CTAs also reads 256 KB of activations from L2. Together that is now the largest GEMM lever at b64, about 200 µs if both reached 3.5 TB/s [math]. The cause was not measured.

### P2. Attention

| | ctx16 | ctx2048 |
|---|---|---|
| b64 attention time | 856 µs for 34 MB of KV | 2,818 µs (59% of the step) |

Marginal KV bandwidth from ctx16 to ctx2048 is **2.15 TB/s against Inductor's 4.40**. At b1 it is 0.38 against 1.21.

The source comment in `sm90/attention.py` gives the cause: a CTA reads K/V at about 16 GB/s against a roughly 59 GB/s per-SM HBM share. Each round also spends 3.3-4.2 µs on sync and staging latency. (Loads in flight are only half of it at long contexts: see correction 5.)

*Today [ours, 2026-11-26, `pipelined_call_us`; KV is 32 KB per token per step]:*
- Marginal KV bandwidth, ctx16 → ctx2048: 1.68 TB/s at b32 and 1.69 at b64 on the step 1 tree, and 1.66 and 1.68 after §8.7. That is 0.36 → 0.39 TB/s at b1. The fixes in §8.7 sped up the GEMMs, not attention.
- At b32 ctx2048, attention takes about 1,400 µs of the step: 87 µs per layer for 134 MB of KV, 1.5 TB/s (CTA timer and light timer agree).
- Little's law fits [math], though the loops were also instruction-bound (correction 5):
  - Each item, 2,049 keys of one KV head with its 4 query heads packed, is one pass over K for the scores, then one over V.
  - Each pass keeps about 16 KB in flight per CTA: in the score loop, 256 threads × 4 keys × 16 B; in the value loop, 8 warps × 16 keys × 128 B.
  - At 256 items on 132 CTAs, that is 12 GB/s per CTA.
- Keeping more loads in flight did not help, because ptxas does not keep them (§8.7):
  - larger unrolls of either loop measured slower;
  - so did L2 bulk prefetches of value rows, or of key rows ahead.
- How many loads the loops do keep in flight depends on the kernel-wide register count (correction 4). For example, sibling splits left the score loop with 1 of its 4 key loads issued before first use.

*After §8.8 [ours, 2026-11-26]:* the register loops were also instruction-bound: 221 (score) and 302 (value) SASS instructions per thread per 64 keys. With staged rows on tensor cores, marginal KV bandwidth is 3.42 TB/s at b32 and 3.22 at b64 (0.49 at b1). At b64 ctx2048 attention takes 1,681 µs of the step (light timer): 105 µs per layer for 268 MB, 2.55 TB/s.

### P3. Barriers

| | barriers | each (median, corrected) | total (corrected) | sweep said |
|---|---|---|---|---|
| b1 (counters on) | 48 | 0.96 µs | 47 µs | 0.94 µs, ~46 µs |
| b8 | 114 | 0.96 µs (gate/up: 3.5 µs) | 156 µs | - |
| b64 | 114 | 0.96 µs | 112 µs | 3.9 µs, 531 µs |

A grid barrier costs about **1 µs at every batch size** [ours, step 0]:
- 0.4 µs to arrive: the CTA sync, then the release fence that comes with `red.release`;
- 0.5 µs for the arrival to become visible and be polled.

The sweep's 3.9 µs at b64 was GEMM work that the early done stamps (see the box at the top) counted as barrier time. That work is the MMA warpgroup's drain and epilogue, plus the split-K owner tail in P1.

The one exception is gate/up at b8 (3.5 µs): its release fence takes 1.5 µs and visibility 1.4 µs. The cause is not confirmed. At b8 the producer warp is on; it may be that the producer's run-ahead loads are in flight when the fence executes [spec].

33 RMSNorm phases cost 68 µs at b1 and 108 µs at b64. At b64 each ends in a barrier. At b1 that is not so [ours, `artifacts/step0-barrier/stamped/b1_ctx16_t2.json`]: the norms are recompute phases (rotation −1). Every CTA normalizes the single row itself in the interval of its consumers, so b1 pays about 2.2 µs of norm work per norm, and no barrier.

After the spread fixup, wait share at b64 ctx16 is 13% (corrected timer, §8.7), against 39% on the step 1 branch.

The top stall is barriers at b64 (9.0 cycles per issued instruction). At b1 it is waiting on global loads (6.0, against Hazy's 3.3). ncu's barrier stall counts warps waiting at CTA-level `bar.sync`, not grid barriers. At b64 that includes the producer warpgroup waiting for the MMA warpgroup at the end of every GEMM phase, and seven warps waiting while warp 0 polls a grid barrier [spec].

### 2.1 The knot that ties them together (code)

| Rule before step 1 | Consequence | After step 1 (2026-11-26) |
|---|---|---|
| The producer warp exists only if *every* GEMM is unsplit swapAB with 16-row token tiles (`planner.producer_possible`) | No producer once any GEMM splits or batch exceeds 16 | **Resolved.** [`planner.ring_token_tile`](../src/megabake/planner.py#L776) accepts split bodies and one token tile of 16, 32 or 64 rows per launch |
| The weight ring refuses split-K (`cutlass_gemm.py:377`) | Split and ring are exclusive | **Resolved.** The guard is lifted ([cutlass_gemm.py:382](../src/megabake/bodies/cuda/sm90/cutlass_gemm.py#L382)); split-K's published count moved from slot 1, which held the ring's stall base, to slot 4 |
| Counted (barrier-free) GEMMs need the ring (`schedule._ring_possible`, `_counted_producer_body`) | No counters without the ring | **Resolved for GEMM → GEMM edges (§8.9).** Unsplit producers now count at any token row their tile holds, into split-K consumers too: a split's wait mode and base sit in two trailing phase-table columns, and its B loader offsets the counter index by its K range (`MEGABAKE_COUNTED_BATCH=0` restores the old rule). Split *producers* still publish nothing, and attention → GEMM edges still keep their barrier. The text below is the earlier status. **Partly.** [`_ring_possible`](../src/megabake/schedule.py#L409) holds with splits. Split GEMMs still neither publish nor wait on counters ([`_counted_producer_body`](../src/megabake/schedule.py#L551), [codegen.py:1590](../src/megabake/codegen.py#L1590)), so an edge out of a split GEMM keeps its barrier. Counted edges exist only at one token row ([schedule.py:486](../src/megabake/schedule.py#L486)). A split *consumer* cannot simply count either: phase-table columns 4-5 hold its split-K state, and a counted GEMM's mode and counter base would go in the same columns ([codegen.py:1369](../src/megabake/codegen.py#L1369)). Its B-loader wait also indexes counters by the split's local K tile ([cutlass_gemm.py:1422](../src/megabake/bodies/cuda/sm90/cutlass_gemm.py#L1422)) |
| `plan_splits` returns no splits when the producer is on (`bodies/cuda/sm90/gemm.py:617`) | O-proj and down-proj split only without the producer | **Resolved.** No early return; both kernels are modelled with the producer ([gemm.py:661](../src/megabake/bodies/cuda/sm90/gemm.py#L661)). It picks the same splits as `main` at b32/b64 |
| `search_plans` varies body choice and worker count, never splits (`plan.py:440`) | The timed search can't find the split | **Resolved for timed searches.** [`_split_selections`](../src/megabake/plan.py#L699) adds one class at another split of 1, 2, 4, 8 or 16, but only when the budget times more than one plan. A full-model compile times one plan, so the default path doesn't use it |
| Phases walk tiles with a fixed stride (`_affine_work_iterator`); the ring uses `StaticPersistentTileScheduler` | No load balancing | Unchanged (step 2) |
| Split-K uses a fixed owner (`_reduce_splits`): the last split waits, sums every other partial and stores the tile | Owner CTAs take 2.1-2.5× the others' work (P1) | **Resolved (§8.7).** `_reduce_spread`: every split sums and stores 1/splits of its tile, bit-identical to the owner; `MEGABAKE_SPLIT_SPREAD=0` restores the owner |
| Splits are chosen per shape class (`plan_splits`), so q (same class as O-proj), k and v each fill the CTAs in turn | The q/k/v interval runs three latency-bound phases one after another | **On at ≤ 32 token rows (§8.9)**, `MEGABAKE_SIBLING_SPLITS=auto`; `1`/`0` force it. Earlier: **Opt-in (§8.7).** `sibling_splits` gives GEMMs that read one activation one joint split within one wave (`MEGABAKE_SIBLING_SPLITS=1`). After §8.8 it gains at b32 at both contexts and costs ~30 µs at b64 ctx16 |
| Decode attention loads K/V into registers and does its math on CUDA cores | Loads in flight follow the kernel-wide register count (correction 4); the loops are instruction-bound besides (correction 5) | **Resolved at long contexts (§8.8).** `cp.async` into the ring's idle B slots and `mma.sync` ([attention.py:1926](../src/megabake/bodies/cuda/sm90/attention.py#L1926)); kernels whose rows stay under 256 keys keep the register body |

Before step 1, the fix for P1 (split-K) and the fix for P3 (counters) were mutually exclusive by construction, and both stopped at 16 token rows. Now split-K and the ring coexist at 16, 32 and 64 rows, and the fixed-owner tail is gone. Long-context attention no longer competes for registers. Split GEMMs still stay outside counting.

## 3. What Inductor does that we don't

Inductor reaches 35-58% of the floor at b≥32 with about 270 kernels per step.

1. **Many more blocks than SMs, scheduled by hardware** [ours: one b1 kernel launches 32,064 blocks]. The tail of each op is tiny, and its step time barely grows with batch (1,033 → 1,493 µs from b1 to b64).
2. **Several blocks resident per SM** [ours: 43% warps active against our 12.5-14%]. More loads in flight, which is Little's law.
3. **Per-shape library kernels** [ours: cuBLAS `nvjet` GEMMs from b8; FlexDecoding split-KV attention at 4.40 TB/s marginal].
4. **Choosing by timing** (max-autotune). Our cost model rejected a split we had measured as a win [ours: comment in `sm90/gemm.py`, 2,080 → 1,881 µs at b32]. Commit e50ace3 now applies that split.
5. **Norm fused into the GEMV** [ours: kernel `triton_red_fused__to_copy_add_mean_mm_mul_pow_rsqrt...`].

Its weakness [ours]: at b64 ctx16, DRAM runs below 30% of peak for 48% of the time. Every one of its about 270 kernel boundaries drains the GPU and refills it, and 137 small kernels cost 265 µs. A persistent kernel can remove that waste.

What we cannot copy: a separate launch shape per op. We pick one shape for the GEMMs (warp-specialized, about 12 warps; Together found 12 warps best for Hopper WGMMA [ext]).

## 4. The design: a stream of work items with weights loaded far ahead

### 4.1 Two facts it rests on [math]

**Fact 1: almost every byte is static.** Weights (2.47 GB) and the past KV cache do not depend on anything computed in the step. Only this step's activations do (hidden rows, Q, the new token's K/V), and they are a few MB. Dependencies need to stall the math, never the HBM stream.

**Fact 2: RMSNorm is the only all-to-all dependency in a layer, and it reduces to one scalar per token:**

```
RMSNorm(x) · W = (1/rms(x)) · ((x ⊙ γ) · W)
```

- γ is known in advance, so it multiplies the activation tile in shared memory per K slice.
- 1/rms is applied in the epilogue, after the split partials are combined.
- No weight is re-rounded.

Every other edge depends on only a slice:

| Consumer | Waits only on |
|---|---|
| Q/K/V tile | the hidden columns in its K range |
| attention for a KV head | that head's Q, K and V tiles (64 columns each) |
| O-proj K range | those heads |
| down-proj K range | the gate/up tiles that produced those columns |

So after the fold there is **no grid barrier in the model**. The norm-scaled epilogues wait only on a per-token sum of squares.

### 4.2 The seven rules

1. **Items.** Every op compiles to work items: (output tile, K range) for GEMMs, and (sequence, KV head, KV chunk) for attention. Each op gets at least 132 equal items. Small ops don't fill the GPU alone; the next op's items fill their tail (rule 5). Item K length is chosen by timing.
2. **Merge Q, K and V into one GEMM** (N = 3,072). Each 64-column tile is exactly one head. RoPE and the KV-cache write move into that tile's epilogue.
3. **One global ticket over all items, sorted in dependency order.** The producer warp claims with one `atomic_add`. This is the software version of Inductor's block scheduler, and also MPK's linearized task list and Hazy's 70B global queue [ext].
   - *Deadlock freedom:* an item waits only on lower tickets, which running persistent CTAs already hold; by induction everything makes progress. This holds only if every CTA claims in increasing ticket order.
4. **Weights load without waiting for dependencies.** The producer issues weight (and past-KV) TMA loads as soon as a ring page is free. Only consumers wait on activation counters.
   - Shared memory is about 200 KB per SM, about 26 MB GPU-wide, which is roughly 6 µs of HBM time [math].
   - Any dependency stall shorter than that is hidden.
   - At least 6-8 page loads of 8 KB stay in flight per SM. Little's law needs 33-66 KB at about 33 KB/µs and 1-2 µs latency [math]. This replaces Inductor's resident-block occupancy.
5. **Completion counters, no grid barriers.**
   - The last finisher of a tile sums the split partials, runs the epilogue, and increments one counter per output range: per head for Q/K/V and attention, per 64 columns for hidden and MLP. Today's split-K is not "last finisher". It uses a fixed owner (`_reduce_splits`: the last K range waits for the others), and step 0 measured that wait as the largest tail at b64 (P1).
   - The O-proj and down-proj epilogues also add each token's Σx² into an FP32 slot, with its own counter.
6. **Attention as two swapAB GEMMs per item.** S = Q·Kᵀ, online softmax, then O = P·V, on the g0 TMA + WGMMA main loop.
   - K/V chunks take the weight's role (64 keys on M); the 4 grouped query heads take the token's role (N padded to 8 or 16).
   - V enters as an MN-major A operand, which WGMMA supports for 16-bit types.
   - Split-KV partials merge through the same "last finisher" counter.
   - Chunk count is derived from the SM count, with no 16-chunk cap.
   - At short context: one chunk, no merge.
   - *Built differently (§8.8):* rows are staged with `cp.async` by the body's own threads into the ring's idle B slots, not through ring TMA pages. The math is warp-level `mma.sync`, with heads padded to N = 8, and the softmax keeps its two passes (BF16 scores and probabilities, as eager rounds them). Split-KV, chunk count and the 16-chunk cap are unchanged.
7. **One launch shape:** warp-specialized, one producer warp plus consumer warpgroups. Only item sizes vary by op.

### 4.3 Item sizing (starting candidates for the timed search) [math]

Assumes 4.3 TB/s ÷ 132 ≈ 33 KB/µs per SM. The unit is one 64 × 64 weight block (8 KB, about 0.25 µs per SM). Partial sums cost tokens × 64 × 4 B per item, in L2.

| Op | Tiles × K blocks | Item | Items | Per SM | Partials at b64 |
|---|---|---|---|---|---|
| Q/K/V | 48 × 32 | 4 K blocks (32 KB) | 384 | 2.9 | 6 MB |
| O-proj | 32 × 32 | 4 K blocks | 256 | 1.9 | 4 MB |
| gate/up (paired) | 128 × 32 | 4 K blocks (64 KB) | 1,024 | 7.8 | 16 MB |
| down-proj | 32 × 128 | 8 K blocks (64 KB) | 512 | 3.9 | 8 MB |
| lm_head | 2,004 × 32 | full K (256 KB) | 2,004 | 15 | none |
| attention | b × 8 × chunks | ~32 KB of K/V | ≥ 512 | ≥ 3.9 | merge statistics |

Each op's total work per SM: Q/K/V 2.9 µs, O-proj 2.0, gate/up 15.6, down-proj 7.8, lm_head 122. Partials add about 30% L2 traffic at b64, which is why K length is timed per batch (down-proj at b64 may prefer 16 K blocks).

### 4.4 Where every idea went

| Idea | Tag | Outcome |
|---|---|---|
| Per-GEMM split-K | ours | Item K range (rule 1) |
| Stream-K | ext | Items plus claiming (rules 1, 3) |
| Inductor's many blocks plus hardware scheduler | ext | Items plus global ticket (rules 1, 3) |
| Inductor's resident blocks | ext | ≥ 6-8 loads in flight from the producer (rule 4) |
| Timed choice | ours | Item size in `search_plans` |
| Merged Q/K/V GEMM | math | Rule 2 |
| Counters at b>1 | ours | Per-range counters (rule 5) |
| Hazy's chunk counters, Luminal's barrier strides | ext | Rule 5 |
| Norm fold | math | γ on load plus 1/rms in the epilogue (Fact 2) |
| Recomputing the norm in each consumer (Inductor, Hazy) | ext | Dropped; the fold keeps the graph fine-grained |
| Producer and page preloading (ours, Hazy, MPK) | ours/ext | Generalized (rule 4) |
| L2 prefetch kernels (Together) | ext | Dropped; rule 4 already keeps HBM busy |
| Tensor-core GQA decode (FlashInfer, FlexDecoding) | ext | Rule 6; built with `mma.sync` over `cp.async` staging (§8.8) |
| Per-head attention → O-proj sync (Hazy 70B) | ext | Falls out of rules 2 and 5 |
| Barrier fence cost | spec | Step 0 |
| gemv against swapAB at b1 | ours | Both remain candidates; timing decides |
| Abandoning megakernels (Together) | ext | Rejected for dense decode: their evidence is batch-1, and their failures came from incompatible launch shapes (MoE, MLA) |

## 5. Implementation plan

Each step is shippable on its own and has a measurable gate. Measure every step with:

- `artifacts/llama1b_decode_sweep/scripts/mb_cta.py`: per-CTA phase timeline, active CTAs, wait share;
- `scripts/run_sweep.sh`: Nsight Systems step time and the DRAM-read band;
- the teacher-forced numeric check in `compiler.py` for correctness.

Configs: b1, b8 and b64 at ctx16 and ctx2048.

### Step 0: why a barrier costs 3.9 µs at b64 (about 1 day)

- In the timer build (`MEGABAKE_PHASE_TIMER=cta`), stamp before and after `counting_grid_arrive` and after `counting_grid_wait`, and the same in `checked_grid_barrier`, in `runtime.py`.
- Split the barrier into: last work done → arrive, arrive → last arrival, last arrival → release observed.
- Leads:
  - `checked_grid_barrier` also reads `globaltimer` in its poll loop;
  - the release reduction waits for earlier stores (the larger outputs at b64);
  - CTAs still inside attention's unit barriers.
- **Gate:** the cause is known, or barrier latency at b64 is ≤ 1.5 µs. Counters in step 4 use the same release/acquire fences, so this matters past the barriers themselves.
- **Result (done, 2026-11-25): both halves of the gate pass.** Measured correctly, a barrier costs 0.96 µs at b1, b8 and b64. The 3.9 µs was a timer artifact. The full write-up is in §8.2.

### Step 1: ring with split-K and 32/64-row token tiles (the knot)

1. **`cutlass_gemm.py`:**
   - **The guard at line 377 is load-bearing.** Ring mode stores the stall-report address and the ring cursor (`RING_CURSOR_SLOT`) in `storage.split_arrival`, the same shared-memory slots split-K uses (`ring_init`, line 882). Relocate those first; the read-only pass in §8.3 maps every slot. Only then lift the guard.
   - In `produce_table`, iterate (tile, K range) items instead of whole-K tiles; each ring page already holds one K tile of A, so a K range is just a run of pages.
   - The consumer accumulates the range and runs the existing split fixup (last arrival sums FP32 partials, then the epilogue).
2. **Larger token tiles.** The ring's B slot grows from 16 to 32 or 64 rows (2 KB → 8 KB per page). Recompute ring pages from the shared-memory budget, favoring A pages (rule 4).
3. **`planner.producer_possible`:** accept split bodies and `cta_shape[0]` in {16, 32, 64}.
4. **`schedule._ring_possible` and `_counted_producer_body`:** accept `_k<n>` bodies. A split producer publishes its tile counter from the last-finisher path.
5. **`sm90/gemm.py:plan_splits`:** delete the `staged` early return. Choose per shape class, so O-proj and down-proj split while gate/up and lm_head stay whole.
6. **`plan.py:search_plans`:** add split candidates per shape class (1, 2, 4, 8, 16) next to the worker-count variants, so the timed path picks them.

**Gate:** O-proj and down-proj show ≥ 128 active CTAs, max/mean work ≤ 1.3, and b≥8 runs with the producer warp.

**Expected:** −150 to −200 µs at b32/b64 [ours], up to about −520 µs on O-proj and down-proj [math].

Part of this shipped in e50ace3, which splits O-proj and down-proj 4 ways at b≥32 (2,736 → 2,588 µs at b64, Nsight, per its comment). What remains [ours, step 0]:
- at b64, the fixed-owner tail, about 350 µs; a last-finisher fixup (rule 5) targets it;
- at b8, the 32-CTA phases, since the producer forbids splits.

**Result (done, 2026-11-26, branch `step1-ring-splitk`): gate partly met.** Full write-up in §8.5.
- Items 1, 3, 5 and 6 are done.
- Item 2 is done without favoring A pages: each page still has its own B slot.
- Item 4 is done for `_ring_possible` only: split producers don't publish counters.
- Gate: ≥ 128 active CTAs passes; b32 and b64 run with the producer, which passes; max/mean work is 1.87, which fails (fixed owner, P1). b8 was not measured.
- Step time (`pipelined_call_us`, ctx16/ctx2048): b1 987/1,169 → 985/1,168 µs, b32 1,509/2,738 → 1,448/2,732 µs, b64 2,028/4,599 → 2,031/4,553 µs [ours].
- The −150 to −200 µs above was already in the baseline (e50ace3), and the producer doesn't speed up the owner CTAs that end each phase.

### Step 2: claimed items (still with today's barriers)

1. **Runtime primitive `claim_item(tickets, phase, epoch)`:** a relaxed `atomic_add` on a per-phase ticket, so no reset is needed.
   - Each CTA claims until its first failed claim, so a phase adds exactly `items + workers` per call.
   - Base for call *e* = `e × (items + workers)` [math].
2. **Producer as the claimer.** In `produce_table`, replace `StaticPersistentTileScheduler` with claims.
   - Write each claimed item id into a per-page tag in shared memory (next to the existing split slots and `RING_CURSOR_SLOT`).
   - The B loader and the MMA warpgroup read the item id from the page, not from a strided iterator.
3. **Codegen.** Bodies that keep the strided iterator (`_affine_work_iterator`) get a claimed-iterator variant. Attention and gemv bodies claim from thread 0 and broadcast through shared memory.

**Gate:** average CTA wait share at b64 drops from 42% of span, and no phase has max/mean work above 1.2.

**Expected:** [spec]. Small while barriers remain, since items are already equal after step 1. Its real payoff comes in step 4, when CTAs arrive at phases at different times.

**Result (2026-11-26): built, gate not met, reverted.** Full write-up in §8.6.
- Claiming ahead defeats balance. The producer claims before the CTA is free, so the first producers in a phase took up to a queue's worth of items each: k and v ran on 8 CTAs instead of about 100 [ours]. GEMMs therefore claimed only past the first wave, which in single-wave phases means nothing.
- Generic bodies claiming from thread 0 cost b1 +30 µs: two atomic round trips per phase on its critical path [ours].
- The final build measured b1 −10/+1 µs, b32 +60/+47 µs and b64 +101/+134 µs (ctx16/ctx2048) [ours].

### Step 3: fold RMSNorm into the GEMMs

1. **Graph rewrite** (in `ops/norm.py` matching or the planner's fusion pass): the pattern `rms_norm(x) * γ → matmul(W)` becomes a GEMM with two attributes:
   - `b_column_scale = γ`, applied to the activation tile in shared memory per K slice;
   - `epilogue_row_scale = rsqrt(ss[token] / H + eps)`.
2. **Producer side.** Epilogues that write the residual stream (O-proj, down-proj, and the embedding for layer 0) compute Σx² over their 64 columns per token and `red.add` it into an FP32 `ss[token]` slot, with a counter. The final norm before lm_head is handled the same way.
3. **Consumer side.** The epilogue (or final split fixup) waits on the `ss` counter (all column tiles of the row), then scales the accumulator rows.
4. Remove the 33 `generic_reduction [rms_norm]` phases and their `mul` phases.

**Gate:** zero norm phases, and the teacher-forced check passes at the existing tolerance.

**Expected:** about −100 µs at b1 and about −140 µs at b64 [ours/math]: the norm critical path (68 and 108 µs) plus 33 barriers at about 1 µs. The earlier −237 µs at b64 used the sweep's 3.9 µs per barrier, which step 0 corrected.

**Risk:** the GEMM now consumes un-normalized x. BF16 keeps relative precision, but verify against the reference.

**Status (2026-11-26): not built.** What the design needs, found while scoping it:
- **γ.** Applying γ to B needs a new ring stage between the B load and the MMA: a warp scales the TMA-landed tile in shared memory, fences the async proxy, then arrives on a second barrier per page. The alternative is γ-scaled weight copies at compile time. They re-round the weights, take about 1.3 GB for Llama-1B, and go stale if parameters change.
- **Σx².** With the spread fixup, a split stores 1/splits of its tile's elements in WGMMA accumulator order. A per-token partial sum over its slice therefore needs a reduction across threads before it can be published.
- **Expected gain.** At b64, the norm path after §8.7 is 2 × 2.1 µs per layer plus 32 barriers: about 100 µs [math]. At b1 the norms have no barrier (P3), so the gain there is at most their 68 µs of work.

**Result, 2026-11-26 (§8.9): built, verified, slower; opt-in (`MEGABAKE_NORM_FOLD=1`).** It uses the third option for γ below, decode only. b64 ctx16 measured 1,541 → 1,975-2,028 µs.
- The fold code alone, in every GEMM variant but folding nothing, measured 1,621 µs. The kernel grew from 23,449 to 39,225 SASS lines.
- Not bit-exact with eager, so prefill never folds.

**Scoping, 2026-11-26 (§8.8; before it was built).**
- **Measured ceiling** [ours, light timer]: the 32 norm intervals take 98 µs at b64 ctx16, 99 µs at b64 ctx2048 and 102 µs at b32 ctx2048. The fold also adds epilogue work, so expect less.
- **A third option for γ** [spec]. The producer epilogue (O-proj and down-proj, which already add the residual) also stores BF16(h·γ) next to h. The consumer GEMM reads that as B and scales its accumulator rows by r = rsqrt(Σh²/H + ε) before rounding. No ring stage and no weight copies. It rounds h·γ where the reference rounds (h·r)·γ: about one BF16 rounding of difference per element of B [math].
- **Σx² must combine deterministically.** Atomic adds across tiles or splits make r differ from run to run. The teacher-forced check reruns the kernel and requires identical outputs (`_outputs_identical` in `compiler.py`), so it rejects such a candidate whenever it runs. Per-tile partial slots, summed in a fixed order by the consumer, avoid that: 32 tiles of 64 columns per token on Llama-1B.
- **Producers that are not GEMM epilogues.** The first norm follows the embedding gather and the last precedes lm_head. At b1 the q/k/v, O-proj and down-proj are GEMVs, so a b1 fold needs the GEMV bodies as well.

### Step 4: per-range counters replace all barriers; one global ticket

1. **Generalize `_count_gemm_inputs` (`schedule.py`)** from "one producer that writes the whole activation" to every edge, waiting per range:
   - Q/K/V → attention: per head;
   - attention → O-proj: per head;
   - gate/up → down-proj: per 64 columns;
   - residual or ss → norm-scaled GEMM: per column tile plus the ss counter.
2. **Use the existing event primitives** (`publish_event` / `wait_for_event` in `runtime.py`), which already use running targets `(epoch + 1) × trigger_count`. Use `poll_at_least` for warp-level waits with stall diagnostics.
3. **One global ticket.** Flatten the per-phase item lists into one list in dependency order; it is the phase table with item counts. `claim_item` returns a global index, mapped to (phase, item) through a prefix-sum table. The producer runs ahead across op boundaries, limited only by free ring pages.
4. **Memory planner.** It currently releases buffers at the barrier that closes their last use. Without barriers, give each layer its own activation buffers: at decode they are small (b64 × 8,192 × 2 B ≈ 1 MB each), so no reuse is needed.
5. **Hang test before anything else.** Using the stall reporter (`STALL_*`, `poll_at_least` timeouts), run 10⁴ calls across b1/b8/b64 with randomized ticket contention.

**Gate:** zero grid barriers inside the step, average CTA wait below 15% of span at b64, and no stall reports.

**Expected:** the barrier latency itself is only about 112 µs at b64 and 156 µs at b8 (corrected; the sweep's 531 µs was mostly GEMM tail work). Most of this step's gain must come from the imbalance waits that barriers expose [ours/math]. Overlaps with steps 1-2. Each counter edge pays the same ~1 µs of fence plus visibility that a barrier does, but only on the edge's own critical path.

**Known risk [ours]:** counting attention after Q/K/V was measured slower (1,564 µs) and removed (comment in `schedule.py`). Re-test it after step 6. If it is still slower, keep that one edge on a barrier; this is a timed choice.

**Status (2026-11-26): not built.** After the spread fixup, average CTA wait at b64 ctx16 is already 13% of the span, below this gate's 15%. The barriers themselves cost about 112 µs per step at b64 [ours, step 0]. What remains for this step is overlap across op boundaries, against the largest change in the plan: memory planner, ticket ordering, hang test. It also carries correction 4's risk: new code in every body moves the kernel's register count.

**Result, 2026-11-26 (§8.9): gate/up → down-proj counts at b>1.** b64 −11/−45 µs (ctx16/ctx2048); b32 within noise (1,264 → 1,277 µs at ctx16, one build each). Not built:
- attention → O-proj: at b64 every head finishes only in attention's last wave, so ~1 µs per layer at most;
- zero barriers and the global ticket: barriers cost ~1 µs each, wait share is 13%, and §8.6's claim path cost more than that.

**Scoping, 2026-11-26 (§8.8).** At b>1 no edge was counted yet (§2.1). The two candidates, and what each needs:
- **gate/up → down-proj** is the only GEMM → GEMM edge with an unsplit producer (paired gate/up publishes per 64-column tile). It needs three changes:
  - lift `_counted_source`'s one-token-row condition;
  - room in the phase table for a split consumer's counted mode and base, since columns 4-5 hold its split-K state;
  - the split's K offset in the B loader's counter index.
- **attention → O-proj.** Attention publishes one counter per (sequence, query head). A GEMM consumer whose token tile holds the whole batch waits per head for `batch` arrivals.
- **Expected** [math]: about 1 µs per removed barrier (§8.2), plus the overlap of the producer's tail. After the spread fixup the GEMM phases are balanced (max/mean ≈ 1.0), so that overlap is small: 16-50 µs per step at b64 for gate/up → down.

### Step 5: verify weight run-ahead

- The ring producer already waits only for free pages (`produce_table`). With the global ticket it runs into the next op's weights while consumers wait on counters.
- Tune `producer_ring_pages()` so that at least 6-8 pages are in flight.

**Gate:**
- time with DRAM below 30% at b64 ctx16 falls from 72% toward 30% or less;
- the global-load stall drops toward 3.3 per issued instruction (ncu).

**Status (2026-11-26): not built**; it follows step 4. At b64 only 10 ring pages fit, because each page carries an 8 KB activation slot as large as its weight block (§8.5, finding 3).
- **Probe again after §8.9:** 8 pages 1,565 against 10 pages 1,545 µs (b64 ctx16). Same answer.
- **Probe (§8.8):** with 8 instead of 10 ring pages, b64 ctx16 measured 1,574 against 1,555 µs, within build noise. Run-ahead depth is not what limits b64 today; the latency-bound small phases (q/k/v, O-proj) and their barriers are. The B slots are also the attention's staging memory now (§8.8), so a ring with fewer B slots would cost attention stages.

### Step 6: attention as swapAB items

1. **New body `attention_decode_swapab`** (`bodies/cuda/sm90/`), built on the g0 ring main loop:
   - A = K chunk (64 keys × 64 dims, K-major), B = Q for the group (4 heads padded to 16), accumulator = Sᵀ;
   - online softmax across keys in registers (warpgroup reductions);
   - then A = V chunk (MN-major), B = P.
   - K/V pages go through the weight ring, so past-KV loads run ahead under rule 4.
2. **Move RoPE and the KV-cache write into the Q/K/V GEMM epilogue** (one head per tile). This removes the prologue that is part of today's 856 µs at b64 ctx16.
3. **Split-KV.** Chunks are derived from the worker count (items ≥ 2 × 132), and `DECODE_MAX_CHUNKS = 16` goes away. Partials (m, l, O) go to scratch; the last finisher merges and publishes the head counter. One chunk at short context means no merge.

**Gate:** marginal KV bandwidth ≥ 4 TB/s at b64, and attention at b64 ctx16 ≤ 150 µs.

**Expected:**
- up to about −900 µs at b64 ctx2048 and about −700 µs at b64 ctx16;
- b1 long context improves from 0.38 TB/s marginal, though only 8 KV heads limit it; Inductor reaches only 1.21 TB/s there.

The approach is proven [ext: FlexDecoding, FlashInfer]. Reaching lm_head's 4.1-4.7 TB/s is [spec].

**Item 3 (§8.9): no change.** `MEGABAKE_ATTENTION_MAX_CHUNKS=0` lifts the 16 cap to the worker count. On Llama-3.2-1B at 132 SMs the split model still picks 16 chunks at b1: 8 rows × 16 = 128 items in one pass. Forcing 32 measured 1,118 → 1,375 µs at b1 ctx2048. Item 2 is not built.

**Status (2026-11-26, later): item 1 is built in another form (§8.8).** Rows are staged by every body thread with `cp.async` into the ring's B slots, which are idle outside GEMM phases, instead of going through the ring's TMA pages. The math is warp-level `mma.sync`, not WGMMA. Marginal KV bandwidth is 3.42 TB/s at b32 and 3.22 at b64, so the gate (4 TB/s) is not met. Attention at b64 ctx16 is 158 µs (light timer, 15 + 1 intervals), just above the 150 µs half of the gate. ctx16 kernels do not use the new path (rows of under 256 keys), so this is the old body's number. Items 2 and 3 are not built. The two paragraphs below are the earlier status, kept for the measurements.

**Earlier status (2026-11-26): only the value sum changed (§8.7).** Items 1-3 are not built. Marginal KV bandwidth is still about 1.7 TB/s at b32 and b64 (P2), against the 4 TB/s gate.
- **Shared memory is the constraint for item 1.** At b32 ctx2048 the kernel uses 228,144 of 232,448 B: 14 ring pages of 12 KB, plus decode attention's chunk scores (4 heads × 2,143 keys in FP32, 34 KB).
  - Scores and probabilities are rounded to BF16 before use, so storing them as BF16 would free about 17 KB with the same results [math].
  - K/V pages through the weight ring would compete with the producer's run-ahead into the next phase's weights.
- **Measured dead ends** for the CUDA-core body (b32 ctx2048, best 2,587 µs):
  - L2 bulk prefetch of value rows from the score loop: 2,953 µs;
  - prefetching key rows 128 or 256 keys ahead as well: 2,967-3,000 µs;
  - score unroll 8: 3,115 µs;
  - value unroll 8 or 32: 2,722 and 2,810 µs.
- Online softmax is not a drop-in fix. Today's body rounds scores and probabilities to BF16 as eager does, and is bit-exact with eager for one chunk (`test_split_context_decode_matches_eager_at_long_contexts`); a running maximum rounds probabilities at a different scale.

### Interim decision (product, not engineering)

Until steps 1 and 6 land, b≥32 runs 1.3-1.9× slower than Inductor [ours]. Routing b≥32 to the Inductor/cuBLAS path stops that loss immediately, at the cost of maintaining two paths.

Step 1 has landed without changing this at b64: 2,031 µs (`pipelined_call_us`) against Inductor's 1,493 µs (Nsight Systems, a different method) at ctx16 [ours]. The decision still waits on the owner-tail fix and step 6.

With the owner-tail fix (§8.7), MegaBake measures b32 1,362/2,644 µs and b64 1,555/4,117 µs (`pipelined_call_us`, ctx16/ctx2048). Inductor was 1,494 µs at b32 ctx16, and 1,493/2,416 µs at b64, measured with Nsight Systems on the old sweep. Inductor has not been re-measured with `pipelined_call_us`. Until it is, b32 ctx16 is roughly even, and long context is still about 1.7× slower at b64 [ours, different methods].

After §8.8, MegaBake measures b32 1,359/1,982 µs and b64 1,555/2,878 µs (ctx16/ctx2048). Against Inductor's old Nsight b64 ctx2048 number (2,416 µs) that is 1.19× rather than 1.7× [ours, different methods].

## 6. Expected landing [spec]

The anchor is Hazy's measured 67% of the floor on our H200 at b1, and 78% of H100 bandwidth in their post, with a smaller version of this design.

| case | today (sweep) | after §8.8 (`pipelined_call_us`) | Inductor | Hazy | at 67-75% of floor |
|---|---|---|---|---|---|
| b1 ctx16 | 985 | 983 | 1,033 | 769 | ~690-770 |
| b64 ctx16 | 2,748 | 1,555 | 1,493 | - | ~700-780 |
| b64 ctx2048 | 4,638 | 2,878 | 2,416 | - | ~1,900-2,100 |

Only steps 1 and 3 have proven or computed gains: about −150 to −200 µs (already shipped at b≥32 by e50ace3) and about −140 µs at b64.

Step 1 itself measured −61 µs at b32 ctx16 and −47 µs at b64 ctx2048, and was flat elsewhere [ours, §8.5].

The owner-tail fix measured −472 µs at b64 ctx16 and −447 µs at b64 ctx2048 (`pipelined_call_us`, §8.7), against the at most 670 µs estimated in P1.

Step 6's attention (§8.8) measured −1,234 µs at b64 ctx2048 and −601 µs at b32 ctx2048, against the up to −900 µs expected at b64 ctx2048. The −700 µs expected at b64 ctx16 did not appear: since e50ace3 attention at ctx16 is ~160 µs per step, and the new path does not apply there.

The "today" column above is the old Nsight sweep. After §8.8, the largest levers left are these [ours/math]:
- the latency-bound small phases at b32/b64 and their barriers: at b64 ctx16, q/k/v 242 µs, O-proj and down-proj 395, the norm intervals 98 (light timer; steps 3 and 4);
- long-context attention from 2.55 TB/s to 4 TB/s: about 600 µs at b64 ctx2048;
- gate/up plus down-proj bandwidth at b64: about 200 µs.

## 7. Risks

- **Producer run-ahead.** Step 1 changes the ring's page unit. The producer's run-ahead is why b1 leads Inductor today; re-check b1 after every step. After step 1, b1 is unchanged (985/1,168 µs, 20/18 ring pages). After §8.7 it is 985/1,154 µs.
- **Register coupling (found 2026-11-26, §8.7).** ptxas picks one register count for the whole megakernel, and loops in every body schedule within it. A change in one body therefore moves the speed of others.
  - Removing the fixed owner's 240-load reduction took the count from 168 to 135. The decode value loop then issued 23 of its 32 loads before first use, instead of 32.
  - Sibling splits took it from 159 to 141, and the score loop issued 1 of 4 key loads instead of 4.
  - The CTA-timer build hides this; only step time or the light timer shows it.
  - Pinning registers (`min_blocks_per_mp=1` at launch) hung the kernel.
  - To check a build, keep the cubin (`CUTE_DSL_KEEP=cubin`, `CUTE_DSL_DUMP_DIR`), read `REG` with `cuobjdump -res-usage`, and count loads before first use in `cuobjdump -sass` (`artifacts/dataflow-e2e/sass_loops.py`). `CUTE_DSL_KEEP=sass` needs nvdisasm 13.4 or later; this machine has 12.8.
  - A durable fix means fewer values held live across phases kernel-wide, or giving hot loops their own register budget [spec].
  - **Attention is out of it after §8.8.** Its long-context loops keep loads in flight with `cp.async` (no registers) and do the math on tensor cores, and REG fell from 159 to 126 at b32 ctx2048. Sibling splits, which cost +600 µs at b32 ctx2048 through this coupling, now gain there (§8.8). Register-load loops remain in the short-context attention body and the b1 GEMVs.
- **Code-size coupling (found 2026-11-26, §8.9).** Code that is compiled in but never executed slows the whole megakernel.
  - The norm fold's paths in every GEMM variant, none of them run, took b64 ctx16 from 1,541 to 1,621 µs, at REG 167 against 162.
  - The SASS went from 23,449 to 39,225 lines.
  - Attention, whose source did not change, slowed with the rest (149 → 191-204 µs, light timer).
  - Compile each feature only into the variants and roles that use it, and compare SASS line counts (`cuobjdump -sass`) before and after.
- **Shared-memory scratch overrun (found in step 1).** Codegen generates each body widened to the launch's CTA but sized its shared scratch from the plan's unwidened body. Decode attention at b32/b64 ctx2048 wrote 660 B past its scratch.
  - Ring kernels now allocate the widened size ([codegen.py:1446](../src/megabake/codegen.py#L1446)).
  - Kernels without the ring still overrun, into GEMM storage that is reset every phase, so it is harmless there (`shortcut:` comment).
  - Anything new that keeps state in shared memory across phases must live in a ring kernel, or this must be fixed for all kernels first. Fixing it everywhere pushed the 30-layer SmolLM unit-test plan 48 B over the 232,448 B limit.
- **Deadlock.** The ticket ordering argument assumes producers claim strictly in increasing order. The hang test in step 4 comes first.
- **Claiming ahead (found in step 2).** Rules 3 and 4 pull against each other: the producer runs ahead, so whatever it claims, it claims before its CTA is free. With about one item per CTA, the first producers into a phase take all the items (§8.6, finding 1). Step 4 needs items small enough that one item of lead is a small share of a CTA's work, and a lead limit of about one item.
- **Divergent code in GEMM bodies (found in step 2).** One `elect_one` mbarrier arrival in the MMA warps' item loop made ptxas serialize every wgmma (C7519). Check every GEMM-body change with `CUTE_DSL_COMPILER_OPT=remarks{ptx}`.
- **Lent shared memory (found in step 6, §8.8).** Long-context decode attention writes the ring's B slots and epilogue stages (`sB`, `sC`) between GEMM phases.
  - Anything that keeps state there across phases would collide with its copies: B loaded ahead for the next GEMM phase (step 1's "favor A pages" item, or a B-slot preload), or a TMA store still reading `sC` after its phase returns.
  - Change [`attention_staging_bytes`](../src/megabake/codegen.py#L1823) together with such a change, or set `MEGABAKE_ATTENTION_STAGED=0`.
- **Attention numerics (step 6, §8.8).** The staged body is not bit-identical to the register body: tensor cores sum in another FP32 order. Per region it is within 4.4e-4 of PyTorch, against 9.6e-5 for the register body, at b32 ctx2048.
  - The bit-exact checks against eager in `test_split_context_decode_matches_eager_at_long_contexts` pass. They hold because BF16 rounding rarely sees an FP32 order change, for this body as for the old one.
  - A test comparing the two bodies bit for bit would fail.
- **Norm-fold numerics** (step 3).
- **L2 traffic** from split partials at b64 (about 30%). Mitigated by the timed choice of K length.
- **One known regression:** counted attention after Q/K/V (see step 4).

## Sources

- Hazy Research, "Look Ma, No Bubbles": https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
- Hazy Research, TP Llama-70B megakernel: https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main
- Together AI, "The road to Together Compiler": https://www.together.ai/blog/road-to-together-compiler
- Luminal, "Compiling Models to Megakernels": https://blog.luminal.com/p/compiling-models-to-megakernels
- Mirage Persistent Kernel (arXiv 2512.22219): https://arxiv.org/html/2512.22219v1
- Stream-K (arXiv 2301.03598): https://arxiv.org/pdf/2301.03598
- FlashInfer (arXiv 2501.01005): https://arxiv.org/html/2501.01005v1

## 8. Agent handoff

Hand agents **one step at a time**. Each brief below is self-contained: give the agent §8.1 plus one step brief, and point it at this doc for background. Write the brief for step N+1 only after step N has landed, because each step's measurements change the next.

| Step | Brief | Ready to hand off? |
|---|---|---|
| 0, barrier cost | §8.2 | Done (result in §8.2) |
| 1, ring + split-K | §8.3 (skipped), result in §8.5 | Done; gate partly met |
| Owner tail at b64 | none, result in §8.7 | Done (spread fixup); also sibling splits (opt-in) and a value-sum fix |
| 2, claimed items | none (done from §5), result in §8.6 | Tried and reverted; gate not met, slower |
| 3, norm fold | none, result in §8.9 | Built and verified, slower; opt-in |
| 4, counters | none, result in §8.9 | gate/up → down at b>1 done; the rest not built (reasons in §5) |
| 5, run-ahead | probes in §8.8 and §8.9 | Not the limit at b64 |
| 6, attention | none, results in §8.8 and §8.9 | Item 1 done in another form (staged rows, `mma.sync`); item 3 measured, no gain; item 2 not built |

**Recommended next** (2026-11-26, from §8.9):
1. **Long-context attention, the rest of the way to 4 TB/s.** It is now the largest lever: ~600 µs at b64 ctx2048 (105 µs per layer at 2.55 TB/s). Profile the staged loop first. `tools/attention_stages.py` reads zeros at batch > 1 (§8.7), so fix that.
2. **A code-size budget for the megakernel** (§7). Unexecuted fold code cost +80 µs. Compile any further epilogue feature only into the variants and roles that use it.
3. **The norm fold, only with that budget.** Ceiling ~98 µs at b64. Its measured costs (§8.9) are the consumers' slot loads before the mainloop, the producers' extra epilogue work, and the code size.
4. **Re-measure Inductor** with `pipelined_call_us`, before deciding the interim routing.

The list from §8.8, kept for its numbers (items 1 and 3 done in §8.9):
1. **Small phases at b32/b64 ctx16** (now the larger share of the step). At b64 ctx16 the light timer gives q/k/v 242 µs, O-proj and down-proj 395, gate/up 388 and the 32 norm intervals 98, against 158 for attention. q/k/v and O-proj move 12 and 8 MB per layer at 0.7-1.0 TB/s: latency, not bandwidth. That is steps 3 and 4's territory. Step 4 at b>1 first needs phase-table columns for split consumers: columns 4-5 hold both the split-K state and the counted mode and base.
2. **Long-context attention, the rest of the way to 4 TB/s** (105 µs per layer at b64 ctx2048, 2.55 TB/s): step 6 item 3 (chunks without the 16 cap, for b1), and more stages from BF16 scores (exact when the scale is a power of two, as with head_dim 64).
3. **Sibling splits by batch:** they gain at b32 (−82/−64 µs) and cost +28-33 µs at b64 ctx16 (§8.8). A per-plan choice, not the global flag.
4. **Re-measure Inductor** with the same method, `pipelined_call_us`, before deciding the interim routing.

### 8.1 Common brief (include with every step)

**Environment**
- Work from `/workspace/megabake` with `.venv/bin/python`.
- Export first: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1`.
- One H200 (132 SMs). Don't run two GPU jobs at once; timings interfere.

**Commands**
- Per-CTA timeline for one config. It takes about 30 s at b1 and about 4 min at b64:
  `.venv/bin/python artifacts/llama1b_decode_sweep/scripts/mb_cta.py --batch 64 --context 16 --out <your_dir>/b64_ctx16.json`
- Step time without a profiler. Read `pipelined_call_us` from the printed `decode_...` line:
  `.venv/bin/python benchmarks/full_model.py --model meta-llama/Llama-3.2-1B --modes decode --contexts 16 --batch 64 --variants megabake --out <your_dir>/run`
- Barrier breakdown for one config, a superset of the timeline above (the step 0 timer is on `main` since 34c51ff):
  `.venv/bin/python artifacts/step0-barrier/mb_cta_barrier.py --batch 64 --context 16 --out <your_dir>/b64_ctx16.json`
- Step 1 tools (local only: `artifacts/` is not tracked):
  - `artifacts/step1-ring-splitk/run_steps.sh <out_dir> [src_tree]` runs b1, b32 and b64 at ctx16 and ctx2048, about 15 minutes.
    - Each batch starts a new process that imports `src/`, so don't edit `src/` while it runs.
    - To measure `main` while you edit, pass a `git worktree` of `main` as `src_tree`.
  - `artifacts/step1-ring-splitk/run_one.sh <out_dir> <batch> <context> [ENV=VAL ...]` runs one config.
  - `artifacts/step1-ring-splitk/gate.py <timeline.json> ...` prints, per GEMM body, the median active CTAs and max/mean work, plus span and wait share.
- Step 6 tools (local only):
  - `artifacts/attn-ring/queue.sh <out_root> <src_tree> <name>:<batch>:<context>[:ENV=VAL,...] ...` runs configs in turn and appends `pipelined_call_us` to `<out_root>/summary.txt`.
    - Pass a snapshot as `src_tree` (`rsync -a src benchmarks tests tools pyproject.toml <dir>/`, about 3 MB) to keep editing `src/` while it runs.
    - b1 takes about 2 minutes per config, b64 about 4.
  - `artifacts/dataflow-e2e/interval_times.py --batch B --context C --out x.json`: barrier-interval times summed per kind, from the light timer. It is the per-part timer that matches step time (correction 4).
  - `artifacts/attn-ring/region_errors.py`: the compiler's teacher-forced check run on every region, recording each region's error against PyTorch on its own inputs. Use it for sharp numerics: logits through 16 layers of random KV state are 3-4% from FP32 for every BF16 path, eager included.
  - `artifacts/attn-ring/ab_numerics.py --knob ENV`: logits and appended KV for two values of one knob, against eager and FP32.
  - A 2-layer truncation of Llama-3.2-1B does not plan ("one structurally complete plan", workers=0). Not investigated.
- Tests:
  - `.venv/bin/python -m pytest tests/unit -q`
  - `.venv/bin/python -m pytest tests/gpu/test_phase_runtime.py tests/gpu/test_table_gemm.py tests/gpu/test_codegen_gpu.py -q`
  - `.venv/bin/python -m pytest tests/gpu/test_stall_diagnostics.py -q`, in its own pytest process. The GPU is in Exclusive_Process mode: these tests start subprocesses, which fail with "CUDA-capable device(s) is/are busy" if this pytest process already holds a context from the other files.
  - End to end: `tests/gpu/test_task31_full_model.py`
  - GPU tests need `MEGABAKE_RUN_GPU_TESTS=1`; without it they are skipped.
  - Three tests in `test_table_gemm.py` fail on `main` (34c51ff) and on the step 1 branch, with the same error, so they don't count as "a test that passed on `main`". The three are `test_table_launch_runs_tuned_gemms_in_stateful_decode`, `test_table_launch_streams_weights_in_stateful_decode` and `test_graphed_stateful_decode_matches_eager`. In each, one KV-cache element differs from eager by one BF16 ULP (1.2e-4 at index (0, 3, 2, 41)). Step 0's report said these files passed.

**Timeline metrics.** A `rows` entry is per CTA: `[start, done_0, left_0, done_1, left_1, ...]` in µs. For phase *i* (with `left_-1 = start`):

| Metric | Definition |
|---|---|
| work | `done_i − left_(i−1)` |
| wait | `left_i − done_i` |
| active CTAs | CTAs with work > 0.3 × the phase's maximum work |
| imbalance | max work ÷ mean work |
| barrier latency | median(`left_i`) − max(`done_i`), for phases with `barrier: true` |
| wait share | Σ wait ÷ (Σ work + Σ wait), averaged over CTAs |

Phases are named in the JSON `phases` list.

**Timer caveat.** `done_i` is the release of the CTA sync after the body, which is when all of the CTA's warps are done. This holds only with the step 0 timer, where thread 0 fences before reading the clock. The sweep's timelines in `artifacts/llama1b_decode_sweep/timelines/` predate the fix. Their GEMM phases' done stamps are when the TMA producer warp finished, so work there is too low, and wait and barrier latency are too high. `tools/gemm_stages.py` has the same bias in its `init` field: stamp 9 is read right after the pipeline-init sync.

**Baselines**
- Before changing anything, run the configs you need **on `main`** and record them. Don't compare against the Nsight numbers in this doc; they were measured differently.
- Never write into `artifacts/llama1b_decode_sweep/`; it is the reference data. Use `artifacts/<step-name>/`.

**Rules**
- Work on a branch named after the step. Commit there; don't push, merge or rebase `main`.
- Keep the change inside the files the step names. If you need another file, say why in the report.
- Every new runtime path needs an environment flag that falls back to today's behavior, like the existing `MEGABAKE_COUNTED_GEMM`.
- Numerics: the teacher-forced check in `compiler.py` and the GPU tests must pass at their current tolerances. Never loosen a tolerance.

**Stop and report, rather than work around, if:**
- a check fails after one honest fix attempt;
- a test that passed on `main` fails;
- the kernel hangs: the stall reporter (`MEGABAKE_STALL_TIMEOUT_S`, default 2 s) names the phase and counter;
- the step would need a design change this doc doesn't describe;
- a claim in this doc turns out to be false in the code. Report that as a finding; it's valuable.

**Report**
- What changed, as a list of files and why.
- Baseline and after numbers for every config, as a table.
- Check passed or failed.
- Anything you didn't verify.
- Measurements as JSON under `artifacts/<step-name>/`.

### 8.2 Step 0 brief: why a grid barrier costs 3.9 µs at b64 and 0.94 µs at b1

**Goal.** Explain where the time goes. Fix it only if the fix is small and obvious. This is a measurement task.

**Background**
- Barriers are emitted by `_grid_barrier` (`src/megabake/codegen.py:2335`).
- Stall diagnostics are on by default (`MEGABAKE_STALL_TIMEOUT_S=2`), so the kernel runs `checked_grid_barrier` / `checked_grid_wait` (`runtime.py:435`). These are `counting_grid_arrive` (a `red.release` by thread 0 after `sync_threads`) followed by an acquire-poll wait.
- Without diagnostics it is `counting_grid_barrier` (`runtime.py:394`).

**Instrument**
- CTA stamps are written by `_cta_timer_stamp` (`codegen.py:2425`) into `ready` with stride `CTA_TIMER_STRIDE` (`runtime.py:34`).
  - Slots 1 … 2n hold `done`/`left` per phase.
  - Slot `1 + 2n + phase` is already used (`codegen.py:1957`).
- Add an "arrived" stamp right after the arrival reduction, in the free slots `1 + 3n + phase`. Check that `4n + 1 ≤ CTA_TIMER_STRIDE` (n = 152 for Llama-1B).
- Extend `mb_cta.py`'s output, or write a copy of it under `artifacts/step0-barrier/`, so the extra column is saved.

**Measure** b1, b8 and b64 at ctx16. Split each barrier's latency into:
- (a) done → arrived: the CTA-wide `sync_threads` plus the reduction;
- (b) arrived → the last CTA's arrival;
- (c) last arrival → left: release visibility plus poll.

**Hypotheses to confirm or kill, each with a number**
1. The checked wait's `globaltimer` reads and votes slow the poll. Compare against `MEGABAKE_STALL_TIMEOUT_S=0`.
2. `red.release` waits for the CTA's outstanding global stores, so latency grows with the bytes a phase writes. Correlate (a) with each phase's output size.
3. CTAs arrive late because they are still in attention's unit barriers or a body's tail. If (b) dominates, it's imbalance, not barrier cost.

**Check.** At least 80% of the b64 barrier latency is assigned to (a), (b) or (c) with a confirmed cause.

**Allowed changes.** Timer instrumentation, plus at most one small fix to the barrier itself if the cause is clear. Measure step time before and after the fix on b1 and b64.

**Hand back.** The report from §8.1 plus `artifacts/step0-barrier/*.json`.

#### Result (2026-11-25, branch `step0-barrier`)

**Answer.** A grid barrier costs about **0.96 µs at b1, b8 and b64**. The 3.9 µs at b64 was a timer artifact, not barrier cost.

The "done" stamp recorded when thread 0 *arrived* at the CTA sync after a body. In GEMM phases, thread 0's warpgroup is the TMA producer, which finishes 3-14 µs before the MMA warpgroup. That gap is GEMM work (the MMA drain, the epilogue and the split-K owner wait), and the old metric counted it as barrier time.

**How it was found**
1. **Split stamps.** The arrival was split into synced and arrived stamps. At b64, 7-14 µs of a GEMM barrier sat in the CTA sync at the start of the arrival. That sync came right after another CTA sync that had supposedly completed, which a real sync can't do.
2. **GEMM-internal stamps** (`MEGABAKE_GEMM_STAMPS=1`). The MMA warpgroup leaves the gate/up body a median 3.4 µs after its CTA's done stamp. In the split-K phases, the owner CTAs leave up to 13.5 µs after.
3. **SASS.** The done stamp compiles to `BAR.SYNC.DEFER_BLOCKING; CS2R SR_GLOBALTIMERLO; STG`, with nothing hoisted. A microbenchmark (`artifacts/step0-barrier/bar_sync_timer.cu`) shows the cause: a timer read right after `bar.sync` returns 0.03 µs, while the barrier completes at 10 µs. With an `LDS` or `fence.acq_rel.cta` first, it returns 10.05 µs.
4. **Fix, in the timer build only.** Thread 0 runs `fence.acq_rel.cta` before every stamp that follows a CTA sync.

**Breakdown, corrected.** Medians per barrier over 8 calls, in µs:

| config | barriers | latency | (a) done → arrived | of which the release fence | (b) later arrival | (c) visible and polled | total |
|---|---|---|---|---|---|---|---|
| b1 ctx16 | 48 | 0.96 | 0.42 | 0.35 | 0.00 | 0.54 | 47 µs |
| b8 ctx16 | 114 | 0.96 | 0.42 | 0.32 | 0.00 | 0.54 | 156 µs |
| b64 ctx16 | 114 | 0.96 | 0.42 | 0.32 | 0.00 | 0.54 | 112 µs |

The rest of (a) is the CTA sync (0.06 µs). For (c), each poll is `LDG.STRONG.GPU` then `CCTL.IVALL`, an L2 round trip. The check passes: 100% of the b64 latency is assigned.

Per phase, only gate/up stands out:
- at b64, 1.15 µs (fence 0.41);
- at b8, 3.5 µs (fence 1.5, visibility 1.4). The cause is not confirmed; at b8 the producer warp is on.

**Hypotheses**

1. **The checked wait slows the poll: killed.** With `MEGABAKE_STALL_TIMEOUT_S=0`, latency is 1.01 against 0.96 µs (b1) and 0.98 against 0.96 µs (b64), and (c) is the same. Step time is also the same: b1 988 against 985 µs, b64 2,044 against 2,039 µs (`pipelined_call_us`). The timer build's span is 4-5% shorter with stall checks off; that effect doesn't reach production.
2. **The release waits for the CTA's stores: killed.** At b64 the fence takes 0.30-0.41 µs for outputs from 0 to 1 MiB, at most 0.1 µs more for 1 MiB.
3. **Late arrivals: true, but they are work, not barrier cost.** With the correction, (b) is about 0. What looked like barrier latency is each GEMM's MMA tail after the producer's last load. At b64 it is mostly the fixed-owner split-K tail, about 350 µs over 32 phases (see P1).

**Step time.** The barrier itself was not changed; at about 1 µs there is nothing small left to fix. So there is no before/after for a fix. With `MEGABAKE_PHASE_TIMER` unset, the generated kernel is the same as on `main`, so step time stays at b1 985 µs and b64 2,039 µs (`pipelined_call_us`).

| config | timer span on `main` (biased stamps) | timer span on the branch (corrected) | barrier total, biased → corrected | wait share, biased → corrected |
|---|---|---|---|---|
| b1 ctx16 | 1,006 µs | 1,011 µs | 45 → 47 µs | 18% → 11% |
| b8 ctx16 | 1,258 µs | 1,300 µs | 287 → 156 µs | 58% → 54% |
| b64 ctx16 | 1,999 µs | 1,999 µs | 585 → 112 µs | 49% → 38% |

**Changes**

All of these are in the timer build only (`MEGABAKE_PHASE_TIMER=cta`):
- `runtime.stamped_grid_arrive`: the arrival, with synced and arrived stamps (slots `1 + 4n + i` and `1 + 3n + i`).
- `codegen`: in the CTA timer build, the phase barrier becomes a stamped arrival plus the existing wait. `_cta_timer_stamp` fences before a stamp that follows a CTA sync. The source map recognizes the new arrival line.
- `artifacts/step0-barrier/`:
  - `mb_cta_barrier.py`, a superset of `mb_cta.py`;
  - `summarize.py`, which writes `summary.json`;
  - `bar_sync_timer.cu`, the microbenchmark;
  - `baseline/`: `main`'s timer build and step time;
  - `stamped_biased/`: arrival stamps before the fence fix, kept as evidence;
  - `stamped/`: corrected runs; `_t2` uses the default stall timeout and `_t0` has it off;
  - `stall_off/`: step time with stall checks off.

**Not done, or open**
- The cause of the owner tail, for the step 1 read-only pass.
- The b8 gate/up barrier.
- Only ctx16 was measured.
- The sweep's timelines were not re-recorded.
- `tests/gpu/test_task31_full_model.py` was not run. The unit tests (321) and the four §8.1 GPU files pass.

### 8.3 Step 1 read-only brief: map the weight ring and its conflicts with split-K

**Status: skipped.** Step 1 was implemented directly, and `docs/ring-protocol-notes.md` was not written. §8.5 records the answers that mattered: the slot map, how split items reach the ring, where 16 rows was hard-coded, and the tests. The brief is kept for reference.

**Goal.** Produce `docs/ring-protocol-notes.md`, from which the step 1 implementation brief will be written. **No source changes.** Running existing tests is allowed; experiments are not. Anything that can't be settled by reading goes into "open questions".

**Answer these, citing file and line for each answer:**

1. **Ring protocol.** Describe the life of one page:
   - `ring_init`, `produce_table`, `_ring_mma_stage`, `_ring_wait`, `_ring_release`, `_ring_advance`, `_ring_align` (all `bodies/cuda/sm90/cutlass_gemm.py`);
   - paired stages that skip an odd page;
   - lap parity;
   - how the cursor survives across phases (`split_arrival[RING_CURSOR_SLOT]`);
   - how consecutive phases with different GEMM variants share the ring (`rotated_block`, `union_shared_storage`).
2. **Slot map.** Every use of `storage.split_arrival` (4 × Int32, line 597) and any other per-CTA shared-memory scalar: split-K arrival counting, the stall base (slots 0-1 in ring mode), `STREAM_TAG_SLOT` and `RING_CURSOR_SLOT` (both = 2). Give a table: slot, user, mode, lifetime. Mark every conflict with split-K.
3. **Split-K today (non-ring).**
   - Where FP32 partials live (phase scratch? its size?).
   - How the last split is determined (which atomic, which memory).
   - Where the epilogue (residual add, paired) runs.
   - How a split GEMM's tile counter could be published from that path.
4. **Counted consumers.**
   - How the ring's B loader waits per K block on the producer's tile counters (`schedule._count_gemm_inputs`, the `counted` codegen paths around `codegen.py:919` and `:1126`).
   - The counter layout: one per 64 output columns, and the per-head attention counters.
5. **Where 16 rows is hard-coded.**
   - `planner.producer_possible`;
   - B slot size;
   - WGMMA N;
   - shared-memory layouts;
   - `TABLE_GEMM_SHARED_BYTES` (`sm90/gemm.py:44`);
   - `producer_ring_pages()` (`runtime.py`).

   What must change for 32- and 64-row token tiles, and how many ring pages would remain in the shared-memory budget.
6. **Design for (tile, K range) ring items.** For each file, the change needed:
   - producer iteration;
   - page accounting and lap parity for partial K ranges;
   - the consumer's knowledge of which item a page belongs to (a per-page tag: where can it live?);
   - the fixup;
   - counter publication.

   Give a risk for each change.
7. **Tests** that exercise the ring, the producer and counted GEMMs, and which would catch a broken change.

**Hand back** `docs/ring-protocol-notes.md` with these sections: protocol, slot map, conflicts, proposed change list per file with risks, open questions, and relevant tests.

### 8.4 Template for steps 2-6

Write each one after the previous step lands, from its report:

- **Goal**: one sentence, with the step's check from §5.
- **Baseline**: the previous step's measured numbers, which are this step's starting point.
- **Files** it may touch, each with a line reference, and the invariants it must keep. Take these from the previous step's report (§8.5 for step 1).
- **Flag**: the environment variable that turns the new path off.
- **Measurements**: configs and metrics from §8.1.
- **Stop conditions** specific to the step, for example step 4: "any stall report means stop; run the hang test before measuring speed".
- **Hand back**: as in §8.1.

### 8.5 Step 1 result (2026-11-26, branch `step1-ring-splitk`, commit 1faaca5)

**Answer.** The producer ring now takes split-K GEMMs and 16-, 32- and 64-row token tiles, so b32 and b64 run with the producer for the first time. The gate is only partly met, and step time moved little:
- b32 ctx16 −61 µs and b64 ctx2048 −47 µs; the other configs are within noise.
- O-proj and down-proj run on 128 CTAs, but max/mean work is 1.87. The fixed-owner split-K tail (P1) is unchanged.

`MEGABAKE_RING_SPLIT=0` restores the old producer rules: unsplit, 16-row ring GEMMs only.

**Step time** (`pipelined_call_us`, `benchmarks/full_model.py`, Llama-3.2-1B decode; `main` is 34c51ff):

| config | `main` | step 1 | change | ring pages, step 1 | shared memory, step 1 |
|---|---|---|---|---|---|
| b1 ctx16 | 987 µs | 985 µs | −2 µs | 20 (same as `main`) | 223,184 B |
| b1 ctx2048 | 1,169 µs | 1,168 µs | −1 µs | 18 (same as `main`) | 221,328 B |
| b32 ctx16 | 1,509 µs | 1,448 µs | −61 µs | 16 (none on `main`) | 226,416 B |
| b32 ctx2048 | 2,738 µs | 2,732 µs | −7 µs | 14 (none on `main`) | 228,144 B |
| b64 ctx16 | 2,028 µs | 2,031 µs | +3 µs | 10 (none on `main`) | 199,824 B |
| b64 ctx2048 | 4,599 µs | 4,553 µs | −47 µs | 10 (none on `main`) | 219,952 B |

Two compiles of the branch at b32 ctx16 measured 1,472 and 1,448 µs, so differences of a few tens of µs are within compile-to-compile noise. The planner picked the same splits as `main` everywhere: q and o 4 ways, k and v 16, down 4; gate/up and lm_head stay whole. b8 was not measured.

**Gate** (b64 ctx16, `mb_cta_barrier.py`, corrected timer; medians over each body's phases):

| GEMM body | phases | active CTAs, `main` → step 1 | max/mean work, `main` → step 1 |
|---|---|---|---|
| O-proj and down-proj (`_k4_epilogue`) | 32 | 128 → 128 | 1.82 → 1.87 |
| q (`_k4`) | 16 | 128 → 128 | 1.72 → 1.78 |
| k and v (`_k16`) | 32 | 100 → 36 | 2.36 → 2.26 |
| gate/up (paired) | 16 | 128 → 128 | 1.11 → 1.14 |

- Timeline span went from 1,999 to 2,002 µs, and wait share from 38% to 39%.
- k and v "active" fell because non-owner work dropped below 0.3 × the owner's; the same CTAs still work.
- Gate: ≥ 128 active passes; producer at b≥8 passes; max/mean ≤ 1.3 fails.

**Why the gains were small**
1. **The expected gain was already in the baseline.** The −150 to −200 µs came from the measured 4-way split of O-proj and down-proj, which e50ace3 shipped. Step 1 kept the same splits and added only the producer at b32/b64.
2. **The producer speeds up only CTAs that don't end the phase.** Non-owners got faster, owners did not (table in P1), and a split phase ends when its slowest owner does. Owner time beyond non-owner time is about 670 µs per step at b64 ctx16 [math].
3. **At b64 half of each page can't be loaded ahead.** A page's 64-row activation slot (8 KB) is as large as its weight block. Activations load only after the phase starts, and only 10 pages fit. At b32 the slots are 4 KB and 14-16 pages fit, which is where the gain came from.
4. **b8 was not measured.** It is the config where step 1 newly allows splits under the producer (32-CTA O-proj and down-proj before).

**Changes** (all under the flag except the scratch fix):
- `bodies/cuda/sm90/cutlass_gemm.py`:
  - `SPLIT_PUBLISHED_SLOT` moved from 1 to 4, and `split_arrival` grew from 4 to 8 Int32 slots (`SPLIT_ARRIVAL_SLOTS`). Slot 1 held the high word of the ring's stall base; slots 2-3 hold the ring cursor.
  - The ring/split-K guard is lifted.
  - `produce_table` needed no change. Split work tiles are (m, n, split), with split as the scheduler's L mode, and split descriptors view A and B as (rows, K / splits, splits). So the producer, the B loader and the MMA warpgroup already walk the same pages per K range.
- `bodies/cuda/sm90/gemm.py`:
  - `union_shared_storage` and `table_gemm_shared_bytes` use the 8 slots.
  - `plan_splits` no longer returns early with the producer, and models both kernels as staged.
  - `split_variants` builds the timed search's split candidates.
- `planner.py`: `ring_token_tile` and `producer_possible` accept split bodies and one token tile of 16, 32 or 64 rows. `ring_page_bytes(rows)` replaces the 16-row constant.
- `codegen.py`:
  - The producer accepts split variants and any of those token tiles.
  - A page is (64 × 64 + rows × 64) × 2 B; the epilogue takes 4 × 64 × min(32, rows) × 2 B.
  - Ring kernels allocate each body's widened scratch (see Findings).
- `schedule.py`: `_ring_possible` holds with split GEMMs.
- `costmodel.py` (not named by the step): split swapAB GEMMs count as paged, so the model stages them like the kernel does.
- `plan.py`: `_split_selections`, used only when the budget times more than one plan.
- `runtime.py`: `ring_split_enabled` and `ring_token_rows`.
- `cache.py`: the plan key includes `MEGABAKE_RING_SPLIT`.

**Findings**
1. **Decode attention overran its shared scratch.** This is pre-existing and was fixed for ring kernels only.
   - At b32/b64 ctx2048 the attention body is generated for 256 threads, but codegen allocated the 128-thread plan body's 9,160 floats. Widening adds a statistic and a head-dim row per added warp: 4 × 65 × 4 B = 1,040 B. Head 3's scores start at float 7,277, so 2,049 keys reach float 9,325: 660 B past the end.
   - On `main` the overrun lands in GEMM storage that is reset every phase. In a ring kernel it corrupted the persistent ring mbarriers: an illegal instruction at the first call, with no stall report.
   - Codegen now allocates the widened size when the ring is used. Applying that to every kernel pushed the 30-layer SmolLM unit-test plan (`test_task31_builds_and_emits_stateful_smollm_decode_plan`) 48 B over the limit, so kernels without the ring keep the old size; see §7.
2. **Three `test_table_gemm.py` tests fail on `main`**, contradicting step 0's report (details in §8.1, Tests).
3. **`test_forced_split_k_decode_matches_fp32_like_eager` was stale on `main`.** Narrow decode projections now default to GEMVs, so only 3 of 13 projections were GEMMs and its count assertion failed. The test now sets `MEGABAKE_GEMV=0` and asserts that the ring producer runs.
4. **The doc's §5 item 1 was partly moot.** Split items already reach the ring as (tile, K range) through the L mode. The only real conflict was slot 1.

**Tests**
- Unit tests: 323 pass. Changed and added in `tests/unit/test_search.py`:
  - "keeps the producer" now runs with `MEGABAKE_RING_SPLIT=0`;
  - new: split ring GEMMs keep the model's choice;
  - new: `split_variants`.
- GPU tests:
  - `test_phase_runtime.py`, `test_table_gemm.py` and `test_codegen_gpu.py`: 12 pass, plus the 3 failures from `main`.
  - `test_stall_diagnostics.py`: 4 pass.
  - New: `test_forced_split_k_ring_takes_wide_token_tiles[32|40]`, prefill with split GEMMs through the ring at 32- and 64-row tiles; 40 tokens gives a partial tile. The stateful decode fixture's KV-attention op lowers only at batch 1, so wide tiles are tested in prefill.
- Numerics at b32/b64 are covered by the compile-time check every full-model compile runs: relative L2 error, then the teacher-forced check.
- Not run: `tests/gpu/test_task31_full_model.py`.

**Not done**
- Last-finisher or any other change to the fixed-owner fixup.
- Split producers publishing tile counters (§5 item 4). An edge out of a split GEMM keeps its barrier, and counted edges exist only at one token row.
- Separate B slots so the ring can favor A pages (§5 item 2).
- b8 and ncu were not measured. The timeline was taken at b64 ctx16 only.

**Next (recommended):** the owner tail at b64. *Done in §8.7 with a spread fixup; the stamp breakdown in item 1 was not run.*
1. One `MEGABAKE_GEMM_STAMPS=1` run at b64 ctx16, analysed per tile as in P1: waiting is the owner's field 4 up to the latest other split's field 5 plus about 1 µs, and summing is the rest. Stamps keep only the last phase per variant, which is enough for one sample per GEMM.
2. Then choose among: a last-finisher fixup; spreading the reduction over the splits; or faster partial loads.
3. Gate: max/mean ≤ 1.3 on the split phases.
4. Also measure b8.

**Artifacts** (`artifacts/step1-ring-splitk/`):
- `summary.json`: the step-time table;
- `baseline/` and `after/`: logs, reports and generated kernels per batch;
- `timeline_b64_ctx16.json`;
- `debug/`: the ctx2048 crash reproduction with stall checks off, and the run after the fix;
- `gate.py`, `run_steps.sh`, `run_one.sh`.

### 8.6 Step 2 result (2026-11-26): tried and reverted

**Answer.** Claimed items were built and passed every check, but they made b32 and b64 decode slower and cannot help while barriers remain. The code was deleted. Its commit (335680d) is unreachable and survives only in the local reflog until it expires; the generated kernels are in the artifacts.

The gate fails. Phases have about one item per CTA (128 items on 132 CTAs), so there is nothing to hand to a CTA that finishes early. The imbalance that does exist, the fixed-owner tail (P1), is not something claiming can move.

**Step time** (`pipelined_call_us`, `benchmarks/full_model.py`, Llama-3.2-1B decode; baseline is the step 1 branch at 9fe49f9, measured again on the same day):

| config | baseline | first build | first wave static | final build | final − baseline |
|---|---|---|---|---|---|
| b1 ctx16 | 986 µs | 978 µs | 976 µs | 976 µs | −10 µs |
| b1 ctx2048 | 1,169 µs | 1,177 µs | 1,165 µs | 1,169 µs | +1 µs |
| b32 ctx16 | 1,476 µs | 1,681 µs | 1,608 µs | 1,536 µs | +60 µs |
| b32 ctx2048 | 2,757 µs | 2,920 µs | 2,873 µs | 2,804 µs | +47 µs |
| b64 ctx16 | 2,044 µs | 2,248 µs | 2,252 µs | 2,146 µs | +101 µs |
| b64 ctx2048 | 4,571 µs | 4,848 µs | 4,832 µs | 4,705 µs | +134 µs |

- First build: GEMM producers claimed every item. Second build: each CTA's first item of a phase stayed static and only later items were claimed. Both still had the C7519 serialization (finding 2). The final build fixed C7519.
- With claims turned off, the branch measured b1 ctx16 987 µs and b32 ctx16 1,467 µs, the same as the baseline.
- Generic claims (finding 4) measured b1 ctx16 1,012 µs, in the first build.
- The baseline b32 ctx16 differs from §8.5's 1,448 µs by compile-to-compile noise (§8.5 measured 1,448 and 1,472).

**What was built.** It differed from §5 in three places, worth keeping for step 4:
1. **Tickets were zeroed every call.** §5 proposed epoch bases instead: `e × (items + workers)`. Block 0 zeroed one ticket per phase in the kernel prologue, before the first grid barrier, next to the counted-GEMM counters. There is no Int32 wrap to manage, and a missed claim cannot shift later calls.
2. **A claim queue, not a per-page tag.** The B loader needs an item before the page's full barrier can complete, and the release warp lags the pages, so neither can read a tag stored in the page. The producer instead wrote each item into an 8-entry queue in the GEMM's shared storage, with a full and an empty mbarrier per entry. The B loader, the release warp and the MMA warps each read every entry. A failed claim was queued too and ended the phase for all of them.
3. **GEMMs claimed only past the first wave.** A CTA's first item of a phase was its static one, and later items were `workers + ticket`. Single-wave phases therefore claimed nothing.

Generic phases inside a barrier interval could also claim (thread 0 claims and broadcasts through shared memory). The phase loop called the body once per claimed item, with the stride set to the phase's units, so no body source had to change.

**Findings**
1. **Claiming ahead concentrates items** [ours]. In the first build, producers claimed every item. Producers run ahead of their MMA warps, so the first producers to reach a phase claimed up to a queue's worth of items each. At b64 ctx16 (`timeline_b64_ctx16_pure.json`), k and v ran on 8 CTAs with 21.5 µs maximum work, against 10.5 µs before, and the span grew from 2,002 to 2,213 µs. A claim balances only if the claimer is about to be free, and the producer never is. See §7.
2. **An elected mbarrier arrival in the consumers serialized every wgmma** [ours]. This was ptxas C7519, "WG.AR in divergent path", and it appeared only with split-K variants (b32/b64; the small split-K decode test reproduced it in 20 s). It cost about +130 µs at b32. Having every lane arrive (the empty count ×32) fixed it; making the claimed index warp-uniform with `redux.sync` did not. To check a build, compile with `CUTE_DSL_COMPILER_OPT=remarks{ptx}` and look for C7519.
3. **The claim path still cost 47-134 µs at b32/b64, cause not identified.** The final build had no C7519, and its single-wave phases claimed no tickets. What remained per item and per phase was three queue reads (mbarrier wait, shared load, 32 arrivals per warp), the release warp draining unsplit variants, and an end-of-phase entry. At b64 there are about 113 GEMM phases, so about 1 µs per phase explains it. It was not measured further.
4. **Generic claims cost two atomic round trips per phase** (a successful claim and the failed one), on the critical path of b1's short in-interval phases: +30 µs. b64 has almost no generic phases inside an interval: after layer 0, every layer is [q, k, v] followed by single-phase intervals.

**What this means for step 4** [math/spec]
- The queue's cost must be near zero first, because step 4 sends every item through it; finding 3 is unexplained.
- The producer's lead must be limited to about one item, and items sized so that this lead is a small share of a CTA's work. The §4.3 sizes (2-15 items per SM per op) are near that limit.
- The measured lever at b64 is still the owner tail (up to about 670 µs, P1). A last-finisher or spread fixup targets it directly; claims do not.

**Checks at the time.** Unit tests: 323 passed. The four §8.1 GPU files: 13 passed plus the 3 known failures, and stall diagnostics 4 passed. A new parametrization of `test_forced_split_k_decode_matches_fp32_like_eager` ran both claim modes with bit-exact repeats. Not run: `tests/gpu/test_task31_full_model.py`, b8, ncu, and a timeline of the final build.

**Next.** The owner tail (§8.5, "Next"); done in §8.7.

**Artifacts** (`artifacts/step2-claimed-items/`):
- `summary.json` and `summarize.py`;
- `baseline/`, `after_pure/` (first build), `after_hybrid_serialized/` (first wave static) and `after/` (final build, ptxas remarks on), each with logs and generated kernels;
- `timeline_b64_ctx16_pure.json` and `gate.py`;
- `debug/`: the C7519 bisection logs.

### 8.7 Owner tail and long-context attention (2026-11-26, branch `dataflow-e2e`, uncommitted)

**Answer.** A spread split-K fixup removes the owner tail. It gains 4-23% at b32 and b64; b1 is unchanged. Its first build made ctx2048 slower. The cause was ptxas register allocation, not its own work, and a register-lean value sum in decode attention fixed it. Attention's bandwidth did not change. Steps 3-5 and step 6's new body were not built.

**Step time** (`pipelined_call_us`, `benchmarks/full_model.py`, Llama-3.2-1B decode; the baseline is the step 1 tree at 9fe49f9, measured again on the same day):

| config | baseline | after | change |
|---|---|---|---|
| b1 ctx16 | 985 µs | 985 µs | 0 |
| b1 ctx2048 | 1,169 µs | 1,154 µs | −15 µs |
| b32 ctx16 | 1,468 µs | 1,362 µs | −106 µs (−7%) |
| b32 ctx2048 | 2,740 µs | 2,644 µs | −96 µs (−4%) |
| b64 ctx16 | 2,027 µs | 1,555 µs | −472 µs (−23%) |
| b64 ctx2048 | 4,564 µs | 4,117 µs | −447 µs (−10%) |

- Run-to-run and build-to-build spread is about ±40 µs; for example, the same b64 ctx16 code measured 1,529 and 1,596 µs in two builds.
- Defaults: spread fixup on, vector values for unchunked rows, sibling splits off. b8 was not measured.

**Changes** (each behind a flag that restores the old path):
1. **Spread fixup** (`cutlass_gemm.py`, `_reduce_spread`; `MEGABAKE_SPLIT_SPREAD=0` restores the fixed owner).
   - Every split stores its FP32 partial in the epilogue's register order. Its release warp publishes the partial and waits until all splits of the tile have arrived.
   - Each split then sums elements [s × per, (s + 1) × per) of every thread slot, in split order and its own partial included, and stores them through the same epilogue (bias, fused kinds, bounds). The order matches the fixed owner's, so results are bit-identical.
   - The tile counter counts arrivals to S and departures to 2S. The last to leave resets it, before the grid barrier that ends the phase.
   - Deadlock: every split waits, so a phase's items must fit one wave. `plan_splits` and `split_k_count` already keep tiles × splits ≤ workers, and codegen sets the flag only when every phase of a variant does.
   - Only unpaired direct-store variants use it; paired split GEMMs keep the owner. A split count that does not divide the tile's elements clamps its last indices, so that split stores the last element again, with the same value.
2. **Sibling splits** (`gemm.py`, `sibling_splits`; opt-in, `MEGABAKE_SIBLING_SPLITS=1`).
   - Plain GEMMs that read one activation (q, k, v) get one joint split: the largest that keeps all their items in one wave, keyed by output value (`HopperLaunchOptions.program_splits`).
   - The interval places each phase after the previous one, so they run side by side: on Llama-1B, q on 64 CTAs and k and v on 16 each, all 2 ways.
   - b32 ctx16: 1,362 → 1,264 µs. b64 ctx16: within spread.
   - b32 ctx2048: 2,644 → 3,197-3,247 µs (finding 2), so it is off by default.
3. **Value sum** (`attention.py`, `MEGABAKE_ATTENTION_VALUE_VECTOR`, default on for rows in one chunk).
   - Each lane takes contiguous head dimensions with one vector load per key, converted at use. Probabilities are read from scratch at use, with weight 0 for keys past the cache.
   - Sums keep their key and warp order (bit-equal).
   - Chunked rows keep the scalar form: at b1 ctx2048, 16 chunks of 128 keys, vector values ran 1,154 → 1,200 µs.
4. **Diagnostics.**
   - GEMM stamp fields 12 (the item's tile coordinate) and 13 (a split saw every arrival).
   - `tools/attention_stages.py --batch`; its stage stamps read as zeros at batch 32, not fixed.
   - Under `artifacts/dataflow-e2e/`: `owner_stamps.py`, `interval_times.py` (light timer), `phase_sums.py`, `sass_loops.py`, `ptxas_check.sh`, `queue.sh`.

**Findings**
1. **The spread fixup removes the owner tail** [ours, b64 ctx16, corrected timer].
   - O-proj and down-proj max/mean 1.87 → 1.03, and q 1.78 → 1.04; span 2,002 → 1,554 µs; wait share 39% → 13%. Tables in P1.
   - k and v stay at max/mean 1.99. Their splits start when each CTA's q item ends, and wait for the latest of 16 CTAs. Their critical time is 5 µs each for 2 MB of weights: fixup and pipeline latency, not bandwidth.
2. **The kernel's register count couples unrelated bodies** [ours, b32 ctx2048]. Measured from kept cubins and `cuobjdump -sass` (`artifacts/dataflow-e2e/ptxas/`):

   | build | REG | score loop: key loads before first use | value loop | step time |
   |---|---|---|---|---|
   | fixed owner, scalar values | 168 | 4 of 4 | 32 of 32 | 2,803 µs |
   | spread, scalar values | 135 | 4 of 4 | 23 of 32 | 3,101 µs |
   | spread, vector values | 159 | 4 of 4 | 13 of 16 | 2,644 µs |
   | spread, vector values, sibling splits | 141 | 1 of 4 | 12 of 16 | 3,247 µs |

   - The light timer put the spread regression all in attention, while the GEMMs it changed got faster (µs per step):

     | part | fixed owner | spread |
     |---|---|---|
     | attention | 1,402 | 1,846 |
     | O-proj and down-proj | 468 | 352 |
     | q, k, v | 246 | 214 |

   - The CTA-timer build did not show it: its span fell 2,749 → 2,572 µs.
   - Neither build serialized wgmma (no C7519). `min_blocks_per_mp=1` at launch hung the kernel (killed after 18 minutes at 100% GPU, no stall report).
3. **Attention bandwidth did not move** [ours].
   - Marginal KV bandwidth ctx16 → ctx2048 is 1.66-1.68 TB/s at b32 and b64, against 1.68-1.69 TB/s on the step 1 tree. The ctx2048 gains are GEMM time.
   - Larger unrolls and L2 prefetches all measured slower (step 6 status). The limit is how many loads ptxas keeps in flight, about 16 KB per CTA, not how many the source asks for.
4. **Claims in this doc that turned out false in the code.**
   - "33 RMSNorm phases each end in a barrier" is not so at b1: there the norms are recompute phases with no barrier (P3).
   - §8.1's tool list implies `tools/attention_stages.py` works at any batch; before this change it ran batch 1 only.
5. **b1 breakdown** [ours, step 0 corrected timeline, b1 ctx16, critical work per step]:

   | part | time | rate |
   |---|---|---|
   | gate/up GEMMs | 274 µs | 3.8 TB/s |
   | O-proj and down-proj GEMVs | 263 µs | 2.4 TB/s |
   | lm_head | 129 µs | |
   | attention | 90 µs | |
   | q GEMV | 84 µs | 1.5 TB/s |
   | norms | 73 µs | |
   | k and v GEMVs | 18 µs | |

   The levers at b1 are GEMV bandwidth and attention latency. Nothing in steps 3-5 removes a b1 barrier.

**Checks**
- Unit tests: 323 pass with the final defaults.
- `test_phase_runtime.py`, `test_table_gemm.py`, `test_codegen_gpu.py`: 13 pass plus the 3 known failures. The mismatch is the same: one element, 1.2e-4 at (0, 3, 2, 41).
- New: `test_spread_split_k_matches_fixed_owner`, decode logits and KV entries bit-exact against the fixed owner over four calls.
- The forced split-K, wide-token-tile and split-context decode tests pass with the final defaults.
- `test_stall_diagnostics.py`: 4 pass.
- Not run: `tests/gpu/test_task31_full_model.py`; b8.

**Artifacts** (`artifacts/dataflow-e2e/`):
- `RESULTS.md`, and `final.patch` (the diff before the last two default changes);
- `baseline/`, `spread/` (sweep and b64 timeline), `final/`, and `q1`-`q5/` (experiment queues, each with a `summary.txt`);
- `ptxas/`: cubins' REG, SASS listings, light-timer intervals and CTA timelines for b32 ctx2048;
- the scripts listed under changes.

### 8.8 Step 6: decode attention on tensor cores over staged rows (2026-11-26, branch `dataflow-e2e`, uncommitted)

**Answer.** Long-context decode attention now copies K and V rows into shared memory with `cp.async` and computes scores and value sums with `mma.sync`. At 2,048 cached tokens the step is 30% faster at b64 and 23% at b32. Short contexts do not use the new path and are unchanged. Steps 3 and 4 were not built; step 5 was probed.

**Step time** (`pipelined_call_us`, `benchmarks/full_model.py`, Llama-3.2-1B decode; the baseline is the §8.7 tree, measured again the same day; `artifacts/attn-ring/baseline/` and `final/`):

| config | baseline | after | change |
|---|---|---|---|
| b1 ctx16 | 983 µs | 983 µs | 0 |
| b1 ctx2048 | 1,155 µs | 1,118 µs | −37 µs (−3%) |
| b32 ctx16 | 1,355 µs | 1,359 µs | +4 µs (noise) |
| b32 ctx2048 | 2,583 µs | 1,982 µs | −601 µs (−23%) |
| b64 ctx16 | 1,553 µs | 1,555 µs | +2 µs (noise) |
| b64 ctx2048 | 4,112 µs | 2,878 µs | −1,234 µs (−30%) |

- Marginal KV bandwidth, ctx16 → ctx2048 (32 KB of KV per token per sequence): 1.67 → 3.22 TB/s at b64, 1.74 → 3.42 at b32, 0.39 → 0.49 at b1.
- Defaults: `MEGABAKE_ATTENTION_STAGED=1`, sibling splits off. `MEGABAKE_ATTENTION_STAGED=0` restores the §8.7 body.
- Against the step 1 tree (9fe49f9): b64 2,027/4,564 → 1,555/2,878 µs, b32 1,468/2,740 → 1,359/1,982 µs.

**What was built** (`sm90/attention.py`, `runtime.py`, `codegen.py`, `cache.py`):
1. **Staging memory.** The ring's B slots and epilogue stages (`sB`, `sC` of the GEMM storage) are written only by a GEMM phase's B loader and epilogue; the producer warp fills only A pages. So outside GEMM phases they are free.
   - Codegen lends them to decode attention: `_ATTENTION_STAGING_BYTES` in the module (48 KB at b1, 72 KB at b32, 96 KB at b64), and the pointer appended to the attention body's epilogue tuple.
   - The body picks 6, 9 or 12 stages of 64 keys at trace time. Without a ring it falls back to the register loops.
   - Proxy fences at the body's start and end order the GEMMs' TMA and WGMMA accesses against the copies.
2. **Copies.** Every body thread issues 16-byte `cp.async` copies (`runtime.cp_async_shared`), one commit group per 64-key stage. A chunk lands XOR-swizzled by its row, so `ldmatrix` reads are conflict-free. The loop is the standard multistage one: one CTA sync per 128 keys, with stages − 2 stages in flight. Keys past the cached range zero-fill.
3. **Scores** (`runtime.mma_bf16_16816`, `ldmatrix_x4`, `pack_bf16x2`). Sᵀ = K·Qᵀ with the KV group's query heads as N, padded to 8; each warp takes 16 keys per iteration. Each score is still the FP32 dot product rounded to BF16, then scaled.
4. **Value sums.** Oᵀ = Vᵀ·Pᵀ with `ldmatrix.trans` and the BF16 probabilities. Each warp takes a 16-dimension tile and half of each iteration's keys; the halves meet in shared scratch, and the new key's value is added after.
5. **Overlap.**
   - The first value stages are issued at the maxima's CTA sync, so they load during the softmax statistics.
   - The next item's first key stages are issued after the value pass, so they load during the item's tail and the next item's staging: b64 ctx2048 2,913 → 2,877 µs, b32 within noise.
6. **Where it applies.** Kernels whose rows can reach 256 visible keys, 8 body warps, head_dim a multiple of 64, at most 8 query heads per item, one item per CTA (no item units), and scores in shared memory. Chunked rows (b1) use it too. head_dim 128 passes these checks but was not run.

**Findings**
1. **The register loops were instruction-bound, not only load-bound** [ours, b32 ctx2048].
   - A first build staged rows with `cp.async` but kept the CUDA-core math. It kept up to 56 KB per CTA in flight (7 stages) and measured only 2,583 → 2,476 µs.
   - SASS (`artifacts/attn-ring/ptxas_staged/sass.txt`): 221 instructions per thread per 64 keys in the score loop (64 FFMA, 24 SHFL, 24 FADD) and 302 in the value loop (64 FFMA, 43 LDS, ~120 address, clamp and select). At 8 warps per SM that is ~0.4-0.5 µs per 8 KB tile, the measured ~15 KB/µs per SM.
   - Grouped-query attention on CUDA cores costs ~2 FMA per KV byte before overhead. On tensor cores the step measured 1,970 µs.
2. **Where the step goes now** [ours, light timer, `artifacts/attn-ring/intervals/`].
   - At b64 ctx2048 attention takes 1,681 µs of the step: 105 µs per layer for 268 MB, 2.55 TB/s. Each CTA runs about 4 items of 524 KB per layer.
   - Per step, µs. Counts are per-layer intervals plus the first layer's, which shares an interval with other work. The light timer's total is block 0's view, so it differs a little from `pipelined_call_us`.

     | interval kind | count | b64 ctx16 | b64 ctx2048 |
     |---|---|---|---|
     | attention (with its prologue) | 15 + 1 | 158 | 1,681 |
     | O-proj and down-proj (`_k4_epilogue`) | 32 | 395 | 429 |
     | gate/up (paired) | 16 | 388 | 386 |
     | q, k, v (one interval) | 15 + 1 | 259 | 256 |
     | RMSNorm | 32 + 1 | 102 | 103 |
     | embedding | 1 | 6 | 6 |
     | total | 114 | 1,306 | 2,861 |

   - In the CUDA-core staging build (finding 1), the light timer put b32 ctx2048 attention at 1,202 µs against 2,032 µs for the register body in the same timer build. That timer build's register count inflates the register body.
3. **Numerics** [ours, b32 ctx2048, random KV state, `region_errors.py`]. The compiler's teacher-forced check was run on every region and recorded:
   - The 16 attention regions are within median 1.0e-4 and max 4.4e-4 of PyTorch on their own inputs. The register body gives median 5.4e-5 and max 9.6e-5; the limit is 1e-2. Tensor-core FP32 accumulation flips a few more BF16 roundings.
   - Logits are 3.40% from FP32, against eager's 3.37% and the register body's 3.09% (16 layers of random KV state amplify every rounding; `ab_numerics.py`).
   - `test_split_context_decode_matches_eager_at_long_contexts` traces the new path (capacity 1,100) and passes, including its bit-exact checks against eager at contexts 0 and 63.
4. **Register coupling no longer reaches long-context attention** (§7). REG fell from 159 to 126 at b32 ctx2048. Sibling splits (`MEGABAKE_SIBLING_SPLITS=1`):

   | config | default | sibling splits |
   |---|---|---|
   | b32 ctx16 | 1,356 µs | 1,274 µs |
   | b32 ctx2048 | 1,979 µs | 1,915 µs (+600 µs before this step) |
   | b64 ctx16 | 1,555 µs | 1,588 and 1,583 µs (two builds) |
   | b64 ctx2048 | 2,877 µs | 2,892 µs |

   They stay opt-in because of the b64 ctx16 cost; a per-batch choice would take the b32 gain.
5. **Step 5 probe.** 8 instead of 10 ring pages at b64 ctx16: 1,574 against 1,555 µs. Run-ahead depth is not the limit there (§5, step 5).
6. **Claim in this doc that changed.** §5's step 6 expected −700 µs at b64 ctx16. Attention at b64 ctx16 was 856 µs in the sweep, but its critical work fell to 199 µs with e50ace3 (correction 2; 158 µs by the light timer today), so that gain was no longer available.

**Not done**
- Steps 3 and 4.
  - Ceilings at b64 ctx16 (light timer): the 32 norm intervals take 98 µs, and the barriers ~112 µs (§8.2).
  - Step 4 at b>1 first needs phase-table room for split consumers' counters (see "Recommended next").
- Step 6 items 2 (RoPE and the KV write in the q/k/v epilogue) and 3 (chunks without the 16 cap). Also the ring-TMA and WGMMA form of item 1.
- head_dim 128 on hardware; b8; `tests/gpu/test_task31_full_model.py`.

**Checks**
- Unit tests: 323 pass.
- `test_phase_runtime.py`, `test_table_gemm.py`, `test_codegen_gpu.py`: 13 pass plus the 3 known failures (one KV element, 1.2e-4 at (0, 3, 2, 41)). `test_stall_diagnostics.py`: 4 pass.
- Every full-model compile's numeric check passed (relative L2, then teacher-forced).

**Artifacts** (`artifacts/attn-ring/`): `baseline/`, `final/` (sweeps); `sweep_mma/`, `prefetch1/`, `sibling/`, `b64check/` (experiments); `intervals/` (light timer); `ptxas_staged/` (cubin REG and SASS of the CUDA-core staging build); `numerics_*.json`, `regions_*.json` and the scripts that wrote them (`ab_numerics.py`, `region_errors.py`); `start.patch` (the tree this step started from); `queue.sh`.

### 8.9 The rest of the plan: steps 3-5 and step 6 item 3 (2026-11-26, branch `dataflow-e2e`)

**Answer.** Two changes gain and are on by default: sibling splits chosen by token tile, and counted gate/up → down-proj at b>1.
- b32: −100/−87 µs (ctx16/ctx2048).
- b64: −11/−45 µs.
- b1: unchanged.

The norm fold (step 3) is built, passes every check, and is slower. It is opt-in. Step 5 and step 6 item 3 were measured and gain nothing. Zero barriers with a global ticket, attention → O-proj counting, and step 6 item 2 were not built (reasons below).

**Step time** (`pipelined_call_us`, `benchmarks/full_model.py`, Llama-3.2-1B decode, H200). The baseline is HEAD f0eba18 (§8.8's tree), measured again the same day:

| config | baseline | final | change |
|---|---|---|---|
| b1 ctx16 | 985 µs | 983 µs | 0 |
| b1 ctx2048 | 1,118 µs | 1,118 µs | 0 |
| b32 ctx16 | 1,357 µs | 1,257 µs | −100 µs (−7%) |
| b32 ctx2048 | 1,975 µs | 1,888 µs | −87 µs (−4%) |
| b64 ctx16 | 1,556 µs | 1,545 µs | −11 µs (noise) |
| b64 ctx2048 | 2,880 µs | 2,835 µs | −45 µs (−2%) |

- Build-to-build spread is about ±20-40 µs. The step 4 tree alone measured b32 1,277/1,868 µs and b64 1,546/2,828 µs (`artifacts/plan-rest/s4/`).
- Defaults: sibling splits `auto`, `MEGABAKE_COUNTED_BATCH=1`, `MEGABAKE_NORM_FOLD=0`, `MEGABAKE_ATTENTION_MAX_CHUNKS=16`.

**Experiments** (same tree):

| experiment | config | default | with it |
|---|---|---|---|
| counted edge off (`MEGABAKE_COUNTED_BATCH=0`) | b32 ctx16 | 1,277 µs | 1,264 µs |
| 8 ring pages (step 5) | b64 ctx16 | 1,545 µs | 1,565 µs |
| 32 chunks, cap lifted (step 6 item 3) | b1 ctx2048 | 1,118 µs | 1,375 µs |
| norm fold, first build | b64 ctx16 | 1,556 µs | 2,241 µs |
| norm fold, one slot per (token, tile) | b64 ctx16 | 1,541-1,545 µs | 1,975-2,028 µs (final tree: 1,977) |
| same | b64 ctx2048 | 2,835 µs | 3,367 µs |
| fold code compiled in, nothing folded | b64 ctx16 | 1,541 µs | 1,621 µs |

**What was built**
1. **Sibling splits by token tile** (`gemm.py`, `sibling_splits`). `MEGABAKE_SIBLING_SPLITS=auto`, the default, turns them on for launches with token tiles of at most 32 rows; `1` and `0` force them.
2. **Counted GEMM → GEMM edges at b>1** (`schedule.py`, `codegen.py`, `cutlass_gemm.py`; `MEGABAKE_COUNTED_BATCH=0` restores the old rule).
   - The producer's token tile must hold every row, so one counter per 64 output columns is still the whole column block.
   - A split-K consumer keeps its partials' offsets in phase-table columns 4-5. Its wait mode and base go in two new trailing columns (`_SPLIT_WAIT_COLUMN`), and its B loader indexes counters at its split's K range.
   - On Llama-1B at b32/b64 this counts gate/up (paired, unsplit) → down-proj (4-way spread).
   - Deadlock: down-proj's 128 items still fit one wave, and gate/up items wait on nothing.
3. **Norm fold** (opt-in, `MEGABAKE_NORM_FOLD=1`): `schedule._fold_norms`, `codegen`, `cutlass_gemm` (`_fold_*`, `_spread_tokens`), and the teacher-forced check in `compiler.py`.
   - **Which norms fold.** A decode RMSNorm with a weight and no residual, alone in its interval, whose only producer is an unpaired swapAB GEMM and whose readers are all swapAB GEMMs of the next interval. It moves into the producer's interval and runs no tiles, so one barrier and the norm's work go away.
   - **Producer** (O-proj, down-proj). Its epilogue also stores BF16(h·w) where the norm's output lives. It stages h² of the tile in the epilogue stages (`sC`) and writes each token's sum over the tile's 64 features, in feature order, into one FP32 slot per (token, tile).
     - Its spread splits then take whole tokens of the tile (`_spread_tokens`). Each element still sums every split's partial in split order, so results match the fixed owner bit for bit.
   - **Consumer** (q, k, v, gate/up, lm_head). At phase start it sums each token's slots in tile order into `sC`, while the first B tile loads. It scales its accumulators by rsqrt(sum / width + eps) before its epilogue.
   - **Checks.** The teacher-forced check skips the folded norm. It hides the norm's output and its views, so each consumer is compared with PyTorch's norm recomputed from h.
   - **Prefill never folds.** The fold rounds BF16(h·w) where eager rounds BF16(w·BF16(h·r)). `test_table_launch_runs_tuned_gemms_in_prefill` requires logits bit-identical to eager, and failed with the fold (73% of logits differ).
   - **b1.** A norm between GEMMs folds instead of becoming a recompute phase (`_norms_between_gemms`). That matters only with GEMM producers at b1 (`MEGABAKE_GEMV=0`); the default b1 producers are GEMVs.
4. **Decode chunk cap knob** (`attention.py`, `MEGABAKE_ATTENTION_MAX_CHUNKS`; 0 = the worker count). The default stays 16.

**Findings**
1. **The norm fold costs more than it saves** [ours, b64 ctx16]. Light timer (`artifacts/plan-rest/intervals/`), µs per step:

   | interval kind | no fold | fold, 128 slots per token | fold, 32 slots per token |
   |---|---|---|---|
   | gate/up + down-proj (one counted interval) | 629 | 906 | 839 |
   | q, k, v | 242 | 813 | 422 |
   | O-proj (+ the folded norm) | 141 + 99 norm | 167 | 238 |
   | attention | 149 | 191 | 204 |
   | total | 1,306 | 2,128 | 1,755 |

   - The consumers' per-token sums dominate. With one slot per (tile, split), 128 per token at b64, each lane loaded 64 slots before its first wgmma. A dynamic loop issued 4 at a time and measured 2,241 µs; unrolling the loads did not help (2,367 µs).
   - Slots per (token, tile), 32 per token, cut that by half, not to the ~1 µs one L2 round trip would take. Why the loads still take several µs per item was not measured: the GEMM stamp script (`artifacts/plan-rest/gemm_item_stages.py`) recorded no items at b64.
   - Producers added ~6 µs per layer: the token-aligned fixup, the weight loads and BF16(h·w) stores, and the sums of squares.
   - With the fold code compiled in and nothing folded, the step measured 1,621 µs. That is +80 µs, close to the 98 µs ceiling. Attention got slower although its source did not change: the code-size coupling in §7.
   - No C7519 (wgmma not serialized). REG 167 with fold against 162 without, STACK 32 in both (`artifacts/plan-rest/ptxas_fold2/`, `ptxas_nofold2/`).
2. **Counting gate/up → down-proj is worth about one barrier per layer.** After the spread fixup both phases are balanced (max/mean ≈ 1.0), so overlap across the edge is small. That fits the 16-50 µs §5 expected at b64.
3. **Step 4's other edges and the global ticket were not built.**
   - **Attention → O-proj.** At b64 attention's 512 items run in 4 waves in row-major order, so every head completes only in the last wave: at most ~1 µs per layer. Reordering items head-major would let O-proj's first splits start after one wave. But each CTA runs its own ~4 attention items before its O-proj item, so the overlap stays small.
   - **Zero barriers and a global ticket.** They need the memory-planner and ticket changes of §5. They would remove ~112 µs of barriers at b64 at most, against a 13% wait share and §8.6's measured claim cost (47-134 µs).
4. **Step 6 item 3 does not apply at 132 SMs.** At b1 the split model picks 16 chunks with or without the cap: 8 rows × 16 = 128 items fill one pass, and 17 or more need two (8.0 against 17.3 µs modeled). Forcing 32 chunks measured 1,118 → 1,375 µs.
5. **Step 6 item 2 was not built.** RoPE pairs dimension d with d + 32, which lie in different warps of the q/k GEMM's accumulator, so the epilogue needs an exchange through shared memory. The attention body would also need a variant without its prologue and KV append. Attention at ctx16 is 149 µs per step in total, and finding 1 shows that epilogue code has a cost of its own.

**Checks**
- Unit tests: 328 pass. New: `tests/unit/test_dataflow_schedule.py` (norm fold on decode and off for prefill and by default; counted edges at 32 and 40 rows into split consumers).
- GPU: `test_phase_runtime.py`, `test_table_gemm.py`, `test_codegen_gpu.py`: 14 pass, plus the 3 known failures (one KV element, 1.2e-4 at (0, 3, 2, 41)). `test_stall_diagnostics.py`: 4 pass.
- New GPU test: `test_folded_norms_decode_as_close_to_fp32_as_eager`, four calls within the fp32 tolerance, bit-exact reruns, 4 norms folded.
- `test_spread_split_k_matches_fixed_owner` now runs with the fold on and stays bit-exact.
- Every full-model compile's numeric checks passed, the fold's included (it compiled and ran at b64).
- Not run: `tests/gpu/test_task31_full_model.py`; b8; numerics of the fold at b32/b64 beyond the compile-time checks.

**Artifacts** (`artifacts/plan-rest/`):
- `baseline/` and `final/` (sweeps, with the probes in `final/`), `s4/` (the step 4 tree), and `s3`, `s3b`, `s3c`, `s3d` (fold builds);
- `intervals/` (light timer), `ptxas_fold2/` and `ptxas_nofold2/` (cubin REG and SASS);
- `gemm_item_stages.py` (recorded nothing at b64; not fixed);
- `snap_*` (source trees each run used).
