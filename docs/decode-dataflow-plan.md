# Decode dataflow plan: closing the gap to Hazy and Inductor

Status: proposal, 2026-11-25; updated 2026-11-26.
- Step 0 is done (§8.2, on `main` since 34c51ff) and corrected the barrier numbers below.
- Step 1 is done (§8.5, branch `step1-ring-splitk`). Its gate is only partly met: the producer now runs at b32 and b64, but the fixed-owner split-K tail still sets max/mean work at 1.87.
- Steps 2-6 are not implemented.

Source data: `artifacts/llama1b_decode_sweep/` (Nsight Systems, Nsight Compute,
and the per-CTA timer build on an H200 with 132 SMs; Llama-3.2-1B decode,
batch 1/8/32/64, context 16 to 2048).

Every claim carries one evidence tag:

- **[ours]**: measured in this repo, either in the sweep or in a code comment that records a measurement.
- **[ext]**: measured by Hazy Research, Together, MPK or Luminal (sources at the end).
- **[math]**: follows from arithmetic on our own numbers.
- **[spec]**: speculation, stated as such.

> **Corrections from steps 0 and 1 (2026-11-25, 2026-11-26).** Three things changed after the sweep.
>
> 1. **The sweep's per-CTA "done" stamps are early in GEMM phases.** `bar.sync` compiles to `BAR.SYNC.DEFER_BLOCKING`: a warp keeps issuing after it, and only its next memory instruction waits for the other warps. So the timer read right after `sync_threads()` recorded when thread 0 *arrived*, not when the CTA finished [ours: `artifacts/step0-barrier/bar_sync_timer.cu`]. Thread 0 sits in the GEMM's TMA producer warpgroup, which finishes 3-14 µs before the MMA warpgroup at b64. In `artifacts/llama1b_decode_sweep/timelines/`, GEMM work is therefore under-counted, and barrier latency and waits are over-counted by the same amount. Numbers marked *corrected* come from the fixed timer build.
> 2. **`main` moved (e50ace3).** O-proj and down-proj now split 4 ways at b≥32, and decode attention changed. At b64 ctx16 the timeline span fell from 2,739 to 1,999 µs (same tool, `mb_cta.py`), and attention's critical work from 842 to 199 µs [ours].
> 3. **Step 1's expected gain was already in `main`.** The −150 to −200 µs expected for step 1 came from the 4-way split of O-proj and down-proj, which e50ace3 had shipped. Step 1 kept the same splits and only added the producer at b32/b64, so its measured gains are small (§8.5). The remaining lever at b64 is the fixed-owner split-K tail, about 670 µs per step (P1).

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

Why an owner takes 11.5 µs more than the other splits of O-proj and down-proj is still not established. A fence and visibility cost about 1 µs (step 0), and reading 48 KB of partials should cost little more. One run with `MEGABAKE_GEMM_STAMPS=1` at b64 ctx16 (fields 4-6: mainloop done, reduction done, store done) separates waiting for the slower splits from the summing itself; that decides the fix (§8.5, "Next").

### P2. Attention

| | ctx16 | ctx2048 |
|---|---|---|
| b64 attention time | 856 µs for 34 MB of KV | 2,818 µs (59% of the step) |

Marginal KV bandwidth from ctx16 to ctx2048 is **2.15 TB/s against Inductor's 4.40**. At b1 it is 0.38 against 1.21.

The source comment in `sm90/attention.py` gives the cause: a CTA reads K/V at about 16 GB/s against a roughly 59 GB/s per-SM HBM share. Each round also spends 3.3-4.2 µs on sync and staging latency.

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

33 RMSNorm phases each end in a barrier; they cost 68 µs at b1 and 108 µs at b64.

The top stall is barriers at b64 (9.0 cycles per issued instruction). At b1 it is waiting on global loads (6.0, against Hazy's 3.3). ncu's barrier stall counts warps waiting at CTA-level `bar.sync`, not grid barriers. At b64 that includes the producer warpgroup waiting for the MMA warpgroup at the end of every GEMM phase, and seven warps waiting while warp 0 polls a grid barrier [spec].

### 2.1 The knot that ties them together (code)

| Rule before step 1 | Consequence | After step 1 (2026-11-26) |
|---|---|---|
| The producer warp exists only if *every* GEMM is unsplit swapAB with 16-row token tiles (`planner.producer_possible`) | No producer once any GEMM splits or batch exceeds 16 | **Resolved.** [`planner.ring_token_tile`](../src/megabake/planner.py#L776) accepts split bodies and one token tile of 16, 32 or 64 rows per launch |
| The weight ring refuses split-K (`cutlass_gemm.py:377`) | Split and ring are exclusive | **Resolved.** The guard is lifted ([cutlass_gemm.py:382](../src/megabake/bodies/cuda/sm90/cutlass_gemm.py#L382)); split-K's published count moved from slot 1, which held the ring's stall base, to slot 4 |
| Counted (barrier-free) GEMMs need the ring (`schedule._ring_possible`, `_counted_producer_body`) | No counters without the ring | **Partly.** [`_ring_possible`](../src/megabake/schedule.py#L409) holds with splits. Split GEMMs still neither publish nor wait on counters ([`_counted_producer_body`](../src/megabake/schedule.py#L551), [codegen.py:1590](../src/megabake/codegen.py#L1590)), so an edge out of a split GEMM keeps its barrier. Counted edges exist only at one token row ([schedule.py:486](../src/megabake/schedule.py#L486)) |
| `plan_splits` returns no splits when the producer is on (`bodies/cuda/sm90/gemm.py:617`) | O-proj and down-proj split only without the producer | **Resolved.** No early return; both kernels are modelled with the producer ([gemm.py:661](../src/megabake/bodies/cuda/sm90/gemm.py#L661)). It picks the same splits as `main` at b32/b64 |
| `search_plans` varies body choice and worker count, never splits (`plan.py:440`) | The timed search can't find the split | **Resolved for timed searches.** [`_split_selections`](../src/megabake/plan.py#L699) adds one class at another split of 1, 2, 4, 8 or 16, but only when the budget times more than one plan. A full-model compile times one plan, so the default path doesn't use it |
| Phases walk tiles with a fixed stride (`_affine_work_iterator`); the ring uses `StaticPersistentTileScheduler` | No load balancing | Unchanged (step 2) |

Before step 1, the fix for P1 (split-K) and the fix for P3 (counters) were mutually exclusive by construction, and both stopped at 16 token rows. Now split-K and the ring coexist at 16, 32 and 64 rows. What still limits P1 is the fixed owner; split GEMMs also stay outside counting.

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
| Tensor-core GQA decode (FlashInfer, FlexDecoding) | ext | Rule 6 |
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

### Step 5: verify weight run-ahead

- The ring producer already waits only for free pages (`produce_table`). With the global ticket it runs into the next op's weights while consumers wait on counters.
- Tune `producer_ring_pages()` so that at least 6-8 pages are in flight.

**Gate:**
- time with DRAM below 30% at b64 ctx16 falls from 72% toward 30% or less;
- the global-load stall drops toward 3.3 per issued instruction (ncu).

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

### Interim decision (product, not engineering)

Until steps 1 and 6 land, b≥32 runs 1.3-1.9× slower than Inductor [ours]. Routing b≥32 to the Inductor/cuBLAS path stops that loss immediately, at the cost of maintaining two paths.

Step 1 has landed without changing this at b64: 2,031 µs (`pipelined_call_us`) against Inductor's 1,493 µs (Nsight Systems, a different method) at ctx16 [ours]. The decision still waits on the owner-tail fix and step 6.

## 6. Expected landing [spec]

The anchor is Hazy's measured 67% of the floor on our H200 at b1, and 78% of H100 bandwidth in their post, with a smaller version of this design.

| case | today | Inductor | Hazy | at 67-75% of floor |
|---|---|---|---|---|
| b1 ctx16 | 985 | 1,033 | 769 | ~690-770 |
| b64 ctx16 | 2,748 | 1,493 | - | ~700-780 |
| b64 ctx2048 | 4,638 | 2,416 | - | ~1,900-2,100 |

Only steps 1 and 3 have proven or computed gains: about −150 to −200 µs (already shipped at b≥32 by e50ace3) and about −140 µs at b64.

Step 1 itself measured −61 µs at b32 ctx16 and −47 µs at b64 ctx2048, and was flat elsewhere [ours, §8.5]. The largest measured lever left at b64 is the fixed-owner tail, at most about 670 µs [math, P1].

## 7. Risks

- **Producer run-ahead.** Step 1 changes the ring's page unit. The producer's run-ahead is why b1 leads Inductor today; re-check b1 after every step. After step 1, b1 is unchanged (985/1,168 µs, 20/18 ring pages).
- **Shared-memory scratch overrun (found in step 1).** Codegen generates each body widened to the launch's CTA but sized its shared scratch from the plan's unwidened body. Decode attention at b32/b64 ctx2048 wrote 660 B past its scratch.
  - Ring kernels now allocate the widened size ([codegen.py:1446](../src/megabake/codegen.py#L1446)).
  - Kernels without the ring still overrun, into GEMM storage that is reset every phase, so it is harmless there (`shortcut:` comment).
  - Anything new that keeps state in shared memory across phases must live in a ring kernel, or this must be fixed for all kernels first. Fixing it everywhere pushed the 30-layer SmolLM unit-test plan 48 B over the 232,448 B limit.
- **Deadlock.** The ticket ordering argument assumes producers claim strictly in increasing order. The hang test in step 4 comes first.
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
| Owner tail at b64 | not written | Recommended next: a GEMM-stamp measurement first (§8.5, "Next") |
| 2-6 | §8.4 template | No; write each one after the previous step lands |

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

**Next (recommended):** the owner tail at b64.
1. One `MEGABAKE_GEMM_STAMPS=1` run at b64 ctx16. It tells whether the owner waits on the slower splits (field 4 → 5 dominated by waiting) or spends the time summing.
2. Then choose among: a last-finisher fixup; spreading the reduction over the splits; or faster partial loads.
3. Gate: max/mean ≤ 1.3 on the split phases.
4. Also measure b8.

**Artifacts** (`artifacts/step1-ring-splitk/`):
- `summary.json`: the step-time table;
- `baseline/` and `after/`: logs, reports and generated kernels per batch;
- `timeline_b64_ctx16.json`;
- `debug/`: the ctx2048 crash reproduction with stall checks off, and the run after the fix;
- `gate.py`, `run_steps.sh`, `run_one.sh`.
