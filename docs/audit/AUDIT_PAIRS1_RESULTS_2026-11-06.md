# PAIRS1 results audit (adversarial), 2026-11-06

Batch `pairs1_gpu01_g7_20261105_2110` (12,514 processes, binhash 513df089f84ae1c1), scored by `analysis/pairs1/score.py` at d10c47e. This is an audit, not a re-analysis. Nothing in `src/pairs/`, `score.py` or `diagnostics.py` was changed. No GPU was used.

Scratch scripts (EXPLORATORY, uncommitted): `analysis/pairs1/audit_scratch/{aload,a1_sampler,a2_ab,a3_lever,a4_drift_ci}.py`. They ran over a copy of the batch at `~/pairs1_audit/` in WSL. Unless marked INFERRED, every number below comes from those scripts or from `score_out/*.csv`.

SASS caveat: the only binary available here is `build/pairs/pairs_sm90` (sha256 prefix 87287c37…, nvcc 12.6, built 2026-11-05 15:12). The batch binary was 513df089… (nvcc 12.8.61, from meta.json `versions`). The `k_residency` source has not changed since 6930289 (08:27), so this build compiles the same source. Its SASS is a proxy only: every SASS claim below is INFERRED for the batch binary. The data evidence that backs each claim comes from the batch itself.

---

## 1. Verdict table

| # | Anomaly | Most likely explanation | Verdict | Conf. | Key evidence |
|---|---|---|---|---|---|
| A1 | S3 ΔN = 0.06245 ≈ 1/16, near-zero spread, same for every co-runner | `residency_check` does not time the sampler buffer. Its closing clock read does not wait for the buffer load, so each sample is the latency of the **offset-table** load `off[i]`. About 1/16 of those loads miss L1. Those loads go to L2 (hit, < 540 cyc) when solo, or to HBM (> 540 cyc) when the be has evicted the 16 KB table. miss_frac therefore reports whether the be evicted a 16 KB index array, and it saturates at 1/16. | **ARTIFACT** | high | (a) miss_frac ≤ 0.0625 in **all** 12,510 data processes; co rows sit at exactly 0.0625 in 1,237–2,743 of ~2,760 rows per evicting cell (a1_sampler.py). (b) SASS k_residency: `LDG.E.STRONG.GPU R15` at /*0180*/ is followed at once by `CS2R R10, SR_CLOCKLO` at /*0190*/. R15 is first consumed at /*0240*/, outside every timed window. (c) The same kernel, used as the hp page-tail probe, reports `page_lat_med_cyc = 26` in **every** ab row (both solo and co). 26 cycles is far too fast for any ld.cg to a 2 MiB-strided address, so the buffer load is not being timed. (d) persist_P24 co rows: residency 0.0625 (at ceiling) while the in-window walk misses only 0.108. With the sampler buffer persisting, the only thing left to evict is the un-windowed `off_d`. |
| A2 | copy16 vs chase100 = 91×; GEMM512 worst cell 19.8× | The k_stressor be (r7.2 verbatim) has **every one of its 8,448 threads, every round**, read the mapped-host `stop_flag` (kernels.cuh:174) and do `atomicMin`/`atomicMax` on the **same two addresses** (kernels.cuh:178, 184). That is a PCIe/host-read storm plus an L2-slice atomic hotspot. It is the harness's own instrumentation, not L2 capacity or bandwidth. | **ARTIFACT** (as an L2 effect; the slowdown itself is measured correctly) | high (that it is an artifact); medium (atomics vs polling) | chase20 ≈ chase100 for every hp: copy8 92.3/92.3, copy12 94.3/95.3, copy16 92.5/90.2, gemm512 18.8/18.6, so the effect does not depend on footprint. Timing is sound: globaltimer span / 20 / event median = 1.037 (co) vs 1.037 (solo); 0 of 5,520 co launches > 2× median, so serialisation and event errors are excluded. The sampler under chase100 has hit_med 327 cyc vs 331 solo, so random L2 hits are not slowed. |
| A3 | Both levers make the twin gap worse (g_real/g_off 1.41; L1 3.62; L2 3.38) | **Misapplied, and harmful by construction.** (i) P = 24 MiB < hp copy16 footprint 30.5 MiB → hitRatio 0.786 (ctx.cuh:190), so 21% of hp lines are marked streaming. (ii) The carve-out is device-wide: readback is 25 MiB in **A and B**, so the 48 MiB be has a 25 MiB normal pool. (iii) The be-window turns the be's L2 hits into HBM misses: large-twin be_gbps falls from 4,450 to 3,449 GB/s while hp co time goes from 35.5 to 84.0 µs. (iv) The placebo is not inert: small-twin slowdown 0.175 → 0.42. | The lever effects are **REAL**. Read as tests of capacity protection, the lever tests are **VOID** | high | a3_lever.py rows in §2-H3; meta.json `persist` {"limit_bytes":25165824,"readback_A_bytes":26214400,"readback_B_bytes":26214400,"hit_ratio":0.786} |
| A4 | cuBLAS "starved" co-runners | All 11 flagged cells are **down1/down16** (realised on_frac 0.86–0.87). Every GEMM shows a fixed ~7.5 µs gap from the two bracketing k_stamp launches, so short GEMMs lose ~13% of their dose. The "27" figure in the prompt is the GEMM_LIVENESS **exclusion** count (concentrated in prefill_gateup 9 and gemm4096 6), not the starved-cell count. A lower dose biases slowdown **down**, so it cannot manufacture slowdown. No registered test uses these cells. | REAL (dose loss), harmless to the registered tests | high | gap = t_gemm·(1/on − 1): down1 49.3 µs → 7.3 µs; gateup1 84.3 µs → 8.3 µs; prefill 1,531 µs → 7.7 µs. canary be_solo_busy_frac 0.860 for down1 equals the co on_frac 0.871, so the loss is there without contention. |
| A5 | T1 gap 1.286; twin B 2.46×, twin A 1.17×; C2 0.643; S5 0.88 | The gap is **measured correctly**, but the twins are not what the card assumes. Twin B = 48 MiB is simply the **largest swept size**: the sweep's residency check uses the same k_residency on a freshly H2D-copied `off_d`, so miss_frac = 0 for every size. 48 MiB of be plus the 30.5 MiB hp copy is about 1.6× the 50 MiB L2. Twin A's 1.17× is L2-bandwidth contention (an unthrottled 2 MiB stream already gives 1.90×). The twins match on L2 request rate (co 4,495 vs 4,450 GB/s), not on HBM traffic, and HBM traffic was not measured. | Gap **REAL** as a number; capacity attribution and C2 **UNRESOLVED / VOID** | high (number); medium (mechanism) | pair.json: sweep miss_frac 0 for 2…48 MiB, large_MiB 48 = max(sizes) (pairs.cu:1391, 1412). T1 recomputed by hand: g = 1.28630, normal CI [1.27582, 1.29677], bootstrap [1.27576, 1.29619]; reported [1.27593, 1.29669]. |

---

## 2. Per hypothesis

### H1 (A1): the 1/16 is structural, not eviction

**How it would fake the result.** If the reporter's "miss" counts something other than eviction of the sampler buffer, ΔN measures the wrong thing. If the metric also has a hard ceiling, every co-runner looks identical. That kills S3 (threshold 0.20) and CAPACITY_FAILS_REAL.

**Checks and results.**

1. *Ceiling.* Over all sampler, persist and onset processes, no row exceeds 0.0625 (max over every results.csv = 0.0625). In heavily evicting cells most co rows sit at exactly 0.0625:

   | cell | co rows == 1/16 | co miss_frac med | solo miss_frac max | co inwin_miss_share med |
   |---|---|---|---|---|
   | sampler_down1 | 2743/2760 | 0.0625 | 0 | 0.995 |
   | sampler_gateup1 | 2704/2730 | 0.0625 | 0 | 0.997 |
   | sampler_gemm4096 | 2545/2760 | 0.0625 | 0 | 0.933 |
   | sampler_chase100 | 2510/2760 | 0.0625 | 0 | 0.973 |
   | sampler_large | 2287/2760 | 0.0625 | 0 | 0.9999 |
   | persist_P24 | 2416/2760 | 0.0625 | 0 | **0.108** |
   | sampler_chase16 / 18 / 20 | 0 / 0 / 1237 | 0.005 / 0.028 / 0.062 | 0 | 0.29 / 0.43 / 0.39 |
   | sampler_small | 0/2760 | 0 | 0 | **0.462** |

2. *Code trace.* `k_residency` (kernels_new.cuh:208-221) times `t0 = clk_dep(o)`, then `v = ldcg(buf+o)`, then `t1 = clk_dep(v)`. `clk_dep`'s input operand (kernels.cuh:28-32) is not used in the asm text, so only the compiler orders on it, not the hardware scoreboard. SASS (local build, INFERRED for the batch binary):
   ```
   /*0150*/ LDG.E.CONSTANT R11, [R8]        // off[i]
   /*0160*/ CS2R R16, SR_CLOCKLO            // t0 (does not wait for R11)
   /*0170*/ IMAD.WIDE.U32 R10, R11, 0x4, R4 // waits for off[i]
   /*0180*/ LDG.E.STRONG.GPU R15, [R10]     // buf load
   /*0190*/ CS2R R10, SR_CLOCKLO            // t1 (does NOT wait for R15)
   /*0240*/ LOP3.LUT R12, R20, R15, R12     // first use of R15, outside the window
   ```
   Each sample is therefore ≈ the latency of `off[i]` plus a few cycles.

3. *Run-data confirmation of the trace.* The hp page-tail probe uses the same kernel over 15 page offsets. It reads `page_lat_med_cyc = 26` in every row of every ab cell examined (n=276 block rows per cell, both phases). No real L2 access takes 26 cycles.

4. *What the 1/16 is.* `off[]` is 4,000 × u32 = 16,000 B, read sequentially through LDG.E.CONSTANT. 250/4,000 = 1/16 corresponds to one L1 miss per 64 B (the granularity is INFERRED). L1-hit samples take ~26 cycles. L1-miss samples go to L2, which takes < 540 cycles when solo and is counted as a hit. When the be has evicted the 16 KB `off_d` from L2, they go to HBM, take > 540 cycles, and are counted as a miss. Hence: solo = 0, a full be = 250/4000, and partial values (chase16–20) give the probability that the table was evicted.

   Discriminating evidence already in the data:
   - **persist_P24.** The whole 20 MiB sampler buffer is persisting (hitRatio 1). The walk misses only 10.8% in-window, yet the residency reads the ceiling. `off_d` lies outside the window, so it is evicted.
   - **sampler_small.** This be cannot evict anything. Residency = 0 in all 2,760 co rows, yet the walk "misses" 46%: those are queueing-inflated hits (see 5).

   Rejected alternatives:
   - Lines per page: 2 MiB/128 B = 16,384 ≠ 16.
   - hop8: not used by the walk.
   - First-touch/compulsory misses: solo is 0.
   - A pure threshold artifact: it would not produce a hard ceiling.

5. *In-window walk metric (inwin_miss_share).* The walk kernel's SASS has `CS2R t0`, then `IMAD.HI` (which waits for the previous hop's load), then LDG, then `CS2R t1`. Each lat[h] is the previous hop's real latency, shifted by one hop, so the walk is a valid latency measurement. It is **not** an eviction measure, though. Under L2 contention the hit-latency median moves to 528–534 cycles (gateup*, down*, gemm4096: hit_med 514–534 vs 322–331 solo), right against the 540 threshold. sampler_small's 0.46 "miss" share with a 2 MiB be proves that bandwidth contention alone pushes hits past 540.

6. *score.py.* S3 = mean dN(sampler_large) − mean dN(sampler_small), with dN = mean co miss_frac − mean solo miss_frac per process (score.py:193-200, 492-506). The threshold is 0.20 (score.py:492). The metric's maximum is 0.0625, so **S3 cannot pass for any data**. CAPACITY_FAILS_REAL uses "CI upper < 0.05" (score.py:640-662) on the same 1/16-scaled metric. Its "OK" reflects only that the off-table was evicted.

7. *Expectations.* "reporter eviction vs chase100 P=24: inside (≤ 0.1)" is also an artifact: 0.0625 is the ceiling, not 6% eviction.

**Verdict: ARTIFACT (high).** miss_frac/dN measures eviction of the 16 KB offset table and saturates at 1/16. S3, CAPACITY_FAILS_REAL, the "reporter eviction" expectations and the "sampler vs chase100 dN" control are void. The k_residency-based `page_tail_frac` (translation check) and the footprint-sweep residency (see H4) are void for the same reason.

### H2 (A2): hp time includes waiting, not contention

**How it would fake the result.** Implicit synchronisation, time-slicing, or event mistiming would inflate hp_ms without any memory contention.

**Checks and results.**

- *Timed region.* hp_block (pairs.cu:470-510) records `ev[0]` after an opening k_stamp. It then issues only `hp_launch` + `cudaEventRecord` on `A.s()` (pairs.cu:478-479) before the closing stamp. There is no malloc, memcpy or free, no legacy-stream call, and no host poll inside it. `be_start`/`be_wait_started` and `probeB_start` (B2 stream, partition B) all come before the region. Events are created and recorded in context A (`use(A)` at pairs.cu:472). The contexts are green contexts built from disjoint SM resources (ctx.cuh:86-100); CANARY_SMIDS has 0 failures in 3,864 checks.
- *Event vs device clock.* sens_copy16_chase100: (t_hp_stop − t_hp_start)/20 ÷ hp_ms_median has median 1.037 in co and 1.037 in solo (n=276 each). The events agree with globaltimer.
- *Serialisation pattern.* There are 0 co launches > 2× the block median, and 0 < 0.5×, out of 5,520 launches (launches.csv). Co hp_ms has median 1.31 ms (p5 1.09, p95 1.59). The slowdown is uniform, not bimodal, so it is not periodic time-slicing.
- *Concurrency.* Co overlap has median 0.998 (min 0.9966).
- *Cell mapping.* "copy16 vs chase100" = 1 + per_cell raw_mean(sens_copy16_chase100) = 1 + 90.2387 = 91.2387. "GEMM 512 vs any (max cell)" = 1 + 18.7986 from sens_gemm512_chase20. Both are mapped correctly.
- *Own hypothesis A2-a (footprint independence).* chase20 ≈ chase100 for every hp (copy8 92.33/92.32, copy12 94.30/95.31, copy16 92.46/90.24, gemm512 18.80/18.58). A 20 MiB chase and a 100 MiB chase produce the same 91×, so capacity is not the cause.
- *Own hypotheses A2-b/c (the be's instrumentation).* In k_stressor (kernels.cuh:170-185), each of 66×128 = 8,448 threads, every round of 8 hops, does:
  - (b) `if (*stop_flag)`: a volatile read of **mapped host memory** (`stopB` = `dB(&h->stop)`, pairs.cu:690, 702);
  - (c) `atomicMin(ts_out+0)` and `atomicMax(ts_out+1)` on the same two device addresses.

  k_stream and k_occupy were rewritten specifically to avoid (b) (kernels_new.cuh header, "mapped read costs microseconds… only block 0's thread 0 reads"; commit 8f6bbb4). k_stressor was kept verbatim. Same-address atomics from 8,448 threads serialise at one L2 slice. hp's copy spreads across all slices and stalls on the hot one. This is consistent with the sampler (a single dependent thread on random lines) showing hit_med 327 vs 331 solo: it rarely touches the hot slice. Which of (b) and (c) dominates is INFERRED and needs run R2.
- *GEMM grids.* `cublasGemmEx` with a 32 MiB workspace (meta `blas`); `cublaslt_plans` is `{}` on the gemmex path, so the grid cannot be checked from the data. sens_gemm512_none slowdown is −0.0003, so any 132-SM-sized grid affects solo and co equally and cannot create slowdown.
- *Smoke "+40%" vs batch.* real_gemm512_gateup1_off has raw 0.933 and clockcorr 0.801. clock_ratio_A is 0.9265 in that cell (sample process c5), so about 13 points of the raw slowdown are an A-partition SM clock drop under the cuBLAS be. The smoke data are not in this batch, so the gap to +40% cannot be checked (§5).

**Verdict.** The timing is sound (REAL slowdowns). The 91× and 19.8× are an **ARTIFACT** of the chase be's own per-thread mapped polling and same-address atomics. They say nothing about L2 interference, and both A2 expectation misses are explained by this.

### H3 (A3): the levers are misapplied, or harm by construction

**How it would fake the result.** A "lever makes it worse" result is evidence against the capacity mechanism only if the lever protects capacity and does nothing else.

**Checks and results** (medians over block medians, a3_lever.py):

| cell | solo µs | co µs | slowdown | co be_gbps |
|---|---|---|---|---|
| copy16 small off | 14.40 | 16.90 | 0.176 | 4495 |
| copy16 large off | 14.40 | 35.48 | 1.461 | 4450 |
| copy16 small placebo | 14.78 | 21.06 | **0.424** | 4633 |
| copy16 large placebo | 14.78 | 37.02 | 1.510 | 4382 |
| copy16 small real | 14.02 | 16.37 | 0.169 | 4849 |
| copy16 large real | 14.06 | 42.05 | 1.978 | 4233 |
| copy16 large off bewin | 14.42 | **84.00** | 4.799 | **3449** |
| copy16 large real bewin | 14.02 | 76.81 | 4.483 | 3599 |
| sens copy16 stream96 | 14.42 | 60.06 | 3.153 | 3902 |

- *Stream, context and buffer.*
  - The persist window is set on `A.s()` over the hp buffer (pairs.cu:798; ctx.cuh:184-196).
  - The be-window is set on `B.s()` over the be footprint or GEMM weight, with hitProp and missProp both streaming (pairs.cu:957-978).
  - Both are applied to the intended stream and buffer.
- *Misapplication 1 (own).* hp copy16 bytes = 32,000,000 (30.5 MiB). With P = 24 MiB, hitRatio = 0.786 (meta `persist`). missProp = Streaming (ctx.cuh:192) marks the remaining ~21% of hp's lines evict-first. `persistingL2CacheMaxSize` = 32,768,000 B (meta), so full coverage was possible.
- *Misapplication 2.* The carve-out is device-wide: P_readback_A = P_readback_B = 25.0 MiB in every persist-on process (controls: max |A − set| = 2.5 MiB, a rounding grain). The large be therefore competes in about 25 MiB of normal L2.
- *Placebo is not inert.* Placebo (carve-out plus a window on an untouched buffer) raises solo hp to 14.78 µs and the small-twin slowdown from 0.175 to 0.424 (CI [0.418, 0.425], with off at [0.172, 0.178]). The carve-out alone shrinks capacity for hp and the be. S4's rule `g_placebo ≥ 0.75 g_off` therefore cannot serve as an inert control.
- *be-window (own).* Making the be's lines evict-first should *help* hp if capacity were the mechanism. Instead the be's own rate falls (4,450 → 3,449 GB/s, so it now misses to HBM) and hp's co time rises 2.4× (35.5 → 84.0 µs). The ranking follows HBM pressure: stream48 1.90, stream96 3.15, large+bewin 4.80. INFERRED: hp is limited by HBM queueing, not by losing its own lines.
- *Scoring (own).* L1/L2 reuse the **persist** placebo as their placebo (score.py:511, `(hp, "placebo", "off")`). There is no be-window placebo, so the L1/L2 "placebo_not" clause compares against an unrelated condition.

**Verdict.** The lever effects are **REAL**. The levers as built (P < footprint, a device-wide carve-out, a placebo that is not inert, and a be-window that converts be hits into HBM traffic) are not tests of capacity protection. S4, L1, L2 and NEGATIVE_ACROSS_CONTEXTS are therefore **void as mechanism tests**. Their numbers stand.

### H4 (A5): the twin gap is bandwidth, not capacity

**How it would fake the result.** Twins matched on L2 request rate can still differ in HBM traffic. A slowdown driven by HBM contention would then masquerade as a capacity (footprint) effect.

**Checks and results.**

- *Twin identity is untested (own, decisive).* footprint_sweep's `residency_B` (pairs.cu:1327-1352) copies a fresh 16 KB `off_d` H2D (which lands in L2) and runs the same k_residency on it. Every size reads miss_frac 0, including 48 MiB (pair.json `sweep`). `large` = the largest S with miss ≤ 0.01 (pairs.cu:1412) is therefore **always the largest swept size, 48**. "residency_99pct_both: true" is vacuous, and with it TWIN_ID's residency half (card l.29).
- *Physical size.* l2CacheSize = 52,428,800 B (meta). 48 MiB of be plus 30.5 MiB of hp is about 1.6× L2, so twin B evicts hp *and* its own lines spill to HBM. Twin B's 2.46× (expected 1.3–2.0×) fits a twin larger than intended.
- *Twin A.* Unthrottled sens_copy16_stream2 (2 MiB, so it cannot evict) gives 1.90× at a co rate of 6,266 GB/s. The throttled small twin at 4,495 GB/s gives 1.17×. This is L2/crossbar bandwidth contention. It is REAL; the ≤ 1.05× expectation ignored it.
- *Co-run rates.* Small 4,495 vs large 4,450 GB/s, matched within 1%. HBM bytes were not recorded, so the hp slowdown cannot be regressed on HBM traffic from existing data.
- *Lever behaviour.* See H3: anything that raises be HBM traffic raises hp slowdown, including changes that should protect hp's lines. This points to a bandwidth component (medium confidence).
- *What S5 can and cannot show.* S5 = (dB − dA)/dB = 0.88 says 88% of twin B's slowdown is associated with footprint at equal request rate. Footprint changes both (i) hp's own L2 misses and (ii) the be's HBM traffic, so S5 cannot separate capacity from bandwidth. C2's |dB − dA|/2 = 0.643 is a lower bound on the error of any predictor that sees *only features on which the twins are equal*. Solo HBM traffic was never shown to be equal, and the residency check that was meant to show it is vacuous. C2 is therefore not a bound on "any solo-profile predictor".

**Verdict.** The gap is REAL as a measurement. Attributing it to capacity is **UNRESOLVED**, and C2 as registered is **VOID**.

### H5 (A4): starved co-runners

**Which cells.** 11 duty-100 cuBLAS cells: real_{copy8,copy12,copy16}_down1_off, real_copy16_down16_{off,real}, real_copy16_down1_{off_bewin,real}, real_gemm512_down{1,16}_{off,real}. Their on_frac ranges 0.8616–0.8735. Every other duty-100 cuBLAS cell is ≥ 0.9029.

**Dose.** Realised on_frac ≈ the canary solo busy fraction (down1 0.860 vs 0.871). The loss comes from the fixed ~7.5 µs per-GEMM bracket (two k_stamp launches, pairs.cu:649-651), not from contention.

**Tests.** None of T1–S5, L1 or L2 uses a cuBLAS cell. CAPACITY_FAILS_REAL uses sampler_down1/16, but it is void under H1. A lower dose under-states slowdown.

The 27 GEMM_LIVENESS exclusions sit in prefill_gateup (5+2+2 in copy16 off/real and copy12) and gemm4096 (6). The largest per-cell exclusion rate is 5/92 (real_copy16_prefill_gateup_off), and no matched cell loses any process.

**Verdict.** REAL dose loss. It cannot manufacture slowdown, and it does not affect any registered test.

### H6: score.py

- *Prefix collisions and wrong cells.* Cells are grouped by exact index cell name. Conditions come from results columns, and condition tuples are checked within each cell (score.py:405-416). mismatches.csv is empty. find() requires a unique exact condition match (score.py:424-431). There are no collisions.
- *Duplicates.* 0 (cell, cycle) pairs have more than one OK process.
- *Phase and solo leakage.* ab effects come from pairs.cu's summary row (median co block / median solo block − 1, pairs.cu:1219). Sampler effects are filtered by phase, and co rows with be_after_walk = 1 are dropped (score.py:192-193).
- *g at the same persist and be_window.* Twin groups are keyed (hp, persist, be_window) (score.py:443-447). recovery() pulls each of off, lever and placebo from that key (score.py:510).
- *CI plausibility.* T1 recomputed by hand: normal CI [1.27582, 1.29677] and bootstrap [1.27576, 1.29619] vs reported [1.27593, 1.29669]. Per-process SD is 0.0143 (small) and 0.0490 (large) at n = 92/92. The within-process CV of co blocks (0.0164) is about the same as the between-process CV (0.0190), so treating a process as the unit is not hiding clustering.
- *Design defects (not code bugs).*
  - S3's threshold (0.20) exceeds the metric's ceiling (0.0625).
  - CAPACITY's 0.05 rule is on the same scaled metric.
  - L1/L2 use the persist placebo (score.py:511).
  - S3's p = 1 sits in the Holm family of 5. Dropping it would not change S1, S2 or S5, whose p = 1e-4 × 5 = 5e-4.

**Verdict.** No analysis bug manufactures slowdown. The analysis defects are in which metrics feed S3 and CAPACITY.

### H7: environment

- *vLLM tenant.* PID 1260212 (VLLM::EngineCore) is resident on GPU 7 throughout, with 29,755 pmon samples, **all** with sm = '-' and mem = '-'. Every runner watch line has fbusy = 0, and every process is labelled TENANT_IDLE. pmon samples once per second, so sub-second activity cannot be excluded (§5). Memory fragmentation and TLB effects cannot be assessed, because the page-tail probe is void (H1).
- *Clock.*
  - Stream, chase and none cells: clock_ratio_A = 1.0000 (min and max) in every process examined. Raw and cc are identical to ≥ 5 digits (per_cell raw vs cc).
  - cuBLAS cells: clock_ratio_A goes down to 0.924 (real_copy16_gateup1_off min), and cc corrects for it (raw 0.268 → cc 0.181).
  - Twin clock agreement is |B/A − 1| ≤ 4e-6 in every group (tests.csv CLK_*).
- *Drift across 92 cycles.* matched_copy16_large_off by thirds: 1.471 / 1.466 / 1.446, a slope of −0.031 per 92 cycles (−2%). small_off: 0.175 / 0.176 / 0.173. chase100: 89.5 / 91.4 / 89.8. This is negligible against a gap of 1.29.
- *Exclusion clustering.* G4_OVERLAP: sampler_gateup1_duty50 7, duty25 4, others ≤ 2. GEMM_LIVENESS: see H5. Zero exclusions in matched_* cells.

**Verdict.** No environmental artifact found. The tenant's sub-second activity and TLB effects remain UNRESOLVED (low prior).

---

## 3. Registered results: survive vs void

**Survive (the measurement is valid and the stated conclusion follows):**
- **G11 PASS** (gate_isolation slowdown 0.0044 with k_occupy). This is the clean evidence that SM partitioning isolates compute, because k_occupy has no per-thread mapped polling.
- **G2a PASS, G2b**, and **CANARY_SMIDS** (0/3,864 failures).
- **sens/none and occupy controls** (|slowdown| ≤ 0.011).
- **Twin clock agreement (CLK_*).**
- **DROP_BLIND_SPOT = NOT** (g = 1.286 ≫ 0.10) and **MITIGATION_HEADLINE = NOT**. No mitigation was observed, though the reason is not attributable (H3).

**Survive as measurements; confirmatory interpretation not established:**
- **T1 (1.286), S1 (1.171), S2 (1.342).** The hp slowdown gap between a 2 MiB and a 48 MiB stream at equal L2 request rate is real, reproducible (my CI matches) and stable over 8.5 h. Its precondition TWIN_ID (residency ≥ 99%) was checked with a non-functional probe, and twin B = 48 MiB is just the sweep maximum. Read the gap as "footprint at equal request rate", not as "L2 capacity".
- **S5 (0.88).** Same caveat: it cannot separate capacity from HBM bandwidth.
- **S4 (1.41), L1 (3.62), L2 (3.38) statistics.** The levers really do increase the gap, but they were applied in harmful configurations (H3).

**Void:**
- **S3_mechanism_dN.** The metric measures eviction of a 16 KB offset table, has a ceiling of 1/16, and cannot reach the 0.20 threshold.
- **CAPACITY_FAILS_REAL = OK.** Same metric.
- **TWIN_ID (residency half).** Vacuous check.
- **C2_bound_copy8/12/16.** Twins are not shown identical on the solo profile beyond L2 request rate.
- **NEGATIVE_ACROSS_CONTEXTS = FIRES.** It is built on S4 and L1, which are void as mechanism tests, so the "next: shared-SM" inference is unsupported.
- **S4/L1/L2 as decisions about capacity protection.** Placebo not inert, P < footprint, device-wide carve-out, wrong placebo for the be-window.
- **Expectations.** All four "reporter eviction" rows (including the P = 24 "inside"), "copy16 vs chase100" (91×) and "GEMM 512 vs any" (19.8×, a chase artifact). The twin A/B expectations were mis-specified rather than violated.
- **Controls.** "sampler vs chase100 dN".
- **Diagnostics.** page_tail_frac / page_lat_med_cyc (translation check).

---

## 4. Minimal discriminating GPU runs (ranked; not run)

**R0 (no GPU, do first).** Run `cuobjdump -sass -fun _Z11k_residencyPKjS0_jPjS1_` on the batch binary (513df089…).
- ARTIFACT: a `CS2R SR_CLOCKLO` directly follows the buf `LDG` with no use of its register in between (as in the 12.6 build).
- REAL: the closing CS2R sits after an instruction that consumes the loaded register.

**R1 (A1).** `ncu --kernel-name regex:k_residency --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum pairs_sm90 --mode sampler --be chase100 --reps 2 --out <new> --binhash 513df089f84ae1c1 --cell audit_r1`.
- ARTIFACT: about 250 L1 sector-lookup misses on the off[] loads per launch. The L2 misses in co ≈ 4,000 (buf) + ~250 (off), yet miss_frac = 0.0625. The timer reflects only the ~250 off misses.
- REAL: miss_frac tracks the L2 miss count of the 4,000 buf loads (≈ 1.0 in co).

**R2 (A2).** `pairs_sm90 --mode sens --hp copy16 --be chase2 --reps 6` (2 MiB chase, which cannot evict).
- ARTIFACT (instrumentation): slowdown ≈ 90× (like chase20/100).
- REAL (L2 capacity or bandwidth from a latency-bound chase): ≤ 1.10×.

To split polling from atomics, the follow-up needs a k_stressor build with a thread-0 relay and no per-round atomics, which is outside this audit. ARTIFACT predicts that it collapses to ≈ 1.0×.

**R3 (H4).** `nsys profile --gpu-metrics-devices=7 --gpu-metrics-frequency=20000` around `--mode matched --hp copy16 --be small --pair pair.json --reps 6` and the same with `--be large`.
- Capacity (REAL as claimed): DRAM throughput during twin-B co blocks well below peak (< ~70% of ~3.35 TB/s), with hp's extra DRAM reads accounting for its slowdown.
- Bandwidth: DRAM read+write near peak during twin-B co blocks, and higher still with `--be-window streaming`.

**R4 (A5 twin identity / C2).** The same nsys GPU-metrics capture around `--mode footprint_sweep --reps 5`.
- Twins identical (C2 valid): DRAM throughput for S = 48 MiB solo ≈ that for S = 2 MiB (≈ 0).
- C2 VOID: the 48 MiB stream draws measurable solo DRAM bandwidth (> ~5% of its L2 rate).

**R5 (A3).** `--mode matched --hp copy16 --be large --pair pair.json --persist real --P 31` vs `--persist placebo --P 31` (hitRatio → 1.0, under persistingL2CacheMaxSize 31.25 MiB).
- Lever works when applied correctly (capacity REAL): co slowdown of real < off (1.46), and real < placebo.
- Harm is by carve-out or bandwidth: real ≥ off, and placebo ≈ real.

---

## 5. What I could not check, and why

- **The batch binary's SASS.** Only a local nvcc 12.6 build exists here. The k_residency conclusions rest on batch data (the 26-cycle page latency, the P24 contradiction, the exact ceiling); the SASS is supporting only. See R0.
- **Raw residency latencies (rlat) and which of the 4,000 lines missed.** These are not written to disk (pairs.cu:877-879 copies them to host and keeps them in memory), so the per-index pattern (i mod 16) and the exact 64 B granularity are INFERRED.
- **HBM/DRAM traffic.** It was never recorded, so capacity vs bandwidth (H4) cannot be decided from existing data (R3, R4).
- **Polling vs atomics as the chase mechanism.** Splitting them needs a code variant.
- **Smoke "+40%" for gemm512 vs gateup1.** The smoke data are not in this batch, and their binary and GPU are unknown.
- **cuBLAS grid and wave counts inside the 40-SM partition.** The gemmex path logs no algorithm or grid (`cublaslt_plans {}`). This cannot create slowdown (sens_gemm512_none ≈ 0) but may change its size.
- **Host-enqueue gaps in cuBLAS cells.** The be host thread contends for the driver while hp launches 20 back-to-back ~14 µs kernels. Event deltas would include GPU idle time if enqueue fell behind. No per-kernel device stamps exist for hp launches to separate this. It does not apply to the stream and chase cells, which have no be host thread.
- **Sub-second vLLM tenant activity and TLB or fragmentation effects.** pmon samples at 1 s, and the page-tail probe is void.
- **persist_P10 solo walk misses of 34% (vs 0.06% at P0/P24).** This suggests hitRatio < 1 windows hurt even solo residency, which bears on H3's 21% streaming hp lines. The mechanism (per-address hitRatio selection) is INFERRED and untested.
