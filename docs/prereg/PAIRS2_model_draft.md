# PAIRS2 model draft (EXPLORATORY, design-only; not registered)

Source: analysis/pairs1/d1_bandwidth.py run on data/pairs1/pairs1_gpu01_g7_20261105_2110 -> analysis/pairs1/d1_bandwidth.csv.
Measured s = median over 92 processes of `slowdown` on the results.csv summary row (s = t_co/t_solo - 1).

## 1. Units
- Sizes in MiB (1 MiB = 2^20 B). Rates in decimal TB/s (1 TB/s = 1e12 B/s). Times in ms or us.
- Conversion used in every formula: t[ms] = Q[MiB] * 2^20 / (beta[TB/s] * 1e12) * 1e3.

## 2. Notation
- C = L2 capacity, 25-50 MiB; the fits use C = 50 MiB (meta l2CacheSize). persistingL2CacheMaxSize = 31.25 MiB, accessPolicyMaxWindowSize = 128 MiB (meta.json).
- r ~ B_be (TB/s) for a streaming be. T_c[us] = C[MiB] * 2^20 / (r[TB/s] * 1e12) * 1e6 is the L2 turnover time.
- hp = gemm512, M=512, K=N=4096. Tile 128x128 is ASSUMED: G_m = M/128 = 4, G_n = N/128 = 32, |A| = 4 MiB, |B| = 32 MiB.
- Q(sA,sB)[MiB] = |A|*[1+(G_n-1)(1-sA)] + |B|*[1+(G_m-1)(1-sB)]. Q_min = 36 MiB, Q_max = 256 MiB.
- t_hp[ms] = max(t_c, Q*2^20/(beta_hp*1e12)*1e3) + t_q, with beta_hp = beta_peak - B_be (TB/s).
- t_c = solo hp time = 0.0865-0.0870 ms in every cell (D1); clock is 1.98-2.00 cycles/ns.
- B_be[TB/s] = 2*(M*K + K*N + M*N)[B] * calls/s / 1e12, i.e. ideal traffic.
  For gemm4096 and prefill_gateup this is a LOWER BOUND, because those shapes re-read tiles and are compute-bound.

## 3. Hypotheses (one scale parameter each, fitted on gateup1_off)
- H_E (eviction): reuse survives while T_c > g (g = reuse gap of the hp tiles). Knee: sigma = min(1, T_c/g), sA = sB = sigma, t_q = 0.
  Fitted parameter: g.
- H_QL (queueing latency): no eviction (sigma = 1, Q = Q_min); harm comes from DRAM queueing.
  Kingman form: s = k * rho/(1-rho), rho = (B_be + 0.43 TB/s)/beta_peak, where 0.43 TB/s is the hp's own demand. Fitted parameter: k.
- The "down ~ 1/2 gateup" falsifier is WITHDRAWN: it assumed linearity, whereas H_E predicts a knee.

## 4. Fit and leave-one-out predictions (off cells; fit cell = gateup1_off)

beta_peak = 3.35 TB/s: H_QL k = 0.296; H_E g = 94 us (implied).

| cell | B_be TB/s | measured s | H_QL | H_E | H_E sigma | H_E Q MiB | H_E A-win | H_E B-win (partial) |
|---|---|---|---|---|---|---|---|---|
| gateup1 (fit) | 2.119 | 0.942 | 0.942 | 0.942 | 0.26 | 198 | 0.046 | 0.270 |
| gateup16 | 2.094 | 0.913 | 0.904 | 0.898 | 0.27 | 198 | 0.023 | 0.242 |
| down16 | 1.600 | 0.504 | 0.455 | 0.237 | 0.35 | 180 | 0.000 | 0.000 |
| down1 | 1.623 | 0.500 | 0.468 | 0.261 | 0.34 | 181 | 0.000 | 0.000 |
| gemm4096 | >=0.327 | 0.136 | 0.086 | 0.000 | 1.00 | 36 | 0.000 | 0.000 |
| prefill_gateup | >=0.284 | 0.145 | 0.080 | 0.000 | 1.00 | 36 | 0.000 | 0.000 |

beta_peak = 3.0 TB/s: H_QL k = 0.166; H_E g = 48 us (implied).

| cell | measured s | H_QL | H_E | H_E sigma | H_E A-win | H_E B-win |
|---|---|---|---|---|---|---|
| gateup1 (fit) | 0.942 | 0.942 | 0.942 | 0.52 | 0.125 | 0.340 |
| gateup16 | 0.913 | 0.883 | 0.871 | 0.52 | 0.086 | 0.293 |
| down16 | 0.504 | 0.348 | 0.000 | 0.69 | 0.000 | 0.000 |
| down1 | 0.500 | 0.361 | 0.000 | 0.68 | 0.000 | 0.000 |
| gemm4096 | 0.136 | 0.056 | 0.000 | 1.00 | 0.000 | 0.000 |
| prefill_gateup | 0.145 | 0.052 | 0.000 | 1.00 | 0.000 | 0.000 |

- In the "A-win" column, sA = 1: the A window is 4 MiB with hitRatio 1.0, and sB follows the knee.
- In the "B-win" column, sB = 31.25/32 = 0.977 (labelled "partial"); with sA = 1 too, Q ~ 162 MiB. The table varies only sB, with sA following the knee.

Reading:
- H_QL is within 10% on gateup16 and the down cells at 3.35 TB/s. It underpredicts the low-B_be cells by about 2x; B_be there is a lower bound, so the true rho is higher.
- H_E (pure eviction, t_q = 0) gets the order of magnitude right on gateup16 at both beta_peak values.
  - down at 3.35: it underpredicts by about 2x. At 3.0 it predicts zero, below the knee.
  - gemm4096 and prefill_gateup: it predicts zero at both beta_peak values.
- Caveat: slowdown_clockcorr for gemm4096 and prefill_gateup is only 0.024 and 0.040, so most of their s may be clock, not memory. INFERRED from d1_bandwidth.csv; not tested.
- Verdict: H_E alone survives only in a weak form, as an order-of-magnitude fit on the gateup cells.
  - It misses down and the low-B_be cells.
  - It cannot be dismissed, because a knee near the down rates is allowed.
  - D3 is the discriminating test.

## 5. Falsifiers (preregister)
- H_E fails if:
  - the A-window recovery R'_A has CI upper < 0.25 at gateup rates; or
  - the D4 sweep shows no knee, i.e. s is monotone convex with no plateau across 5 rates.
- H_QL fails if:
  - the A-window recovers R'_A >= 0.5 (CI lower > 0.3); or
  - D4 s(r) is not convex-increasing toward rho -> 1.
- Both fail if the leave-one-out predictions on PAIRS2 off cells miss the measured order of magnitude (|log10(pred/meas)| > 1).

## 6. Predictions for PAIRS2
- D3 (A-window):
  - H_E predicts large recovery: s goes from 0.94 to 0.05-0.13 at gateup1, so R'_A ~ 0.87-0.95.
  - H_QL predicts none: R'_A ~ 0, because the window does not change DRAM queueing.
- D3 (B-window, partial): H_E predicts partial recovery, s ~ 0.27-0.34 at gateup1; H_QL predicts none.
- D4 (rate sweep, 0.3-3 TB/s):
  - H_E predicts s ~ 0 below the knee (T_c > g), a steep rise at the knee, then a plateau at Q -> Q_max.
  - H_QL predicts a smooth convex rise, s ~ rho/(1-rho), diverging toward saturation.

## 7. Design stubs (no code)
- T0 confinement: a low-power occupier in partition A (warps hold resources, __nanosleep, no memory traffic, no host-flag polling) vs A idle, randomized per block.
  If confined, the ratio is 1.00; if leaking, it is ceil(tiles/92)/ceil(tiles/132).
- D3 window factorial: {none, A-win (4 MiB, hitRatio 1.0), B-win (32 MiB, hitRatio 31.25/32, "partial"), placebo} x {be streaming window off, on}.
  - Randomized per process: Phase 1 has NO within-process arms (STOP A item 3c deferred).
  - n = 8/cell x 1.6 inflation.
- D4 rate sweep: 5 rates in 0.3-3 TB/s, set by synthetic-streamer CTA count (footprint >> L2, no spin delays), x {none, A-win}.
- Decision rules:
  - R'_w = (s_placebo - s_w)/s_placebo.
  - Confirm H_E if R'_A >= 0.5 with CI lower > 0.3; refute it if CI upper < 0.25.
  - VOID if a control fails, be busy < 0.85, the window readback mismatches, or the placebo costs > 0.2.

## 8. PAIRS2 build requirements (from STOP A)
- Pinned cuBLASLt algorithm, identical across arms (algo id/config serialized into meta.json), plus an Nsight Systems kernel-name trace per cell.
  PAIRS1 logged no algo_id: every GEMM ran through cublasGemmEx with CUBLAS_GEMM_DEFAULT (pairs.cu:352).
- Window on a chosen buffer and size (needs change, ~30 lines; today the window is the hp's own buffer, pairs.cu:856-864).
- Low-power occupier (missing, ~40 lines). Synthetic streamer with rate set by CTA count (~30 lines, INFERRED).
- Process-level be_busy_frac: fill it when duty = 100 too (pairs.cu:1360 fills it only when duty < 100). D1 used the mean over co-block rows.
- Absent and to be built: C1 (fdtd hp), C2 (memthrash be), mixture-fit classifier.

## 9. Sampler check (STOP B2, PAIRS1 sampler_* cells, co rows)
- Median hit_med_cyc:
  - every cuBLAS be (gateup*, down*, gemm4096, prefill): 528-534 cycles;
  - chase*, small and stream48 duty/split72: 320-336 cycles;
  - large and stream48_split8: ~205-246; gateup1_split8: 210.
- There is no `none` sampler cell and no solo hit_med, so the "rise vs none" is taken against chase10 (322): cuBLAS is about +210 cycles. INFERRED baseline.
- miss_frac is 0.0625 in nearly every co cell (solo 0). This is a fixed-threshold cap (1/16), so miss_frac does not discriminate. Do not use it as an outcome in PAIRS2.

## 10. Refit on s_mem (supersedes §4 for model comparison)
- s_mem = (s+1) - 1/kappa, kappa = clock_ratio_A = med_co(cpn)/med_solo(cpn) (pairs.cu:1336), per process; median over 92 processes.
  Run: `d1_bandwidth.py RUN OUT --smem`.

| cell | B_be | s_mem meas | H_QL 3.35 | H_E 3.35 | H_QL 3.0 | H_E 3.0 |
|---|---|---|---|---|---|---|
| gateup1 (fit) | 2.119 | 0.867 | 0.867 | 0.867 | 0.867 | 0.867 |
| gateup16 | 2.094 | 0.837 | 0.832 | 0.823 | 0.812 | 0.797 |
| down16 | 1.600 | 0.441 | 0.419 | 0.167 | 0.321 | 0.000 |
| down1 | 1.623 | 0.435 | 0.431 | 0.191 | 0.332 | 0.000 |
| gemm4096 | >=0.327 | 0.027 | 0.079 | 0.000 | 0.052 | 0.000 |
| prefill_gateup | >=0.284 | 0.046 | 0.074 | 0.000 | 0.048 | 0.000 |

- Fitted parameters: H_QL k = 0.272 (3.35) and 0.153 (3.0); H_E g = 83 us (3.35) and 46 us (3.0).
- On s_mem, H_QL at 3.35 TB/s matches all four high-B_be cells within 5%. H_E misses down by 2.3x or more.
- Consistency of g:
  - H_E needs g < t_c = 87 us for within-launch reuse.
  - The raw-s fit's g = 94 us (§4) is INCONSISTENT (g > t_c).
  - The s_mem fit's g = 83 us is marginal, inside t_c by about 5%.

## 11. D3 added arm: rotated buffers
- ">=3" hp buffer sets (A, B, C each), rotated per launch, total > L2 (>= 3 x 40 MiB > 50 MiB). This gives a cold-across-launch solo baseline.
- Prediction: solo time unchanged within 5% vs the single-buffer solo (gemm512 is compute-bound; Q_min/beta_peak ~ 0.011 ms << t_c).
  A larger change voids the t_c = solo assumption in §2.

## 12. B2 is uninformative
- miss_frac is the F167 cap (0.0625 = 1/16 in nearly every co cell).
- hit_med_cyc is censored at T = 540 cyc (median over lat <= 540, pairs.cu:131-134), so the cuBLAS values of 528-534 sit at the censor.
- §9 is withdrawn as evidence.

## Next
- Why the low-B_be cells' s is mostly clock (slowdown vs slowdown_clockcorr) is a separate question.
