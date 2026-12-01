# Phase B — wave 1, stratum S1 (gpu02 GPU 0)

Governed by `docs/prereg/W1_RESULTS_2026-11-04.md` and `docs/prereg/prereg_r7_wave1_2026-11-03.md`,
the latter governing every conflict except strata (deviation log D2). §8 read per D9; placement per D8.

Scripts, all run with `python -I`: `phaseB.py` (independent W50 derivation and R2–R7, T1–T4),
`phaseB_r1.py` (R1 against the locked scorer), `phaseB_1103.py` (the 11-03 governing criteria).
Primary analysis is VERIFIED runs only (E1): n = 56, 8 per arm.

## R1 — the halting gate: PASS

`phaseB.py` derives W50 from the pre-registered definition without consulting `report_data.py`;
`phaseB_r1.py` then feeds `report_data.py`'s own `w50()` (locked hash `5dc20e5a7c4554e4`, verified by
assertion at import) the same per-run data.

**57 of 57 runs agree exactly. Max |Δ| = 0 MiB**, against a 0.02 MiB band. Analysis proceeds.

The agreement is exact rather than approximate because the two implementations turn out to be
structurally identical — same `h > 0` filter, same `> 5000` stall drop, same `> 540` miss test, same
first-upward-crossing linear interpolation over the non-floor levels. This is a weaker check than R1
intends: it confirms my transcription of the definition, not the definition's robustness. R3–R5 carry
the real sensitivity load.

## The primary metric (E2, §2)

| arm | n | mean W50 | sd | min | max |
|---|---|---|---|---|---|
| def | 8 | 18.171 | 0.169 | 17.858 | 18.362 |
| pe1 | 8 | 18.291 | 0.075 | 18.190 | 18.403 |
| pe1ts | 8 | 18.193 | 0.057 | 18.081 | 18.251 |
| seed1 | 8 | 18.229 | 0.069 | 18.151 | 18.329 |
| seed2 | 8 | 18.264 | 0.047 | 18.182 | 18.335 |
| seed3 | 8 | 18.336 | 0.148 | 18.116 | 18.504 |
| stamp | 8 | 18.086 | 0.079 | 17.971 | 18.180 |
| **ALL** | **56** | **18.224** | **0.124** | 17.858 | 18.504 |

**E2 regime: all 56 runs are regime A** (evict@100 MiB ≥ 0.5). Zero regime-B runs, so no W50 is
undefined and none is imputed. Every run crossed 0.5 inside the grid; none crossed at the first level.

Per §12, "more than 2 of 8 runs in regime B on S1" would have left F18 bimodality unresolved on the
primary card. **0 of 56 — that trigger does not fire.** On this card, in this configuration, the A/B
bimodality does not appear at all.

## Predictions

| | prediction | result | verdict |
|---|---|---|---|
| P1 | ρ(f_far, W50) > 0 | ρ = −0.157, p = 0.248 | **INCONCLUSIVE + CONFOUNDED** |
| P2 | ΔW50 = 2.5 × Δf_far ± 0.4 | OLS slope −1.98, r² = 0.020 | **EXPLORATORY** (D3) |
| P3 | pe1/pe1ts vs def within ±0.4 | superseded by C1 (11-03 governs) | see C1 |
| P4 | stamp ΔW50 ≥ 0 | Δ = −0.086 MiB, one-sided p = 0.888 | **MISS** |
| P5 | def mean W50 in 18.237 ± 0.5 | 18.171, 95% CI [18.030, 18.313] | **HIT** |
| P6 | process-state rule | precondition met; tested as R7 | **active, no split found** |
| P7 | \|S1 − S2\| ≤ 0.5 | S2 not collected | **NOT TESTABLE** |

### P1 — INCONCLUSIVE and CONFOUNDED

Two independent reasons, both pre-committed or integrity-derived, neither contingent on the result:

1. **Leverage.** f_far range across the 56 runs is 0.0247 against the ≥ 0.10 P1 requires. Settled in
   Phase A, blind.
2. **Placement (D8).** f_far is a floor quantity measured on **SM 124**; W50 is measured on **SM 116**.
   P1 correlates across SMs, so f_far is not a property of the SM whose W50 it is meant to predict.
   The floor is additionally not SM-disjoint from the stressor.

The measured ρ is **negative** (−0.157), i.e. pointing against P1's direction, but with p = 0.248 and
r² = 0.020 there is no relationship to speak of either way. Reported for completeness; not scorable.

### P4 — MISS

stamp's mean W50 is **below** def's by 0.086 MiB, where the prediction was ΔW50 ≥ 0 on the reasoning
that "stamp adds stressor writes". The sign is wrong. It is not a statistically strong effect
(one-sided p = 0.888 against the predicted direction; Holm-adjusted two-sided p = 0.703, not
significant), so the honest reading is that the predicted positive shift is absent and a small negative
one is observed. Per §4 all three outcomes are reported: this is a MISS, not an INCONCLUSIVE, because
the point estimate falls outside the predicted half-line rather than being merely imprecise.

### P5 — HIT

def mean 18.1715 MiB, 0.0655 below the prior 18.237, well inside ±0.5. The prior value replicates.
Per §12 this means W50 is **not** forced to be reported as session-specific — though P7 remains
untested, so the card-specificity question is open, not settled.

## The 11-03 governing contrasts (C1–C4)

### C1 — pe1 vs def: PASS on both limbs (11-03:41)

| limb | value | band | verdict |
|---|---|---|---|
| stressor rate | def 7.092e8, pe1 7.086e8 → **−0.092 %** | ±5 % | PASS |
| W50 | \|Δ\| = **0.1195 MiB** | ±0.2 | PASS |

11-03:41's consequence clause ("every variant result is reported relative to pe1 only") is therefore
**not triggered**. The variant kernel does not perturb the measurement.

**A caveat that matters.** 11-03's criterion is a point criterion on \|Δ\|, and it passes. A stricter
TOST equivalence test at the same ±0.2 margin does **not** establish equivalence for pe1: the 90 % CI
is [+0.0005, +0.2385], whose upper limit exceeds 0.2. pe1ts is equivalent on the same test (90 % CI
[−0.0945, +0.1381]). The study is underpowered for this margin — the §9 MDE at n = 8 is **0.2548 MiB,
larger than the ±0.2 band itself** — so "equivalent" cannot be asserted statistically at this n even
where the point estimate complies. C1's verdict stands as PASS under the governing document; the
equivalence claim is weaker than the PASS makes it look.

### C2 — pe1ts vs pe1: PASS on both limbs (11-03:46), and the strongest result in the batch

| limb | value | band | verdict |
|---|---|---|---|
| slow (≥ 900 cyc) fraction at 2.5 MiB | **0.000000** (mean and max over 8 runs) | < 0.002 | PASS |
| s-arm stressor rate rise | **7.36×** | ≥ 2× | PASS |

Both of 11-03:46's readings resolve in the affirmative, and decisively:

- The rate rose 7.36× (5.216e9 vs 7.086e8 rounds/s), far past the 2× band, so **the stressor is
  atomic-bound**.
- The slow population does not merely shrink, it **vanishes**: 0.000000 at 2.5 MiB in all 8 pe1ts runs,
  against 0.0234 in pe1, 0.0215 in def, and 0.0166–0.0193 in the other arms. So **the atomics are the
  slow population's cause** — turning them off removes the population entirely, not partially.

This is a clean mechanistic result and it is independent of the threshold problems below, being a
latency-band count rather than a crossing.

### C3 — the seed rule: chain-robust (11-03:35)

Per-chain mean W50: def 18.1715, seed1 18.2294, seed2 18.2636, seed3 18.3360.
**Spread = 0.1646 MiB ≤ 0.2**, so by 11-03's tiered rule **W50 is chain-robust** and is reported as a
single value rather than per chain or as a distribution.

Note this sits oddly beside f_far, which *does* track the chain strongly (def/pe1/pe1ts/seed3 ≈ 0.250,
seed1 0.236, seed2 0.228, with within-arm spread ≤ 0.0017). The chain visibly changes the floor
latency mix while leaving W50 within 0.165 MiB. Under D3 no prediction is attached to this, and P2's
guessed slope of +2.5 is not merely imprecise but **opposite in sign** (observed −1.98) with
essentially no fit (r² = 0.020).

### C4 — stamp, hi vs lo stressor rounds in Q1: NOT COMPUTABLE

11-03:52's claim is about stressor rounds **in the first quarter of the victim window**.
`points.tsv` records `stressor_rounds_total` and `rounds_block_min/median/max`, but no per-quarter round
counts; the `q1..q4_evict_frac` columns are eviction fractions, not rounds. The claim cannot be
evaluated from these files, and no substitute is offered. Descriptively, total rounds at 2.5 MiB are
9.78e5 (lo, n 24) against 1.352e6 (hi, n 32), Welch p = 0.244 — the opposite direction to the claim, but
on the wrong quantity, so it scores nothing.

## Robustness (§6)

| # | result | band | verdict |
|---|---|---|---|
| R1 | max \|Δ\| = 0 vs `report_data.py`, 57/57 | ≤ 0.02 MiB | **PASS** |
| R2 | thr 570: mean +0.726, max 0.861 · thr 600: mean +2.868, max 3.385 · 0 regime changes | < 0.3 MiB | **FAIL** |
| R3 | plateau (2048–4095): mean −0.230, max \|d\| 0.486 | < 0.3 MiB | **FAIL** |
| R4 | raw vs normalised: mean −0.111, max \|d\| 0.160 | < 0.3 MiB | **PASS** (cross-SM, D8) |
| R5 | linear mean inside the isotonic 95 % CI in **7 of 7** arms | inside | **PASS** |
| R6 | slope +0.00100 MiB/run, ×56 = +0.056, p = 0.332 | \|·\|×56 < 0.3 | **PASS** |
| R7 | lo 18.209 (n 24) vs hi 18.236 (n 32), Δ = +0.028, p = 0.409 | report only | **no split** |

R3's pass band is specified for the plateau only; the Q1 (1–1023) column has no band and is reported
descriptively: mean +0.758, max \|d\| 1.322 — a large, systematic early-hop offset.

R5 bootstraps **over processes**, 2000 resamples, per the C5 ruling, not over hops.

**R2 and R3 fail, and they fail for the same underlying reason as T2** — see below. Per §6 these are
reported as limitations on the claim's precision, not as halts: only R1 halts.

R7: the warm_delta cut is clean (lo = {382, 383} n 24, hi = {398, 399, 400} n 32) but the W50 split is
**+0.028 MiB, p = 0.409** — far below the ±0.3–0.5 MiB that P6's descriptive text anticipated, and
indistinguishable from zero. On this card the process state does not move W50. No claim is made, per R7.

## Threshold validity (§5) — T2 FAILS, and it is the headline limitation

### T2 — valley occupancy, fraction of hops in 520–560 cycles

| level | mean | max | runs ≥ 1 % | verdict |
|---|---|---|---|---|
| floor | 4.51 % | 5.37 % | 56 / 56 | **FAIL** |
| 20 MiB | 3.49 % | 4.10 % | 56 / 56 | **FAIL** |
| 100 MiB | **10.32 %** | 12.11 % | 56 / 56 | **FAIL** |

The prediction was < 1 % at every level. Observed occupancy is 3.5× to 10× that, at every level, in
every run. **This is the RISK §5 stated in advance, and it has materialised.**

### T3 — the empirical minimum between the ~500 and ~580 modes

| level | lower mode | upper mode | interior minimum | count at the minimum |
|---|---|---|---|---|
| floor | 490 cyc | 570 cyc | **550 cyc** | 0 (0.000 %) |
| 20 MiB | 480 cyc | 570 cyc | **530 cyc** | 463 (0.212 %) |
| 100 MiB | **540 cyc** | **560 cyc** | 550 cyc | 13,492 (**6.26 %**) |

T3 explains T2 and, with it, R2 and R3. At the floor the valley is genuinely empty at 550 cycles and a
540 threshold is unambiguous. At 20 MiB it is still fairly clean. **At 100 MiB there is no valley at
all**: the two modes are 540 and 560, adjacent, with 6.26 % of hops in the bin between them. The
distribution has closed over the threshold by the time the stressor is large.

So 540 is a well-placed threshold where the curve starts and a badly-placed one where it saturates.
Because W50 is a crossing of the *curve*, moving the threshold reprices every level and shifts the
crossing: +0.73 MiB at 570 and +2.87 MiB at 600 (R2). The same closure explains R3 — early and late
hops have different latency mixes, so hop subsetting moves the crossing too.

Per §12, **"T2 fail → the precision claim is limited by the threshold."** That is the governing
consequence. Concretely: W50 ≈ 18.22 MiB is reproducible to ~0.12 MiB sd *at a fixed threshold of 540*,
but the choice of 540 carries roughly ±0.7 MiB of its own at a 30-cycle perturbation. **The precision of
W50 as an absolute quantity is threshold-limited to about ±0.7 MiB, not ±0.12 MiB.** Within-batch
comparisons at a fixed threshold — which is what every contrast here is — remain valid, since all arms
are priced on the same 540.

### T4 — SM clock: stable, no confound

1976.9–1978.9 MHz across all 56 VERIFIED runs: **0.101 % spread**, against the 5 % threshold. The cycle
threshold's stable-clock assumption holds comfortably. Logged per run in `phaseB_w50.csv`
(`clk_min`/`clk_max`/`clk_mean`); source locations in D6.

### T1 — histograms

10-cycle bins over 250–1000 cycles at floor, 20 MiB and 100 MiB, per run, in `phaseB_hist.csv`
(poolable by arm and by stratum). No figures were generated; T2 and T3 above are the numeric readings.

## §9 power

def sd = 0.1691 MiB. **MDE at n = 8 per arm, α = 0.05, two-sided, power 0.8 = 0.2548 MiB.**

This is the documented reason behind every equivalence caveat here: the design cannot resolve a ±0.2
MiB margin, so TOST at that margin cannot confirm equivalence even when point estimates comply. All six
contrasts against def are below the MDE (largest \|Δ\| = 0.165, seed3), and none survives Holm
correction — Holm-adjusted p ranges 0.346 (seed3) to 0.786. Welch and the 10,000-shuffle permutation
test agree at α = 0.05 on all six.

## §12 — what this changes

| trigger | fired? |
|---|---|
| P5 MISS → W50 session-specific | **no** (P5 HIT) |
| P7 MISS → W50 card-specific | **untested** — S2 not collected; question open |
| T2 fail → precision limited by the threshold | **YES** — the headline limitation |
| > 2 of 8 in regime B → F18 bimodality unresolved | **no** (0 of 56 in regime B) |

## Appendix: the CONTAMINATED attempt (E1)

`w1_gpu02_055_seed1`: W50 **18.1110** MiB, regime A, evict@100 = 0.9757, floor f_far = **0.0000**.
Its W50 falls just below the seed1 arm's VERIFIED range (18.151–18.329), and below its own retry.
Reported, not used. The striking feature remains its floor: zero hops in the 400–540
band, against 0.2357–0.2364 across the VERIFIED seed1 runs, while its coarse-level curve looks ordinary
enough to yield a normal-looking W50. The contamination was a single active pmon sample.

## Outputs

| file | contents |
|---|---|
| `phaseB_w50.csv` | 57 rows: W50 and all variants, regime, state, clock, f_far |
| `phaseB_curves.csv` | 57 × 14 eviction fractions per level |
| `phaseB_hist.csv` | T1 histograms, 10-cyc bins, 3 levels per run |
| `phaseB_r1.csv` | R1 per-run comparison against `report_data.py` |
| `phaseB_1103.csv` | per-run stressor rate, slow fraction, rounds (C1/C2/C4 inputs) |
| `phaseB_report_data.json` | every scored number in machine-readable form |
