# Pre-registration: Mosaic consistency check (2026-11-04)

Committed before any H100 run. Branch `r7.3`. Author: Veer.
Status: binding. Any change after this commit goes in §9, the deviation log.

Reference under test: Mosaic, arXiv 2610.07504, Fig 3 partition split.

## 1. The claim under test

Stated exactly, and nothing is claimed beyond it:

> "With victim and stressor in disjoint green-context SM partitions (40/92 SMs, Mosaic Fig 3 split),
> victim slowdown still appears, is monotone in stressor footprint S, and its onset is predicted by
> W50 (18.22 MiB, S1) measured with a different instrument."

Any agreement found is stated as **"consistent with"**. The words "reproduces" and "validates" are not
used, here or in any output of this check.

## 2. Instrument

**Victim — deliberately independent of the pointer chase, to avoid circularity.** A kernel that
repeatedly sweeps a V = 20 MiB buffer with coalesced `ld.global.cg`, resident in partition A (40 SMs).
Metric: **median sweep time over N sweeps**. It shares no code path with `k_concurrent_hops`, whose
per-hop chase produced the 18.22 MiB W50; the only quantity carried across is the number 18.22 MiB.

**Stressor.** The existing cyclic stressor with the device stop flag, in partition B (92 SMs), at
S ∈ {2.5, 5, 10, 15, 17.5, 20, 25, 30, 50, 100} MiB.

**Arms.**

| arm | partition B | purpose |
|---|---|---|
| `none` | idle | baseline |
| `occupy` | same grid, no memory traffic | SM-presence control |
| `stress` | full stressor | the measurement |

`slowdown = stress / none`. `occupy / none` isolates mere SM occupancy from memory interference.

**Reps.** ≥ 20 processes per cell. **Bootstrap over processes, not over sweeps** — the process is the
unit of replication, as in the W50 campaign. Equal stream priority for A and B. Clocks and driver
logged per run.

## 3. Predictions (fixed now, before any run)

| # | prediction | FAIL condition |
|---|---|---|
| P1 | slowdown(S ≤ 10 MiB) equivalent to 1.0, TOST margin ±3 % | the 90 % CI falls outside ±3 %, or its half-width exceeds 3 % → INCONCLUSIVE, never a MISS |
| P2 | slowdown(S ≥ 25 MiB) ≥ 1.10 | point estimate < 1.10 |
| P3 | half-rise point of the slowdown curve within ±25 % of 18.22 MiB, i.e. **13.67–22.78 MiB** | the half-rise point falls outside that band, or the curve never half-rises |
| P4 | occupy/none equivalent to 1.0, margin ±2 % | outside ±2 % → SM presence alone perturbs the victim, and every slowdown is then reported relative to `occupy`, not `none` |
| P5 | slowdown monotone non-decreasing in S, Spearman ρ ≥ 0.9 | ρ < 0.9 |

Half-rise point: the S at which slowdown reaches `1 + (max_slowdown − 1)/2`, by linear interpolation
on the S grid. Defined now so it cannot be chosen after seeing the curve.

**A FAIL is reported, not retuned.** No prediction, margin, grid or metric in this document is changed
after the first H100 run. P3 is the only prediction that bears on the claim's "onset is predicted by
W50" limb; P1/P2/P5 bear on "appears and is monotone"; P4 guards the interpretation.

## 4. Disclosed limitations of the comparison

- **Mosaic omits reps, clocks, driver version and compiler flags.** Any agreement is therefore
  consistency between our measurement and a figure whose conditions are incompletely specified, not a
  replication. This is stated in advance so it cannot be presented otherwise afterwards.
- The 40/92 split is read off Mosaic Fig 3. Our card has 132 SMs; 40 + 92 = 132 exactly, so the split
  is taken as-is, but Mosaic's own device may differ.
- W50 = 18.22 MiB comes from stratum S1 and is **threshold-limited to roughly ±0.7 MiB** by the choice
  of the 540-cycle threshold (Phase B, T2 FAIL and R2). P3's ±25 % band is wide enough to absorb that,
  and no tighter claim about onset is made.
- A single card, one session. Card-specificity is untested (P7 of the W50 prereg is still open).

## 5. Validity gates (a row is refused, not corrected)

A per-run CSV row is **not emitted** if either holds:

- the SM-id census shows leakage, i.e. any victim block outside partition A's SM set, any stressor
  block outside B's, or any SM shared between the two sets;
- globaltimer overlap between the victim and stressor windows is **< 90 %**.

A refused row is counted and reported. Refusals are never repaired by retrying with different
parameters.

## 6. Order of operations

1. Commit and push this file. (Done before any H100 run.)
2. V0 gate: `src/probes/gc_verify.cu` compiles and runs; all its `[PASS]` checks pass.
3. `src/probes/mosaic_check.cu`, then `tools/analyze_mosaic.py`.
4. First cluster run — which is also the first execution of either program (§9, D2).
5. Analysis at home, on pulled data. No analysis on the cluster.

## 7. V0 gate criterion

`gc_verify.cu` is committed unchanged at `545590c8dbc81d30`. It signals success by **exit code 0 and
four `[PASS]` check lines** — control uses all SMs, A confined to its SMs, B confined to its SMs, A and
B disjoint — not by printing the literal string `GC_VERIFY PASS`, which the file does not contain
(§9, D3). The gate is: exit 0 with all four checks `[PASS]`. If any check reads `[FAIL]`, work stops.

## 8. Analysis

`tools/analyze_mosaic.py` applies §3 verbatim and prints PASS / FAIL / INCONCLUSIVE per P1–P5 plus the
slowdown table. It contains no tunable parameters.

## 9. Deviation log

### D1. Laptop compile gate replaced by a compile-and-1-second-run on gpu02
R18 asks for a laptop compile and smoke test before any cluster run. **This laptop has no CUDA
toolchain**: `nvcc` is absent from PATH and no `nvcc.exe` exists anywhere under `C:\` (the GPU itself is
present, an RTX 3050, sm_86). The gate is therefore replaced by a **compile plus a ~1 second run on an
idle gpu02 GPU**. Reason: no toolchain on the laptop. This is a compile and a smoke run, **not a
measurement**, and no number from it enters any result.

### D2. Steps 2–3 are written but not smoke-tested
`mosaic_check.cu` and `analyze_mosaic.py` are committed **unexecuted**. Neither has ever been compiled
or run, because of D1. **The first cluster run is the smoke test.** No claim that either program works
is made before that run, and the first run is expected to shake out build and API problems rather than
produce data.

### D3. The V0 gate string
The task specified that `gc_verify.cu` must print `GC_VERIFY PASS`. The committed file does not contain
that string; it reports four `[PASS]`/`[FAIL]` check lines and exits 0 or 1. The file is committed
unchanged as instructed, and §7 states the criterion actually implemented. No edit was made to force
the expected string.

### D3 correction
D3 corrected: gc_verify.cu prints GC_VERIFY PASS (line 138) and has five checks, not four.
