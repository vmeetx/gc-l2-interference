# Phase A (blind) — wave 1, stratum S1

Governed by `docs/prereg/W1_RESULTS_2026-11-04.md` (commit `b7620a1`) and
`docs/prereg/prereg_r7_wave1_2026-11-03.md`, the latter governing every conflict except strata.
Script: `analysis/w1_phaseA/phaseA.py`, run as `python -I`.
Data (read-only): `<HOME>\Downloads\w1_gpu02_final\`.

**No W50 was computed. No eviction fraction at any level other than the floor was computed.**
Per §10.2 this report is committed before Phase B begins.

## 1. Inventory

57 attempts, all 57 directories present locally.

| | count |
|---|---|
| VERIFIED | 56 |
| CONTAMINATED | 1 (`w1_gpu02_055_seed1`, first attempt; `_r2` VERIFIED) |

Per arm, VERIFIED: def 8, seed1 8, seed2 8, seed3 8, pe1 8, pe1ts 8, stamp 8. This matches §1's
declared design exactly (56 VERIFIED, 8 per arm, 1 CONTAMINATED attempt on run 55).

All 57 attempts carry `gpu_uuid = GPU-da9cbc5e-5af7-36d0-efea-fcc1da157861`, the S1 card named in §1.

Full per-attempt table: `phaseA_runs.csv` (one row per attempt; run, idx, arm, retry, status, label,
bin_hash, gpu_uuid, start, end, own_pid, warm_delta, integrity and f_far fields).

## 2. Integrity (E3)

**0 runs INVALID.** Every criterion passes on all 57 attempts, the CONTAMINATED one included.

- **Binary hash.** `runs.txt` `bin_hash` and the `bin=` field of every `RUN` file are
  `5a0458a45907eebc` on all 57. Matches §1.
- **Victim path hash.** The hash function is **sha256, first 8 hex characters**, established by
  reproducing the expected `def` value and corroborated by the producer code at
  `src/h100_verify/scripts/autorun2.sh:132`. Not guessed. All 57 match their arm:
  def/pe1/pe1ts/stamp `89ac2cae`, seed1 `76d452bb`, seed2 `53954bc0`, seed3 `1155cae5`.
- **Row count.** All 57 CSVs have exactly **57,344** data rows, confirming E3's `[CONFIRM: 14 levels ×
  4096]`. Structure: 14 level blocks × 4,096 rows. The 14 are `floor` (1.0 MiB stressor) plus 13
  `coarse_*` levels at 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 37.5, 50, 75, 100 MiB — so 11-03's
  "coarse levels" and 11-04's "13-level grid" denote the same set. File lines are 57,351 = 6 `#`
  metadata lines + 1 column header + 57,344 data.
- **F19 block hashes.** 798 distinct block hashes over 57 files × 14 blocks = 798. **Zero blocks shared
  between any two files.** No duplicated or copied measurement data. Per-block table:
  `phaseA_blocks.csv`.

## 3. Pmon evidence (§8)

56 VERIFIED runs checked. **This section does not resolve cleanly and needs your ruling.**

| reading | runs failing |
|---|---|
| §8 literal — "no foreign process for the whole victim window" | **56 of 56** |
| runner rule — a foreign process with sm>0 or mem>0 | **0 of 56** |

Two foreign PIDs are resident on GPU 0 for essentially every sample of every run: one named `python`
and one named `VLLM::Worker_TP`. They hold a context on the card but show `sm = -` and `mem = -` in
every sample — **zero active samples across all 56 VERIFIED runs**. That is precisely why the runner
labelled all 56 `TENANT_IDLE` rather than `CLEAN`.

Taken literally, §8 ("must show no foreign process") plus its consequence ("a run that fails becomes
CONTAMINATED") would reclassify all 56 VERIFIED runs as CONTAMINATED and leave stratum S1 empty. That
reading cannot be what the document intends, because §1 of the same document declares S1 to be 56
VERIFIED, and §7 defines CONTAMINATED as what the tenant gate sets — and the gate's frozen rule
(`rt.sh` `label()`, hash `7e512680` runner) treats a present-but-idle tenant as `TENANT_IDLE`, not
CONTAMINATED. So §1, §7 and the instrument all presuppose the activity-based reading, while §8's
wording states the presence-based one.

**I have not resolved this.** Phase B proceeds on the runner rule, consistent with §1 and §7, and the
strict count is carried alongside. If you rule the other way, S1 has no primary data and the campaign
needs a card without resident tenants.

The one CONTAMINATED attempt (`w1_gpu02_055_seed1`) is the only run in the batch with an active foreign
process: 1 active sample from 1 of its 2 foreign PIDs. The gate fired on a single sample.

Window assumption: each run's own `pmon.log` is used in full, which is a superset of the victim windows
within that run. Restricting to per-level victim windows is not possible from these files, because
`victim_gt_first`/`victim_gt_last` in `points.tsv` are `%globaltimer` nanoseconds while `pmon.log`
timestamps are wall-clock seconds, and no file records an offset between the two clocks. The superset
is conservative: it cannot miss a foreign process that was active during a victim window.

Sample counts per run range 753–1129.

## 4. Floor only: f_far and stall drop

f_far = fraction of floor hops with 400 < `lat_cyc_raw` < 540, over hops h > 0 after dropping
latencies > 5000 cycles (P1's definition; the 11-03 analysis lock supplies the hop and stall rules).

| arm | n | f_far mean | min | max | floor stall-drop mean | E4 flags |
|---|---|---|---|---|---|---|
| def | 8 | 0.2502 | 0.2496 | 0.2513 | 0.0000 % | – |
| pe1 | 8 | 0.2499 | 0.2496 | 0.2501 | 0.0000 % | – |
| pe1ts | 8 | 0.2498 | 0.2496 | 0.2501 | 0.0000 % | – |
| seed1 | 8 | 0.2361 | 0.2357 | 0.2364 | 0.0000 % | – |
| seed2 | 8 | 0.2278 | 0.2276 | 0.2281 | 0.0000 % | – |
| seed3 | 8 | 0.2505 | 0.2498 | 0.2510 | 0.0000 % | – |
| stamp | 8 | 0.2516 | 0.2508 | 0.2523 | 0.0000 % | – |

All 56 VERIFIED runs: mean 0.2451, sd 0.0087, min 0.2276, max 0.2523.

**Floor stall drop is 0.0000 % on every run** — not one floor hop anywhere in the batch exceeded 5000
cycles (4,095 floor hops retained out of 4,095 in all 57 attempts). **No run is E4-flagged**, so E4's
sensitivity analysis is vacuous for S1 and is not run.

### P1 is INCONCLUSIVE, determined blind

P1 declares itself informative "only if the range of f_far across runs is ≥ 0.10. Otherwise the result
is INCONCLUSIVE (no leverage)." The observed range across all 56 VERIFIED runs is **0.0247**, a quarter
of the required leverage. **P1 is INCONCLUSIVE by its own pre-registered clause**, and this is settled
without reference to any W50 value. Phase B reports the Spearman ρ for completeness but it cannot be
scored HIT or MISS.

The f_far structure is nonetheless orderly: the three arms sharing the default chain (def, pe1, pe1ts)
and seed3 all sit at 0.250 ± 0.001, while seed1 (0.236) and seed2 (0.228) are displaced. f_far tracks
the chain, and within a chain it is extremely stable (spread ≤ 0.0017 within every arm). With P2
exploratory (D3) no prediction is attached to this.

## 5. Process state (11-03 §State rule, P6)

`warm_delta` is recorded in every `RUN` file. Across the 56 VERIFIED runs it takes 5 distinct values:
**382, 383, 398, 399, 400** cycles. The largest empty gap is **383 → 398** (15 cycles wide; the next
largest is 1). The 11-03 rule — "the cut is at the largest empty gap in warm_delta among that GPU's
processes" — therefore yields an unambiguous cut at 383/398: **lo = {382, 383}, hi = {398, 399, 400}**.
The GPU has 56 processes, well past the "at least 8" condition, so a state is assignable.

**P6's precondition is met and the cut is well defined.** Phase B assigns the state on this cut and
runs R7.

## 5b. Placement integrity (added before any W50; deviation D8)

Script: `analysis/w1_phaseA/placement.py`. Outputs `placement_runs.csv`, `placement_levels.csv`.
No W50 and no eviction fraction is involved.

| check | result |
|---|---|
| (a) coarse `victim_smid` all 116 | **PASS** — `116` on all 13 coarse levels in all 56 runs; 0 runs flagged |
| (b) floor vs coarse SM | **DIFFERS** — floor is `124` in all 56 runs; floor SM equals a coarse SM in 0 of 56 |
| (c) L2 side of SM 116 / 124 | **NOT IN DATA** — no `sm_side.tsv` anywhere in the repo |
| (d) 66 distinct stressor SMs per level | **PASS** — exactly 66 at all 784 levels (56 × 14); column agrees with the files |
| (d) victim's SM never in the stressor set | **FAILS at the floor** — SM 124 is in the floor's stressor set in all 56 runs; SM 116 is in no coarse stressor set in any run |

**(b) is a consequence of the launch structure, not of SM pinning.** The floor is a separate
`measure_eviction_rate()` call issued before the coarse scan
([h100_verify_rev17w_r7_2.cu:3241](../../src/h100_verify/h100_verify_rev17w_r7_2.cu#L3241), against
[:3327](../../src/h100_verify/h100_verify_rev17w_r7_2.cu#L3327) for the coarse points), and the comment at
[:3172-3174](../../src/h100_verify/h100_verify_rev17w_r7_2.cu#L3172-L3174) states the null control is
"measured before the coarse scan". `victim_smid` is read back from the device
([:2641](../../src/h100_verify/h100_verify_rev17w_r7_2.cu#L2641),
[:2673](../../src/h100_verify/h100_verify_rev17w_r7_2.cu#L2673)) and is never set: the source contains no
SM pinning at all. So the floor/coarse split is what separate launches happen to produce, and its
perfect reproducibility across 56 runs reflects a deterministic scheduler for a fixed launch sequence
rather than an intended placement. Calling it "by design" would overstate it — it is undesigned and
consistent.

### P1 is CONFOUNDED, in addition to being INCONCLUSIVE

The conditional in the instruction has one limb that cannot be discharged — (c) is NOT IN DATA, so the
L2-side question stays open. But the confound does not depend on it:

**f_far is measured at the floor on SM 124; W50 is measured on SM 116.** P1 therefore correlates a
quantity from one SM against a quantity from another, and f_far is not a property of the SM whose W50 it
is supposed to predict. P1 is reported as **INCONCLUSIVE (leverage 0.0247 < 0.10) and CONFOUNDED
(placement)**, with both reasons stated. If the two SMs also turn out to be on opposite L2 sides, the
confound is worse, but it is already sufficient without that.

Two consequences follow for Phase B, both flagged there:

- **R4's normalisation** `(y − f0)/(y100 − f0)` takes f0 from SM 124 and applies it to curves measured on
  SM 116. Its pass band is still evaluated, but the quantity is cross-SM.
- **The floor is not a clean null control at the SM level**, since by (d) a stressor block shares SM 124
  with the victim there. The floor's 0.2451 mean f_far and its 0.0000 % stall rate were measured under
  that condition.

**The primary metric is unaffected.** W50 is computed from the coarse levels only, every one of which is
on SM 116 with no stressor block on it.

## 6. Metadata (§9) and the clock (T4)

Recorded, from `stdout.log`:

| field | value |
|---|---|
| device | NVIDIA H100 80GB HBM3, SM 9.0 × 132, L2 52.4 MB |
| H100 variant | SXM (the binary's own check reads "expected 1.980 GHz on H100 SXM") |
| GPU UUID | GPU-da9cbc5e-5af7-36d0-efea-fcc1da157861 |
| source SHA | 16dc746e1ddac3d3 (matches the 11-03 lock) |
| SM clock, nominal | 1.980 GHz |
| SM clock at calibration | 1977.7 MHz |
| SM clock per level | 14 `[sweep]` readings, 1977.4–1978.3 MHz |

**Not recorded anywhere in the tarball: driver version, CUDA version, ECC state, MIG state.** §9 is
partially unmet for S1; logged as deviation D5. `r7.sh go` would capture these in `pre_q.txt`.

**T4 (`[CONFIRM: is it logged?]`) — yes, SM clock is logged, but not by pmon.** `pmon.log` has no clock
column. The clock appears in `stdout.log` (`[CLK]`, `[cal]`, and a `[sweep]` line at every level), as
`clock_raw` on every CSV row with `# cal_sm_clock` in the CSV metadata, and as `sweep_hz` per point in
`points.tsv`. Within the first run the 14 level readings span 0.9 MHz, 0.046 % — far inside T4's 5 %
threshold. The across-run clock check is a Phase B item.

## 7. Assumptions made about the file formats

Every one of these was established from the data or from producer code, not assumed by convention.

1. **Victim-path hash = sha256[:8].** Verified by reproducing `89ac2cae` on a `def` run; md5 (`b4aba537`),
   sha1 (`98033c90`) and crc32 (`bb109cf5`) on the same file all differ. Corroborated by `autorun2.sh:132`.
2. **`evict_curve.csv`** has 6 leading `#` metadata lines, then a header
   `label,stressor_mb,hop,lat_cyc_raw,clock_raw,lat_cyc_adj`, then data. Latency is `lat_cyc_raw` per
   §2; `lat_cyc_adj` (clock-normalised) is deliberately unused. The level is identified by `label`
   (`floor` / `coarse_*`), with `stressor_mb` as its size.
3. **The floor level is `label == "floor"`**, stressor 1.0 MiB — one level, 4,096 rows, excluded from the
   W50 crossing by §2 and the only level Phase A touches.
4. **Hop indexing starts at 0**; `h > 0` retains 4,095 of 4,096 rows per level.
5. **F19 "block" = one level's 4,096-row `lat_cyc_raw` sequence**, hashed as sha256[:16] of the
   newline-free joined values, giving 14 blocks per file. The prereg does not define the block unit;
   this is the natural choice and is stated so it can be redone differently. A collision would mean two
   files share a whole level of measurements.
6. **`pmon.log` columns** are `Date Time gpu pid type sm mem enc dec jpg ofa command`; a process is
   foreign when its `pid` differs from the `pid=` recorded in that run's `RUN` file, and active when
   `sm > 0` or `mem > 0`, matching the frozen `rt.sh` `label()` rule.
7. **Cluster-to-local path mapping**: `/home/<user>/w50/<batch>/<run>` → `<DATA_ROOT>/<batch>/<run>`.
   All 57 resolved.
8. **`out/calibration.json` is not valid JSON** (parse error at line 19, column 35 in the run checked).
   It is not an E3 criterion and Phase A does not read it; any later script needs a tolerant parser.

## 8. Appendix: the CONTAMINATED attempt (E1)

`w1_gpu02_055_seed1` passes every E3 criterion — 57,344 rows, 14 levels, victim path `76d452bb` correct
for seed1, binary hash correct, 4,095 floor hops all retained. Its floor f_far is **exactly 0.0000**:
not one floor hop in 400–540 cycles, against 0.2361 on its own retry `_r2` and 0.2357–0.2364 across the
seed1 arm. The floor distribution is wholly displaced out of the far band. Under E1 it is excluded from
the primary analysis and reported here; its W50 goes in the Phase B appendix.

## 9. Outputs

| file | contents |
|---|---|
| `phaseA_runs.csv` | 57 rows, one per attempt, all inventory + integrity + floor fields |
| `phaseA_blocks.csv` | 798 block hashes with their file:level occurrences |
| `phaseA_report.md` | this report |
