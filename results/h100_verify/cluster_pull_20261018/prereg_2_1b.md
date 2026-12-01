---
title: Pre-registration 2.1b — Pressure Sweep (§11.4c)
date: 2026-10-17
status: FROZEN — do not modify. Changes require a dated amendment below.
supersedes: none. Dated note: prereg_2_1.md's §11.4d (three-victim linear model) was dropped
  by session decision. This file does not reopen it.
---

## SCOPE

This experiment tests whether W_interference declines linearly with applied pressure buffer size, and whether that slope is independent of victim size, at V = 4 MiB and V = 20 MiB, under synthetic finite preconditioning pressure, at pressure levels below the censoring onset.

It does not test: slope behavior at or above the censoring onset; actual L2 occupancy at measurement time (victim_warm partially evicts the pressure buffer — the pressure characterization is buffer allocation size, not measured residency); victim sizes other than 4 and 20 MiB; the ambient interference model (F_ambient and its effect on W_eff are tested separately in §10/§11.3); or whether the additive model holds when F_ambient is high (all pressure sweep runs must pass S11.3 first — if S11.3 fails at a given pressure level, that level is classified S11.3_FAIL and excluded).

The regression slope estimate is valid only over the pressure range where W_interference was directly measured. The censoring-onset test separately checks the model's zero-crossing prediction over the full pressure grid.

## EXPERIMENT

- pressure_levels_mib: [0, 5, 10, 20, 30, 40]
- victim_sizes_mib: [4, 20]
- floor_probe_mib: max(1, 0.05 × V_mib)
- null_eviction_gate: 0.05
- preconditioning: k_pressure on dedicated stream s_bg, two full passes over the buffer with
  ld.global.cs, cudaStreamSynchronize(s_bg) only, then 10 ms sleep. The pressure is finite
  preconditioning, not a persistent background kernel.
- order_per_level: pressure_preconditioning → victim_warm → S11.3_check → S11.4b
- pressure_characterization: buffer_size_mib. Not a measured occupancy.

## CLASSIFICATION (applied per level, in this order)

1. **S11.3 failed** (warm_solo p50 > 400 cyc): level excluded. Reported as S11.3_FAIL.
2. **Censored**: predicted by the additive model with no margin term:
   `pressure_mb > L2_mb − V_mb − floor_mb`
   This means the model predicts zero or less space for the victim at that pressure.
   Censored levels are excluded from the regression. Reported as upper bounds:
   W_interference ≤ floor_mb.
3. **Null failure, not censored** (null_eviction > 0.05 and not censored): instrument
   failure. Excluded and reported as ABORTED. Not imputed.
4. **Otherwise**: valid. Included in the regression.

## REGRESSION (per victim size; never pooled)

- x = pressure_buffer_mib (P), y = W_interference_mib, valid points only.
- Slope band: slope ∈ [−1.0, −0.5]. A slope of magnitude at least 0.5 confirms a real effect;
  a magnitude of at most 1.0 is consistent with the additive model.
- R² > 0.85 for each victim size.
- Minimum n = 3 valid points per victim size, or the test is reported as not evaluable.
- Secondary test: |slope_4 − slope_20| / mean(|slope_4|, |slope_20|) < 0.15.

pass_criterion: both victim sizes pass the slope band and R² test, AND the secondary test passes.

## CENSORING-ONSET TEST

For each victim size, the onset is the predicted boundary of the additive model:
`onset_predicted_mib = L2_mib − V_mib − floor_mib`.

Test: the observed onset bracket (last uncensored pressure, first censored pressure) must
contain onset_predicted_mib. Bracket resolution is set by the pressure grid, not by a
tolerance literal. If no censored level occurs, the test is reported as "no onset observed"
and does not pass.

## REPORTING (required, regardless of outcome)

- Every level's row, including excluded levels, with its reason.
- Censored levels reported as upper bounds, separately from the regression.
- The number of valid points per victim size.
- All tolerances and thresholds are the values in this file. No literal in the code may
  override them.

## REFERENCE VALUES (taken from the calibration JSON, not assumed)

- L2_mib = l2_bytes / 1048576 from the run's JSON. Expected 50 MiB on H100 (52428800 bytes).
  The value used is the one in the JSON.
- V_mib = victim_mb_override from the run's JSON.
- floor_mib = max(1, 0.05 × V_mib), computed in code from the same formula.

## AMENDMENTS

- amendment_1 (2026-10-17): regression is run separately per victim size; slope independence
  is the secondary test.
- amendment_2 (2026-10-17): the censoring rule uses the additive model with no margin term.
  The earlier draft's margin = 6.0 is removed.
- amendment_3 (2026-10-17): the expected-slope band from the earlier draft ([−0.6, −1.0]) is
  removed. The slope band is [−1.0, −0.5], registered as above.
- amendment_4 (2026-10-17): censored points are excluded from the regression and reported as
  upper bounds. The censoring-onset test is added.

## FILES

- Source: h100_verify_rev16.cu
- Analysis: analyze_2_1b.py
- Runner: run_2_1b.sh
- The 2.1 scripts (analyze_2_1.py, run_2_1.sh) are not modified.
