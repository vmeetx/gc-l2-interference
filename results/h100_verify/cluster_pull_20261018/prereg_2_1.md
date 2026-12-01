# Pre-registration: [2.1] Three-victim W_interference

Date written: 2026-10-17. Written before any [2.1] data exists. Do not edit the predictions after the runs; if the design changes, write a new dated file.

## Units
- All sizes in MiB (1 MiB = 1048576 bytes). The harness reports stressor sizes in MiB.
- L2 = `l2_bytes` / 1048576 from the calibration JSON. On H100 this is expected to be 50 MiB (52428800 bytes). The prediction uses the value read from the JSON, not an assumed constant.
- W_mid = (W_low + W_high) / 2, where W_low and W_high are `w_interference_low_mb` and `w_interference_high_mb` from each run's JSON.
- margin(V) = L2 − V − W_mid.

## Gates (a run that fails a gate is excluded and reported, not repaired)
- **G0, exclusive GPU.** `nvidia-smi --query-compute-apps=pid` lists no processes at run start. The cluster script enforces this.
- **G1, latency reference separates.** From the ladder run's JSON: `hbm_lat_cyc / l2_lat_cyc >= 2.0` and `latency_ref_from_ambient` is false. The expected values (about 291 / 718 cyc) are not targets; only the ratio is a gate.
- **G2, S11.4b completed.** Each [2.1] JSON has `complete: true` and contains `w_interference_low_mb`, `w_interference_high_mb`, and `victim_mb_override`. If any key is missing, that victim has no W value and the analysis stops.

## Predictions (stated before the runs)
Victims: V ∈ {4.0, 14.1, 16.0} MiB.

**H1 (slope).** Regress W_mid on V across the three points. Prediction: slope = −1.
- **Confirmed** if |slope + 1| ≤ 0.05.
- **Not confirmed** otherwise. Report the slope, intercept, R², and the standard error with its 95% t-interval (df = 1, t = 12.71). State that a 3-point fit has one residual degree of freedom and cannot falsify H1 strongly.

**H2 (constant margin).** Under W_int = L2 − V − margin with constant margin, margin(V) is the same for all V.
- **Confirmed** if max(margin) − min(margin) ≤ max over V of (W_high − W_low). That is, the spread in margin is within the binary-search uncertainty band.
- **Not confirmed** otherwise. Report margin(V) as a function of V, and state the candidate mechanism (partition non-uniformity, access-pattern interaction, or PLRU way-count effect). These are hypotheses to test, not conclusions.

H1 and H2 are both reported. H2 is the stronger test because it does not depend on the regression.

## Step 5 (uncertainty scaling, descriptive)
Report (W_high − W_low) for each V. Descriptive only, with no pre-registered threshold. If the band grows with V, report it as a limitation on threshold precision for larger KV caches.

## Limitations stated in advance
- n = 3 victims. Any slope has one residual degree of freedom.
- The victim sizes come from the prompt's production table, not from a calibrated sweep. Their implied L2-residency fraction is not independently verified.
- The coarse sweep grid is in fractions of L2 (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0). The bisection bracket can only be as wide as the coarse grid allows. If a predicted W falls outside the coarse bracket, S11.4b will report WARN and no W value for that run.
