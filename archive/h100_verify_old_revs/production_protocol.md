# Production protocols: Triton autotuner reversal ([2.3]) and TBT threshold ([3.x])

Written 2026-10-17, before any data exists for these experiments. Dependencies: both require the
[2.1] W_interference result. Neither can run until [2.1] passes its gates (prereg_2_1.md).

---

## Part A: Triton autotuner reversal ([2.3])

### A0. Corrections to the spec (stated before running)

1. **The working-set formula is wrong as written.** The spec gives
   `WS = BLOCK_M × BLOCK_N × head_dim × dtype_bytes × num_stages × 2`.
   `BLOCK_M × BLOCK_N` is the attention score tile. It is not a resident buffer, so multiplying
   by it does not describe L2 pressure. The buffers that stay live per CTA are:
   - Q tile, loaded once: `BLOCK_M × D × bytes`
   - K and V tiles, one pair per pipeline stage: `2 × BLOCK_N × D × bytes × num_stages`

   So `WS = BLOCK_M·D·bytes + 2·BLOCK_N·D·bytes·num_stages`.
   This is a per-CTA estimate. It is an upper bound on what a CTA keeps hot, not a measurement.
   The NCU counter in A3 is the measurement; the formula is only a prediction to compare against it.

2. **Decode attention has one query per sequence.** Autotuning `BLOCK_M` over production decode
   shapes is largely degenerate. Record the BLOCK_M values the autotuner actually selects. Do not
   assume the top-5 configs span a useful range.

3. **Verify the Triton kernel and its flush behavior before using them.**
   - `triton.ops.flash_attention` does not exist in current Triton. Use the fused-attention tutorial
     from the installed Triton release (`python/tutorials/06-fused-attention.py`). Record the exact
     Triton version.
   - The claim that `do_bench()` flushes L2 must be checked in the installed source
     (`grep -n "cache" triton/testing.py`), not assumed. Record the flush buffer size and the line.
     If there is no flush, the isolation ranking is not a cold-cache ranking and Step 5's inversion
     claim needs a different baseline.

4. **Verify the NCU metric name before use:** `ncu --query-metrics | grep -i "lts__t_tag"`.
   Use the exact name the installed NCU reports.

5. **Gate:** Steps 2–5 need `w_interference_low_mb` and `w_interference_high_mb` from a passing
   [2.1] run. The 1.5× stressor size is computed from the measured W_mid, not from the
   predicted 26 MiB.

### A1. Isolation ranking (Steps 1–2)
- Build the production shape from the model table in [P.2].
- Run the autotuner in isolation. Record for each config: BLOCK_M, BLOCK_N, num_warps, num_stages,
  and the do_bench median.
- Keep the top 5 by median. Record the analytical WS from A0.1 for each.

### A2. NCU L2 pressure in isolation (Step 3)
- For each of the 5 configs, record `lts__t_tag_requests` (verified name) in isolation.
- Report the measured value next to the analytical WS. The two may disagree. Report both.

### A3. Concurrent latency (Steps 4–5)
- Stressor: a cuBLAS GEMM (Step 7), sized so its working set is 1.5 × W_mid MiB. Pointer-chase is
  calibration only, not the reported result.
- Run each config concurrently with the stressor. Time with CUDA events on the kernel's stream.
  Do not use `do_bench` for the concurrent number.
- Record `concurrent_latency / solo_latency` for each config, where solo is measured under the same
  event timing, not taken from `do_bench`.

### A4. Interpretation (pre-registered)
- **Inversion confirmed** if the isolation-rank-1 config is not rank 1 under concurrency. Report:
  - the rank drop of the isolation-rank-1 config,
  - the rank gain of the concurrent-rank-1 config,
  - the L2 WS difference between the two, using the measured NCU value, and
  - the implied constraint `WS ≤ W_mid − V − margin` for the operator.
- **No inversion**: report the range of concurrent/solo ratios. If all configs slow down by similar
  factors, tile size is not the variable for this stressor. The paper's claim for this shape then
  changes: the cost is bandwidth, not L2 eviction. Say so.
- Noise: run each config at least 3 times. Report the spread of the concurrent/solo ratio. An
  inversion smaller than that spread is not an inversion.

---

## Part B: TBT protocol ([3.1]–[3.3])

### B0. Corrections to the spec (stated before running)

1. **TBT definition.** "Submission of step N to submission of step N+1" measures the CPU scheduling
   loop as well as the GPU work. Decide before running whether TBT is:
   - (a) engine step wall time, measured with `time.perf_counter()` around the engine step call
     with a device synchronize, or
   - (b) GPU time, measured with CUDA events.
   Pre-register (a) as primary; report (b) as a cross-check. Do not mix them.

2. **vLLM has no stable per-step timing hook.** Wrap the engine's step method in the harness and
   time it there, rather than relying on an internal hook whose name may change between versions.
   Record the vLLM version.

3. **A prefill stream is not a concurrent kernel.** In vLLM, prefill and decode tokens share a
   scheduler step (chunked prefill), or alternate between steps. Either way, the prefill work
   changes the decode batch composition, which changes TBT even with no L2 effect. Measured TBT
   changes would therefore mix batch-size effects with L2 eviction. Required control: run the same
   token count as decode-only batching with no prefill, and attribute only the excess to L2.

4. **The intensity axis is undefined for a prefill stream.** "0.8× / 1.2× W_interference" cannot be
   set directly on a prefill request stream. Intensity must be measured, not assumed:
   - Vary the prefill token count per step.
   - Measure the resulting L2 footprint with NCU (`lts__t_tag_requests`) or a probe, per token count.
   - Bin the runs by measured footprint relative to W_mid. The 0.8× and 1.2× labels then refer to
     measured footprints, not requested ones.

5. **The 1.05 threshold needs a noise floor.** Before the stressor runs, measure baseline TBT in
   at least three independent sessions. Pre-register the threshold as max(1.05, noise band). A
   ratio inside the baseline spread is not a cliff.

6. **Pointer-chase inside the decode step (Step 5) changes the thing measured.**
   - vLLM captures the forward pass in CUDA graphs. Inserting a probe between attention and the
     output projection requires eager mode, so the baseline and all stressor runs must also be eager.
     Otherwise the comparison mixes execution modes.
   - The probe itself adds L2 traffic. Measure the probe alone on a decode step with no stressor,
     and report that as its perturbation. Report the residual as the difference beyond that
     perturbation.

### B1. Protocol
- Warmup: discard steps 0–9. Measure steps 10–50 (41 steps). Record all step times, not just the
  mean.
- Three conditions, each run in at least 3 sessions:
  - baseline, decode only, no prefill
  - matched-token control: same token count, no prefill
  - stressor at each measured footprint bin (below and above W_mid)
- Report TBT_stressor / TBT_baseline per bin, with the per-session spread.

### B2. Interpretation (pre-registered)
- **Threshold confirmed** if the above-threshold bin exceeds the baseline noise band and the
  below-threshold bin does not, and the matched-token control accounts for none of the excess.
- **Residual** (Step 5): report it only if TBT does not recover below threshold after the
  matched-token control. Report the measured residual with its perturbation control, not an
  estimate.

---

## Commands for the cluster (after [2.1] passes)

```
# Triton version and flush behavior (A0.3)
python -c "import triton; print(triton.__version__)"
grep -n "cache" $(python -c "import triton.testing as t; print(t.__file__)")

# NCU metric name (A0.4)
ncu --query-metrics | grep -i "lts__t_tag"

# vLLM version (B0.2)
python -c "import vllm; print(vllm.__version__)"
```
