# GPU L2 interference on H100: a measurement record, including what failed

**Status:** working research record, not a finished result. Nothing in this directory has been
independently replicated. Several central claims are unverified or have been retracted (Section 6).
The purpose of this file is to say exactly what was tried, what broke, and what is and is not
supported by evidence, so that a reader can judge each claim without rebuilding the history.

**Provenance rule used throughout:** a number is marked as coming from (a) a file in this repository,
(b) a log or message from the operator that is not in the repository, or (c) a script output
reproduced here. Where the provenance is (b), the source is not checkable from this directory.

**Authorship note:** much of the code in `h100_verify_rev1x.cu` and the scripts was written by an AI
assistant in an iterative session with the operator. The assistant did not compile or run the H100
binaries. Compilation and runs were done by the operator on cluster nodes. Some compile logs and
runs are described below from pasted messages. Treat the code as a proposal that has been partly
exercised, not as validated instrument code.

---

## 1. Question

How much L2 capacity does a co-running workload need to evict a resident "victim" working set on an
NVIDIA H100 (sm_90), and does that threshold depend on the victim size in the way a simple additive
model predicts?

The working quantity is **W_interference**: the size of a stressor working set, in MiB, at which the
victim's measured access latency crosses an eviction threshold. The working model is additive:
`W_int ≈ L2 − V − margin`, with V the victim size and margin a PLRU uncertainty band.

Secondary questions were added over time: whether the W estimate is a point or a range, whether it
depends on the ambient load on the GPU, whether it holds for the production kernels named in the
plan (FlashInfer decode, Triton autotuned attention, cuBLAS), and whether it changes the autotuner's
ranking or the decode time-between-tokens (TBT). **Only the first question has any measurements at
all, and those are partial (Section 5).**

---

## 2. Claim status

| # | Claim | Status | Evidence in hand | What would falsify or confirm it |
|---|---|---|---|---|
| C1 | A victim array of several MiB is held warm in L2 by a warm-up pass, then measurably evicted by a stressor of a few tens of MiB | **Partially supported, single session** | Operator logs: warm p50 under 400 cyc on some runs, over 400 on others (Section 5). | Repeated warm passes across sessions with the warm-residency gate (S11.3) passing. |
| C2 | W_interference is a sharp threshold on a clean GPU | **Not established** | A binary search produced W trial results on two GPUs (5 trials each). The spread within a session was about 0.1–0.25 MiB (GPU 5: 9.57–9.80; GPU 2: 10.86–10.98). | Multiple independent sessions per device, plus the null control passing. |
| C3 | W_int ≈ L2 − V − margin (additive model) | **Not tested** | Only one V was measured in a clean state (Rev 12, 26.2 MB at V = 20, operator message, not reproduced). V = 4 and 14.1/16 runs were planned and not completed. | Pressure sweep slope and V-independence test (prereg_2_1b), not yet run. |
| C4 | The L2-hit and HBM latency references (l2_lat, hbm_lat) can be measured per run | **Implemented, partially checked** | Gated in code (S_LAT.1). One run on a shared node gave l2 = 795, hbm = 865 (operator message), which failed the 2× separation gate. | A clean-node ladder with S_LAT.1 PASS and a plausible ratio. |
| C5 | The W estimate is hardware-instance-specific (GPU 5 ≈ 9.66, GPU 2 ≈ 10.91 MiB) | **Unsupported.** The test used is pseudoreplicated. | Welch test on trial values gives p ≈ 0 (local_analysis/welch_ttest.py), but the trials come from one session per GPU. | At least 3 independent sessions per device; between-session variance compared to between-device variance. |
| C6 | ambient load changes W_eff (ambient occupancy model, S_AMB.2) | **Not built.** The spec was rejected (Section 6, F-09). | None. | Not applicable until a valid occupancy probe exists. |
| C7 | `ld.global.cg` in this kernel compiles to an L2-only load (LDG.E.CG) | **Unverified.** Asserted in old comments; now marked `[SASS: verify post-compile]`. | None in hand. A SASS check script exists (local_analysis/cuobjdump_sass.sh) and has not been run on a binary. | cuobjdump output on the Rev 16 binary. |
| C8 | The timed pointer chase covers the victim footprint | **Refuted as a framing.** The timed walk covers ~1.9 MiB of a 20 MiB array (local_analysis/footprint_check.py). The warm pass covers the whole array, which is the relevant quantity. | Script output (Section 5.4). | Not applicable; the "bug" hypothesis cannot be tested by this script (Section 6, F-12). |
| C9 | Autotuner rank inversion under co-execution (FlashInfer / Triton) | **Not run.** | None. | The planned Block 2.3 experiment. |
| C10 | Decode TBT cliff at W_interference | **Not run.** | None. | The planned Block 3 experiment. |
| C11 | Cross-architecture behaviour (A100, GA107) | **Not run** for the H100 harness. GA107 (sm_86) work from earlier revisions is not recorded here. | None. | Not planned in this record. |

---

## 3. Hardware and environments

- **H100 (sm_90)**: cluster nodes. Operator runs on `gpu01` (nvcc, CUDA 12.8 per the `nvcc -v`
  output in the operator log), `gpu02` (GPU 6 used for the clean runs), `gpu02`/`gpu3` for shared-node
  runs, `gpu5` and `gpu2` for the W trials in Section 5.
- **Shared nodes**: several runs were on nodes with other workloads. The clearest case is `gpu3`,
  whose ladder produced a latency ratio of about 1.09 (795 vs 865 cycles), and whose warm victim
  stayed above the 400-cycle residency gate. Shared-node data are recorded here but are not used as
  primary evidence.
- **Local, not an H100**: an RTX 3050 Laptop GPU (sm_86, GA107). Used only for analysis scripts.
  Triton and vLLM are not installed here.
- **Toolchain notes**: `-DNO_GREEN` is used for the standard build because the green-context API
  is not available on every node. Without it, the Rev 14 build failed (Section 6, F-14).

---

## 4. Method (Rev 16 design)

The harness (`h100_verify_rev16.cu`, ~2970 lines) runs a sequence of sections:

1. **Topology** (§1): reads L2 size and SM count at runtime. L2 is taken from `cudaDeviceProp.l2CacheSize`.
   The JSON key `l2_bytes` is the reference; the prereg uses it, not a literal.
2. **Warm and clock** (§2b): clock calibration, L2 flush by streaming 2× L2 (`k_flush`) followed by
   `cudaCtxResetPersistingL2Cache`.
3. **DCE probe** (F1): single-thread chase; flags a warning if the median cycles per hop is below 50.
4. **Ladder** (§3): chase over 1–60 MB after a flush and a warm pass. Sets `l2_lat` from the 1 MB
   point (`g_topo.l2_lat`) and `hbm_lat` from a separate cold chase over 2× L2
   (`measure_hbm_latency`). Skipped with `--no-ladder`, in which case both values come from `--cal-input`.
5. **Ambient probe** (§3b): 200 fused warm-then-chase trials, clustered with k-means into an "L2"
   and an "HBM" group. Its medians are a fallback reference for `S_LAT.1` only (Section 6, F-07).
6. **Partition probe** (§4): 4096 per-hop samples on a warm array, split with k-means.
7. **Bandwidth, occupancy, dispatch, green contexts** (§5–§9): diagnostics; green contexts are
   compiled out in the standard build.
8. **rho_confirm** (§10): solo vs concurrent chases; a warm residency gate (S11.3) with up to
   three retries at 500, 1000 and 2000 ms; warm-solo and warm-concurrent arms; a stressor-size
   sweep (S11.4); the W_interference search (S11.4b); the S11.5 green-context arm; the S12
   persisting-L2 arm.
9. **Pressure sweep** (§11.4c, only with `--pressure-sweep`): for each pressure level, a finite
   `ld.global.cs` preconditioning pass, then warm and S11.3, then the search. Levels are recorded
   and classified (S11.3_FAIL, CENSORED, ABORTED, VALID). Analysis is in `analyze_2_1b.py`.
10. **Elvinger copy stressor** (§13): a copy-kernel stressor for the Figure 3 comparison, and a
    persistence-mechanism arm with a null control. Neither has been run to completion by the operator
    in a form recorded here.

**The eviction criterion (S11.4b):** a hop counts as evicted if its latency is above
`(l2_lat + hbm_lat)/2`, measured per run. The "evicted" fraction is `eviction_rate`. The bracket
and bisection use `eviction_rate ≥ 0.10` as the boundary. Five independent bisections give a range
`[W_low, W_high]`. The range is reported as the uncertainty band, not as a point estimate.

**The null control:** since Rev 16, a probe at the floor size `max(1 MiB, 0.05·V)`. Before Rev 16
the null was the 0.1×L2 coarse point (Section 6, F-05).

---

## 5. Results so far

Everything below is either from a file in this directory, from a script output reproduced here, or
from an operator message (marked **[msg]**). Operator logs are not in this directory.

### 5.1 Operator runs

- **[msg] gpu02, GPU 6, clean run, S11.4b before the floor probe (Rev 13–15):** null control at 5 MiB stressor gave
  eviction_rate = 0.201, above the 0.10 threshold. The binary search aborted. This is the reason the
  null probe was moved to the floor size (Section 6, F-05).
- **[msg] gpu3 (shared):** l2_lat = 795, hbm_lat = 865, S_LAT.1 WARN (ratio 1.09). Warm solo
  870–878 cycles, so S11.3 FAIL and S11.4b never ran.
- **[msg] ambient probe on gpu3:** V = 16 MiB: ambient L2 cluster 308 cycles, HBM cluster 718 cycles
  (ratio 2.33). V = 4 MiB: L2 cluster 291 cycles from only 3 samples (ambient_l2_hit_fraction 1.5%),
  HBM cluster 292 (not a usable separation).
- **[msg] W trials, two GPUs, S11.4b, 5 trials each:**
  - GPU 5: 9.57, 9.57, 9.80, 9.57, 9.80 MiB
  - GPU 2: 10.86, 10.98, 10.86, 10.86, 10.98 MiB
- **[msg] Rev 12 (one clean run at V = 20 MiB):** W ≈ 26.2 MB, cited as "confirmed". I have not
  seen this log and cannot reproduce it. The unit (MB vs MiB) is not stated.
- **[msg] Rev 14 build on gpu01:** failed with three `g_green is undefined` errors under
  `-DNO_GREEN`. Fixed by a null stub (Section 6, F-14). Rev 15 compiled on gpu02 (per the operator).

### 5.2 Welch test (local_analysis/welch_ttest.py, output reproduced)

```
GPU 5: n=5  mean=9.6620 MiB  std(ddof=1)=0.1260  95% CI for mean=[9.5056, 9.8184]
GPU 2: n=5  mean=10.9080 MiB  std(ddof=1)=0.0657  95% CI for mean=[10.8264, 10.9896]
Welch t-test: t = -19.6081   p = 0.0000
Gap (GPU2 - GPU5) of means: 1.246 MiB
```

**Interpretation, and why it is not evidence of hardware dependence:** the five values per GPU are
bisection trials inside one session. Their spread measures repeatability within a session. The
between-GPU gap is one comparison of two sessions, which gives no estimate of between-session
variance. A very small p-value here reflects how tightly the trials cluster, not how much the
devices differ. This is pseudoreplication. The script prints the caveat, and the verdict line it was
given by the spec is retained but must not be read alone.

### 5.3 Pre-flight and static checks

- `preflight/pre_flight.sh` and `h100_verify/preflight.sh` were written and syntax-checked. The
  H100 runs of these were not reported back to me. Their outputs are not in this directory.
- `ptxas -v` spill check: the grep-based check in the earlier spec could not match spill lines to
  their kernels (Section 6, F-13). The replacement awk check exists but its output is not recorded.

### 5.4 Footprint check (local_analysis/footprint_check.py, output reproduced)

```
--- victim_mb = 20.0  (n = 5242880 elements, 163840 sectors = 20.00 MiB array)
Total hops walked:                 16384
Unique indices visited:            16384
Unique 128-byte sectors touched:   15626
Effective footprint (timed walk):  1.907 MiB
Max possible for 16384 hops:          2.000 MiB (= hops x 128 B)
Fraction of array sectors walked:  9.5374%
BUG CONFIRMED: footprint ~1.9 MB, not 20.0 MB. Rev17 required.
NOTE: the verdict is fixed by construction ... It cannot discriminate.
```

The 20.5 MiB run gives the same result (1.907 MiB). The verdict line is generated by the spec's rule
and is **not a finding**: the maximum footprint of 16384 hops is 2.0 MiB, below the 3.0 MiB
threshold, so the verdict is fixed whatever the hardware does. It also measures the wrong quantity
(Section 6, F-12). The file is kept so that the reasoning is recorded.

### 5.5 Not produced

- No ladder JSON with S_LAT.1 PASS on a clean node is in hand.
- No binary search on a passing latency reference is in hand.
- No pressure sweep, no three-victim analysis, no SASS dump, no NCU counters, no autotuner runs,
  no TBT runs.

---

## 6. Failures, dead ends and retractions

These are listed in roughly the order they happened. Each entry records what was believed, what
happened, and the current status.

**F-01 · p50 as the binary-search criterion (Rev 8–12).** Early searches used whether the victim's
p50 latency crossed a midpoint threshold. The argument was that p50 is bimodal near the cliff and
non-monotone in stressor size. *Status:* replaced in Rev 13 by an eviction-rate criterion. The
bimodality argument is a reasoned claim from the code comments; it was not measured directly in
isolation.

**F-02 · k-means eviction classification (Rev 12, rejected).** K-means on a clean L2-only run
reportedly splits L2 noise into two near clusters, which would report about 50% eviction. *Status:*
rejected. The claim is from comments, and the k-means result was not reproduced in this record.

**F-03 · `hbm_lat = warm_coex.p50` (Rev 12, retracted).** The HBM reference was the output of the
concurrent measurement it was meant to classify. The threshold therefore depended on the result.
*Status:* retracted in Rev 9.

**F-04 · Literal latency references 291/691 (Rev 9–13, retracted).** The literals came from Rev 12
runs on one GPU at one thermal state. Their provenance is a cited Rev 12 note that I have not
checked. The values were moved to per-run measurement in Rev 14 (`l2_lat` from the ladder,
`hbm_lat` from a 2× L2 cold chase). *Status:* the literals are gone from measurement code, but the
Rev 12 values remain in comments. Those comments are historical and should not be read as settings.

**F-05 · Null control at 0.1×L2 (Rev 12–15, replaced).** On gpu02 GPU 6, the null probe at 5 MiB
gave eviction_rate 0.201, above the 0.10 threshold, so the binary search could not start. Moving the
null to a floor probe of `max(1 MiB, 0.05·V)` was a response to this failure, made after the
failure was seen. The floor rule was then written into a pre-registration, but the pre-registration
was written after the failure, so it does not remove the forking-path concern. *Status:* the change
is registered in `prereg_2_1b.md`. Rev 15 and Rev 16 null values are not comparable.

**F-06 · Ambient and l2 values on a shared node (Rev 15, partly rejected).** On a shared node, the
ladder's 1 MiB point gave 795 cycles, far above the L2-hit values seen on clean runs, so the ladder was
not measuring L2 hits there. The warm victim then failed S11.3 (870–878 cycles), and the binary search
never ran. These are two different gates: the ladder reference (S_LAT.1) and the warm residency
gate (S11.3). Both failed on the same node. The Rev 15 fallback promotes ambient clusters to the
latency reference when they show ≥2× separation and at least 10% L2 hits. Both thresholds are
heuristics. The ambient clusters are k-means outputs, and k-means always splits a distribution in
two, so the separation test does not show that the two clusters are real modes (Section 7, D-03).
*Status:* the fallback is gated and flagged in the JSON (`latency_ref_from_ambient`). Its results
must be reported with that flag.

**F-07 · Ambient probe measures victim survival, not occupancy.** The ambient probe warms the
victim and then chases it. Its L2-hit fraction is therefore the fraction of the victim still resident
after the ambient load, not the fraction of L2 that ambient work occupies. This was noticed while
specifying the ambient occupancy model. *Status:* the name "ambient L2 occupancy fraction" in the
spec is not what the probe measures. The probe is kept as a latency-reference fallback. It is not an
occupancy measure.

**F-08 · Rev 15 ambient fallback ordering (Rev 15).** The first version of the fallback was placed
after the S11.4b call in the file, which made it unable to feed S11.4b. The ambient call was moved
earlier. *Status:* fixed.

**F-09 · The S_AMB.2 ambient occupancy model (rejected as specified).** The proposed model used a
cold, unwarmed chase on a fresh array to measure ambient occupancy. On a cold array every first
touch is a miss, so the measured fraction is zero on every GPU, and the model reduces to a constant.
It would have passed or failed on that constant. *Status:* not built. The design needs a
warm-then-chase probe on a separate array, a decision not yet taken, and a pre-registration.

**F-10 · Proposed `ld.global.lu` fix for warm residency (rejected).** A proposed fix for an
L1-caching warm load was to use `ld.global.lu`. The description of that operator does not match
what was claimed for it, and `k_warm` uses `ld.global.ca`, which does cache in L2. *Status:* not
applied. The SASS check (C7) is the test that would decide whether any change is needed.

**F-11 · The warm-retry selection (Rev 15).** Retries until the warm p50 passes 400 cycles select the
first passing value. The reported warm baseline is therefore a selected value. The first attempt and
each retry are written to the JSON so that the selection can be seen. *Status:* the selection is
real and is documented, not removed.

**F-12 · The "footprint bug" hypothesis (Rev 16 proposal, not supported).** The proposal was that the
timed chase walks only a small part of the victim, so the warm measurement is wrong. The timed walk
does cover about 1.9 MiB of a 20 MiB array (Section 5.4). But the warm pass covers the whole array, and
residency depends on the array size, not the walk. The walk coverage is therefore not the quantity
that decides whether the victim is warm. The verdict rule in the spec cannot discriminate because
the maximum possible footprint is below its threshold. *Status:* the hypothesis is not supported by
the reasoning above. The script is kept as a record of the check.

**F-13 · ptxas spill check (Rev 14 spec, replaced).** The spec's check grepped for kernel names and
"spill" on the same line. `ptxas -v` prints spill counts on lines after the kernel name, so the
check could never fail. I believe this is how `ptxas -v` lays out its output, but I have not checked it against a log. A replacement awk check tracks the current kernel. *Status:* the replacement
is in `h100_verify/preflight.sh`. Its output has not been recorded.

**F-14 · Green contexts under `-DNO_GREEN` (Rev 14).** Under `-DNO_GREEN`, three call sites referenced
an undeclared `g_green`. The operator's compile on gpu01 failed with those three errors. A null stub
with the same fields fixes this, and the stub is gated by `g_green_ok`. *Status:* fixed by a stub;
the stub was lost once from the local file and restored. The restored file is the one the operator
should compile.

**F-15 · Pressure sweep as a persistent background kernel (Rev 16 design, rejected).** A persistent
`k_pressure` on another stream would deadlock with `cudaDeviceSynchronize` calls in `l2_flush`. The
design is now finite preconditioning with stream-only synchronisation. *Status:* replaced. The
sweep has not been run.

**F-16 · Pressure sweep regression: bug and design issues (Rev 16 spec).** The spec's regression
loop had a brace bug that paired `y` values with the wrong `x` values. Its null-failure rule imputed
the floor as W for censored points, which would have made the slope test partly circular. Its
`analyze_2_1.py` read keys the harness does not write, used a wrong L2 default (54939648 bytes,
52.4 MiB, rather than 50 MiB), and passed a flag that does not exist. *Status:* corrected. The
censored points are excluded and reported separately (the decision of prereg_2_1b). The scripts
for 2.1b are `analyze_2_1b.py` and `run_2_1b.sh`; the 2.1 scripts were left unchanged.

**F-17 · Victim-size sets conflict across pre-registrations.** `prereg_2_1.md` plans V = 4, 14.1, 16
MiB. `prereg_2_1b.md` uses V = 4 and 20 MiB. The 2.1 design was dropped for §11.4d (the three-victim
linear model), and the 2.1b file records that it does not reopen it. *Status:* the 14.1 and 16 MiB
runs have not been made.

**F-18 · Prereg text that cannot pass as written.** An early `prereg_2_1b` draft had an expected
slope band of [−0.6, −1.0] and a pass band of [−1.25, −0.75]. Those cannot both hold. The draft was
revised before freezing, and the pass band was set to [−1.0, −0.5] with the reason given in the
file. *Status:* the frozen file has a scope statement, the revised bands, and one known inaccuracy:
the scope text says the ambient model is tested in §10/§11.3, which is not true (F-09).

**F-19 · Revision headers.** Most revision files (`rev08`, `rev10`, `rev10_gatefix`, `rev11`,
`rev12_extended`) have the header `Rev 8`. They are not Rev 8. The header is not a reliable version
label. The filename is the version. *Status:* not corrected in those files, to avoid editing
historical sources.

**F-20 · Dispatch script for remote GPUs (not built).** The proposed `run_remote_dispatch.sh` had
several bugs: `JOB_ID=$?` took the exit status of `qsub`, not a job ID; `$PBS_O_WORKDIR` expanded on
the wrong shell; `tail -f` never exits; free memory was used as the exclusivity test. The
cluster's PBS settings (queue name, resource key, node attribute names, shared home directory) were
not available. *Status:* not built. The proposed fixes depend on those settings.

**F-21 · The copy of the search logic.** Rev 16 has two copies of the S11.4b search: the inline
block in `rho_confirm()` and `run_binary_search()`. They are kept in sync by hand. *Status:* a
known duplication. Consolidation was proposed and not done, because it changes the baseline path and
needs a check against Rev 15 output.

**F-22 · Units.** The harness mixes MB and MiB in comments and some printf output. The L2 size is
52428800 bytes = 50 MiB. Several comments say "52.4 MB", which is the decimal figure for the same
capacity. The W values in the logs are in MiB (stressor size in MiB). Earlier notes mixed MB and MiB
(for example "26.2 MB" in Section 5.1). *Status:* the analysis code uses MiB and reads L2 from the
JSON; older comments are not corrected.

---

## 7. Known defects and open issues (code and scripts)

- **D-01 · Unused code.** `wait_started()`, `upload_u32()`, `k_smid_map`, `Topo::below_elems`,
  and the `predicted_delta` stub in `model()` are defined but never used. `IterRec::start_ns` and
  `stop_ns` are written and not read. The `emit_gate = true` branch of `run_warm()` is unused now.
  *Status:* identified, not removed.
- **D-02 · Duplicated helpers.** The partition probe exists twice (`partition_probe()` and the
  inline copy in `rho_confirm()`). The bandwidth kernel is launched in two places (`bandwidth()` and
  `bw_sample_gbps()`). `run_conc()` and `run_warm_conc()` are two versions of the same concurrent run.
- **D-03 · k-means as a regime classifier.** K-means with k = 2 is used for the ambient
  "L2" and "HBM" clusters and for the partition probe. It always returns two clusters, so a
  separation test on its output does not establish two real modes. The partition probe has a
  degenerate-cluster guard; the ambient fallback has only a hit-fraction guard.
- **D-04 · S_LAT.1 fallback logic.** The fallback can promote a reference that the ladder rejected.
  It is flagged in the JSON, but the S11.4b threshold does not know which reference it used except
  through the flag.
- **D-05 · Retry selection.** See F-11. Selection is not removed, only recorded.
- **D-06 · Warm residency gate at 400 cycles.** A literal. The retry loop uses 500, 1000 and 2000 ms
  waits, also literals. The gate was chosen between an L2 value of about 265 and a DRAM value of about
  695 cycles, both from comments, not measured in this record.
- **D-07 · Single-thread chase timing.** The chase uses `clock64()` per hop and `globaltimer` per
  round. The clock-to-time conversion for the W search does not use the clock rate for the eviction
  criterion, since that criterion compares cycles to cycles. This is not a bug, but the two timers are
  not cross-checked.
- **D-08 · No SASS verification yet.** C7 is unverified. Any claim about LDG variants in the paper
  waits on the SASS check.
- **D-09 · The stressor is sized to 2× L2.** The S12 arm and the Elvinger arm size the stressor to
  the victim or to fractions of L2. The reasons are in the comments. Stressor size is a free choice,
  and the sweep results depend on it.
- **D-10 · `-DNO_GREEN` is not the default.** The standard build used in the runs is
  `-DNO_GREEN`. The S11.5 disjoint-SM arm and the Elvinger arm are therefore skipped in those runs.
  Results from the green-context arms have never been obtained in this record.

---

## 8. Remaining literals (inventory)

These are not derived from measurement in the code. Each should be either registered in a
pre-registration or derived, before the paper relies on it.

| Literal | Where | Used for | Derivation |
|---|---|---|---|
| 0.10 | S11.4b, measure_eviction_rate callers, run_binary_search | eviction threshold | Reasoned from noise claims; not measured |
| 0.05 | pressure_sweep null gate, floor fraction | null gate; floor = 0.05·V | Pre-registered in prereg_2_1b |
| 400 cycles | run_warm, S11.3, S_FUSED.1, S12_EXT.baseline | warm residency gate | From comments; not measured here |
| 50 cycles | dce_probe_check | DCE warning | Reasoned |
| 1.3, 1.5, 1.10 | ladder S3.1–S3.3 | plateau and cliff criteria | Reasoned |
| 50 cycles, 3 % , 15 cycles | S11.2, S11.0, S11.6 | verdict thresholds | Reasoned |
| 0.375 | S11.4b range gate | gate = 3/8 of bracket | Chosen (F-22 comment explains); diagnostic only |
| 5 trials, 6 bisection steps | S11.4b, run_binary_search | search design | Chosen; trade-off stated in comments |
| 2048 rounds, 4096 hops | rho_confirm, ladder, partition | sample sizes | Chosen |
| 1 MiB, 10 ms | floor minimum, pressure settle | sweep design | Chosen; pre-registered |
| 0.25, 0.5, 0.75, 1.0, 1.5, 2.0 × L2 | sweep fractions | coarse grid | Chosen |

---

## 9. Pre-registrations

- **`prereg_2_1.md`**: the original three-victim design (V = 4, 14.1, 16 MiB). The §11.4d linear
  model was dropped by session decision. Not run.
- **`prereg_2_1b.md`**: FROZEN. Pressure sweep §11.4c, V = 4 and 20 MiB, slope band [−1.0, −0.5],
  R² > 0.85, 15 % slope-independence test, censoring-onset test, censored points excluded from the
  regression. Its scope statement is the operator's text. It contains one known inaccuracy (F-09,
  F-18). Not run.

What these pre-registrations do and do not establish: they fix the tests in advance, which limits
post-hoc choice. They do not show the tests are the right ones. Two of their choices were made after
a failure was seen (F-05 floor probe, F-16 censoring rule), and the file records the dates.

---

## 10. Local analysis (`local_analysis/`)

| File | Purpose | Run here | Caveat |
|---|---|---|---|
| `footprint_check.py` | Walks the chase on CPU and reports the timed walk's sector coverage | Yes (Section 5.4) | Verdict is fixed by construction; cannot falsify. Uses Python RNG, not C rand(). |
| `welch_ttest.py` | Welch t-test on per-trial W values | Yes (Section 5.2) | Pseudoreplicated within sessions; does not show hardware dependence. |
| `cuobjdump_sass.sh` | Counts LDG variants in the k_victim body | Syntax only; cuobjdump not installed here | Needs the compiled Rev 16 binary from the cluster. |

---

## 11. Reproduction

Build (cluster, sm_90):
```
nvcc -O2 -arch=sm_90 -lcuda -std=c++17 -DNO_GREEN h100_verify_rev16.cu -o h100_verify_rev16 -Xptxas -v 2> ptxas16.log
```

Static checks:
```
bash preflight.sh 2>&1 | tee preflight_results.txt
bash local_analysis/cuobjdump_sass.sh ./h100_verify_rev16    # needs CUDA toolkit
python local_analysis/footprint_check.py
python local_analysis/welch_ttest.py
```

Ladder (exclusive node, produces `calibration.json` with `l2_lat_cyc`, `hbm_lat_cyc`):
```
./h100_verify_rev16 2>&1 | tee run_ladder.log
```

Pressure sweep (after a passing ladder):
```
LADDER_JSON=calibration.json bash run_2_1b.sh 2>&1 | tee run_2_1b_log.txt
```

Do not interpret a run with `latency_ref_from_ambient: true` as a ladder result.

---

## 12. What would change the conclusions

- A clean-node ladder with S_LAT.1 PASS and a plausible hbm/l2 ratio. Without it, every W value is
  of uncertain meaning.
- At least three independent sessions per device, each with a passing null control and a passing
  residency gate. Only then can between-device differences be estimated. The current two-GPU
  comparison cannot.
- The SASS check for the LDG variant in k_victim. If it is LDG.E.STRONG.GPU rather than LDG.E.CG,
  the L2-only assumption is wrong and the W numbers need reinterpretation.
- The pressure sweep: if the slope is near −1 with V-independence, the additive model gains support.
  If the slope is flat, W is not the additive quantity and the paper's central framing changes.
- An occupancy probe that does not share its confounds with the victim measurement. Without one, the
  ambient model cannot be tested at all.

---

## 13. Not done (planned, with reasons)

- **Block 0 [0.3]**, FlashInfer proxy validation: needs FlashInfer; not installed here.
- **Block 1 [1.1]**, NCU falsification: needs an NCU run on the cluster. Not run.
- **Block 1 [1.2]**, SASS of the warm and chase kernels: covered by `cuobjdump_sass.sh`; not run.
- **Block 2 [2.1]–[2.2]**: the 4 and 20 MiB sweep is pre-registered and the scripts exist. Not run.
- **Block 2 [2.3]**, autotuner reversal: needs Triton and the production shapes. Not run. A proposed
  working-set formula in the spec was wrong (it multiplied score-tile sizes) and was corrected in
  `production_protocol.md`.
- **Block 3**, TBT: needs vLLM. A proposed stressor (prefill) confounds batch composition with
  cache effects; the protocol in `production_protocol.md` addresses this but was not run.
- **Block 5**, cross-architecture: not planned in this record.
- **Remote dispatch** (F-20): not built.
- **Ambient occupancy model** (F-09): not built.

---

## 14. File inventory

Repository root (`interference/formal/h100_verify/`):

- `h100_verify_rev08.cu` … `h100_verify_rev16.cu`: harness revisions. Filenames are the version.
  Headers in several files are wrong (F-19).
- `preflight.sh`: static build and SASS checks for Rev 16.
- `analyze_2_1.py`, `run_2_1.sh`: the original 2.1 scripts. Not modified after the 2.1b work.
- `analyze_2_1b.py`, `run_2_1b.sh`: the pressure-sweep analysis and runner.
- `prereg_2_1.md`, `prereg_2_1b.md`: pre-registrations (Section 9).
- `production_protocol.md`: protocols for the autotuner and TBT blocks. Not run.
- `sass_check.sh`: an earlier SASS check script (superseded by `local_analysis/cuobjdump_sass.sh`).
- `local_analysis/`: `footprint_check.py`, `welch_ttest.py`, `cuobjdump_sass.sh`.

Other directories: `preflight/pre_flight.sh` (environment checks, with a WS_KB change from GA107
values to H100 values; the stressor duration test it contains is labelled "TEST-7" in the script and
"ENV-5" in the spec).

Not in this directory: operator logs, `calibration.json` files, cluster outputs, the `archive_old/`
tree, the `debug_sessions/` tree (only referenced, not read in this record).

---

## 15. External sources cited in code comments (not verified here)

These are cited in comments, and I have not checked them:

- arXiv 2501.12084 (partition methodology; cited for 1-D k-means of per-hop latencies).
- Elvinger et al., `eth-easl/gpu-util-interference` (copy-kernel stressor, cited for Figure 3).
- H800 near/far partition latencies (cited as ~258 and ~414 cycles).
- NVIDIA DevForum #281839 (allocation scrubbing spikes).
- Triton `python/triton/testing.py` L2 flush behaviour (cited in the spec; not read here).

If any of these is relied on in the paper, its content should be read and quoted directly.
