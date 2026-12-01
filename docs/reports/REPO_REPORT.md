# REPO_REPORT — audit of the GPU L2-interference repository

Generated 2026-10-22. Read-only audit. No GPU workload was run. No compiler is installed on this machine (`nvcc` not found), so nothing was compiled. Cleanup was **planned, not executed** (see §8).

Terms used below:
- **W50**: the aggressor (stressor) working-set size at which the eviction rate reaches 50%. The analysis code computes it from a logistic fit to a *normalized* rate; the prompt's definition is the first raw grid point with rate ≥ 0.5. Both are reported where they differ.
- **Floor probe**: a null control. A stressor size that should not evict. Its eviction rate must sit below 0.10.
- **DGNA**: the address-to-partition formula in arXiv 2607.19922, which the side thread tests.
- **PAV**: pool-adjacent-violators, the isotonic-regression fit.

Evidence tags: **FACT** (seen in a file, cited path:line), **INFERRED** (reasoned from names or commits), **UNKNOWN**.

---

## 1. Executive summary

- **What it measures:** L2 cache interference between two pointer-chase kernels on an NVIDIA H100 80GB HBM3 (132 SMs, 52.4 MB L2; FACT, `rev17_gpu*.log` line 3). Main program: `h100_verify_rev17.cu`. Side thread: L2 partition and DGNA address-mapping probes in `simplestupidtests/`.
- **State:** the rev17 source has a fixed hop-count bug, but the W50 data was produced from a *different* source file. The floor null control fails in every rev17 run (eviction 0.160–0.198 vs the required < 0.10). No partition-mapping result in the repo is reproducible from the code alone.
- **Top open problems:**
  1. **No partition or page-placement control.** The probe buffers are plain `cudaMalloc`; their base alignment and physical page size are never checked or controlled (H3, H8, H9). Any same- vs cross-partition claim is unsupported (BLOCKS-RESULT).
  2. **The W50 numbers are not stable and not reproducible from the current code.** Model-free W50 spans 18.2–79.2 MB across files; the stored 19.86 ± 0.015 comes from an older analyzer (`contamination_audit.csv`). The binaries that produced the data were built from a source 144 changed lines away from the current `h100_verify_rev17.cu` (§4, §6).
  3. **The floor null control fails in every run**, so the W-band it gates is flagged "not trustworthy" by its own code (rev17.cu:2292–2293). The cause is not the footprint bug (H1).

---

## 2. Hardware targeted (derived from code and logs)

| Item | Evidence |
|---|---|
| Cluster GPU: NVIDIA H100 80GB HBM3, SM 9.0, 132 SMs, L2 52.4 MB | FACT: `old runs/cluster_pull_20261018/rev17_gpu2_s1.log:3`, `rev17_gpu5_s1_batch.log:3`, `rev17_gpu7_s11_batch.log:3` |
| Compile target `-arch=sm_90` | FACT: `h100_verify_rev17.cu:1`, `old runs/preflight.sh:14`, `old runs/sass_check.sh:14` |
| Local GPU: RTX 3050 6GB Laptop, sm_86 (GA107), 20 SMs | FACT: `interference/formal/preflight/pre_flight_results.json`, `fakeinter/results_*.json`. Used for early analysis and for `fakeinter/` results, not the H100 data |
| Hardcoded constants | FACT: "L2 partition count is 2 on sm_90. Hardcoded here, not queried" `rev17.cu:3200` (comment only, no effect on logic); "52.4 MB" in comments `rev17.cu:2107, 2227`; warm-residency gate `400.0` cycles `rev17.cu:1439, 1954`; eviction criterion `0.10` `rev17.cu:1785–1797`; ladder-cliff recalibration `0.5 × cliff` `rev17.cu:651`; delay `2000 bytes/ns` `rev17.cu:1588`; `init_flush<<<264,256>>>` (2 × 132) in `xor_probe_working.cu` |
| Clock | `cudaDevAttrClockRate` is not used in `h100_verify`; the SM clock is measured per run (`host_read_sm_clock`, defined `rev17.cu:412`, called `:2253`, `:2266`) and logged. Observed 1.902–1.979 GHz (`messy_run.log`, `curve_gpu7_s11_batch.csv` header). Not boosted or locked |

---

## 3. File inventory

Full per-file listing (path, bytes, mtime, tracked, last commit) for all **335** files is in a local scratch file, `repo_inventory.tsv` (not committed). Git tracks **324** files; **11** are untracked. Below is the grouped inventory for the files that matter.

### 3.1 Harness code and scripts (CURRENT / SUPERSEDED)

| Path | What | Status | Superseded by / produced by |
|---|---|---|---|
| `interference/formal/h100_verify/h100_verify_rev17.cu` (3332 lines, modified 2026-10-19 19:06) | Main harness: ladder, S11.4b W-search, partition probe, S11.5 green, S12 persistence, Elvinger, ambient | **CURRENT** (repo copy). Differs from the copy that produced the data (see §4) | — |
| `old runs/h100_verify_rev{08,10,10_gatefix,11,12_extended,13,14,15,16}.cu` | Earlier revisions | SUPERSEDED by rev17 | lineage in §4 |
| `old runs/cluster_pull_20261018/h100_verify_rev{08,9,10,10_gatefix,11,12_extended,13,14,15,16,17}.cu` and `h100_verify_rev17` (binary) | Copies as pulled from the cluster on 2026-10-18 | Copy of the W50 build source (rev17: 155,844 B vs repo 162,801 B) | — |
| `interference/formal/h100_verify_rev10.cu` (top level, untracked) | Copy of `old runs/h100_verify_rev10.cu` (differs by 1 byte) | DUPLICATE, DEAD | `old runs/h100_verify_rev10.cu` |
| `interference/formal/rev10debugchecks/h100rev10testing.cu`, `interference/formal/debug_sessions/rev10_debug_*.cu` (3 files) | Rev10 debugging variants (warm-CA, baseline-CG, fused warm chase) | DIAGNOSTIC | — |
| `interference/formal/preflight/rho_confirm_rev6.cu`, `pre_flight.sh`, `run_all_tests.sh` (+logs, JSON) | Pre-flight suite on the local sm_86 GPU | DIAGNOSTIC (sm_86) | — |
| `fakeinter/p_chase.cu`, `fakeinter/rho_confirm.cu`, `fakeinter/*.json` | Early sm_86 harness and results | DEAD for H100 claims | — |
| `interference/archive_old/**` (9 files) | Older unversioned code and small tests | DEAD (already archived by the owner) | — |
| `interference/hustler.py` | Plots a BCE vs linear penalty; no connection to GPU work | DEAD (unrelated) | — |
| `interference/formal/h100_verify/analyze_curve.py` (22,819 B, committed 58d1f5a) | Per-file W50 analyzer (logistic on normalized rate; CI by curve and hop resampling; jackknife) | **CURRENT** | `cluster_pull/analyze_curve.py` (identical, 22,819 B) |
| `interference/formal/h100_verify/run_gated.sh` | Wrapper: find a clean GPU, run 20 epochs, pre/post `nvidia-smi dmon` gate | CURRENT | — |
| `interference/formal/h100_verify/extract_results.sh` | Extracts per-epoch rows from logs into `results_combined.tsv` | CURRENT | — |
| `interference/formal/h100_verify/verify_w50.py`, `verify_w50_output.txt` | Written in this session: checks A–J of the W50 accuracy audit | CURRENT (new, not reviewed by owner) | — |
| `interference/formal/h100_verify/local_analysis/*` (4 files) and `old runs/local_analysis/*` (4 files) | Analysis helpers (`refit_w50.py`, `footprint_check.py`, `welch_ttest.py`, `cuobjdump_sass.sh`) | Duplicated in two folders | — |
| `interference/formal/h100_verify/simplestupidtests/xor_probe_working.cu` (modified; comment-only annotation this session) and `.cu.orig` | Pinned-SM partition probe with warm + 100 MB flush + timed chase; prints DGNA agreement and pair rule | CURRENT (the source that the owner called "working"; no output log in repo) | — |
| `simplestupidtests/xor_probe.cu` (repo root copy) | Second, *reconstructed* version of the same probe with `--cold` flag | **Reconstruction written in this session; not the original working file** | — |
| `simplestupidtests/partition_verify.cu` | Three-test partition-bit check (alternation, shift, realloc) | CURRENT (not run) | — |
| `simplestupidtests/two_chase.cu` (299 lines), `sm_exclusion_check.cu`, `burst_analyze.py`, `run_burst.sh`, `run_smcheck.sh`, `run_10x.sh` | Co-run chase, SM-exclusion check, burst sampler and analysis | CURRENT (not run) | root `two_chase.cu` and `plot_two_chase.py` are older copies |
| `two_chase.cu`, `plot_two_chase.py` (repo root) | Older copies of the two-chase tool | SUPERSEDED | `simplestupidtests/two_chase.cu` |

### 3.2 Data and results (provenance in §5)

| Path | Contents | Producer |
|---|---|---|
| `old runs/cluster_pull_20261018/curve_gpu{2,5,7}_*.csv` (24 non-empty; 25 incl. `curve_gpu5_s10_batch.csv`, 0 bytes) | Per-hop latency curves; header `# cal_sm_clock`, `l2_lat`, `hbm_lat`, `thr_adj_at_floor`, `partition_c*` | `h100_verify_rev17` NO_GREEN build, 2026-10-18 |
| `old runs/cluster_pull_20261018/evict_curve.csv` | **Byte-identical** to `curve_gpu7_s11_batch.csv` (`cmp`) | INFERRED: a copy of the gpu7_s11 run, recorded under a generic name |
| `interference/formal/h100_verify/curve_gpu7_s10_batch.csv`, `curve_gpu7_s11_batch.csv` (top level, untracked, mtime 2026-10-21 15:46–15:47) | Copies of the cluster curves | UNKNOWN (timestamps precede my `verify_w50.py` run) |
| `old runs/cluster_pull_20261018/w50_gpu*.txt` (26 files) | Output of an *older* analyzer (no `VERDICT`, `init_check`, `jackknife`, `CI_curve`, `CI_hop` keys) | Older `analyze_curve`, UNKNOWN version |
| `old runs/cluster_pull_20261018/contamination_audit.csv` | Table listing `verdict_w50` 19.86 ± 0.015 for gpu5_s1, 49.86 for gpu5_s3, etc. | Older analyzer, UNKNOWN version. **Not reproducible** with current `analyze_curve.py` (which gives 18.55 MB for gpu5_s1; see §5) |
| `old runs/cluster_pull_20261018/rev17_gpu*.log` (26 files) and `run_*.log`, `messy_run.log`, `gpu3_messy_*.log` | Run logs of rev17 (NO_GREEN) and older revisions | Logs record the GPU index only through file names; banner has no hostname |
| `old runs/cluster_pull_20261018/raw_analyze_output.txt`, `refit_real.txt`, `refit_all.txt` | Analyzer outputs | UNKNOWN |
| `old runs/cluster_pull_20261018/gpu2_monitor.csv`, `gpu7_batch_monitor.csv`, `pre_gpu{2,7}_state.txt`, `post_gpu{2,7}_state.txt` | `nvidia-smi` snapshots | Producer: shell (not in repo) |
| `RESULTS/results_combined.tsv` | **Header only** (21 columns, no data rows) | `extract_results.sh` before the 2026-10-21 change |
| `evict_test.csv` (root, 1.3 MB, committed 58d1f5a) | Curve file with `l2_lat=290`, `hbm_lat=690`, `partition_c0=280` (literal references from rev10 era) | UNKNOWN |
| `interference/formal/h100_verify/simplestupidtests/all_clean_so_far.tsv` (17,600 rows, no header) | Two-chase rows (columns match `two_chase` output) | UNKNOWN script; no burst directory present |
| `interference/formal/preflight/*.json`, `*.log`, `fakeinter/results_*.json` | Local sm_86 GPU | Local RTX 3050, Oct 12–13 |
| `old runs/cluster_pull_20261018/cal_*.json` (32 files) | Calibration JSON per run | rev17 / older |

### 3.3 Other committed content that is not research data

- **11 committed ELF binaries** (~12.3 MB total): `old runs/cluster_pull_20261018/{h100_verify, h100_verify_rev10, _rev10_gatefix, _rev12_extended, _rev14, _rev15, _rev16, _rev17, h100rev10testing, rev10_debug_baseline_cg, rev10_debug_variant1_warm_ca}`. FACT, magic-byte check.
- **~100 NVIDIA Nsight Compute installation files** under `old runs/cluster_pull_20261018/Documents/NVIDIA Nsight Compute/` (`.section`, `.py`), committed by the 2026-10-21 commit `a00c80b`.
- **`__pycache__/`** (`analyze_curve.cpython-313.pyc` tracked in git, and a `cpython-39` copy in the pull).
- **No `.gitignore`.**

---

## 4. Revision lineage

Feature presence and diff sizes (from the revision files; diff size = changed lines between consecutive files):

| Step | Lines | Diff from previous | Change (FACT where cited) |
|---|---|---|---|
| rev08 | 1542 | — | Hard-coded `n_rounds = 2048` (2048 × 8 = **16,384 hops** regardless of victim size). `wait_started`, `k_smid_map` present (`rev08.cu:1283`) |
| rev10 | 1547 | 17 | Minimal change |
| rev11 | 1749 | 490 | Adds persisting-L2 budget (`persistingL2MaxBytes`) and green-context code (`cuGreenCtxCreate` ×2) |
| rev12_extended | 2535 | 786 | Adds Elvinger copy stressor (35 refs), ambient probe (15), fused warm-chase kernel (4), S12_EXT arms |
| rev13 | 2641 | 272 | Incremental |
| rev14 | 2746 | 5387 | Structural rewrite. The only ptxas log in the pull shows `#550-D` and `#177-D` warnings from this step onward (see §7) |
| rev15 | 2804 | 88 | Incremental (ambient refs 15 → 25) |
| rev16 | 2966 | 180 | Incremental |
| rev17 | 3332 | 550 (repo copy vs rev16) | **Fixes the footprint bug**: `int n_rounds = (int)(g_topo.victim_elems / 8);` (`rev17.cu:1328`). Victim size is now the full array; log line shows `footprint_hops = victim_elems` (FACT, `rev17_gpu5_s1_batch.log`). Adds `[PART-STRESSOR]` probe and `ALLOCATION_VARIANT` line. Adds the flush buffer as process-lifetime (`rev17.cu:481–503`). Adds a `victim_elems` override from the ladder (`rev17.cu:651`) |
| rev17 (cluster copy) | 3,2xx lines, 155,844 B | — | **Built and run 2026-10-18 12:36:57, NO_GREEN** (log banner). Differs from the repo copy by **144 changed lines** (diff, FACT) |

Git history for the rev17 file: `3ab8c52` (2026-10-18, "fix footprint bug", adds rev16 and rev17), `58d1f5a` (2026-10-19, "update"), `a00c80b` (2026-10-21, "PLeASE WORK BEFORE V SWEEP", moves files into `old runs/`, edits rev17 by 130 lines).

---

## 5. Results inventory and provenance

### 5.1 W50 values (H5)

Two definitions give different answers:

- **Prompt definition (raw first grid point with rate ≥ 0.5, thr_far from the verify run):**

| File | thr_far | First raw ≥ 0.5 |
|---|---|---|
| curve_gpu2_s1 | 630 | none |
| curve_gpu2_s2 | 570 | 20.00 MB (0.537) |
| curve_gpu5_s1_batch | 570 | 20.00 MB (0.505) |
| curve_gpu5_s2 | 550 | 25.00 MB (0.705) |
| curve_gpu5_s2_batch | 550 | 20.00 MB (0.577) |
| curve_gpu5_s3_batch | 590 | none |
| curve_gpu5_s4_batch | 550 | 25.00 MB (0.739) |
| curve_gpu5_s5_batch | 550 | none |
| curve_gpu5_s6_batch | 570 | none |
| curve_gpu5_s7_batch | 550 | none |
| curve_gpu5_s8_batch | 550 | 20.00 MB (0.544) |
| curve_gpu5_s9_batch | 550 | 20.00 MB (0.554) |
| curve_gpu7_s1 | 550 | 20.00 MB (0.560) |
| curve_gpu7_s10_batch | 550 | 20.00 MB (0.551) |
| curve_gpu7_s11_batch | 550 | 20.00 MB (0.556) |
| curve_gpu7_s1_batch | 570 | 25.00 MB (0.701) |
| curve_gpu7_s2_batch | 550 | 37.50 MB (0.555) |
| curve_gpu7_s3_batch | 550 | 20.00 MB (0.513) |
| curve_gpu7_s4_batch | 550 | none |
| curve_gpu7_s5_batch | 550 | 100.00 MB (0.795) |
| curve_gpu7_s6_batch | 550 | 20.00 MB (0.512) |
| curve_gpu7_s7_batch | 550 | 20.00 MB (0.539) |
| curve_gpu7_s8_batch | 550 | none |
| curve_gpu7_s9_batch | 550 | 20.00 MB (0.554) |
| curve_gpu5_s10_batch | — | file is 0 bytes |

Most files reach 0.5 at the 20 MB grid point, so this definition is quantized to the grid. Files marked "none" never reach 0.5 raw. Their analyzer W50 comes from a rescaled normalized curve, not an observed crossing.

- **Analyzer definition (`analyze_curve.py`, logistic fit to the normalized rate):** values range from 18.2 to 100 MB across files (`verify_w50_output.txt`, check B).

The current `analyze_curve.py` does **not** compute "first raw size ≥ 0.5". Its W50 is the logistic midpoint of the normalized rate.

### 5.2 Per-file provenance

| Item | What is recoverable | Confidence |
|---|---|---|
| Build | `Build: Oct 18 2026 12:36:57  NO_GREEN=yes` (all rev17 logs) | High (FACT) |
| GPU | Index from file names `gpu2`, `gpu5`, `gpu7`. Hostname not recorded in any file. `old runs/README.md` says the operator ran on `gpu01`, not verified against logs | Medium: index is FACT, hostname INFERRED |
| Session timestamp | Log mtimes 2026-10-18 15:42 (copy), not run start | Low |
| Other tenants | `pre_gpu2_state.txt` and `gpu2_monitor.csv`: 0 % utilization, 6 MiB used at pre-run; `pre_gpu7_state.txt` and `gpu7_batch_monitor.csv`: 0 %. Samples are short (≤ a few minutes). No monitor covers the full run | Medium |
| Deliberate contention | `gpu3_messy_*.log`, `messy_run.log`: a loaded GPU 3 run with `Dispatch surface` 4714.9 µs | High (FACT) |

### 5.3 Data files with no traceable producer

`RESULTS/results_combined.tsv`, `evict_test.csv`, `all_clean_so_far.tsv`, `contamination_audit.csv`, `curve_gpu{7}_s{10,11}` and `w50_gpu7_s{10,11}` at the top level, `cal_gpu5_s2_batch.json` at the top level of `cluster_pull_20261018/`. These are listed in §3.2 with the producer status.

---

## 6. Hypotheses H1–H12

| # | Verdict | Evidence |
|---|---|---|
| **H1** footprint bug | **FIXED in code (rev17); the causal claim is FALSE** | Footprint: rev08–16 hard-code `n_rounds = 2048` (rev16 `old runs/h100_verify_rev16.cu:1676`; rev08 `:1283`). Fixed in rev17: `rev17.cu:1328`. Log check: `[make_rig] victim_elems=5373952 n_rounds=671744 footprint_hops=5373952` (rev17 logs). Symptom: the floor null control still fails in **all 26** rev17 logs (`null eviction_rate` 0.160–0.198, e.g. `rev17_gpu7_s11_batch.log`), and at 0.180–0.201 in rev15/16 logs. The footprint was not the cause. |
| **H2** flush buffer lifecycle | **Allocated once, freed at exit; not per epoch. Persistence is intentional** | `rev17.cu:492–503` (alloc/free), `rev17.cu:3209` (alloc in `main`), `rev17.cu:3329` (free at exit). Size = 2 × L2 (`rev17.cu:173`, ≈ 105 MB). Design note `rev17.cu:481–488`. **Not validated**: no residency check after flush. The "displaced warm set" concern is the intended eviction mechanism. |
| **H3** 64 KB alignment check | **TRUE (no check)** | No file in the repo prints or asserts `(uintptr_t)base % 65536`. Grep for `uintptr_t`, `% 65536`, `DGNA`, `alignment` across all sources and scripts finds only comments. `xor_probe_working.cu:179` states "base alignment is not checked or printed". **Top blocker.** |
| **H4** probe method | **Four different probes; only one is same-SM** (see table below) | No output in the repo contains "ABBA" (grep = 0 hits in any text or log). The ABBA pattern appears only in the task prompt, not in program output. **ABBA-producing probe: NOT FOUND.** |
| **H5** W50 data | See §5.1 | Raw W50 quantized to 20 MB in most files, undefined (no crossing) in 8 files. Analyzer W50 spans 18.2–79.2 MB. Verify run (`verify_w50_output.txt`) shows the spread and failed checks |
| **H6** census bounds | **HOLDS for smid < 160 on 132-SM part; bound is not derived from `%nsmid`** | `k_census` (`rev17.cu:940–946`): bitmask `sm_count/32 + 1` = 5 words = 160 bit positions (`rev17.cu:957`). smid ≤ 131 on this device. The bound uses `cudaDevAttrMultiProcessorCount`, not `%nsmid`. A part with smid ≥ 160 would overflow. Not observed. |
| **H7** green contexts | **Implemented; NO_GREEN build is what produced all data.** No green result exists in the repo | NO_GREEN path: `rev17.cu:1078, 1088` (`#ifndef NO_GREEN`), `:1143–1154` (stub `#else`), banner `:3182`. Green launch is real code: `cuGreenCtxCreate` at `:1131–1132`, streams `:1133–1134`, `g_green_ok = true` at `:1136`. Used by S11.5 (`:2393`), Elvinger (`:2703`), S12_EXT (`:2881`). Every rev17 log shows `[SKIP] S9.1 … compiled out (-DNO_GREEN)` and `[SKIP] S11.5`. D-10 in `old runs/README.md` says the same. |
| **H8** partition-filtered allocation | **TRUE: no partition-filtered allocation exists** | `chase_fill` (`rev17.cu:237–261`) builds one contiguous single-cycle chain over the first `n` indices. No partition label or page filter in any allocation path. No start-page parity filter in code. |
| **H9** 2 MB page backing | **NOT CONTROLLED** | No `cuMemCreate`, `cuMemAddressReserve`, `cuMemMap`, `cuMemGetAllocationGranularity`, or `cudaMallocManaged` in any repo source (grep = 0 outside comments). All buffers are `cudaMalloc` or `cudaHostAlloc`. "2 MB" appears only in comments (`rev17.cu:634`). Physical page size is whatever the driver picks. |
| **H10** XOR probe | **Producer of the 7-cycle gap, 0.539, and 0.797 NOT FOUND.** Probe analysis below | No output in any file in the repo contains 7-cycle gap, 0.797, or a DGNA agreement value. The only "0.539" hits are unrelated (`w50_gpu7_s9_batch.txt:20` plateau; `verify_w50_output.txt`). |

**H4 detail: partition probes in the repo.**

| Probe | Location | Warm | Measure | SM pinned? |
|---|---|---|---|---|
| P1 `partition_probe()` | `rev17.cu:703–720` (approx. lines of the probe body) | `k_warm` grid over all SMs | `k_partition_hops<<<1,32>>>` block 0 | **No** |
| P2 inline probe in `rho_confirm()` on `warm_rig.victim` | `rev17.cu:1981–2052` | `k_warm` all SMs | `k_partition_hops` block 0 | **No**. Duplicate of P1 (D-02) |
| P3 `[PART-STRESSOR]` on `warm_rig.stressor` | `rev17.cu:2059–2099` | `k_warm` all SMs | `k_partition_hops` block 0 | **No** |
| P4 `xor_probe_working.cu` | `simplestupidtests/xor_probe_working.cu:51–95` | warm on target SM, flush, timed chase | same block | **Yes**, same SM |
| P5 `simplestupidtests/xor_probe.cu` (reconstructed) | repo root | warm on target SM (or none with `--cold`) | same block | **Yes** |
| P6 `partition_verify.cu` | `simplestupidtests/partition_verify.cu:36–58` | warm on SM 0 in the same kernel; flush in a prior kernel | same block | **Yes**, SM 0 only |

P1–P3 warm on all SMs and then measure from an unidentified SM. Their output is the "near/far" split, which is not tied to any SM. P4–P6 are same-SM. None of them outputs ABBA.

**H10 detail (the XOR probe, `xor_probe_working.cu`):**

- **(a) Warm or cold:** both. The warm pass runs first (`xor_probe_working.cu:67–72`), then a 100 MB flush (`:74–80`), then the timed chase (`:88–94`). The warm pass is erased by the flush, so the timed chase starts with the page's 32 lines evicted. **The first touch of each line in the timed window goes to DRAM.** That is 32 of 512 hops, 6.25 % of the mean.
- **(b) Same-SM:** yes. Warm, flush, and timed chase all run in the same block on the target SM (`:57`, `:59–61`).
- **(c) n per page:** 20 launches per (SM, page) (`REPS = 20`). Repetitions are independent launches, but they share the same chain, the same page, and the same SM. Their correlation is not measured.
- **(d) bit0 vs bit0⊕bit1:** **the pair rule cannot discriminate them.** For labels that depend only on bit 0, and for labels that depend on bit0⊕bit1, the two pages of every aligned pair (2j, 2j+1) always differ. The pair-rule value is exactly 1.0 under both models (`xor_probe_working.cu:271–272`). A reported 0.797 means the labels are not a function of bit 0 alone. The DGNA agreement test can discriminate, but only at x = 9, 11, 13, 15, where the two predictions differ (computed earlier in this session). The pair-rule line is `xor_probe_working.cu:272`.

**H11 detail: the contamination gate.**

- Sampling: `nvidia-smi dmon -i $GPU -s u -d 1 -c 3` (`run_gated.sh:34–44`). 1 s interval, 3 samples, takes the max. Device-wide, no PID.
- **Visibility of harness activity:** pre-launch and post-run checks see only other processes (the binary is not running at pre-launch, and exits before the post-run check after `sleep 3`). **Nothing monitors the timed window.** Unknown whether the binary's own kernels are visible in dmon during a run (no run is recorded).
- Paired or interleaved reference arm: **none** in `run_gated.sh`. `sm_exclusion_check.cu` and `two_chase.cu` (`SENT_SOLO`/`SENT_COEX`) include in-process reference arms. `run_burst.sh` uses `pmon` with own-PID exclusion, which sees per-process activity during the run.
- The claim "Gate caught pid 74267 live" in `run_gated.sh:3` has **no log in the repo**. UNKNOWN.

**H12 detail: the "9 µs spinloop" runs.**

- No file in the repo mentions a spin-loop test or a "9 µs" run.
- The closest match is the **dispatch-surface** line: `Dispatch surface: 9.6–11.1 µs` in clean rev17 logs (`rev17_gpu2_s2.log:121`, `rev17_gpu5_s2.log:121`, others). Cause of the number: `dispatch_surface()` (`rev17.cu:1047–1066`) times a host-chrono interval around `k_null8<<<132,32>>>` + `cudaDeviceSynchronize()`. That interval includes launch overhead for 132 blocks and one atomic on a host-mapped counter (`Mapped`, `rev17.cu`, `cudaHostAlloc` with `cudaHostAllocMapped`). The number therefore measures launch and sync overhead plus a host-memory atomic, not a spin loop.
- Messy runs show `Dispatch surface: 4714.9 µs` (`gpu3_messy_v141mb.log:22`, `messy_run.log:404`), so the figure reacts to contention.
- No failed-launch or swallowed-error path is evident (every CUDA call is wrapped in `CK`).

---

## 7. Findings

Severity: **BLOCKS-RESULT** = a fix would change which hardware property is measured. **AFFECTS-PRECISION** = a fix would make the same property less noisy. **COSMETIC**.

### 7.1 BLOCKS-RESULT

| # | Location | Finding | One-line fix |
|---|---|---|---|
| B1 | `rev17.cu:1335–1336` (`make_rig`), `xor_probe_working.cu:179` | No base-alignment check. Page-to-physical mapping is unknown (H3) | Print `(uintptr_t)p % (1<<16)` and `% (2<<20)` for every buffer |
| B2 | `rev17.cu:237–261` (`chase_fill`), `xor_probe_working.cu:180` | Buffers placed by `cudaMalloc` only; no partition or page selection (H8, H9) | Allocate via `cuMemCreate` at 2 MB granularity and select page sets by measured label |
| B3 | `rev17.cu:703–720, 1981–2052, 2059–2099` | Partition probes warm on all SMs and measure on an unidentified SM (H4, P1–P3) | Pin the measuring block to a chosen SM as the xor probe does |
| B4 | `xor_probe_working.cu:272` | Pair rule is 1.0 under both bit0 and bit0⊕bit1 (H10d) | Test x = 9, 11, 13, 15 directly, and report agreement on those four |
| B5 | `xor_probe_working.cu:74–94` | Flush evicts the warm lines, so 32 of 512 timed hops are DRAM first touches (≈ 6.25 % of the mean). The flush is not validated | Remove the warm pass or use a residency check; print the first-touch and steady-state means separately |
| B6 | `rev17.cu:2292–2293` (null control), data in all rev17 logs | Floor null eviction 0.160–0.198 > 0.10 in all 26 rev17 runs. The S11.4b W-band is gated as "not trustworthy" by its own code | Find the cause of the floor eviction (not H1). Do not report a W band from these runs until fixed |
| B7 | `rev17.cu:651–653` and logs | Victim size is set by the ladder to 0.5 × cliff (≈ 20.5 MiB in these runs), while comments say "0.25 × L2" (13.1 MB), e.g. `rev17.cu:135` | Correct the comments and print the victim size in every results header |
| B8 | `rev17.cu:1078–1154`, all rev17 logs | Every W50 build used `-DNO_GREEN`. No green-context result exists in the repo (H7, D-10) | Do not claim S11.5, S12_EXT, or Elvinger results until a green build produces them |
| B9 | `h100_verify_rev17.cu` vs cluster copy | The W50 data came from a source 144 changed lines away from the repo (§4) | Commit the exact cluster source with the data and record its hash |
| B10 | `contamination_audit.csv`, `w50_gpu*.txt` | 19.86 ± 0.015 (and similar) from an older analyzer; current `analyze_curve.py` gives 18.55 for gpu5_s1 | Re-run the current analyzer on every curve file and replace the table |
| B11 | `run_gated.sh:34–44` (check), `:58–79` (pre/post gates) | Contamination gate is pre- and post-run only. Nothing monitors the timed window (H11) | Add a `pmon` sampler during each run with own-PID exclusion, as `run_burst.sh` does |
| B12 | `evict_curve.csv` | Byte-identical to `curve_gpu7_s11_batch.csv`, under a generic name | Keep one copy and record which run it came from |

### 7.2 AFFECTS-PRECISION

| # | Location | Finding | One-line fix |
|---|---|---|---|
| P1 | `rev17.cu:1439, 1954`, `1785–1797` | Literal thresholds (400 cycles gate, 0.10 criterion) | Derive from the calibration run and record in JSON |
| P2 | `rev17.cu:1586–1588` | Victim delay uses `2000 bytes/ns` (≈ 2 TB/s) as a bandwidth assumption | Measure bandwidth (`bandwidth()` already exists) and use that |
| P3 | `xor_probe_working.cu:80` | `asm volatile("")` does not wait for the flush loads, so the timer may start inside the flush tail (≤ 1 cycle per hop claimed; not measured) | Add a `__syncwarp()` and a memory fence before the timer read |
| P4 | `rev17.cu:1047–1066` | Dispatch surface includes host-mapped atomics (see H12) | Use a device-side counter or drop the metric from calibration |
| P5 | `rev17.cu` (globaltimer reads at `:1200–1256`; `clock64` via `clock_dep`) | Mixed timers: `clock64` per hop and `globaltimer` per round. Resolution of `%globaltimer` on this GPU is UNKNOWN | Record `%globaltimer` resolution once per run |
| P6 | `rev17.cu:940–946` | `k_census` bounded by `sm_count` not `%nsmid` (H6) | Size by `%nsmid` |

### 7.3 COSMETIC

| # | Location | Finding |
|---|---|---|
| C1 | `rev17.cu:1` | Header says "Rev17 — not compiled", but logs exist. Stale |
| C2 | `rev17.cu:2504–2505` | `predicted_delta` placeholder, suppressed with `(void)` |
| C3 | `rev17.cu:3129` | `node4` parsed and discarded (`(void)node4`) |
| C4 | `rev17.cu:266` | `upload_u32` never called (D-01) |
| C5 | `rev17.cu:1363` | `wait_started` never called (D-01); warned as `#177-D` in rev14–16 |
| C6 | `rev17.cu:1072` (`k_smid_map`) | Never launched (D-01) |
| C7 | `Topo::below_elems` | Unused (D-01) |
| C8 | `rev17.cu:703` (`partition_probe`) vs `:1981–2052` (inline copy in `rho_confirm`); `run_conc` `:1557` vs `run_warm_conc`; `bandwidth()` vs `bw_sample_gbps()` | Duplicate logic (D-02) |
| C9 | `xor_probe_working.cu` vs `simplestupidtests/xor_probe.cu` | Two diverging copies of the same probe, with different flags and names |
| C10 | `xor_probe_working.cu:1–2` | Header and build line name `xor_probe.cu`, but the file is `xor_probe_working.cu` |
| C11 | `simplestupidtests/partition_verify.cu:3` | Header says "untimed warm cycle", which is true; header line is correct (no finding) |
| C12 | `rev17.cu` (42 launches) | No `cudaGetLastError` after any launch (0 occurrences). Launch-configuration errors surface only at the next sync. `cudaFree` unchecked at 29 sites, `cudaFreeHost` at 2 |
| C13 | Compiler warnings (ptxas logs `old runs/cluster_pull_20261018/ptxas.log`, `ptxas16.log`, `preflight_results.txt`) | `h100_verify_rev16.cu(2182): #550-D predicted_delta set but never used`; `(2798): #550-D node4`; `(264): #177-D upload_u32 declared but never referenced`; `(1193): #177-D wait_started declared but never referenced`. Same warnings in rev14 and rev15. **No ptxas log for rev17.** UNKNOWN whether rev17 compiles warning-free |
| C14 | `xor_probe_working.cu:140–150` (`kmeans2`) | Undefined behaviour if all entries are non-finite (`min_element` on empty). Reachable when no SM yields a valid sample |
| C15 | `analyze_curve.py` | Used by `verify_w50.py` through `import`. Not modified |
| C16 | `old runs/README.md` | Claims in §6 of that file (D-01 to D-10, F-03, F-04) match the findings here |

### 7.4 Undefined behaviour and out-of-bounds: none found in rev17

No out-of-bounds write was found in rev17's kernels, beyond the `k_census` bound noted in P6. `cudaMalloc` sizes match their use (checked for `make_rig`, `chase_fill`, `init_flush_buf`). `rig.d_sink` has `n_stress + 1` entries and is written at `+1` by the stressor (consistent).

---

## 8. Cleanup performed

**None.** Nothing has been moved, deleted, renamed, or edited for cleanup. No commit was made. Two files were edited earlier in this session and are not cleanup: `simplestupidtests/xor_probe_working.cu` (comment-only annotation, diff verified) and `interference/formal/h100_verify/verify_w50.py` (new).

### 8.1 Cleanup plan (awaiting approval)

1. **Archive (move, never delete)** to `_archive/` with the relative path kept:
   - `fakeinter/` (sm_86 era, not H100 data)
   - `interference/formal/h100_verify_rev10.cu` (duplicate)
   - `interference/formal/rev10debugchecks/`, `interference/formal/debug_sessions/` (DIAGNOSTIC)
   - `interference/hustler.py` (unrelated)
   - root `two_chase.cu`, `plot_two_chase.py` (superseded by `simplestupidtests/`)
   - `old runs/cluster_pull_20261018/Documents/` (NVIDIA Nsight install files, not research data)
   - `__pycache__/` directories
2. **Results** to `results/<node>_<gpu>_<date>/` where provenance is recoverable (curves and logs of `gpu2`, `gpu5`, `gpu7`, build 2026-10-18), and `results/_unsorted/` for the rest (`RESULTS/`, `evict_test.csv`, `all_clean_so_far.tsv`, `contamination_audit.csv`, top-level `curve_gpu7_*` and `w50_gpu7_*`).
   - **Breaks:** `verify_w50.py` defaults to `old runs/cluster_pull_20261018`. Update it, and list the change.
3. **`.gitignore`**: add `*.pyc`, `__pycache__/`, `*.o`, `*.ncu-rep`, `*.nsys-rep`, and the eleven binary names listed in §3.3. **Untracking the 11 committed binaries** (`git rm --cached`) is a git change, so it needs your separate approval.
4. **Headers** on current source files: `h100_verify_rev17.cu`, `analyze_curve.py`, `run_gated.sh`, `extract_results.sh`, `verify_w50.py`, and the `simplestupidtests/` sources. Each gets purpose, compile command, run command, and the revision it supersedes.
5. **COSMETIC fixes** only: `rev17.cu:1` stale header (C1), `node4` and `predicted_delta` unused variables (C2, C3). Dead functions (C4–C7) are *not* variables, so they are out of scope unless you widen the scope.
6. **Commit** as one cleanup commit after your approval.

**Not allowed and not planned:** changing measurement logic, timing, flush, or constants; renaming scripts that reference files; rewriting history; force operations.

---

## 9. Publication readiness

| Claim | Producing code | BLOCKS-RESULT issues | Ready? |
|---|---|---|---|
| W50 ≈ 19.86 ± 0.015 MB | Older analyzer, not in repo | B9, B10 | **No** |
| W50 by current analyzer, 18–19 MB group | `analyze_curve.py` on rev17 NO_GREEN curves | B6, B7, B9, B11 | **No** (floor failure, victim size, source drift, no in-run gate) |
| W50 47 MB group | Same | B6, B7 | **No** (normalized curve; raw never reaches 0.5) |
| Footprint bug fixed (H1) | rev17 | none | **Yes**, as a code fix (log-verified). Not a cause of the W-band failure |
| Same vs cross-partition (partition probes) | P1–P3 | B1, B2, B3 | **No** |
| 7-cycle gap, 0.797 pair rule, DGNA 0.539 | No producer in repo | B4 | **No** |
| Green-context interference (S11.5, S12_EXT, Elvinger) | Not run | B8 | **No** |
| Dispatch surface 9–11 µs | rev17 `dispatch_surface` | P4 | Not a publication claim |
| Floor null 0.16–0.20 | rev17 logs | B6 | Reported as failure, correctly |

---

## 10. Recommended next actions (ordered)

1. **Establish one canonical source for the W50 data.** Copy the cluster's `h100_verify_rev17.cu` (`old runs/cluster_pull_20261018/h100_verify_rev17.cu`) into the repo as a *separately named* file, e.g. `h100_verify_rev17_w50build.cu`. Diff it against the repo copy and record the hash in the data headers. Command: `git hash-object <file>`.
2. **Re-run the current analyzer on every curve file** and replace `contamination_audit.csv` with its output: `python3 analyze_curve.py <file>` for each `curve_gpu*_s*.csv`.
3. **Add a base-alignment and page-size print** to `make_rig` and `xor_probe_working.cu` (B1). Run once on the cluster and record `base % 65536` and `base % (2 << 20)`.
4. **Investigate the floor null eviction** (B6). Run the floor probe alone with the flush on and off, and print the first-touch versus steady-state split (B5).
5. **Pin the partition probes** (B3): add the SM-pinned launch from `xor_probe_working.cu` to `partition_probe()`. Do not interpret any near/far result from P1–P3 until this is done.
6. **Test the DGNA prediction at the four discriminating pages** (x = 9, 11, 13, 15) with the pinned probe (B4). Replace the pair rule.
7. **Run a green build** (`nvcc -O2 -arch=sm_90 -std=c++17 -lcuda h100_verify_rev17.cu -o h100_verify_rev17_green`, without `-DNO_GREEN`) once, to check that the green arms run at all (B8).
8. **Recover the original `xor_probe` working file** from the cluster (`scp <cluster-user>@<cluster-host>:~/scp/xor_probe.cu` — see your own SSH config for the actual host/user). The repo copy at `simplestupidtests/xor_probe.cu` is my reconstruction (§3.1).
9. **Add `.gitignore` and move binaries** after approval (§8.1).

---

## 11. Open questions for you

1. **Which file is the canonical `xor_probe`?** The one that produced the 11-cycle gap is not in the repo. The repo copies are `simplestupidtests/xor_probe.cu` (my reconstruction) and `h100_verify/simplestupidtests/xor_probe_working.cu`. Their outputs differ. Which should be kept?
2. **Where did the 7-cycle gap, 0.797 pair rule, and 0.539 DGNA agreement come from?** No file in the repo contains them. Please paste the run or point to its log.
3. **Which node ran the W50 curves?** The logs record only the GPU index. Is `gpu01` the hostname, and which run is each `gpuN` index on?
4. **"9 µs spinloop test"**: is this the dispatch-surface line (§6, H12), or a different run?
5. **DGNA reference tables.** Table 3 (SM→NUMA) and Table 4 (sub-NUMA) in the prompt contradict each other for SM IDs 0–15 (Table 3 puts 0, 1, 8–13 in NUMA 0; Table 4 puts them in NUMA 1). Which transcription is correct? Please check the paper.
6. **Should the W50 analysis use the raw first-crossing definition or the normalized logistic?** The two give different numbers (§5.1).
7. **Untracking the 11 binaries** (`git rm --cached`): approve or not?
8. **`interference/hustler.py`, `fakeinter/`, and the root `README.md`** describe a GA107 warp-scheduling project, not the H100 interference work. Should they be archived as a separate project, or is the repo meant to hold both?
9. **Is `evict_test.csv` (root, 1.3 MB) needed?** It holds `l2_lat=290 / hbm_lat=690` literals from the rev10 era. Its producer is not in the repo.
