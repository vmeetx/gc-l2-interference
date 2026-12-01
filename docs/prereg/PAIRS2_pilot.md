# PAIRS2 pilot card

Status: EXPLORATORY PILOT. All decisions below are provisional and must be confirmed by a later registered run.
Model and predictions: docs/prereg/PAIRS2_model_draft.md (§4, §6, §10, §11).
Code: src/pairs/pairs.cu modes `pilot` and `t0` (commits d2f2a0e, 749d1b9). Scorer: analysis/pairs2/pilot_score.py.

## 1. Cells (processes shuffled across cells; one cell per process)
D3, 8 processes each, `--mode pilot --hp gemm512 --be gateup1 --duty 100` (be in B ctx), hp B rotated K = 4 (4 x 32 MiB = 128 MiB >= 2 x L2):

| cell | --persist-buf | --be-window |
|---|---|---|
| d3_none_off | none | off |
| d3_A_off | A (4 MiB window, hitRatio 1.0, set-aside 4 MiB) | off |
| d3_placebo_off | placebo (untouched 4 MiB buffer) | off |
| d3_none_str | none | streaming |
| d3_A_str | A | streaming |
| d3_placebo_str | placebo | streaming |

Controls, 8 processes each, `--mode pilot --hp gemm512 --be none`: ctl_none (persist none), ctl_A (persist A).
Legacy, 8 processes: `--mode real --hp gemm512 --be gateup1 --persist off` (PAIRS1 path: no rotation, no warm-up).
T0, 6 processes each, `--mode t0`, 8 blocks (4 held / 4 idle, shuffled order per process):
t0_prefill_B (`--be prefill_gateup`), t0_gateup1_B (`--be gateup1`), t0_prefill_ALL (`--be prefill_gateup --be-ctx all`, POSITIVE control).
Total: 9 x 8 + 3 x 6 = 90 processes. Blocks per pilot/real process: 16 (8 solo, 8 co).

## 2. Quantities (per process)
- s = summary-row slowdown; kappa = clock_ratio_A.
- s_clk = 1/kappa - 1; s_mem = (s+1) - 1/kappa. s_mem is the primary outcome.
- Per cell: the mean over processes, with a process-bootstrap 95% CI (B = 10000, seed 1). The CI is labelled single-placement: one node and one GPU, so placement variance is not covered.
- R'_w = (s_placebo - s_w)/s_placebo for w = A (be-window off cells). R'_streaming = (s_none,off - s_none,str)/s_none,off.
- Interaction = (s_A,str - s_placebo,str) - (s_A,off - s_placebo,off).
- T0 ratio = t_be(A idle)/t_be(A held), per process from block medians of be per-call time; cell mean.

## 3. Predictions (copied from PAIRS2_model_draft.md)
- D3, A-window, on s_mem:
  - H_E: large recovery, s_mem from ~0.87 to ~0.05-0.13, R'_A ~ 0.87-0.95.
  - H_QL: no recovery, R'_A ~ 0.
- D3, be streaming window: H_E predicts it reduces be L2 pollution, so R'_streaming > 0. H_QL predicts ~0 (DRAM demand unchanged).
- T0: if partition A is confined, the ratio is 1.00. If it leaks, ~0.70 = ceil(tiles/92)/ceil(tiles/132).
  POSITIVE (ALL ctx) must show the leak (< 0.90).
- Rotated B: control ctl_none solo hp time is within 5% of 0.087 ms (PAIRS1 single-buffer solo; gemm512 is compute-bound).
- Legacy: s within the PAIRS1 gateup1_off CI region (s ~ 0.94, s_mem ~ 0.87). This is descriptive.

## 4. Decision rules (provisional)
- Confirm H_E (over H_QL) if R'_A >= 0.5 with CI lower > 0.3.
- Refute H_E if the R'_A CI upper < 0.25.
- Otherwise inconclusive; the pilot then sizes the confirmatory run.

## 5. Void rules (any one voids the D3 verdict)
- A control fails:
  - |s| > 0.05 in ctl_none or ctl_A;
  - the T0 POSITIVE ratio >= 0.90;
  - the rotated-B solo time is off by more than 5% from 0.087 ms.
- The be is not busy: cell mean be_busy_frac < 0.85 in any D3 cell (span-weighted, summary row).
- Window readback mismatch (meta persist_buf.readback_ok false) in any process.
- Placebo cost > 0.2: s_placebo,off - s_none,off > 0.2.
- Warm-up hit its 6 s cap (meta warmup.settled false) in > 20% of processes.

## 6. Deferred
- H3 (NVML power and temperature per block) moves to the confirmatory run.
- Within-process arms (STOP A 3c) are not used in Phase 1.

## 7. Deviations (before the run)
- Persisting set-aside is granted in 6.25 MiB granules. PERSIST_BUF_READBACK passes when granted >= requested, and meta logs granted bytes and granularity = granted/requested.
- A separate PERSIST_BUF_WINDOW check fails only if the stream's window (base, num_bytes, hitRatio, hitProp) differs from what was set.
- Lever positive control added, 8 processes each: copy16 hp vs 48 MiB L2-resident stream48 be, `--mode pilot --hp-rotate-b 1`.
  - Cells: pc_none, pc_window (own-buffer window, --persist real --P 30.5), pc_placebo (--persist placebo --P 30.5).
  - Requirement: mean s(pc_window) < mean s(pc_placebo).
  - If it fails, the window lever is not shown to work and an R'_A ~ 0 in D3 cannot refute H_E.
  - The scorer is unchanged: the check is read from the per-cell table in PILOT_SCORE.txt.
- run_pairs.sh --plan pilot: 8 cycles for every cell (T0 has 8 processes, not 6). There are no gates. The nsys process is unlabelled.

## 8. Plan change (before data): rate-controlled stream be; supersedes §1 cells
- Stream be rate is set by `--be-ctas N`, the number of active CTAs of the grid-stride k_stream; there are no spin delays. GB/s is logged per co block.
- N comes from a calibration batch (run_pairs.sh --plan pilotcal, solo be GB/s per N, through the GPU pick). pilot_cal.py logs the choice.
- W (8 processes each): copy16 hp vs stream48 at N giving ~1, 2, 4 TB/s plus unthrottled, x persist {none, own-buffer window 30.5 MiB}. 8 cells.
- R (8 processes each): gemm512 hp (rotate-B 4) vs stream256 at 5 N spanning ~0.3-3 TB/s (log-spaced), no windows. 5 cells.
- Kept controls: ctl_none (the none-neighbour control) and t0_gateup1_B. All other §1 and §7 cells are dropped.
- Predictions:
  - W: the window helps at the slowest rate (s_win < s_none at ~1 TB/s) and hurts at the fastest (s_win > s_none unthrottled; displacement of the be's L2-resident set).
  - R: s rises convexly toward saturation (queueing).
- The scorer adds co-run time (co_ms) and be GB/s per cell.
