# 4a: MECHC2 design numbers (2026-11-30). No files except this report; nothing run. STOP.

Source code: src/pairs/pairs.cu in wt_wave1b at HEAD 40f9a49 (the measurement code is unchanged since 77653ea). Data: runs_pulled/e1_mechc_20261130/runs/gated_gpu01_g2_20261130_1254 and gated_gpu02_g4_20261130_1244, co rows of results.csv, status OK.

Definitions:
- gemm_equiv per block = be_gemms_per_s × (t_hp_stop_ns − t_hp_start_ns) (pairs.cu:1836, :1802). This is the window-matched GEMM count.
- Worst-case edge error = 2 / gemm_equiv (REPORT_1a Q4).

## 1. Neighbour GEMMs per probe block (MECHC, 20 launches per block, 64 co blocks per cell)
| node | cell | block ms med (min) | GEMMs per block (gemm_equiv) med (min) | gemms_overlapping_span med (min) | edge error med (max) |
|---|---|---|---|---|---|
| gpu01 | p_tw_v16_u4_c2 | 1.598 (1.581) | 8.9 (8.8) | 9 (9) | 0.225 (0.228) |
| gpu01 | p_tw_v16_u8_c3 | 2.291 (2.229) | 16.2 (15.9) | 17 (16) | 0.124 (0.126) |
| gpu01 | p_d1 | 2.570 (2.540) | 19.9 (19.7) | 20 (20) | 0.101 (0.101) |
| gpu02 | p_tw_v16_u4_c2 | 1.597 (1.571) | 8.9 (8.8) | 9 (9) | 0.225 (0.228) |
| gpu02 | p_tw_v16_u8_c3 | 2.310 (2.239) | 16.6 (15.9) | 17 (16) | 0.121 (0.126) |
| gpu02 | p_d1 | 2.595 (2.548) | 20.0 (19.8) | 20 (20) | 0.100 (0.101) |

The worst cell is p_tw_v16_u4_c2 on both nodes, with min 8.8 GEMMs per 20-launch block.

For reference (P1 group, not changed): g_tw_u4_c2 has 17.9 (17.7) GEMMs per block, and g_tw_u8_c3 has 24.8 (24.0) on gpu01 and 24.9 (18.4) on gpu02.

## 2. The flag: `--clk-burst N`, not `--reps`
- **`--reps` sets the number of blocks, not their length.** `g.reps` (pairs.cu:2398) counts blocks; the block length is `nlaunch` (pairs.cu:1736).
- **`--clk-burst N` sets launches per block.** `nlaunch = has("clk-burst") ? stoi(arg("clk-burst")) : kLaunchesPerBlock` (pairs.cu:1736), and kLaunchesPerBlock = 20 (:42). Both default and burst blocks run through the same `hp_block(hp, nlaunch, ...)` (:1765).
- **Usage check** (pairs.cu:2430-2434): `if (has("clk-burst")) { ... if (v.empty() || v.size() > 4 || v.find_first_not_of("0123456789") != npos || stoi(v) < 20 || stoi(v) > kMaxBurst) usage("--clk-burst must be an integer reps count in [20, 4000]"); }`, with kMaxBurst = 4000 (:43). There is no mode restriction, so it is valid in pilot. It is in the known-flag set (:2380).
- **Burst-only code path:** lines :1779-1786 run only when `g_clkA_host` is non-empty, i.e. --clk-spin-a 1. That flag is not used here.

**Arithmetic.** The worst rate is 8.8 GEMMs / 20 launches = 0.44 GEMMs per probe launch (gpu01 and gpu02 min).
- N ≥ 100 / 0.44 = 227.3, so N = 228 is the minimum.
- **Proposed: `--clk-burst 240`.** Worst case gives 240 × 0.44 = 105.6 GEMMs, so edge error ≤ 2/105.6 = 0.0189 ≤ 0.02.
- The other cells: u8_c3 ≈ 240 × 15.9/20 = 191 GEMMs (0.010); D1 ≈ 240 × 19.7/20 = 236 GEMMs (0.0085).

**Assumption (INFERRED):** the GEMM rate per probe launch stays the same in a 240-launch block as in a 20-launch block.
- It is a rate measured at steady state, and the 20-launch blocks already sit well inside the be window (1.7-2.0× the block).
- If the rate drops, the check still catches it: the 4b prereg VOIDs a cell whose median edge error exceeds 0.02.

**Ring:** at about 0.44-1.0 GEMMs per launch, a 240-launch block holds ≤ 240 GEMMs, far below kRingCap 65536 per co phase (:724). No wrap is expected, and window_bw voids a block if one occurs.

**Control:** the probe control MECHC_p_ctl must get the same `--clk-burst 240`. Otherwise its solo timing (Bp, s2's reference) comes from 20-launch blocks while the twin cells use 240-launch blocks.

## 3. P1-group cells unchanged
--clk-burst is added only to the probe-group lines (`--hp copy64`). The P1 lines MECHC_g_ctl, g_tw_v16_u4_c2, g_tw_v16_u8_c3 and g_d1 (mechc_cells.md:7-10) are copied verbatim, so their flag strings are byte-for-byte identical. Only the cell-name prefix changes (MECHC_ → MECHC2_), if you want new names.
- With the MECHC_g_* names kept: byte-identical lines.
- With MECHC2_g_* names: the bytes after the name are identical.

**Your call for 4b:** keep the MECHC_g_ names, or rename to MECHC2_g_. 4b will check this with a diff of those four lines against mechc_cells.md:7-10.

One cost to note: each probe block runs 12× longer. That changes the per-process wall time, not the measurement path.
