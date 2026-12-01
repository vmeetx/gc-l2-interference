# PAIRS4b cells (docs/prereg/PAIRS4b_2026-11-08.md; PAIRS4 cells + exploratory pr_D1_D2): d3_none_off flag set (8416cda:src/pairs/pilot_cells.md:2) + --mem-check 1; only --hp/--be vary.
# Run: PILOT_CELLS=pairs4b_cells.md PILOT_CYCLES=6 (6 processes per cell, shuffled per cycle by run_pairs.sh --plan pilot).
CELL pr_P1_P2 --mode pilot --hp gemm512 --be prefill_gateup --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL pr_P1_D1 --mode pilot --hp gemm512 --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL pr_P1_D2 --mode pilot --hp gemm512 --be down1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL pr_P2_D1 --mode pilot --hp prefill_gateup --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL pr_P2_D2 --mode pilot --hp prefill_gateup --be down1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL pr_D2_D1 --mode pilot --hp down1 --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL ctl_none --mode pilot --hp gemm512 --be none --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL pr_D1_D2 --mode pilot --hp gateup1 --be down1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
