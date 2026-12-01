# DIAG_D1 (29 Nov; organiser entry 29). DIAGNOSTIC, never scored (d1_busy.py prints min / p10 / median be_busy_frac and FAIL
# counts per cell; no verdict). E1's gu1 and gu256 cells, flags exactly as e1_cells.md:9,13,17,21; clock sampler off (as E1).
# chain_t "SMOKE DIAG_D1": gpu01 twice (PAIRS_PIN_GPU=2, then PAIRS_PIN_GPU=!2), gpu02 once (reference); 2 cycles each.
# No D1 preflight here (diag_*): the dropout is the thing being measured.
CELL DIAG_p_gu1 --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be gateup1
CELL DIAG_p_gu256 --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be gateup256
CELL DIAG_g_gu1 --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 100 --be gateup1
CELL DIAG_g_gu256 --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 100 --be gateup256
