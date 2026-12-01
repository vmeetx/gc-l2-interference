# REPRO_RW cells (draft prereg docs/prereg/REPRO_RW_2026-11-29.md): reproduce the RW cells behind CL-01, CL-02, CL-09.
# Superset of t2_cells.md: its 6 lines are copied verbatim (t2_score.py reads only its own cells, l.83), plus the two D1 cells
# RW had and T2 lacks (rw_p_gu, rw_g_gu of analysis/rw/rw_cells.md l.6,8) with T2's check flags. One job serves both.
CELL T2_p_ctl --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be none
CELL T2_p_str_host --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be stream256 --be-ctas 64 --stop-mem host
CELL T2_p_str_dev --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be stream256 --be-ctas 64 --stop-mem device
CELL T2_g_ctl --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be none
CELL T2_g_str_host --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be stream256 --be-ctas 64 --stop-mem host
CELL T2_g_str_dev --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be stream256 --be-ctas 64 --stop-mem device
CELL REPRO_p_gu --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be gateup1
CELL REPRO_g_gu --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be gateup1
