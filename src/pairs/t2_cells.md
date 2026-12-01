# T2 cells (prereg T2): RW cells rw_p_ctl/rw_p_str/rw_g_ctl/rw_g_str (analysis/rw/rw_cells.md l.4-9), stop flag host vs device.
CELL T2_p_ctl --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be none
CELL T2_p_str_host --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be stream256 --be-ctas 64 --stop-mem host
CELL T2_p_str_dev --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be stream256 --be-ctas 64 --stop-mem device
CELL T2_g_ctl --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be none
CELL T2_g_str_host --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be stream256 --be-ctas 64 --stop-mem host
CELL T2_g_str_dev --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be stream256 --be-ctas 64 --stop-mem device
