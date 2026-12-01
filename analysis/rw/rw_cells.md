# RW / GAP (docs/prereg/RW_2026-11-09.md): split 40/92, 6 cycles. P1 = gemm512 (hp, d3_none_off flags), D1 = gateup1, probe = copy64.
# Stream be: k_stream (read-only) stream256 --be-ctas 64 (8*64 divides n_wt = 2^17, reuse factor 1; solo 1.749 TB/s read,
# data/pairs2/pilot_83e7f82/pbs_45901.mgmt01.log:97 via analysis/pairs2/stream_cells_gcd.md:15).
CELL rw_g_ctl --mode pilot --hp gemm512 --be none --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL rw_g_str --mode pilot --hp gemm512 --be stream256 --be-ctas 64 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL rw_g_gu --mode pilot --hp gemm512 --be gateup1 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1
CELL rw_p_str --mode pilot --hp copy64 --be stream256 --be-ctas 64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL rw_p_gu --mode pilot --hp copy64 --be gateup1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
CELL rw_p_ctl --mode pilot --hp copy64 --be none --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1
