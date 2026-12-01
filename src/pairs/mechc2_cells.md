# MECHC2 (docs/prereg/MECHC2_2026-11-30.md): C1 rerun with a window-matched validity sum. Both nodes in parallel, one gated job per node, 8 cycles.
# P1 group: flags byte-identical to src/pairs/mechc_cells.md:7-10 (names MECHC_ -> MECHC2_ only).
# Probe group: MECHC probe flags + --clk-burst 240 on every cell (p_ctl included), so each probe block holds >= 100 neighbour GEMMs
#   (MECHC worst cell p_tw_v16_u4_c2: 8.8 GEMMs per 20-launch block -> 240 x 0.44 = 105.6; edge error <= 0.019). p_tw_v16_u8_c2 dropped.
CELL MECHC2_g_ctl --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be none
CELL MECHC2_g_tw_v16_u4_c2 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 4 --tw-ctas-sm 2
CELL MECHC2_g_tw_v16_u8_c3 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 3
CELL MECHC2_g_d1 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be gateup1
CELL MECHC2_p_ctl --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be none --clk-burst 240
CELL MECHC2_p_tw_v16_u4_c2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 4 --tw-ctas-sm 2 --clk-burst 240
CELL MECHC2_p_tw_v16_u8_c3 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 3 --clk-burst 240
CELL MECHC2_p_d1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be gateup1 --clk-burst 240
