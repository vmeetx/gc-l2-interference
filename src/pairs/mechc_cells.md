# MECHC (docs/prereg/MECHC_2026-11-29.md): confirms C1 only. Both nodes in parallel, one gated job per node, 8 cycles.
# Same build and code paths as MECHX2a (src/pairs/mechx2a_cells.md): twin gemv 16 B, T 256; U4 C2 and U8 C2/C3 are
#   order=exact in twin_sass_gate.sh. Exact bif (92 SMs): U4 C2 3,014,656 B; U8 C2 6,029,312 B; U8 C3 9,043,968 B.
# P1 group (claimed, C1): P1 control, twin U4 C2 (3 MB), twin U8 C3 (9 MB), D1 reference.
# Probe group (NOT claimed; descriptive; same-batch basis for a later C2 confirmation): probe control, twin U4 C2,
#   twin U8 C2, twin U8 C3, D1 reference. Its U4 C2 / U8 C3 cells also give the HBM-peak sums for the P1 twin cells.
CELL MECHC_g_ctl --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be none
CELL MECHC_g_tw_v16_u4_c2 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 4 --tw-ctas-sm 2
CELL MECHC_g_tw_v16_u8_c3 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 3
CELL MECHC_g_d1 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be gateup1
CELL MECHC_p_ctl --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be none
CELL MECHC_p_tw_v16_u4_c2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 4 --tw-ctas-sm 2
CELL MECHC_p_tw_v16_u8_c2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 2
CELL MECHC_p_tw_v16_u8_c3 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 3
CELL MECHC_p_d1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be gateup1
