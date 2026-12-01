# MECH Phase 1 (docs/prereg/MECH_2026-11-10.md), 6 cycles. Probe = copy64 hp. Families: T0 (split 64/68, identical copy pair,
# be grid = hp copy grid via --be-ctas hp), T1 (split 40/92, k_stream_u read be stream256 --be-ctas 128, --stream-unroll 1/2/4/8),
# G (split 40/92, be gateup1). --be-ctas 128: 8*128 warps divide n_wt = 2^28/(512u) for every u (reuse factor 1); its u=1 solo
# rate is UNCALIBRATED (no u=1 data; INFERRED ~1.2 TB/s from k_stream u=4 calibration 0.94/1.75 TB/s at 32/64 CTAs); measured be_solo is in meta.
# AMENDMENT 1 (prereg): T1 replaced by arms K (hp gemm512) and Y (hp copy64), u {1,4,8} x --be-ctas {64,128,256}, split 40/92.
# AMENDMENT 3: T0 66/66 with --hp-ctas 256 = --be-ctas 256; arms K/Y add u4/u8 at --be-ctas 512; every cell --log-smid 1 (descriptive).
CELL mech_t0_ctl --mode pilot --hp copy64 --hp-ctas 256 --be none --split-a 66 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_t0_cc --mode pilot --hp copy64 --hp-ctas 256 --be copy64 --be-ctas 256 --split-a 66 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_ctl --mode pilot --hp gemm512 --be none --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u1_c64 --mode pilot --hp gemm512 --be stream256 --be-ctas 64 --stream-unroll 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u1_c128 --mode pilot --hp gemm512 --be stream256 --be-ctas 128 --stream-unroll 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u1_c256 --mode pilot --hp gemm512 --be stream256 --be-ctas 256 --stream-unroll 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u4_c64 --mode pilot --hp gemm512 --be stream256 --be-ctas 64 --stream-unroll 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u4_c128 --mode pilot --hp gemm512 --be stream256 --be-ctas 128 --stream-unroll 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u4_c256 --mode pilot --hp gemm512 --be stream256 --be-ctas 256 --stream-unroll 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u8_c64 --mode pilot --hp gemm512 --be stream256 --be-ctas 64 --stream-unroll 8 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u8_c128 --mode pilot --hp gemm512 --be stream256 --be-ctas 128 --stream-unroll 8 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u8_c256 --mode pilot --hp gemm512 --be stream256 --be-ctas 256 --stream-unroll 8 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u4_c512 --mode pilot --hp gemm512 --be stream256 --be-ctas 512 --stream-unroll 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_k_u8_c512 --mode pilot --hp gemm512 --be stream256 --be-ctas 512 --stream-unroll 8 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_ctl --mode pilot --hp copy64 --be none --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u1_c64 --mode pilot --hp copy64 --be stream256 --be-ctas 64 --stream-unroll 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u1_c128 --mode pilot --hp copy64 --be stream256 --be-ctas 128 --stream-unroll 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u1_c256 --mode pilot --hp copy64 --be stream256 --be-ctas 256 --stream-unroll 1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u4_c64 --mode pilot --hp copy64 --be stream256 --be-ctas 64 --stream-unroll 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u4_c128 --mode pilot --hp copy64 --be stream256 --be-ctas 128 --stream-unroll 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u4_c256 --mode pilot --hp copy64 --be stream256 --be-ctas 256 --stream-unroll 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u8_c64 --mode pilot --hp copy64 --be stream256 --be-ctas 64 --stream-unroll 8 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u8_c128 --mode pilot --hp copy64 --be stream256 --be-ctas 128 --stream-unroll 8 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u8_c256 --mode pilot --hp copy64 --be stream256 --be-ctas 256 --stream-unroll 8 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u4_c512 --mode pilot --hp copy64 --be stream256 --be-ctas 512 --stream-unroll 4 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_y_u8_c512 --mode pilot --hp copy64 --be stream256 --be-ctas 512 --stream-unroll 8 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_g_ctl --mode pilot --hp copy64 --be none --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
CELL mech_g_gu --mode pilot --hp copy64 --be gateup1 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1
