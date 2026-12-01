# MECHX EXPLORATORY pilot (MECH Step 2 slim; no prereg, no verdict). Probe copy64 on A (40 SMs), neighbour on B (92 SMs).
# Twin instances at C=2 CTAs/SM, T=256 (defaults); anchor = twin_stream at the RW stream's parameters (16 B, U4, 256 thr, 64 CTAs).
CELL MECHX_p_ctl --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be none
CELL MECHX_d1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be gateup1
CELL MECHX_str --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be stream256 --be-ctas 64 --stop-mem device
CELL MECHX_anchor --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 16 --tw-unroll 4 --tw-threads 256 --tw-grid 64
CELL MECHX_tw_gemv_v4_u1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 4 --tw-unroll 1
CELL MECHX_tw_gemv_v4_u2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 4 --tw-unroll 2
CELL MECHX_tw_gemv_v4_u4 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 4 --tw-unroll 4
CELL MECHX_tw_gemv_v4_u8 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 4 --tw-unroll 8
CELL MECHX_tw_gemv_v8_u1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 8 --tw-unroll 1
CELL MECHX_tw_gemv_v8_u2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 8 --tw-unroll 2
CELL MECHX_tw_gemv_v8_u4 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 8 --tw-unroll 4
CELL MECHX_tw_gemv_v8_u8 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 8 --tw-unroll 8
CELL MECHX_tw_gemv_v16_u1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-unroll 1
CELL MECHX_tw_gemv_v16_u2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-unroll 2
CELL MECHX_tw_gemv_v16_u4 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-unroll 4
CELL MECHX_tw_gemv_v16_u8 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-unroll 8
CELL MECHX_tw_stream_v4_u1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 4 --tw-unroll 1
CELL MECHX_tw_stream_v4_u2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 4 --tw-unroll 2
CELL MECHX_tw_stream_v4_u4 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 4 --tw-unroll 4
CELL MECHX_tw_stream_v4_u8 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 4 --tw-unroll 8
CELL MECHX_tw_stream_v8_u1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 8 --tw-unroll 1
CELL MECHX_tw_stream_v8_u2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 8 --tw-unroll 2
CELL MECHX_tw_stream_v8_u4 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 8 --tw-unroll 4
CELL MECHX_tw_stream_v8_u8 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 8 --tw-unroll 8
CELL MECHX_tw_stream_v16_u1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 16 --tw-unroll 1
CELL MECHX_tw_stream_v16_u2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 16 --tw-unroll 2
CELL MECHX_tw_stream_v16_u4 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 16 --tw-unroll 4
CELL MECHX_tw_stream_v16_u8 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_stream --tw-vec 16 --tw-unroll 8
