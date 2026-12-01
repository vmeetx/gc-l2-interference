# MECHX2a EXPLORATORY pilot (no prereg, no verdict). Probe copy64 / P1 gemm512 on A (40 SMs), neighbour on B (92 SMs).
# Instance choice (twin_sass_gate.sh on the sm_90 build, 2026-11-29): only order=exact instances in cells. At 16 B gemv:
#   U8 exact (62 regs, no spill); U16 upper_bound (gemv and stream: consumer before the 16th weight LDG) -> NOT used.
#   C 2/3/4 CTAs/SM at T 256: residency is measured per process (meta twin_residency) and TWIN_OCC is fatal if the
#   computed occupancy is short; predicted from 62 regs + 16 KiB smem: 4 CTAs/SM fit (65536 regs, 1024 threads) (INFERRED).
# Exact bif = C x 256 x U x 16 B x 92 SMs: U4C2 3,014,656; U8C2 6,029,312; U8C3 9,043,968; U8C4 12,058,624.
# LEVER LEVELS (twin gemv next to P1), chosen before any run from src/pairs/scratch/mechx_1645.csv (batch
#   runs/gated_gpu01_g2_20261129_1645, organiser entry 24), exact gemv instances only, solo BW within 5%:
#   L1 = v16 U4 C2 (bif 3.01 MB, solo 2315.38 GB/s), L2 = v16 U8 C2 (bif 6.03 MB, solo 2346.16 GB/s): 1.3% apart.
#   No other exact gemv bif level in 1645 lies within 5% of these (next exact gemv group is 1346-1368 GB/s, all at 0.75 MB).
#   L3 = v16 U8 C3 (9.04 MB) and L4 = v16 U8 C4 (12.06 MB) have no 1645 solo; they are PROVISIONAL. Rule, fixed now:
#   a provisional level enters the lever comparison only if its in-batch solo BW (meta be_solo.gbps, mean of its processes)
#   is within 5% of 2330.77 GB/s (mean of the L1/L2 1645 solos), i.e. in [2214.2, 2447.3]; otherwise it is reported and dropped.
#   L1/L2 stay in regardless; their in-batch solos are reported next to the 1645 values.
# TWO ROUTES (added before any run): probe-group v16 U4 C4 has the same exact bif as U8 C2 (6,029,312 B) by more CTAs
#   instead of deeper unroll (U4 exact, 54 regs; C4 residency measured). Equal shares vs the probe at equal bif => bif is
#   the variable. In the P1 group it is L5 (same bif as L2), PROVISIONAL under the same band rule as L3/L4.
# P1 control: MECHX2_g_ctl (gemm512, --be none, no neighbour) is the P1 group's own no-neighbour control.
CELL MECHX2_p_ctl --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be none
CELL MECHX2_p_d1 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be gateup1
CELL MECHX2_p_tw_gemv_v16_u8_c2 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 2
CELL MECHX2_p_tw_gemv_v16_u8_c3 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 3
CELL MECHX2_p_tw_gemv_v16_u8_c4 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 4
CELL MECHX2_p_tw_gemv_v16_u4_c4 --mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 4 --tw-ctas-sm 4
CELL MECHX2_g_ctl --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be none
CELL MECHX2_g_d1 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be gateup1
CELL MECHX2_g_tw_L1_v16_u4_c2 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 4 --tw-ctas-sm 2
CELL MECHX2_g_tw_L2_v16_u8_c2 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 2
CELL MECHX2_g_tw_L3_v16_u8_c3 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 3
CELL MECHX2_g_tw_L4_v16_u8_c4 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 8 --tw-ctas-sm 4
CELL MECHX2_g_tw_L5_v16_u4_c4 --mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --be twin_gemv --tw-vec 16 --tw-threads 256 --tw-unroll 4 --tw-ctas-sm 4
