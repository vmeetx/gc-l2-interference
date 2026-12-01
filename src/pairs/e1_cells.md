# E1 batch size (docs/prereg/E1_2026-11-29.md). Confirmatory, both nodes (gpu01 and gpu02), one gated job per node.
# Rule: D1 = cuBLAS gateupM (N 28672, K 4096, bf16; pairs.cu gemm_named, M parsed from the name) at M in {1, 8, 16, 64, 256},
#   duty 100, on B (92 SMs). Share group: next to the copy64 HBM probe on A (40 SMs); probe-alone control E1_p_ctl.
#   Harm group: the same M grid next to P1 (gemm512) on A; P1 no-neighbour control E1_g_ctl.
#   Duty 50 at M = 8 only, both groups. In-batch references: the RW stream (device stop flag) next to the probe and next
#   to P1 (the M = 1 RW comparison). Flags per group exactly as T2_p_* / T2_g_* (src/pairs/t2_cells.md); 6 cycles.
# Scored by analysis/e1/e1_score.py (registry id E1); the verdict needs both nodes.
CELL E1_p_ctl --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be none
CELL E1_p_gu1 --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be gateup1
CELL E1_p_gu8 --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be gateup8
CELL E1_p_gu16 --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be gateup16
CELL E1_p_gu64 --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be gateup64
CELL E1_p_gu256 --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be gateup256
CELL E1_p_gu8_d50 --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 50 --be gateup8
CELL E1_p_str --mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1 --duty 100 --be stream256 --be-ctas 64 --stop-mem device
CELL E1_g_ctl --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 100 --be none
CELL E1_g_gu1 --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 100 --be gateup1
CELL E1_g_gu8 --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 100 --be gateup8
CELL E1_g_gu16 --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 100 --be gateup16
CELL E1_g_gu64 --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 100 --be gateup64
CELL E1_g_gu256 --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 100 --be gateup256
CELL E1_g_gu8_d50 --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 50 --be gateup8
CELL E1_g_str --mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1 --duty 100 --be stream256 --be-ctas 64 --stop-mem device
