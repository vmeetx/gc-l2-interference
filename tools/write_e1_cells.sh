#!/usr/bin/env bash
# write_e1_cells.sh (2026-11-29): writes src/pairs/e1_cells.md, the E1 batch-size cells (confirmatory, both nodes,
# docs/prereg/E1_2026-11-29.md). Run from the worktree root: bash tools/write_e1_cells.sh
set -u -o pipefail
R=$(pwd -P)
[ -f "$R/src/pairs/pairs.cu" ] || { echo "run from the worktree root" >&2; exit 2; }
P="--mode pilot --hp copy64 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1"                       # HBM copy probe, as T2_p_ctl
G="--mode pilot --hp gemm512 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1"   # P1, as T2_g_ctl / rw_g_*
STR="--be stream256 --be-ctas 64 --stop-mem device"                                                      # as T2_*_str_dev
{
    printf '%s\n' \
        '# E1 batch size (docs/prereg/E1_2026-11-29.md). Confirmatory, both nodes (gpu01 and gpu02), one gated job per node.' \
        '# Rule: D1 = cuBLAS gateupM (N 28672, K 4096, bf16; pairs.cu gemm_named, M parsed from the name) at M in {1, 8, 16, 64, 256},' \
        '#   duty 100, on B (92 SMs). Share group: next to the copy64 HBM probe on A (40 SMs); probe-alone control E1_p_ctl.' \
        '#   Harm group: the same M grid next to P1 (gemm512) on A; P1 no-neighbour control E1_g_ctl.' \
        '#   Duty 50 at M = 8 only, both groups. In-batch references: the RW stream (device stop flag) next to the probe and next' \
        '#   to P1 (the M = 1 RW comparison). Flags per group exactly as T2_p_* / T2_g_* (src/pairs/t2_cells.md); 6 cycles.' \
        '# Scored by analysis/e1/e1_score.py (registry id E1); the verdict needs both nodes.'
    echo "CELL E1_p_ctl $P --duty 100 --be none"
    for m in 1 8 16 64 256; do echo "CELL E1_p_gu$m $P --duty 100 --be gateup$m"; done
    echo "CELL E1_p_gu8_d50 $P --duty 50 --be gateup8"
    echo "CELL E1_p_str $P --duty 100 $STR"
    echo "CELL E1_g_ctl $G --duty 100 --be none"
    for m in 1 8 16 64 256; do echo "CELL E1_g_gu$m $G --duty 100 --be gateup$m"; done
    echo "CELL E1_g_gu8_d50 $G --duty 50 --be gateup8"
    echo "CELL E1_g_str $G --duty 100 $STR"
} > "$R/src/pairs/e1_cells.md" || exit 3
echo "WROTE e1=$(grep -c '^CELL' "$R/src/pairs/e1_cells.md")"
