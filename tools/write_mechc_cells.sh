#!/usr/bin/env bash
# write_mechc_cells.sh (2026-11-29): writes src/pairs/mechc_cells.md, MECHC (confirms C1 only; docs/prereg/MECHC_2026-11-29.md).
# Run from the worktree root: bash tools/write_mechc_cells.sh
set -u -o pipefail
R=$(pwd -P)
[ -f "$R/src/pairs/pairs.cu" ] || { echo "run from the worktree root" >&2; exit 2; }
P="--mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1"                       # probe, as MECHX2_p_*
G="--mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1"   # P1, as MECHX2_g_*
TW="--be twin_gemv --tw-vec 16 --tw-threads 256"
{
    printf '%s\n' \
        '# MECHC (docs/prereg/MECHC_2026-11-29.md): confirms C1 only. Both nodes in parallel, one gated job per node, 8 cycles.' \
        '# Same build and code paths as MECHX2a (src/pairs/mechx2a_cells.md): twin gemv 16 B, T 256; U4 C2 and U8 C2/C3 are' \
        '#   order=exact in twin_sass_gate.sh. Exact bif (92 SMs): U4 C2 3,014,656 B; U8 C2 6,029,312 B; U8 C3 9,043,968 B.' \
        '# P1 group (claimed, C1): P1 control, twin U4 C2 (3 MB), twin U8 C3 (9 MB), D1 reference.' \
        '# Probe group (NOT claimed; descriptive; same-batch basis for a later C2 confirmation): probe control, twin U4 C2,' \
        '#   twin U8 C2, twin U8 C3, D1 reference. Its U4 C2 / U8 C3 cells also give the HBM-peak sums for the P1 twin cells.'
    echo "CELL MECHC_g_ctl $G --be none"
    echo "CELL MECHC_g_tw_v16_u4_c2 $G $TW --tw-unroll 4 --tw-ctas-sm 2"
    echo "CELL MECHC_g_tw_v16_u8_c3 $G $TW --tw-unroll 8 --tw-ctas-sm 3"
    echo "CELL MECHC_g_d1 $G --be gateup1"
    echo "CELL MECHC_p_ctl $P --be none"
    echo "CELL MECHC_p_tw_v16_u4_c2 $P $TW --tw-unroll 4 --tw-ctas-sm 2"
    echo "CELL MECHC_p_tw_v16_u8_c2 $P $TW --tw-unroll 8 --tw-ctas-sm 2"
    echo "CELL MECHC_p_tw_v16_u8_c3 $P $TW --tw-unroll 8 --tw-ctas-sm 3"
    echo "CELL MECHC_p_d1 $P --be gateup1"
} > "$R/src/pairs/mechc_cells.md" || exit 3
echo "WROTE mechc=$(grep -c '^CELL' "$R/src/pairs/mechc_cells.md")"
