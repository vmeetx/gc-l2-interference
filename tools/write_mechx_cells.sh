#!/usr/bin/env bash
# write_mechx_cells.sh (2026-11-29): writes src/pairs/mechx_cells.md, the MECHX EXPLORATORY pilot (one node, no verdict).
# Probe = copy64 hp on A (as T2_p_ctl / REPRO_p_gu); every neighbour on B. Each cell's be solo bandwidth comes from the
# in-process be_solo measurement (pairs.cu mode_ab, meta be_solo.gbps), so no separate solo cells.
# Run from the worktree root: bash tools/write_mechx_cells.sh
set -u -o pipefail
R=$(pwd -P)
[ -f "$R/src/pairs/pairs.cu" ] || { echo "run from the worktree root" >&2; exit 2; }
P="--mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1"
{
    echo "# MECHX EXPLORATORY pilot (MECH Step 2 slim; no prereg, no verdict). Probe copy64 on A (40 SMs), neighbour on B (92 SMs)."
    echo "# Twin instances at C=2 CTAs/SM, T=256 (defaults); anchor = twin_stream at the RW stream's parameters (16 B, U4, 256 thr, 64 CTAs)."
    echo "CELL MECHX_p_ctl $P --be none"
    echo "CELL MECHX_d1 $P --be gateup1"
    echo "CELL MECHX_str $P --be stream256 --be-ctas 64 --stop-mem device"
    echo "CELL MECHX_anchor $P --be twin_stream --tw-vec 16 --tw-unroll 4 --tw-threads 256 --tw-grid 64"
    for m in gemv stream; do for v in 4 8 16; do for u in 1 2 4 8; do
        echo "CELL MECHX_tw_${m}_v${v}_u${u} $P --be twin_$m --tw-vec $v --tw-unroll $u"
    done; done; done
} > "$R/src/pairs/mechx_cells.md" || exit 3
echo "WROTE mechx=$(grep -c '^CELL' "$R/src/pairs/mechx_cells.md")"
