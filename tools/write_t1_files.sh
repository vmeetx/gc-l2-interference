#!/usr/bin/env bash
# EXPLORATORY one-shot (rev 2, 2026-11-28): SMOKE/T1/T2 cells files, SUMS, registry rows, deploy t2 block.
# rev 3 (2026-11-29): --clk-burst 500 on every spin and T1 cell (T1 amendment 2026-11-29); cold_log unchanged.
# Run from the worktree root: bash tools/write_t1_files.sh (moved from src/pairs/scratch/ 2026-11-29)
set -u -o pipefail
R=$(pwd -P)
[ -f "$R/src/pairs/pairs.cu" ] || { echo "run from the worktree root" >&2; exit 2; }
G="--mode pilot --hp gemm512 --hp-rotate-b 4 --persist-buf none"
{
    echo "# SMOKE cells (prereg T1SMOKE). Never scored. Each plant carries only the switches its check needs."
    echo "CELL SMOKE_pass $G --blas lt --be stream48 --stop-mem device --clk-spin-a 1 --clk-burst 500 --nan-check 1 --reps 4"   # --blas lt: the only path that runs LT_CPU_REF (pairs.cu:355-359)
    echo "CELL SMOKE_plant_uuid $G --be stream48 --reps 4 --plant uuid"
    for x in nan_before nan_after refill; do echo "CELL SMOKE_plant_$x $G --be stream48 --nan-check 1 --reps 4 --plant $x"; done
    for x in spin_smid spin_starve; do echo "CELL SMOKE_plant_$x $G --be stream48 --clk-spin-a 1 --clk-burst 500 --reps 4 --plant $x"; done
    echo "CELL SMOKE_plant_mapped_reads $G --be stream48 --stop-mem device --reps 4 --plant mapped_reads"
} > "$R/src/pairs/t1_smoke_cells.md" || exit 3
t1() {
    echo "# T1 cells (prereg T1). P1 = gemm512 on A (40 SMs); neighbours on B (92 SMs). 16 blocks/process (8 solo, 8 co)."
    echo "CELL T1_solo_spin0 $G --be none --clk-spin-a 0 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16"
    echo "CELL T1_solo_spin1 $G --be none --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16"
    echo "CELL T1_stream_spin1 $G --be stream48 --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16"
    echo "CELL T1_d1_spin0 $G --be gateup1 --clk-spin-a 0 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16"
    echo "CELL T1_d1_spin1 $G --be gateup1 --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16"
    echo "CELL T1_fma_spin1 $G --be fma --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16"
    echo "CELL T1_g8k_spin1 $G --be gemm8192 --duty 100 --clk-spin-a 1 --clk-burst 500 --nan-check 1 --log-smid 1 --reps 16"
}
t1 > "$R/src/pairs/t1_cells.md" || exit 3
{ t1; echo "CELL T1_cold_log $G --be none --clk-spin-a 0 --cold-start 10 --reps 4"; } > "$R/src/pairs/t1_cells_gpu01.md" || exit 3
P="--mode pilot --hp copy64 --duty 100 --hp-rotate-b 1 --reps 16 --mem-check 1 --log-smid 1"
Q="--mode pilot --hp gemm512 --duty 100 --hp-rotate-b 4 --reps 16 --persist-buf none --mem-check 1 --log-smid 1"
S="--be stream256 --be-ctas 64"
{
    echo "# T2 cells (prereg T2): RW cells rw_p_ctl/rw_p_str/rw_g_ctl/rw_g_str (analysis/rw/rw_cells.md l.4-9), stop flag host vs device."
    echo "CELL T2_p_ctl $P --be none"
    echo "CELL T2_p_str_host $P $S --stop-mem host"
    echo "CELL T2_p_str_dev $P $S --stop-mem device"
    echo "CELL T2_g_ctl $Q --be none"
    echo "CELL T2_g_str_host $Q $S --stop-mem host"
    echo "CELL T2_g_str_dev $Q $S --stop-mem device"
} > "$R/src/pairs/t2_cells.md" || exit 3
( cd "$R/analysis/t1" && sha256sum t1_score.py smoke_check.py > SHA256SUMS && sha256sum -c --quiet SHA256SUMS ) || exit 3
( cd "$R/analysis/t2" && sha256sum t2_score.py > SHA256SUMS && sha256sum -c --quiet SHA256SUMS ) || exit 3
REG="$R/src/pairs/gated_registry.tsv"
grep -q "^T2	" "$REG" || printf 'T2\tdocs/prereg/T2_2026-11-28.md\tanalysis/t2/t2_score.py\tanalysis/t2/SHA256SUMS\n' >> "$REG" || exit 3
D="$R/tools/deploy.sh"
if ! grep -q 'analysis/t2' "$D"; then
    awk '{ print } /^if \[ -d "\$BASE\/x_\$COMMIT\/analysis\/t1" \]; then/ { f = 1 } f && /^fi$/ && !done {
        print "if [ -d \"$BASE/x_$COMMIT/analysis/t2\" ]; then   # T2 (archive includes analysis/t2 analysis/rw analysis/pairs4 docs/prereg/T2_2026-11-28.md)"
        print "    cp \"$BASE/x_$COMMIT\"/analysis/t2/t2_score.py \"$BASE/\" || fail \"flat-copy t2\""
        print "    (cd \"$BASE/x_$COMMIT/analysis/t2\" && sha256sum -c SHA256SUMS > /dev/null) || fail \"t2 SHA256SUMS\""
        print "fi"; done = 1 }' "$D" > "$D.new" || exit 3
    mv "$D.new" "$D" || exit 3
fi
bash -n "$D" || exit 4
echo "WROTE smoke=$(grep -c '^CELL' "$R/src/pairs/t1_smoke_cells.md") t1=$(grep -c '^CELL' "$R/src/pairs/t1_cells.md") t1_gpu01=$(grep -c '^CELL' "$R/src/pairs/t1_cells_gpu01.md") t2=$(grep -c '^CELL' "$R/src/pairs/t2_cells.md")"
grep -E '^T' "$REG"
grep -n 'analysis/t[12]' "$D"
