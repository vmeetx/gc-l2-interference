#!/bin/bash
# run_matrix.sh — stage-1 matrix runner for xor_probe_v2.
# Usage: bash run_matrix.sh <CUDA_VISIBLE_DEVICES> [--force] [--outdir DIR]
# Loops axis x load x rep: {cold,twosm,atomic,chase} x {0,50,100} x 3 reps, one fresh process per run.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$HERE/xor_probe_v2"
LOCKFILE="$HERE/.run_matrix.lock"
OUTDIR="$HERE/results"
FORCE=0
GPU="${1:-}"
shift || true
while [ $# -gt 0 ]; do
    case "$1" in
        --force) FORCE=1 ;;
        --outdir) shift; OUTDIR="$1" ;;
    esac
    shift
done
if [ -z "$GPU" ]; then echo "usage: $0 <CUDA_VISIBLE_DEVICES> [--force] [--outdir DIR]"; exit 1; fi
if [ ! -x "$BIN" ]; then echo "missing $BIN — build it first (see README.md)"; exit 1; fi

# SASS build gate (L1 survival + L2 ordering): delegated to check_sass.sh, which does real
# per-function attribution of cuobjdump -sass output (not grep -A5). A stale binary or a future
# regression fails here, not silently in the data. See check_sass.sh for what GATE_SASS/GATE_ORDER
# actually check and their limits (GATE_ORDER is a text-pattern heuristic, not a dataflow proof).
if [ ! -f "$HERE/check_sass.sh" ]; then echo "missing $HERE/check_sass.sh"; exit 1; fi
bash "$HERE/check_sass.sh" "$BIN" || exit 1

mkdir -p "$OUTDIR"
ATTEMPTS="$OUTDIR/attempts.tsv"
[ -f "$ATTEMPTS" ] || echo -e "ts\taxis\tload\trep\tgpu\trc\tnote" > "$ATTEMPTS"

export CUDA_VISIBLE_DEVICES="$GPU"

util_pct() {
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' '
}

AXES=(cold twosm atomic chase)
LOADS=(0 50 100)
REPS=3

(
flock -n 200 || { echo "another run_matrix.sh holds the lock; exiting"; exit 1; }

for axis in "${AXES[@]}"; do
    for load in "${LOADS[@]}"; do
        for rep in $(seq 1 $REPS); do
            U=$(util_pct)
            if [ -n "$U" ] && [ "$U" -gt 10 ] && [ "$FORCE" -ne 1 ]; then
                echo "$(date): GPU $GPU at ${U}% utilization, refusing without --force"
                echo -e "$(date -Iseconds)\t$axis\t$load\t$rep\t$GPU\tSKIP\tutil_${U}pct" >> "$ATTEMPTS"
                continue
            fi
            echo "$(date): nvidia-smi before axis=$axis load=$load rep=$rep"
            nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -i "$GPU"
            SEED=$(( $(date +%s) ^ RANDOM ))
            "$BIN" --outdir "$OUTDIR" --axis "$axis" --load "$load" --seed "$SEED"
            RC=$?
            echo "$(date): nvidia-smi after axis=$axis load=$load rep=$rep rc=$RC"
            nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -i "$GPU"
            echo -e "$(date -Iseconds)\t$axis\t$load\t$rep\t$GPU\t$RC\t-" >> "$ATTEMPTS"
        done
    done
done
) 200>"$LOCKFILE"

echo "matrix complete; attempts logged to $ATTEMPTS"
echo "next: python3 $HERE/analyze_xor.py --outdir $OUTDIR/analysis $OUTDIR/*/"
