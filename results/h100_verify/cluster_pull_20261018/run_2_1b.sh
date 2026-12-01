#!/bin/bash
# run_2_1b.sh — pre-registered section 11.4c pressure sweep, V = 4 and 20 MiB (prereg_2_1b.md, FROZEN).
# Run on the cluster, in the directory holding h100_verify_rev16 and the ladder JSON:
#   LADDER_JSON=calibration.json bash run_2_1b.sh 2>&1 | tee run_2_1b_log.txt
# The ladder JSON must come from a passing ladder run (S_LAT.1 PASS).  The 2.1 scripts are not used.
set -euo pipefail
BIN=./h100_verify_rev16
LADDER_JSON=${LADDER_JSON:-calibration.json}
TS=$(date +%Y%m%d_%H%M)

echo "=== G0: exclusive GPU ==="
PROCS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
if [ "$PROCS" -ne 0 ]; then
    echo "ABORT: $PROCS other compute process(es) on this GPU. Not an exclusive run."
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
    exit 1
fi
echo "PASS: no other compute processes"

echo "=== G1: latency reference separates (ladder JSON: $LADDER_JSON) ==="
[ -f "$LADDER_JSON" ] || { echo "ABORT: $LADDER_JSON not found"; exit 1; }
L2=$(grep '"l2_lat_cyc"' "$LADDER_JSON" | sed -E 's/.*: *([0-9.eE+-]+).*/\1/' || true)
HBM=$(grep '"hbm_lat_cyc"' "$LADDER_JSON" | sed -E 's/.*: *([0-9.eE+-]+).*/\1/' || true)
AMB=$(grep '"latency_ref_from_ambient"' "$LADDER_JSON" | sed -E 's/.*: *(true|false).*/\1/' || true)
echo "l2_lat=$L2  hbm_lat=$HBM  latency_ref_from_ambient=${AMB:-absent}"
[ -n "$L2" ] && [ -n "$HBM" ] || { echo "ABORT: latency keys missing from $LADDER_JSON"; exit 1; }
awk -v l="$L2" -v h="$HBM" 'BEGIN { exit (l > 0 && h >= 2.0*l) ? 0 : 1 }' \
    || { echo "ABORT: G1 failed (hbm < 2x l2)."; exit 1; }
if [ "$AMB" = "true" ]; then
    echo "ABORT: latency reference came from the ambient fallback; prereg needs a ladder-measured reference."
    exit 1
fi
echo "PASS: ratio $(awk -v l="$L2" -v h="$HBM" 'BEGIN{printf "%.2f", h/l}')x, ladder-measured"

echo "=== Sweep: V = 4 and 20 MiB ==="
for V in 4 20; do
    echo "--- V = ${V} MiB"
    $BIN --victim-mb "$V" --no-ladder --cal-input "$LADDER_JSON" --pressure-sweep \
         --output-prefix "sweep_v${V}mb_${TS}" 2>&1 | tee "run_sweep_v${V}mb_${TS}.log"
done

echo "=== Analysis ==="
python3 analyze_2_1b.py "sweep_v4mb_${TS}.json" "sweep_v20mb_${TS}.json" | tee "analysis_2_1b_${TS}.txt"
echo "Done. Logs: run_sweep_v4mb_${TS}.log, run_sweep_v20mb_${TS}.log.  Analysis: analysis_2_1b_${TS}.txt"
