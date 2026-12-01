#!/bin/bash
# run_2_1.sh — [2.1] three-victim W_interference. Pre-registered in prereg_2_1.md.
# Run on the cluster, from the directory holding h100_verify_rev15 and the ladder JSON:
#   bash run_2_1.sh 2>&1 | tee run_2_1_log.txt
# Assumes: calibration.json is the JSON from a completed ladder run (Step 0).
set -e
BIN=./h100_verify_rev15
LADDER_JSON=${LADDER_JSON:-calibration.json}
VICTIMS="4.0 14.1 16.0"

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
L2=$(grep '"l2_lat_cyc"'  "$LADDER_JSON" | sed -E 's/.*: *([0-9.eE+-]+).*/\1/')
HBM=$(grep '"hbm_lat_cyc"' "$LADDER_JSON" | sed -E 's/.*: *([0-9.eE+-]+).*/\1/')
AMB=$(grep '"latency_ref_from_ambient"' "$LADDER_JSON" | sed -E 's/.*: *(true|false).*/\1/' || true)
echo "l2_lat=$L2  hbm_lat=$HBM  latency_ref_from_ambient=${AMB:-absent}"
awk -v l="$L2" -v h="$HBM" 'BEGIN { exit (l > 0 && h >= 2.0*l) ? 0 : 1 }' \
    || { echo "ABORT: G1 failed (hbm < 2x l2). Do not proceed."; exit 1; }
if [ "$AMB" = "true" ]; then
    echo "ABORT: latency reference came from the ambient fallback. Preregistration requires a ladder-measured reference."
    exit 1
fi
echo "PASS: ratio $(awk -v l="$L2" -v h="$HBM" 'BEGIN{printf "%.2f", h/l}')x, ladder-measured"

echo "=== STEP 1: three victims ==="
for V in $VICTIMS; do
    echo "--- V = ${V} MiB"
    $BIN --victim-mb "$V" --no-ladder --cal-input "$LADDER_JSON" \
         --output-prefix "victim${V}mb" 2>&1 | tee "run_victim${V}mb.log"
done

echo "=== STEP 2: check G2 for each run ==="
for V in $VICTIMS; do
    J="victim${V}mb.json"
    if [ ! -f "$J" ]; then echo "ABORT: $J not written"; exit 1; fi
    for key in '"complete": true' '"w_interference_low_mb"' '"w_interference_high_mb"'; do
        grep -q "$key" "$J" || { echo "ABORT: $J lacks $key (S11.4b did not complete). Exclude V=$V and report."; exit 1; }
    done
    echo "PASS: $J complete with W_low/W_high"
done

echo "=== STEP 3: analysis ==="
python3 analyze_2_1.py victim4.0mb.json victim14.1mb.json victim16.0mb.json
