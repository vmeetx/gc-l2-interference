#!/bin/bash
# sass_check.sh — compile rev15 and record the LDG variants emitted by each timed kernel.
# Run on the cluster from the directory containing h100_verify_rev15.cu:
#   bash sass_check.sh 2>&1 | tee sass_check_results.txt
# Writes: sass.txt (full dump), sass_ldg.txt (per-kernel counts), sass_ldg.json (for the paper).
set -e
SRC=h100_verify_rev15.cu
BIN=h100_verify_rev15
# Kernel names as they exist in the source. k_ladder and k_chase_warm do not exist:
# the ladder uses k_chase; the warm-then-time kernel is k_fused_warm_chase.
KERNELS="k_chase k_warm k_victim k_fused_warm_chase k_concurrent_hops"

echo "=== BUILD ==="
nvcc -O2 -arch=sm_90 -lcuda -std=c++17 -DNO_GREEN $SRC -o $BIN
echo "Build OK"

echo "=== SASS DUMP ==="
cuobjdump -sass $BIN > sass.txt
echo "Function lines:"
grep "Function :" sass.txt || true

echo "=== LDG VARIANTS PER KERNEL ===" | tee sass_ldg.txt
JSON="{"
SEP=""
for k in $KERNELS; do
    BLOCK=$(awk -v k="$k" '$0 ~ "Function : .*"k {f=1; next} /Function : /{f=0} f' sass.txt)
    if [ -z "$BLOCK" ]; then
        echo "$k: NOT FOUND in SASS" | tee -a sass_ldg.txt
        JSON="$JSON$SEP\"$k\": \"not_found\""
        SEP=", "
        continue
    fi
    echo "-- $k" | tee -a sass_ldg.txt
    VARIANTS=$(echo "$BLOCK" | grep -oE "LDG[.A-Z0-9]*" | sort | uniq -c || true)
    TOTAL=$(echo "$BLOCK" | grep -c "LDG" || true)
    if [ -z "$VARIANTS" ]; then
        echo "  (no LDG loads)" | tee -a sass_ldg.txt
        JSON="$JSON$SEP\"$k\": {\"total_ldg\": 0, \"variants\": {}}"
    else
        echo "$VARIANTS" | tee -a sass_ldg.txt
        echo "  total LDG lines: $TOTAL" | tee -a sass_ldg.txt
        VJSON=$(echo "$VARIANTS" | awk '{gsub(/"/,"",$2); printf "%s\"%s\": %s", (NR>1?", ":""), $2, $1}')
        JSON="$JSON$SEP\"$k\": {\"total_ldg\": $TOTAL, \"variants\": {$VJSON}}"
    fi
    SEP=", "
done
JSON="$JSON}"
echo "$JSON" > sass_ldg.json

echo
echo "=== WRITTEN ==="
echo "sass.txt, sass_ldg.txt, sass_ldg.json"
echo "Record the variant names in the paper from sass_ldg.txt. The check is not a pass/fail gate:"
echo "the variant in each kernel is a property of the binary, not a requirement."
echo "DO NOT PUBLISH with the [SASS: verify post-compile] comment still in the source."
