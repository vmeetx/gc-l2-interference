#!/bin/bash
# preflight.sh — static checks on h100_verify_rev14. Compiles and inspects; does NOT run the binary.
# Run from the directory containing h100_verify_rev14.cu:  bash preflight.sh 2>&1 | tee preflight_results.txt
set -e
BIN=h100_verify_rev14
SRC=h100_verify_rev14.cu
MEASURED="k_victim|k_chase|k_concurrent_hops|k_fused_warm_chase"
WARNINGS=()

warn() { echo "WARN: $1"; WARNINGS+=("$1"); }
fail() { echo "FAIL: $1"; exit 1; }

echo "=== 1. BUILD ==="
nvcc -O2 -arch=sm_90 -lcuda -std=c++17 -DNO_GREEN $SRC -o $BIN -Xptxas -v 2> ptxas.log
echo "Build OK"
NV_WARN=$(grep -i "warning" ptxas.log || true)
if [ -n "$NV_WARN" ]; then
    echo "$NV_WARN"
    warn "nvcc/ptxas emitted warnings (see above)"
fi

echo
echo "=== 2. CHECK 1 — spills in measured kernels ==="
# ptxas -v prints spill counts AFTER the 'Compiling entry function' line, not on it.
# Track the current function and flag only non-zero spill counts.
SEEN=$(grep "Compiling entry function" ptxas.log | grep -cE "$MEASURED" || true)
echo "Measured kernels found in ptxas output: $SEEN (expect 4)"
[ "$SEEN" -gt 0 ] || fail "none of the measured kernels appear in ptxas.log — check names"
[ "$SEEN" -eq 4 ] || warn "only $SEEN of 4 measured kernels found in ptxas.log"
SPILL_LINES=$(awk -v pat="$MEASURED" '
    /Compiling entry function/ { cur = $0 }
    /[1-9][0-9]* bytes spill/ && cur ~ pat { print cur " || " $0 }' ptxas.log || true)
if [ -n "$SPILL_LINES" ]; then
    echo "Offending lines:"
    echo "$SPILL_LINES"
    fail "spills present in a measured kernel"
fi
echo "PASS: no spills in measured kernels"

echo
echo "=== 3. CHECK 2 — SASS dump, kernel names ==="
cuobjdump -sass $BIN > sass.txt
grep "Function :" sass.txt | head -30 || true
for k in k_warm k_victim k_fused_warm_chase k_concurrent_hops k_chase; do
    grep -q "Function :.*$k" sass.txt || warn "kernel $k not found in SASS — name mismatch?"
done
echo "Operator: confirm the names above match what you expect before proceeding."

echo
echo "=== 4. CHECK 3 — cache hint per kernel (record for paper; no pass/fail) ==="
for k in k_warm k_victim k_fused_warm_chase k_concurrent_hops; do
    echo "-- $k"
    OPS=$(awk -v k="$k" '$0 ~ "Function : .*"k {f=1; next} /Function : /{f=0} f' sass.txt \
          | grep -oE "LDG[.A-Z0-9]*" | sort | uniq -c || true)
    if [ -z "$OPS" ]; then
        echo "  (no LDG)"
        warn "$k: no LDG instructions — investigate"
    else
        echo "$OPS"
    fi
done

echo
echo "=== 5. CHECK 4 — DCE gate (store present) ==="
for k in k_victim k_chase k_concurrent_hops; do
    STORES=$(awk -v k="$k" '$0 ~ "Function : .*"k {f=1; next} /Function : /{f=0} f' sass.txt \
             | grep -cE "STG|ST\.E" || true)
    echo "$k stores: $STORES"
    [ "$STORES" -gt 0 ] || fail "DCE — $k has no stores (compiler eliminated the chase)"
done
echo "PASS: store present in all timed kernels"

echo
echo "=== 6. CHECK 5 — flush ordering (manual) ==="
grep -n "l2_flush\|measure_hbm_latency\|cudaCtxReset" $SRC || true
# Operator: verify l2_flush appears BEFORE measure_hbm_latency in call order.
# No automatic check: call order across functions is not reliably greppable.

echo
echo "=== 7. CHECK 6 — hardcoded latency literals ==="
LITS=$(grep -n "= 291\|= 691\|= 3\.0" $SRC | grep -vE "^[0-9]+:[[:space:]]*//" || true)
if [ -n "$LITS" ]; then
    echo "$LITS"
    warn "literal assignment(s) above — confirm they are not measurement inputs"
else
    echo "Clean — no hardcoded literals"
fi

echo
echo "=== 8. CHECK 7 — cal_input / no-ladder guard present ==="
GUARD=$(grep -n "cal.input\|cal_input\|no.ladder\|no_ladder" $SRC | head -10 || true)
if [ -z "$GUARD" ]; then
    fail "neither --cal-input nor --no-ladder guard found in $SRC"
fi
echo "$GUARD"

echo
echo "=== 9. SUMMARY ==="
if [ ${#WARNINGS[@]} -eq 0 ]; then
    echo "Zero warnings."
else
    echo "${#WARNINGS[@]} warning(s):"
    for w in "${WARNINGS[@]}"; do echo "  - $w"; done
fi
echo
echo "Change-site lines (grep, not a diff — no baseline is available):"
grep -n "l2_lat\|hbm_lat\|gate_threshold\|cal_input\|no_ladder" $SRC || true
echo
echo "DO NOT RUN THE BINARY. Run pre_flight.sh first."
