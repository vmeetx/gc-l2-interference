#!/usr/bin/env bash
# run_all_tests.sh — unified test runner
# PHASE 1: pre_flight.sh (env + mini-tests, no rho_confirm changes needed)
# PHASE 2: compile rho_confirm_rev6.cu
# PHASE 3: Rev 6 modes — sweep, stressor-only, dump-smid, per-iter-delta, delay sweep
# Read output top-to-bottom: PASS/FAIL/YES/NO tells you whether to proceed to H100.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RHO_SRC="${SCRIPT_DIR}/rho_confirm_rev6.cu"
RHO_BIN="${SCRIPT_DIR}/rho_confirm_rev6"
LOG="${SCRIPT_DIR}/run_all_tests.log"
JSON_OUT="${SCRIPT_DIR}/run_all_tests_results.json"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
pass(){ echo -e "${GREEN}[PASS]${NC} $*"; }
fail(){ echo -e "${RED}[FAIL]${NC} $*"; }
warn(){ echo -e "${YELLOW}[WARN]${NC} $*"; }
info(){ echo -e "${CYAN}[INFO]${NC} $*"; }
header(){ echo; echo -e "${CYAN}══════════════════════════════════════════${NC}"; echo -e "${CYAN}  $*${NC}"; echo -e "${CYAN}══════════════════════════════════════════${NC}"; }

PHASE1_OK=0
PHASE2_OK=0
declare -A RESULTS

# ─── PHASE 1: PRE-FLIGHT ───────────────────────────────────────────────────
header "PHASE 1 — PRE-FLIGHT (environment + mini-tests)"

PF="${SCRIPT_DIR}/pre_flight.sh"
if [[ ! -f "$PF" ]]; then
    fail "pre_flight.sh not found at $PF"
    echo "PHASE1_SKIPPED=YES" >> "$LOG"
else
    chmod +x "$PF"
    info "Running pre_flight.sh ..."
    if bash "$PF" 2>&1 | tee -a "$LOG"; then
        pass "pre_flight.sh completed"
        PHASE1_OK=1
    else
        warn "pre_flight.sh exited non-zero — review output above before continuing"
        PHASE1_OK=1  # non-fatal: continue to Phase 2 so we can see Rev 6 behavior
    fi
fi

# Read Phase 0b anchor from pre_flight_results.json if present
PF_JSON="${SCRIPT_DIR}/pre_flight_results.json"
PASSES_ANCHOR="N/A"
if [[ -f "$PF_JSON" ]]; then
    PASSES_ANCHOR=$(python3 -c "
import json,sys
d=json.load(open('$PF_JSON'))
v=d.get('phase0b',{}).get('passes_for_2x_victim','N/A')
print(v)
" 2>/dev/null || echo "N/A")
    info "Phase 0b anchor from pre_flight: PASSES_FOR_2X_VICTIM=${PASSES_ANCHOR}"
fi

# ─── PHASE 2: COMPILE REV 6 ────────────────────────────────────────────────
header "PHASE 2 — COMPILE rho_confirm_rev6.cu"

if [[ ! -f "$RHO_SRC" ]]; then
    fail "rho_confirm_rev6.cu not found at $RHO_SRC"
    echo "Cannot continue without source. Exiting."
    exit 1
fi

# Detect GPU arch
ARCH=$(python3 -c "
import subprocess, re, sys
try:
    out = subprocess.check_output(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader'],
                                   stderr=subprocess.DEVNULL).decode().strip().split('\n')[0]
    major,minor = out.strip().split('.')
    print(f'sm_{major}{minor}')
except:
    print('sm_86')
" 2>/dev/null || echo "sm_86")
info "Detected arch: $ARCH"

COMPILE_CMD="nvcc -O3 -arch=${ARCH} -o ${RHO_BIN} ${RHO_SRC}"
info "Compile: $COMPILE_CMD"
if eval "$COMPILE_CMD" 2>&1 | tee -a "$LOG"; then
    pass "COMPILE — rho_confirm_rev6 built OK (arch=${ARCH})"
    PHASE2_OK=1
    RESULTS["compile"]="PASS"
else
    fail "COMPILE — nvcc failed. Check $LOG."
    RESULTS["compile"]="FAIL"
    echo
    echo "═══════════════════════════════════════════"
    echo "  COMPILE FAILED — cannot run Phase 3 tests"
    echo "  Fix nvcc errors above, then re-run."
    echo "═══════════════════════════════════════════"
    exit 1
fi

# ─── PHASE 3: REV 6 MODES ──────────────────────────────────────────────────
header "PHASE 3 — REV 6 TEST MODES"

# ── TEST-A: standard run (WS_ABOVE vs WS_BELOW) ───────────────────────────
header "TEST-A  Standard run — delta_above vs delta_below"
info "Measures 17.4% claim. Prints rho distribution and co-location verdict."
echo
if "${RHO_BIN}" 2>&1 | tee -a "$LOG"; then
    pass "TEST-A COMPLETE — review delta_above / rho_mean / co-location line above"
    RESULTS["test_a_standard"]="PASS"
else
    fail "TEST-A FAILED"
    RESULTS["test_a_standard"]="FAIL"
fi

# ── TEST-B: WS sweep (FIX-6 cliff location) ───────────────────────────────
header "TEST-B  WS sweep — cliff location (FIX-6)"
info "8-point sweep: 64 128 256 512 1024 2048 3072 4608 KB"
info "Identifies W_interference onset. Look for delta inflection between points."
echo
SWEEP_CSV="${SCRIPT_DIR}/sweep_results.csv"
if "${RHO_BIN}" --sweep 2>&1 | tee -a "$LOG"; then
    pass "TEST-B COMPLETE"
    RESULTS["test_b_sweep"]="PASS"
    if [[ -f "$SWEEP_CSV" ]]; then
        info "Sweep CSV: $SWEEP_CSV"
        echo
        echo "  WS_KB   delta_above   delta_below   rho_mean"
        echo "  ──────  ───────────   ───────────   ────────"
        python3 -c "
import csv
with open('$SWEEP_CSV') as f:
    for row in csv.DictReader(f):
        print(f\"  {row.get('ws_kb','?'):>6}  {row.get('delta_above','?'):>11}   {row.get('delta_below','?'):>11}   {row.get('rho_mean','?'):>8}\")
" 2>/dev/null || cat "$SWEEP_CSV"
    fi
else
    fail "TEST-B FAILED"
    RESULTS["test_b_sweep"]="FAIL"
fi

# ── TEST-C: stressor-only (Phase 0b duration anchor) ──────────────────────
header "TEST-C  Stressor-only — Phase 0b duration anchor (FIX for H100)"
info "Measures per-pass stressor duration at WS=4608KB."
info "Output: PER_PASS_MS and PASSES_FOR_2X_VICTIM."
info "This anchors STRESSOR_PASSES for H100 concurrent window."
echo
if "${RHO_BIN}" --stressor-only 2>&1 | tee -a "$LOG"; then
    pass "TEST-C COMPLETE — note PER_PASS_MS and PASSES_FOR_2X_VICTIM above"
    RESULTS["test_c_stressor_only"]="PASS"
else
    fail "TEST-C FAILED"
    RESULTS["test_c_stressor_only"]="FAIL"
fi

# ── TEST-D: dump-smid (raw smid arrays + SM uniqueness) ───────────────────
header "TEST-D  dump-smid — raw per-iteration smid + SM uniqueness (FIX-2 validation)"
info "Prints smid_v[i] and smid_s[i] for first 20 iterations."
info "YES/NO: did any iteration see smid_v == smid_s?"
info "On GA107: YES = SM reuse (not co-location). Expected behavior."
info "Confirms FIX-2 instrumentation is capturing per-iteration data."
echo
if "${RHO_BIN}" --dump-smid 2>&1 | tee -a "$LOG"; then
    pass "TEST-D COMPLETE — review SM reuse line above"
    RESULTS["test_d_dump_smid"]="PASS"
else
    fail "TEST-D FAILED"
    RESULTS["test_d_dump_smid"]="FAIL"
fi

# ── TEST-E: per-iter-delta (CV population check) ──────────────────────────
header "TEST-E  per-iter-delta — CV population check (TEST-6)"
info "Checks whether delta distribution is unimodal or bimodal."
info "Bimodal = two populations mixing (ρ=0 and ρ=1 have different means)."
info "On GA107 with sequential execution: expect roughly unimodal (one mechanism)."
echo
if "${RHO_BIN}" --per-iter-delta 2>&1 | tee -a "$LOG"; then
    pass "TEST-E COMPLETE — review CV and population split above"
    RESULTS["test_e_per_iter_delta"]="PASS"
else
    fail "TEST-E FAILED"
    RESULTS["test_e_per_iter_delta"]="FAIL"
fi

# ── TEST-F: delay sweep (memory controller residual, TEST-4) ──────────────
header "TEST-F  delay sweep — memory controller residual state (TEST-4)"
info "Runs rho_confirm with increasing stressor→victim delay."
info "If delta falls as delay grows: stressor leaves controller in degraded state."
info "If delta is flat: interference is pure eviction persistence, not controller state."
info "Delays: 0 2 5 10 20 50 ms"
echo

DELAY_LOG="${SCRIPT_DIR}/delay_sweep.csv"
echo "delay_ms,delta_above,rho_mean" > "$DELAY_LOG"

DELAY_OK=1
for DELAY_MS in 0 2 5 10 20 50; do
    info "  delay=${DELAY_MS}ms ..."
    ROW=$("${RHO_BIN}" --delay-ms "$DELAY_MS" 2>/dev/null | \
          grep -E 'delta_above|rho_mean' | \
          awk -F': ' '{printf "%s ", $2}' | \
          awk '{print $1","$2}' 2>/dev/null || echo "ERR,ERR")
    echo "${DELAY_MS},${ROW}" >> "$DELAY_LOG"
    echo "    delay=${DELAY_MS}ms → delta_above,rho_mean = ${ROW}"
done

echo
echo "  delay_ms  delta_above  rho_mean"
echo "  ────────  ───────────  ────────"
python3 -c "
import csv
with open('$DELAY_LOG') as f:
    for row in csv.DictReader(f):
        print(f\"  {row.get('delay_ms','?'):>8}  {row.get('delta_above','?'):>11}  {row.get('rho_mean','?'):>8}\")
" 2>/dev/null || cat "$DELAY_LOG"

echo
info "Interpret: flat delta across delays → pure eviction persistence"
info "Interpret: falling delta → memory controller residual contributes"
info "Either way: residual_controller_state = 'unquantified' until slope is zero"
RESULTS["test_f_delay_sweep"]="DONE"
pass "TEST-F COMPLETE — delay_sweep.csv written"

# ─── SUMMARY ───────────────────────────────────────────────────────────────
header "SUMMARY"

echo
echo "  Phase 1 (pre_flight):    $([ $PHASE1_OK -eq 1 ] && echo 'RAN' || echo 'SKIPPED')"
echo "  Phase 2 (compile):       ${RESULTS[compile]:-?}"
echo
echo "  TEST-A  standard run:    ${RESULTS[test_a_standard]:-?}"
echo "  TEST-B  WS sweep:        ${RESULTS[test_b_sweep]:-?}"
echo "  TEST-C  stressor-only:   ${RESULTS[test_c_stressor_only]:-?}"
echo "  TEST-D  dump-smid:       ${RESULTS[test_d_dump_smid]:-?}"
echo "  TEST-E  per-iter-delta:  ${RESULTS[test_e_per_iter_delta]:-?}"
echo "  TEST-F  delay-sweep:     ${RESULTS[test_f_delay_sweep]:-?}"
echo

# Write JSON summary
python3 -c "
import json, datetime
results = $(python3 -c "
r = {k:v for k,v in [
    ('compile','${RESULTS[compile]:-?}'),
    ('test_a_standard','${RESULTS[test_a_standard]:-?}'),
    ('test_b_sweep','${RESULTS[test_b_sweep]:-?}'),
    ('test_c_stressor_only','${RESULTS[test_c_stressor_only]:-?}'),
    ('test_d_dump_smid','${RESULTS[test_d_dump_smid]:-?}'),
    ('test_e_per_iter_delta','${RESULTS[test_e_per_iter_delta]:-?}'),
    ('test_f_delay_sweep','${RESULTS[test_f_delay_sweep]:-?}'),
]}
import json; print(json.dumps(r))
")
out = {
    'run_date': '$(date -Iseconds)',
    'phase0b_anchor': '${PASSES_ANCHOR}',
    'results': results,
    'output_files': {
        'sweep_csv': '${SWEEP_CSV}',
        'delay_csv': '${DELAY_LOG}',
        'log': '${LOG}',
    }
}
with open('${JSON_OUT}','w') as f:
    json.dump(out, f, indent=2)
print('JSON written: ${JSON_OUT}')
" 2>/dev/null || warn "JSON summary write failed (non-fatal)"

echo
echo "  Outputs:"
echo "    run_all_tests.log           — full stdout"
echo "    run_all_tests_results.json  — machine-readable summary"
echo "    sweep_results.csv           — TEST-B WS cliff data"
echo "    delay_sweep.csv             — TEST-F controller residual data"
echo "    pre_flight_results.json     — Phase 0b anchor + env checks"
echo

# ─── H100 READINESS GATE ───────────────────────────────────────────────────
header "H100 READINESS GATE"
echo
echo "  Before committing H100 PBS script, confirm ALL of the following:"
echo
echo "  [ ] COMPILE = PASS                  (Phase 2)"
echo "  [ ] CLOCK_STATE = PASS              (pre_flight ENV-3)"
echo "  [ ] BARSYNC_OVERHEAD_NS < 10        (pre_flight TEST-1)"
echo "  [ ] COLOC_ACHIEVED = YES or NO      (pre_flight ENV-6)"
echo "      YES → GA107 can reuse SMs, H100 Green Contexts forces ρ=0"
echo "      NO  → expected on WSL; H100 still valid via Green Contexts"
echo "  [ ] PASSES_FOR_2X_VICTIM is a number (pre_flight TEST-7 / TEST-C)"
echo "      Use this to anchor STRESSOR_PASSES in H100 backend"
echo "  [ ] sweep shows cliff between 256KB and 4608KB (TEST-B)"
echo "      If flat: W_interference claim needs revision"
echo "  [ ] delay sweep: flat OR interpretable slope (TEST-F)"
echo "      Flat → residual_controller_state confirmed unquantified but not dominant"
echo "      Rising slope → controller residual is real and must be addressed"
echo "  [ ] delta_above > delta_below in standard run (TEST-A)"
echo "      The 17.4% signal must replicate"
echo
info "All gates green? Commit H100 PBS script and book session."
info "Any gate red? Fix before booking — H100 time is non-refundable."
echo
