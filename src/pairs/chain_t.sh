#!/bin/bash
# chain_t.sh NODE: SMOKE -> T1 -> T2 on one node, one gated job at a time (P6), run from the deploy dir inside tmux on
# the login node. Each step waits for its MANIFEST's RESULT line. T1 runs only after SMOKE_OK; any FAILED or STOPPED
# result stops the chain. When the chain ends it prints a banner and sends a tmux message.
# Usage: bash chain_t.sh gpu01   (run gpu01 and gpu02 in two tmux windows)
# CHAIN_STEPS="SMOKE T2" skips T1 (default "SMOKE T1 T2"). SMOKE always runs first and gates every later step.
# CHAIN_STEPS="SMOKE REPRO": one gated job on repro_rw_cells.md (T2 cells + REPRO_p_gu/REPRO_g_gu) under prereg REPRO,
# scored in the job by repro_score.py (per-node lines; the two-node verdict needs both batches); then t2_score.py on the
# same batch, here on the login node, output in the gated dir next to MANIFEST (SCORE_T2.txt); nothing is written into the batch.
# CHAIN_STEPS="SMOKE MECHX": MECH Step 2 EXPLORATORY pilot (mechx_cells.md, 28 cells x 6 cycles), mechx_explore.py, no verdict.
# CHAIN_STEPS="SMOKE MECHX2": MECHX2a EXPLORATORY pilot (mechx2a_cells.md, 13 cells x 6 cycles), mechx_explore.py, no verdict.
# CHAIN_STEPS="SMOKE E1": E1 batch size (e1_cells.md, 16 cells x 6 cycles) under prereg E1; run on BOTH nodes (one chain per node);
# in-job e1_score.py prints per-node lines (INCOMPLETE alone); the verdict: python3 e1_score.py <gpu01 batch> <gpu02 batch>.
# CHAIN_STEPS="SMOKE MECHC": MECHC confirms C1 (mechc_cells.md, 9 cells x 8 cycles) under prereg MECHC; both nodes in parallel;
# the verdict: python3 mechc_score.py <gpu01 batch> <gpu02 batch>.
# CHAIN_STEPS="SMOKE MECHC2": C1 rerun (mechc2_cells.md, 8 cells x 8 cycles, probe group --clk-burst 240) under prereg MECHC2;
# both nodes in parallel; the verdict: python3 mechc2_score.py <gpu01 batch> <gpu02 batch>.
# CHAIN_STEPS="SMOKE DIAG_D1": DIAGNOSTIC, never scored (diag_d1_cells.md, 4 cells x 2 cycles, d1_busy.py summary): gpu01 runs
# it twice (GATED_PIN_GPU=2, then GATED_PIN_GPU=!2), gpu02 once (reference); a STOPPED/FAILED diag run does not stop the chain.
# NODE_UNFIT (run_gated.pbs D1 preflight: no batch, nothing scored): wait CHAIN_UNFIT_WAIT_S (1800) off the GPU, resubmit;
# at most CHAIN_UNFIT_TRIES (3) submissions per step, then the chain stops with NODE_UNFIT.
# After every step: wait until its job id is gone from qstat (poll CHAIN_QSTAT_POLL_S=10, cap CHAIN_QSTAT_CAP_S=300 -> WAIT_QSTAT).
set -u -o pipefail
NODE=${1:?usage: chain_t.sh gpu01|gpu02}
cd "$(dirname "$0")" || exit 2
LOG=chain_${NODE}_$(date +%Y%m%d_%H%M%S).log
say() { echo "$(date +%T) $*" | tee -a "$LOG"; }
done_msg() { say "CHAIN $NODE END: $*"; tmux display-message "chain $NODE: $*" 2> /dev/null; printf '\a'; exit "${2:-0}"; }
step() {   # step NAME CELLS PREREG CYCLES BUDGET WALL -> sets MAN; STEP_NOSTOP=1: a non-clean RESULT is logged, not fatal
    local out rc try=1 tries=${CHAIN_UNFIT_TRIES:-3}
    while :; do
        out=$(GATED_CYCLES=$4 GATED_BUDGET_S=$5 GATED_WALLTIME=$6 bash run_gated.sh "$2" "$3" "$NODE" 2>&1); rc=$?
        echo "$out" >> "$LOG"
        [ $rc = 0 ] || done_msg "$1 preflight/submit rc=$rc (see $LOG)" 1
        MAN=$(echo "$out" | sed -n 's/^SUBMITTED [0-9]*  manifest //p' | tail -n 1)
        [ -n "$MAN" ] || done_msg "$1 no manifest path in run_gated output" 1
        say "$1 submitted (try $try of $tries): $(echo "$out" | grep '^SUBMITTED')"
        local dl=$(( $(date +%s) + ${CHAIN_WAIT_MAX_S:-21600} ))   # queue + walltime bound: never wait forever
        until grep -q '^RESULT ' "$MAN" 2> /dev/null; do
            [ "$(date +%s)" -lt "$dl" ] || done_msg "CHAIN_WAIT_TIMEOUT $1: no RESULT in $MAN after ${CHAIN_WAIT_MAX_S:-21600}s" 1
            sleep 60
        done
        say "$1 $(grep '^RESULT ' "$MAN")"
        grep -iE '^verdict|VERDICT |^PREFLIGHT (PASS|NODE_UNFIT)' "$MAN" | tee -a "$LOG"
        # The job writes RESULT before PBS has removed it; the next preflight (P6: one gated job per node) must not see it.
        local job; job=$(echo "$out" | sed -n 's/^SUBMITTED \([0-9][0-9]*\) .*/\1/p' | tail -n 1)
        [ -n "$job" ] || done_msg "$1 no job id in SUBMITTED line" 1
        local t0; t0=$(date +%s)
        while ${CHAIN_QSTAT:-qstat} 2> /dev/null < /dev/null | grep -qE "^${job}([.[:space:]]|$)"; do
            [ $(( $(date +%s) - t0 )) -lt "${CHAIN_QSTAT_CAP_S:-300}" ] || done_msg "WAIT_QSTAT $1: job $job still in qstat after ${CHAIN_QSTAT_CAP_S:-300}s" 1
            sleep "${CHAIN_QSTAT_POLL_S:-10}"
        done
        say "$1 job $job gone from qstat after $(( $(date +%s) - t0 ))s"
        grep -q '^RESULT failed=0 stopped=NODE_UNFIT' "$MAN" || break
        [ "$try" -lt "$tries" ] || done_msg "NODE_UNFIT $1: D1 preflight failed on all $tries tries ($(grep -m1 '^PREFLIGHT NODE_UNFIT' "$MAN")); no batch, chain stops" 1
        say "$1 NODE_UNFIT (try $try of $tries); GPU released, resubmitting in ${CHAIN_UNFIT_WAIT_S:-1800}s"
        sleep "${CHAIN_UNFIT_WAIT_S:-1800}"; try=$((try + 1))
    done
    if [ "${STEP_NOSTOP:-0}" = 1 ]; then grep -q '^RESULT failed=0 stopped=none' "$MAN" || say "$1 not clean (diagnostic, chain continues): $MAN"
    else grep -q '^RESULT failed=0 stopped=none' "$MAN" || done_msg "$1 FAILED or STOPPED, chain stops ($MAN)" 1; fi
}
STEPS=${CHAIN_STEPS:-SMOKE T1 T2}
case "$STEPS" in "SMOKE T1 T2"|"SMOKE T2"|"SMOKE REPRO"|"SMOKE MECHX"|"SMOKE MECHX2"|"SMOKE E1"|"SMOKE MECHC"|"SMOKE MECHC2"|"SMOKE DIAG_D1") ;; *) echo "chain_t: CHAIN_STEPS must be \"SMOKE T1 T2\", \"SMOKE T2\", \"SMOKE REPRO\", \"SMOKE MECHX\", \"SMOKE MECHX2\", \"SMOKE E1\", \"SMOKE MECHC\", \"SMOKE MECHC2\" or \"SMOKE DIAG_D1\", got \"$STEPS\"" >&2; exit 2 ;; esac
C1=t1_cells.md; [ "$NODE" = gpu01 ] && C1=t1_cells_gpu01.md
say "CHAIN $NODE steps: $STEPS"
# SMOKE runs the live D1 plant check (run_gated.pbs: clean D1 pilot must pass, planted stall must trip; +~5 min, walltime 40 min).
# In a DIAG_D1 chain the clean result is recorded but not gating (GATED_PF_UNFIT_CONTINUE=1): the dropout is what DIAG measures.
PFC=""; case " $STEPS " in *" DIAG_D1 "*) PFC=1 ;; esac
GATED_PF_UNFIT_CONTINUE=$PFC step SMOKE t1_smoke_cells.md T1SMOKE 1 1200 00:40:00
grep -q 'SMOKE_OK' "$MAN" || done_msg "SMOKE not OK, T1/T2 not submitted ($MAN)" 1
case " $STEPS " in *" T1 "*) step T1 "$C1" T1 8 3000 01:10:00 ;; esac
case " $STEPS " in
    *" T2 "*) step T2 t2_cells.md T2 6 3000 01:10:00 ;;
    *" REPRO "*) step REPRO repro_rw_cells.md REPRO 6 3000 01:10:00
        RB=runs/$(sed -n "s/^batch //p" "$MAN" | tail -n 1)
        [ -d "$RB" ] || done_msg "REPRO batch dir $RB not found ($MAN)" 1
        timeout 600 python3 t2_score.py "$RB" < /dev/null > "${MAN%/*}/SCORE_T2.txt" 2>&1; say "REPRO t2_score rc=$? $(grep -m1 -i verdict "${MAN%/*}/SCORE_T2.txt")" ;;   # login node: never write into the batch dir
    *" MECHX "*) step MECHX mechx_cells.md MECHX 6 3000 01:10:00 ;;
    *" MECHX2 "*) step MECHX2 mechx2a_cells.md MECHX2 6 3000 01:10:00 ;;
    *" E1 "*) step E1 e1_cells.md E1 6 3000 01:10:00 ;;
    *" MECHC "*) step MECHC mechc_cells.md MECHC 8 3000 01:10:00 ;;
    *" MECHC2 "*) step MECHC2 mechc2_cells.md MECHC2 8 3000 01:10:00 ;;
    *" DIAG_D1 "*) if [ "$NODE" = gpu01 ]; then
            GATED_PIN_GPU=2 STEP_NOSTOP=1 step DIAG_D1_pin2 diag_d1_cells.md DIAG_D1 2 1200 00:40:00
            GATED_PIN_GPU="!2" STEP_NOSTOP=1 step DIAG_D1_not2 diag_d1_cells.md DIAG_D1 2 1200 00:40:00
        else STEP_NOSTOP=1 step DIAG_D1_ref diag_d1_cells.md DIAG_D1 2 1200 00:40:00; fi ;;
esac
done_msg "done: $STEPS; manifests listed in $LOG" 0
