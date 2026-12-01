#!/bin/bash
# REPO HEADER. Purpose: round-8 batch -- C4r equivalence gate, then 12 interleaved rev17w
# processes testing the --victim-hops and --stop-flag-device arms (d1 h1 s1 d2 h2 s2 d3 h3 s3
# d4 h4 s4). Strictly sequential, numactl node 0 throughout, one pmon window per run, unique
# outdirs. Run: bash batch_round8.sh <gpu_uuid> <outroot>.
# Supersedes: batch_round7.sh (fff8c468...; same run_one mechanism, different run list --
# round 7's flat 10-smoke loop is replaced by the d/h/s interleave below, per round 8 §4).
# Nothing here is hand-patched on the cluster.
set -euo pipefail

GPU_UUID="${1:?usage: batch_round8.sh <gpu_uuid> <outroot>}"
OUTROOT="${2:?usage: batch_round8.sh <gpu_uuid> <outroot>}"
MARGIN="${BATCH_MARGIN:-10}"   # seconds of pmon before launch / after exit, same convention as run_w50.sh

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
command -v numactl >/dev/null 2>&1 || { echo "ABORT: numactl not on PATH (node 0 required by this batch)" >&2; exit 1; }
mkdir -p "$OUTROOT"

# run_one NAME CMD... -- CMD's own first word is the binary (relative or absolute). Writes
# $OUTROOT/$NAME/{pmon.log,stdout.log,stderr.log,EXIT_CODE,PREFLIGHT}. Every run gets its own
# pmon window [launch-MARGIN, exit+MARGIN], same convention as run_w50.sh's watchdog. Unchanged
# from batch_round7.sh.
run_one() {
    local name="$1"; shift
    local d="$OUTROOT/$name"
    mkdir "$d" || { echo "ABORT: $d already exists -- pick a fresh outroot" >&2; exit 1; }

    {
        echo "argv=$*"
        echo "binary_sha256=$(sha256sum "$1" 2>/dev/null | cut -d' ' -f1)"
        echo "gpu_uuid=$GPU_UUID"
        echo "numactl=--cpunodebind=0 --membind=0"
    } > "$d/PREFLIGHT"

    nvidia-smi pmon -i "$GPU_UUID" -s u -d 1 -o DT > "$d/pmon.log" 2>/dev/null &
    local pmon_pid=$!
    sleep "$MARGIN"

    set +e
    # FIX (round 8): "exec" inside the subshell replaces the subshell process itself with
    # numactl (which then replaces itself with the real binary) -- so $! below is the actual
    # compute process's PID, the same one pmon will report. WITHOUT the explicit exec, bash
    # forks an extra process for numactl inside the "cd ... && numactl ..." compound command,
    # and $! would capture the WRONG (wrapper) PID, one off from what pmon actually sees --
    # caught this by testing against a fake binary that prints its own $$, not assumed.
    local t0; t0=$(date +%s)
    ( cd "$d"; exec numactl --cpunodebind=0 --membind=0 "$@" > stdout.log 2> stderr.log ) &
    local our_pid=$!
    # Logged so postflight.py (operating on output files only, per its own rule) can apply the
    # pmon label without guessing which PID is ours, and compute the UNWATCHED density check
    # the same way run_w50.sh's label_run does -- batch_round7.sh logged neither.
    echo "our_pid=$our_pid" >> "$d/PREFLIGHT"
    wait "$our_pid"
    local rc=$?
    local t1; t1=$(date +%s)
    echo "t0=$t0" >> "$d/PREFLIGHT"
    echo "t1=$t1" >> "$d/PREFLIGHT"
    set -e
    echo "$rc" > "$d/EXIT_CODE"

    sleep "$MARGIN"
    kill "$pmon_pid" 2>/dev/null || true
    wait "$pmon_pid" 2>/dev/null || true

    echo "$(date): $name rc=$rc -> $d"
}

BIN_BASE="$(pwd)/base"
BIN_W="$(pwd)/h100_verify_rev17w"
[ -x "$BIN_BASE" ] || { echo "ABORT: $BIN_BASE not found or not executable" >&2; exit 1; }
[ -x "$BIN_W" ]    || { echo "ABORT: $BIN_W not found or not executable" >&2; exit 1; }

# --- C4r equivalence gate: 3 alternating base/w pairs, unique outdirs (kept at the front, per
# round 8 §4 "Keep the C4r gate ... at the front") ---
for n in 1 2 3; do
    run_one "base_${n}" "$BIN_BASE" --victim-mb 20
    run_one "w_${n}"    "$BIN_W" --victim-mb 20 --w50-only --w50-log --outdir "$OUTROOT/w_${n}/out"
done

# --- 12 interleaved processes: d1 h1 s1 d2 h2 s2 d3 h3 s3 d4 h4 s4 ---
# d = default; h = --victim-hops 16384; s = --stop-flag-device. All three still get
# --victim-mb 20 --w50-only --w50-log, same as every other rev17w invocation this round.
for n in 1 2 3 4; do
    run_one "d${n}" "$BIN_W" --victim-mb 20 --w50-only --w50-log --outdir "$OUTROOT/d${n}/out"
    run_one "h${n}" "$BIN_W" --victim-mb 20 --w50-only --w50-log --victim-hops 16384 \
        --outdir "$OUTROOT/h${n}/out"
    run_one "s${n}" "$BIN_W" --victim-mb 20 --w50-only --w50-log --stop-flag-device \
        --outdir "$OUTROOT/s${n}/out"
done

echo "=== batch_round8.sh done: 6 gate runs + 12 interleaved (d/h/s x4) runs in $OUTROOT ==="
