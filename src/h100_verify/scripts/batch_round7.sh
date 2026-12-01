#!/bin/bash
# REPO HEADER. Purpose: round-7 batch (item 2) -- C4r equivalence gate (base_1/w_1/base_2/w_2/
# base_3/w_3) then 10 rev17w smoke processes. Strictly sequential, numactl node 0 throughout,
# one pmon window per run, unique outdirs. Run: bash batch_round7.sh <gpu_uuid> <outroot>.
# Supersedes: none. Nothing here is hand-patched on the cluster.
set -euo pipefail

GPU_UUID="${1:?usage: batch_round7.sh <gpu_uuid> <outroot>}"
OUTROOT="${2:?usage: batch_round7.sh <gpu_uuid> <outroot>}"
MARGIN="${BATCH_MARGIN:-10}"   # seconds of pmon before launch / after exit, same convention as run_w50.sh

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
command -v numactl >/dev/null 2>&1 || { echo "ABORT: numactl not on PATH (node 0 required by this batch)" >&2; exit 1; }
mkdir -p "$OUTROOT"

# run_one NAME CMD... -- CMD's own first word is the binary (relative or absolute). Writes
# $OUTROOT/$NAME/{pmon.log,stdout.log,stderr.log,EXIT_CODE,PREFLIGHT}. Every run gets its own
# pmon window [launch-MARGIN, exit+MARGIN], same convention as run_w50.sh's watchdog.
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
    ( cd "$d" && numactl --cpunodebind=0 --membind=0 "$@" > stdout.log 2> stderr.log )
    local rc=$?
    set -e
    echo "$rc" > "$d/EXIT_CODE"

    sleep "$MARGIN"
    kill "$pmon_pid" 2>/dev/null || true
    wait "$pmon_pid" 2>/dev/null || true

    echo "$(date): $name rc=$rc -> $d"
}

# --- C4r equivalence gate: 3 alternating base/w pairs, unique outdirs ---
BIN_BASE="$(pwd)/base"
BIN_W="$(pwd)/h100_verify_rev17w"
[ -x "$BIN_BASE" ] || { echo "ABORT: $BIN_BASE not found or not executable" >&2; exit 1; }
[ -x "$BIN_W" ]    || { echo "ABORT: $BIN_W not found or not executable" >&2; exit 1; }

for n in 1 2 3; do
    run_one "base_${n}" "$BIN_BASE" --victim-mb 20
    run_one "w_${n}"    "$BIN_W" --victim-mb 20 --w50-only --w50-log --outdir "$OUTROOT/w_${n}/out"
done

# --- 10 rev17w smoke processes, strictly sequential ---
for i in $(seq 1 10); do
    run_one "smoke_${i}" "$BIN_W" --victim-mb 20 --w50-only --w50-log --outdir "$OUTROOT/smoke_${i}/out"
done

echo "=== batch_round7.sh done: 6 gate runs + 10 smoke runs in $OUTROOT ==="
