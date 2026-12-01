#!/bin/bash
# REPO HEADER (2026-10-22). Purpose: wrap h100_verify_rev17 in a contamination-gated loop. Run: bash run_gated.sh [outdir].
# Supersedes: none. Writes epoch logs, curves and calibration JSON per attempt. Gate is pre/post only (REPO_REPORT B11).
# run_gated.sh — contamination-gated wrapper for h100_verify_rev17
# Proven design from 2026-10-19 session. Gate caught pid 74267 live.

find_clean_gpu() {
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    local clean=""
    while [ -z "$clean" ]; do
        # Max sm per GPU over 3 samples across all GPUs; a GPU is clean only if every sample was numeric and 0
        local candidates
        candidates=$(nvidia-smi dmon -s u -d 1 -c 3 2>/dev/null \
            | grep -v '#' | grep -v '^$' \
            | awk '{
                  seen[$1] = 1
                  if ($2 !~ /^[0-9]+$/) { bad[$1] = 1; next }
                  if ($2 + 0 > max[$1] + 0) max[$1] = $2 + 0
              }
              END { for (g in seen) if (!bad[g] && max[g] + 0 == 0) print g }' \
            | sort -n)
        # Memory check on each SM-clean candidate; first one under 1000 MB wins
        for c in $candidates; do
            MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $c 2>/dev/null | tr -d ' ')
            if [[ "$MEM" =~ ^[0-9]+$ ]] && [ "$MEM" -le 1000 ]; then
                clean=$c
                break
            fi
            echo "GPU $c has memory in use, skipping"
        done
        if [ -z "$clean" ]; then
            echo "No clean GPU available, waiting 30s"
            sleep 30
        fi
    done
    GPU=$clean
    export CUDA_VISIBLE_DEVICES=$GPU
    echo "Selected GPU $GPU (CUDA_VISIBLE_DEVICES=$GPU)"
}
find_clean_gpu
BINARY=./h100_verify_rev17
EPOCHS=20
OUTDIR=${1:-./gated_runs}
mkdir -p "$OUTDIR"

# Read 3 dmon samples, take the max sm value
check_clean() {
    SM=$(nvidia-smi dmon -i $GPU -s u -d 1 -c 3 2>/dev/null \
        | grep -v '#' | grep -v '^$' \
        | awk '{print $2}' | sort -n | tail -1)
    if [ -z "$SM" ]; then echo "WARN: could not read sm, proceeding"; return 0; fi
    if [ "$SM" -gt 0 ] 2>/dev/null; then
        echo "CONTAMINATED: sm=$SM on GPU$GPU — skipping this epoch"
        return 1
    fi
    return 0
}

echo "Starting gated sweep: $EPOCHS epochs on GPU$GPU"
echo "Binary: $BINARY"
echo "Output: $OUTDIR"
echo ""

COMPLETED=0
SKIPPED=0
ATTEMPT=0
CONSECUTIVE_FAILS=0

while [ $COMPLETED -lt $EPOCHS ]; do
    ATTEMPT=$((ATTEMPT + 1))

    # Pre-launch gate
    if ! check_clean; then
        SKIPPED=$((SKIPPED + 1))
        CONSECUTIVE_FAILS=$((CONSECUTIVE_FAILS + 1))
        if [ $CONSECUTIVE_FAILS -ge 3 ]; then
            echo "[attempt $ATTEMPT] $CONSECUTIVE_FAILS consecutive failures — re-selecting GPU"
            find_clean_gpu
            CONSECUTIVE_FAILS=0
            continue
        fi
        echo "[attempt $ATTEMPT] Skipped. Waiting 10s..."
        sleep 10
        continue
    fi

    echo "[attempt $ATTEMPT] GPU clean. Launching epoch $((COMPLETED + 1))..."

    LOGFILE="$OUTDIR/epoch_$(printf '%02d' $((COMPLETED + 1))).log"
    CSVFILE="$OUTDIR/evict_curve_$(printf '%02d' $((COMPLETED + 1))).csv"

    # Pre-launch re-check: narrows the window between selection and launch
    if ! check_clean; then
        SKIPPED=$((SKIPPED + 1))
        echo "Pre-launch recheck failed, retrying"
        continue
    fi

    $BINARY 2>&1 | tee "$LOGFILE"
    cp evict_curve.csv "$CSVFILE" 2>/dev/null
    cp calibration.json "$OUTDIR/cal_$(printf '%02d' $((COMPLETED + 1))).json" 2>/dev/null

    # Post-run check — 3s sleep first to let own residual SM activity drop to 0
    # (confirmed: sm drops to 0 immediately after h100_verify exits, 3s is conservative)
    sleep 3
    if ! check_clean; then
        echo "[attempt $ATTEMPT] POST-RUN CONTAMINATION detected — flagging epoch $((COMPLETED + 1))"
        mv "$LOGFILE" "${LOGFILE%.log}_CONTAMINATED.log"
        mv "$CSVFILE" "${CSVFILE%.csv}_CONTAMINATED.csv" 2>/dev/null
        SKIPPED=$((SKIPPED + 1))
        COMPLETED=$((COMPLETED + 1))
        # still counts toward epoch total but is flagged — don't discard silently
    else
        echo "[attempt $ATTEMPT] Post-run clean. Epoch $((COMPLETED + 1)) accepted."
        COMPLETED=$((COMPLETED + 1))
        CONSECUTIVE_FAILS=0
    fi

    echo ""
done

echo "Done. $COMPLETED epochs completed, $SKIPPED contaminated or skipped over $ATTEMPT attempts."
echo "Results in $OUTDIR/"