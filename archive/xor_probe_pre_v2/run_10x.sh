#!/bin/bash
# REPO HEADER (2026-10-22). Purpose: repeated burst rounds with clean-GPU selection (driver for run_burst). Run: bash run_10x.sh.
# Supersedes: none.
# run_10x.sh — find clean GPU, run bursts, retry forever until 10 rounds done
ROUNDS=10
BURSTS_PER_ROUND=40
BURST_SEC=300
OUT_BASE=~/scp/burst_runs
cd ~/scp
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# sm_quiet: SM% must read 0 on EVERY one of 10 consecutive 1 s dmon samples (10 s total).
# Memory is deliberately ignored here (a resident-but-idle tenant process is fine for us --
# we care about SM contention, not VRAM occupancy). Returns 0 (quiet) or 1 (saw activity),
# via awk's exit-code-from-END trick: b starts 0, any nonzero SM sample sets b=1, "exit b"
# makes awk itself exit 1 when any sample was nonzero.
sm_quiet() { nvidia-smi dmon -i "$1" -s u -d 1 -c 10 2>/dev/null | awk '!/^#/&&NF{if($2+0>0)b=1}END{exit b}'; }

find_clean_gpu() {
    while true; do
        for g in 0 1 2 3 4 5 6 7; do
            if sm_quiet "$g"; then
                echo "$g"; return
            fi
        done
        echo "$(date): No clean GPU (10 consecutive quiet samples required), waiting 30s" >&2
        sleep 30
    done
}

check_sass() {
    local n=$(cuobjdump -sass ~/scp/two_chase 2>/dev/null | grep -c "LDG.E.STRONG.GPU")
    [ "$n" -gt 0 ] && return 0
    echo "ABORT: LDG.E.STRONG.GPU not found in binary" >&2; exit 1
}

check_sass
NODE=$(hostname)
round=0

while [ $round -lt $ROUNDS ]; do
    round=$((round+1))
    OUTDIR="${OUT_BASE}_r$(printf '%02d' $round)_${NODE}"
    mkdir -p "$OUTDIR"
    echo "=== Round $round/$ROUNDS on $NODE $(date) ==="

    # keep trying this round until we get BURSTS_PER_ROUND clean bursts
    while true; do
        GPU=$(find_clean_gpu)
        export CUDA_VISIBLE_DEVICES=$GPU
        echo "$(date): GPU $GPU selected for round $round"

        # Boundary-activity log: started just before run_burst.sh's own pick_gpu/launch and
        # killed just after it exits. run_burst.sh's own pmon-based per-window DIRTY marking
        # (its .flags file) is the authoritative signal DURING the run, since pmon is per-PID
        # and can tell our own kernels' SM% apart from a tenant's. This dmon log cannot make
        # that distinction (dmon has no PID column) -- it only adds a BOUNDARY check: any SM
        # activity in the handful of samples right before launch or right after exit means a
        # tenant was active right at our edges, a window run_burst.sh's own internal pmon
        # sampling (which starts only once the binary is already running) cannot see.
        ACTLOG="$OUTDIR/activity.dmon"
        nvidia-smi dmon -i "$GPU" -s u -d 1 > "$ACTLOG" 2>/dev/null &
        DM=$!

        bash run_burst.sh "$OUTDIR" $BURSTS_PER_ROUND $BURST_SEC
        RC=$?

        kill "$DM" 2>/dev/null; wait "$DM" 2>/dev/null

        PRE_DIRTY=$(awk '!/^#/&&NF{print $2+0; c++; if(c==5) exit}' "$ACTLOG" | awk '$1>0' | wc -l)
        POST_DIRTY=$(awk '!/^#/&&NF{print $2+0}' "$ACTLOG" | tail -5 | awk '$1>0' | wc -l)
        if [ "$PRE_DIRTY" -gt 0 ] || [ "$POST_DIRTY" -gt 0 ]; then
            echo "$(date): WARNING round $round: foreign SM activity at the run's own boundary (pre_dirty_samples=$PRE_DIRTY post_dirty_samples=$POST_DIRTY) — see $ACTLOG" >&2
            echo "$(date) pre=$PRE_DIRTY post=$POST_DIRTY" >> "$OUTDIR/BOUNDARY_ACTIVITY_WARNING"
        fi

        CLEAN=$(ls "$OUTDIR"/*.tsv 2>/dev/null | grep -vc DIRTY || echo 0)
        echo "$(date): Round $round — $CLEAN/$BURSTS_PER_ROUND clean bursts so far (rc=$RC)"

        [ "$CLEAN" -ge "$BURSTS_PER_ROUND" ] && break

        echo "$(date): Not enough clean bursts, reselecting GPU"
        sleep 10
    done

    echo "Round $round complete: $CLEAN clean bursts in $OUTDIR"
done

echo "=== All $ROUNDS rounds complete ==="
echo "Merging results..."
cat ${OUT_BASE}_r*_${NODE}/*.tsv 2>/dev/null | grep -v '^#' > ~/scp/all_results_${NODE}.tsv
echo "Saved to ~/scp/all_results_${NODE}.tsv"
echo "Lines: $(wc -l < ~/scp/all_results_${NODE}.tsv)"