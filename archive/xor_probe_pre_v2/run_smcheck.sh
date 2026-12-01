#!/bin/bash
# REPO HEADER (2026-10-22). Purpose: find a clean GPU, run sm_exclusion_check for seeds 1 and 2. Run: bash run_smcheck.sh (from ~/scp).
# Supersedes: none.
cd ~/scp
export CUDA_DEVICE_ORDER=PCI_BUS_ID
BIN=./sm_exclusion_check
OUT=./smcheck_runs
mkdir -p "$OUT"

sm_max() { nvidia-smi dmon -i "$1" -s u -d 1 -c 3 2>/dev/null | awk '!/^#/&&NF{if($2~/^[0-9]+$/&&$2+0>m)m=$2+0}END{print m+0}'; }
mem_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' '; }

find_clean_gpu() {
    while true; do
        for g in 0 1 2 3 4 5 6 7; do
            SM=$(sm_max "$g")
            MEM=$(mem_used "$g")
            if [[ "$SM" == "0" && "$MEM" =~ ^[0-9]+$ && "$MEM" -lt 1000 ]]; then
                echo "$g"; return
            fi
        done
        echo "$(date): no clean GPU, waiting 30s" >&2
        sleep 30
    done
}

for seed in 1 2; do
    while true; do
        GPU=$(find_clean_gpu)
        export CUDA_VISIBLE_DEVICES=$GPU
        echo "$(date): seed=$seed GPU=$GPU"

        TAG="smcheck_g${GPU}_s${seed}_$(date +%H%M%S)"
        OUT_FILE="$OUT/${TAG}.tsv"
        PMON_FILE="$OUT/${TAG}.pmon"

        nvidia-smi pmon -i "$GPU" -s u -d 1 > "$PMON_FILE" 2>/dev/null &
        PMON=$!

        $BIN --seed $seed > "$OUT_FILE" 2>"$OUT/${TAG}.err" &
        ME=$!
        wait $ME; RC=$?

        sleep 1
        kill $PMON 2>/dev/null; wait $PMON 2>/dev/null

        MYPID=$(cat "$OUT/${TAG}.err" | grep "pid=" | awk -F= '{print $2}' | head -1)
        intruder=$(awk -v me="$ME" '!/^#/&&NF&&$2!=me&&$4~/^[0-9]+$/&&$4+0>0{print $2;exit}' "$PMON_FILE")
        post=$(sm_max "$GPU")

        if [ $RC -ne 0 ] || [ -n "$intruder" ] || [ "$post" -gt 0 ] 2>/dev/null; then
            mv "$OUT_FILE" "$OUT/${TAG}_DIRTY.tsv"
            echo "$(date): DIRTY seed=$seed intruder=${intruder:-none} post=${post:-?} rc=$RC — retrying"
            sleep 10
        else
            echo "$(date): CLEAN seed=$seed saved to $OUT_FILE"
            break
        fi
    done
done

echo "Done. Results in $OUT/"
echo "Summary:"
for f in $OUT/*.tsv; do
    echo "=== $f ==="
    tail -6 "$f"
done
