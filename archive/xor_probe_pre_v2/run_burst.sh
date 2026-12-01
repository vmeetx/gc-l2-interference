#!/bin/bash
# REPO HEADER (2026-10-22). Purpose: wrapper for one persistent two_chase run with pmon sampling. Run: bash run_burst.sh [outdir] [duration] [mark] [seed].
# Supersedes: none.
# run_burst.sh — wrapper for one persistent two_chase run with pmon sampled alongside.
# Usage: bash run_burst.sh [outdir] [duration_sec] [burst_mark_sec] [seed]
# Writes <tag>.tsv (data + BURST_START marks), <tag>.pmon (timestamped pmon samples),
# and <tag>.flags (one line per burst window: index, start_ns, end_ns, pmon_dirty).
# Does NOT touch anything outside simplestupidtests/.

BIN=./two_chase
OUT=${1:-./burst_runs}
DUR=${2:-120}
MARK=${3:-3}
SEED=${4:-1}
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

sm_now() { nvidia-smi dmon -i "$1" -s u -d 1 -c 1 2>/dev/null | awk '!/^#/ && NF {print $2}'; }

pick_gpu() {
  while true; do
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1}'); do
      s=$(sm_now "$g")
      [[ "$s" =~ ^[0-9]+$ ]] && [ "$s" -eq 0 ] && { echo "$g"; return; }
    done
    sleep 5
  done
}

GPU=$(pick_gpu)
export CUDA_VISIBLE_DEVICES=$GPU
tag=run_s${SEED}_g${GPU}

$BIN --duration-sec "$DUR" --burst-mark-sec "$MARK" --seed "$SEED" > "$OUT/$tag.tsv" 2> "$OUT/$tag.err" &
ME=$!

# pmon sampler: one realtime-stamped snapshot per loop while the binary is alive.
( while kill -0 $ME 2>/dev/null; do
    t=$(date +%s%N)
    nvidia-smi pmon -i "$GPU" -s u -c 1 2>/dev/null | awk -v t="$t" '!/^#/ && NF {print t, $0}'
  done ) > "$OUT/$tag.pmon" &
SAMP=$!

wait $ME; rc=$?
wait $SAMP 2>/dev/null

# Burst windows: [mark_k, mark_k+1).  A window is pmon-dirty if any other PID shows SM activity in it.
awk -v me="$ME" '
  FNR == NR { if ($0 ~ /^# BURST_START/) { split($0, a, "t="); m[++n] = a[2] + 0 }; next }
  { t = $1 + 0; pid = $3; sm = $5
    if (pid != me && sm ~ /^[0-9]+$/ && sm + 0 > 0)
      for (k = 1; k <= n; k++) if (t >= m[k] && (k == n || t < m[k + 1])) bad[k] = 1 }
  END { for (k = 1; k <= n; k++) print k - 1, m[k], (k < n ? m[k + 1] : 0), (bad[k] ? 1 : 0) }' \
  "$OUT/$tag.tsv" "$OUT/$tag.pmon" > "$OUT/$tag.flags"

post=$(sm_now "$GPU")
if [ $rc -ne 0 ] || ! [[ "$post" =~ ^[0-9]+$ ]] || [ "$post" -gt 0 ]; then
  # Run-level problem: the whole run is suspect.  Post-run SM activity also marks the last window.
  if [ $rc -ne 0 ]; then
    mv "$OUT/$tag.tsv" "$OUT/${tag}_DIRTY.tsv" 2>/dev/null
    echo "$tag DIRTY run rc=$rc"
    exit 1
  fi
  awk 'BEGIN{OFS=" "} {last=$0; lines[NR]=$0} END{for(i=1;i<NR;i++) print lines[i]; split(last,f," "); print f[1],f[2],f[3],1}' \
    "$OUT/$tag.flags" > "$OUT/$tag.flags.tmp" && mv "$OUT/$tag.flags.tmp" "$OUT/$tag.flags"
  echo "$tag post-run SM activity (sm=${post:-?}) — last window flagged"
fi

total=$(wc -l < "$OUT/$tag.flags")
dirty=$(awk '$4==1' "$OUT/$tag.flags" | wc -l)
echo "$tag: $total burst windows, $dirty pmon-dirty, $((total - dirty)) clean"
