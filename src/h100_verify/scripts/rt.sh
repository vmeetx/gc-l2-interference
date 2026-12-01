#!/bin/bash
# rt.sh MODE ... : run tools for the W50 work. One file, every mode (pattern of w50run.sh).
#   preflight G | watch G DIR | label LOG T0 T1 PID | selftest G DIR | start G NAME [cmd...] | status [DIR] | relabel ROOT LOG
set -u
W=~/w50; SELF=$(readlink -f "$0"); MODE=${1:-help}; [ $# -gt 0 ] && shift
fail(){ echo "FAIL: $*"; exit 1; }; ok(){ echo "ok   $*"; }

label(){ # LOG T0 T1 OURPID : frozen w50run2 (7e512680) rule on window [T0-10, T1+10]
  local LOG=$1 T0=$2 T1=$3 P=$4 M=10 S; S=$(mktemp)
  awk -v a=$((T0-M)) -v b=$((T1+M)) '$1!~/^#/ && NF>=7 {t=mktime(substr($1,1,4)" "substr($1,5,2)" "substr($1,7,2)" "gensub(/:/," ","g",$2)); if(t>=a && t<=b) print}' "$LOG" > "$S"
  awk -v P="$P" -v W="$((T1-T0+2*M))" 'BEGIN{split("",ts);split("",f);split("",a)} $1!~/^#/ && NF>=7 {ts[$2]=1; if($4!=P && $4!="-"){f[$4]=1; if(($6!="-"&&$6+0>0)||($7!="-"&&$7+0>0)) a[$4]++}}
    END{st=(length(a)>0)?"CONTAMINATED":(length(f)>0?"TENANT_IDLE":"CLEAN"); if(length(ts)<0.9*W) st=st"+UNWATCHED"; for(p in a) ap=ap p":"a[p]"s "; print st" samples="length(ts)"/"W" active=["ap"]"}' "$S"
  rm -f "$S"; }

case "$MODE" in
preflight)
  G=${1:?gpu}
  [ -n "${PBS_JOBID:-}" ] || fail "not inside a PBS job (qsub -I first)"
  case "$(hostname -s)" in gpu01|gpu02) ok "host $(hostname -s), job $PBS_JOBID";; *) fail "host $(hostname -s) is not gpu01/gpu02";; esac
  echo "note can't see tmux from the compute node: confirm qsub was started inside tmux on mgmt01"
  U=$(nvidia-smi -i "$G" --query-gpu=uuid --format=csv,noheader 2>/dev/null) || fail "nvidia-smi cannot see GPU $G"
  [ -n "$U" ] || fail "no UUID for GPU $G"
  mine=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null \
         | awk -F'[,[:space:]]+' -v u="$U" '$2==u && $1 ~ /^[0-9]+$/ {print $1}' \
         | while read -r p; do
             { [ "$p" = "$$" ] || [ "$p" = "$PPID" ]; } && continue
             [ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" = "$USER" ] || continue
             c=$(ps -o args= -p "$p" 2>/dev/null)
             echo "$c" | grep -qE 'rt\.sh|r7\.sh' && continue
             echo "$p $c"
           done)
  [ -z "$mine" ] || fail "processes of yours already running on GPU $G: $mine"; ok "no processes of yours on GPU $G ($U)"
  pgrep -a nvidia-cuda-mps >/dev/null && fail "MPS daemon is running"; ok "MPS off"
  awk --version 2>/dev/null | grep -q "GNU Awk" || fail "awk is not gawk"; ok "$(awk --version | head -1)"
  [ "$(sha256sum $W/w50run2.sh | cut -c1-8)" = 7e512680 ] || fail "w50run2.sh hash is not 7e512680"; ok "w50run2.sh 7e512680"
  [ "$(sha256sum $W/w6 | cut -c1-8)" = b6f47d55 ] || fail "w6 hash is not b6f47d55"; ok "w6 b6f47d55"
  [ -x $W/base ] || fail "~/w50/base missing (knownbad needs it)"; ok "base present"
  nvidia-smi -i "$G" --query-gpu=uuid,name,driver_version --format=csv,noheader || fail "nvidia-smi on GPU $G"
  df -h ~ | tail -1
  L=$(timeout 4 nvidia-smi pmon -i "$G" -s u -d 1 -o DT 2>/dev/null | awk '$1!~/^#/ && NF>=7 {print; exit}')
  [ -n "$L" ] || fail "pmon gave no data line"
  echo "$L" | awk '{exit !($1 ~ /^[0-9]{8}$/ && $2 ~ /^[0-9][0-9]:[0-9][0-9]:[0-9][0-9]$/)}' || fail "pmon date/time format unexpected: $L"
  ok "pmon format: $L"
  C=$(mktemp); bash $W/w50run2.sh wake 60 | tee "$C"
  a=$(awk -v g="$G" '$1=="GPU" && $2==g":" {split($3,x,"/"); print x[1]}' "$C"); rm -f "$C"
  [ "${a:-X}" = 0 ] || fail "GPU $G was active ${a:-?} s in the 60 s census"; ok "GPU $G idle in census"
  echo "PREFLIGHT PASS" ;;
watch)
  G=${1:?gpu}; D=${2:?dir}; mkdir -p "$D"
  echo "start=$(date +%s) gpu=$G uuid=$(nvidia-smi -i "$G" --query-gpu=uuid --format=csv,noheader) host=$(hostname -s) self=$(sha256sum "$SELF" | cut -c1-8)" >> "$D/watch_meta.txt"
  nvidia-smi pmon -i "$G" -s u -d 1 -o DT >> "$D/pmon_cont_g$G.log" 2>&1 &
  echo $! > "$D/watch_g$G.pid"
  while kill -0 "$(cat "$D/watch_g$G.pid")" 2>/dev/null; do date +%s > "$D/watch_g$G.heartbeat"; sleep 5; done
  echo "pmon_stopped=$(date +%s)" >> "$D/watch_meta.txt" ;;
label) label "$@" ;;
selftest)
  G=${1:?gpu}; B=${2:?dir}; LOG=$B/pmon_cont_g$G.log; sleep 3
  k0=$(date +%s); bash $W/w50run2.sh knownbad "$G" > "$B/selftest_knownbad.txt" 2>&1; k1=$(date +%s)
  grep -q "KNOWN-BAD OK" "$B/selftest_knownbad.txt" || fail "w50run2 knownbad did not report OK"
  lab=$(label "$LOG" "$k0" "$k1" 0); echo "known-bad window : $lab"
  echo "$lab" | grep -q '^CONTAMINATED' || fail "continuous watcher missed the known-bad tenant"
  sleep 15; q0=$(date +%s); sleep 30; q1=$(date +%s)
  lab=$(label "$LOG" "$q0" "$q1" 0); echo "quiet window     : $lab"
  echo "$lab" | grep -qE '^(CLEAN|TENANT_IDLE) ' || fail "false alarm or UNWATCHED on a quiet window"
  echo "SELFTEST PASS" ;;
start)
  G=${1:?gpu}; NAME=${2:?batch name}; shift 2
  [ -n "${PREREG:-}" ] || fail "set PREREG=<git commit of the pre-registration> first"
  bash "$SELF" preflight "$G" || exit 1
  B=$W/batch_${NAME}_$(hostname -s)_g${G}_$(date +%Y%m%d_%H%M%S); mkdir -p "$B"
  { echo "batch=$B prereg=$PREREG job=${PBS_JOBID:-none} host=$(hostname -s) gpu=$G uuid=$(nvidia-smi -i $G --query-gpu=uuid --format=csv,noheader) start=$(date +%s)"
    echo "command: $*"; sha256sum $W/w6 $W/w50run2.sh "$SELF"; for x in "$@"; do [ -f "$x" ] && sha256sum "$x"; done; } > "$B/HEADER.txt"
  setsid bash "$SELF" watch "$G" "$B" > "$B/watch.out" 2>&1 &
  sleep 7; hb=$(cat "$B/watch_g$G.heartbeat" 2>/dev/null || echo 0)
  [ $(( $(date +%s) - hb )) -lt 10 ] || fail "watcher not alive"
  trap 'kill "$(cat "$B/watch_g$G.pid" 2>/dev/null)" 2>/dev/null; echo "watcher stopped"' EXIT
  bash "$SELF" selftest "$G" "$B" | tee "$B/selftest.txt"; grep -q "SELFTEST PASS" "$B/selftest.txt" || exit 1
  echo "READY  batch=$B"
  if [ $# -gt 0 ]; then export BATCH=$B G; "$@" 2>&1 | tee -a "$B/batch.log"
  else read -r -p "no command given. Watcher is running; press Enter to stop it. " _; fi ;;
status)
  B=${1:-$(ls -dt $W/batch_* 2>/dev/null | head -1)}; echo "batch: $B"
  for h in "$B"/watch_g*.heartbeat; do [ -f "$h" ] && echo "$(basename "$h") age $(( $(date +%s) - $(cat "$h") )) s"; done
  tail -n 3 "$B"/pmon_cont_g*.log 2>/dev/null; echo "--"; tail -n 5 "$B/batch.log" 2>/dev/null ;;
relabel)
  ROOT=${1:?root}; LOG=${2:?pmon_cont log}
  for r in $(find "$ROOT" -name RUN); do d=$(dirname "$r")
    p=$(grep -o "pid=[0-9]*" "$r" | head -1 | cut -d= -f2); w=$(grep -o "wall=[0-9]*" "$r" | head -1 | cut -d= -f2)
    t1=$(stat -c %Y "$d/stdout.log"); t0=$((t1-w)); a=$(grep -oE "CLEAN|TENANT_IDLE|CONTAMINATED" "$r" | head -1)
    b=$(label "$LOG" "$t0" "$t1" "$p" | awk '{print $1}')
    echo "$(basename "$d") runner=${a:-NONE} continuous=$b $([ "${a:-NONE}" = "${b%%+*}" ] && echo AGREE || echo DISAGREE)"; done ;;
*) sed -n '2,3p' "$SELF" ;;
esac
