#!/bin/bash
#PBS -N w50run
#PBS -q gpu
#PBS -l select=1:host=gpu02:ncpus=4:mem=16gb:ngpus=1
#PBS -j oe
# w50run.sh, a reusable runner for the W50 work on gpu02. One file, every mode.
#
# Interactive (inside a GPU job):
#   bash ~/w50/w50run.sh wake [SECS=300]           tenant activity census, all GPUs
#   bash ~/w50/w50run.sh knownbad [G=0]            classifier self-test: must print KNOWN-BAD OK
#   bash ~/w50/w50run.sh f18 [G=0] [N=5]           base, numactl node 0/1 alternating, N each
#   bash ~/w50/w50run.sh c4r [G=0]                 base vs w equivalence (2+2) + w smoke
#   bash ~/w50/w50run.sh one NAME NODE CMD...      one labelled run; NODE = 0 | 1 | none
# Batch (survives logout):  qsub -v ARGS="f18 0 5" ~/w50/w50run.sh
#   chained:                J=$(qsub -v ARGS="f18 0 5" ~/w50/w50run.sh); qsub -W depend=afterany:$J -v ARGS="c4r 0" ~/w50/w50run.sh
#
# Labels (frozen 24 Oct, claude/run_protocol_2026-10-24.md), from per-process pmon running
# from 10 s before launch to 10 s after exit:
#   CLEAN         no foreign PID
#   TENANT_IDLE   foreign PID(s), sm and mem "-" or 0 in every sample
#   CONTAMINATED  any foreign sm>0 or mem>0
#   +UNWATCHED    distinct samples < 0.9 x (t1-t0+2*MARGIN)
set -u
SELF=$(readlink -f "$0")
[ $# -eq 0 ] && [ -n "${ARGS:-}" ] && set -- $ARGS
W=~/w50; cd "$W" || { echo "no $W"; exit 1; }
MARGIN=10
MODE=${1:-help}; [ $# -gt 0 ] && shift

uuid_of() { nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader; }
newbatch() { local b="$W/$1_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$b"; echo "$b"; }
label() { # $1=pmon.log $2=our pid $3=window seconds
  awk -v P="$2" -v W="$3" '$1!~/^#/ && NF>=7 {ts[$2]=1; if($4!=P && $4!="-"){f[$4]=1; if(($6!="-"&&$6+0>0)||($7!="-"&&$7+0>0)) a[$4]++}}
    END{st=(length(a)>0)?"CONTAMINATED":(length(f)>0?"TENANT_IDLE":"CLEAN"); if(length(ts)<0.9*W) st=st"+UNWATCHED"; for(p in a) ap=ap p":"a[p]"s ";
        print st" samples="length(ts)"/"W" active=["ap"]"}' "$1"; }

# run_one DIR NAME NODE G CMD...  -> writes DIR/NAME/{pmon.log,stdout.log,RUN}; sets LAST_WALL
LAST_WALL=0
run_one() {
  local dir=$1 name=$2 node=$3 g=$4; shift 4
  local d="$dir/$name" u pre=() wd p rc t0 t1 st
  mkdir "$d" || { echo "exists: $d"; return 1; }
  u=$(uuid_of "$g")
  [ "$node" != none ] && pre=(numactl --cpunodebind="$node" --membind="$node")
  ( cd "$d"
    nvidia-smi pmon -i "$g" -s u -d 1 -o DT > pmon.log 2>&1 & wd=$!; sleep $MARGIN; t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$u "${pre[@]}" "$@" > stdout.log 2>&1 & p=$!; wait $p; rc=$?; t1=$(date +%s)
    sleep $MARGIN; kill $wd 2>/dev/null; wait $wd 2>/dev/null
    st=$(label pmon.log $p $((t1-t0+2*MARGIN)))
    echo "$name bin=$(sha256sum "$1" | cut -c1-16) gpu=$g node=$node rc=$rc pid=$p wall=$((t1-t0))s $st $(grep -m1 'warm_delta' stdout.log)" | tee RUN
    echo $((t1-t0)) > .wall )
  LAST_WALL=$(cat "$d/.wall" 2>/dev/null || echo 0)
}

case "$MODE" in
wake)
  S=${1:-300}; out=$W/wake_$(date +%Y%m%d_%H%M%S).log
  timeout "$S" nvidia-smi pmon -s u -d 1 -o DT > "$out"
  awk '$1!~/^#/ && NF>=7 {g=$3; t=$2; seen[g][t]=1; if(($6!="-"&&$6+0>0)||($7!="-"&&$7+0>0)) act[g][t]=1}
    END{for(g in seen){a=(g in act)?length(act[g]):0; printf "GPU %s: %d/%d s active\n",g,a,length(seen[g])}}' "$out" | sort -k2n
  echo "log: $out" ;;
knownbad)
  g=${1:-0}; u=$(uuid_of "$g"); out=$W/kb_$(date +%Y%m%d_%H%M%S).log
  nvidia-smi pmon -i "$g" -s u -d 1 -o DT > "$out" & wd=$!; sleep 2; T0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$u timeout 25 "$W/base" --victim-mb 20 > /dev/null 2>&1; sleep 3; kill $wd; wait $wd 2>/dev/null; T1=$(date +%s)
  awk '$1!~/^#/ && NF>=7 {if($4!="-"){if(($6!="-"&&$6+0>0)||($7!="-"&&$7+0>0)) a[$4]++}}
    END{print (length(a)>0)?"KNOWN-BAD OK: CONTAMINATED":"KNOWN-BAD FAILED: classifier blind"; for(p in a) print "  pid "p" active "a[p]" s"}' "$out"
  echo "samples: $(awk '$1!~/^#/{print $2}' "$out" | sort -u | wc -l) in $((T1-T0+2)) s  log: $out" ;;
f18)
  g=${1:-0}; N=${2:-5}; B=$(newbatch f18_batch); echo "batch: $B  job=${PBS_JOBID:-interactive}  $(grep Cpus_allowed_list /proc/self/status)"
  i=0
  while [ $i -lt $N ]; do i=$((i+1))
    for n in 0 1; do
      run_one "$B" "r${i}_n$n" "$n" "$g" "$W/base" --victim-mb 20
      if [ $i -eq 1 ] && [ $n -eq 0 ] && [ "$LAST_WALL" -gt 900 ] && [ "$N" -gt 3 ]; then N=3; echo "wall>900s: cutting to 3+3 (frozen stop rule)"; fi
    done
  done
  cat "$B"/*/RUN > "$B/SUMMARY.txt"; echo "== SUMMARY ($B/SUMMARY.txt)"; cat "$B/SUMMARY.txt" ;;
c4r)
  g=${1:-0}; B=$(newbatch c4r_batch); echo "batch: $B  job=${PBS_JOBID:-interactive}"
  run_one "$B" base_1  0 "$g" "$W/base" --victim-mb 20
  run_one "$B" w_1     0 "$g" "$W/w"    --victim-mb 20
  run_one "$B" base_2  0 "$g" "$W/base" --victim-mb 20
  run_one "$B" w_2     0 "$g" "$W/w"    --victim-mb 20
  run_one "$B" w_smoke 0 "$g" "$W/w"    --victim-mb 20 --w50-only --w50-log --w50-repeat 1 --outdir "$B/w_smoke/out"
  cat "$B"/*/RUN > "$B/SUMMARY.txt"
  { for r in base_1 w_1 base_2 w_2; do echo "== $r"; grep -iE "l2_lat|hbm_lat|warm_solo|null_evict|warm_delta" "$B/$r/stdout.log" | head -12; done
    echo "== smoke"; ls -la "$B/w_smoke/out"; head -3 "$B/w_smoke/out/points.tsv"; } > "$B/CALIB.txt" 2>&1
  echo "== SUMMARY"; cat "$B/SUMMARY.txt"; echo "== CALIB ($B/CALIB.txt)"; cat "$B/CALIB.txt" ;;
one)
  [ $# -lt 3 ] && { echo "usage: one NAME NODE CMD..."; exit 1; }
  name=$1 node=$2; shift 2; B=$(newbatch one_batch); run_one "$B" "$name" "$node" "${G:-0}" "$@" ;;
*)
  sed -n '6,22p' "$SELF" | sed 's/^# \{0,1\}//' ;;
esac
