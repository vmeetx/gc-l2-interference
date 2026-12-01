#!/bin/bash
# check_paths.sh BASE: print every path run_sst.pbs will touch; exit 1 if any lies outside BASE.
BASE=$(cd "${1:?usage: check_paths.sh BASE}" && pwd -P) || exit 2
SHORT=${2:-$(git -C "$BASE" rev-parse --short HEAD 2>/dev/null || echo nogit)}
RUNS=${PAIRS_RUNS_ROOT:-$BASE/runs}
paths=("$BASE" "$BASE/pairs.cu" "$BASE/pairs_$SHORT" "$BASE/sst_score.py" "$BASE/sst_cells.md" "$BASE/run_pairs.sh"
       "$BASE/fixtures" "$BASE/tmp" "$BASE/sass" "$BASE/ref_6c22a36" "${TMPDIR:-/tmp}" "$BASE/pbs_${PBS_JOBID:-JOBID}.log" "$RUNS" "$RUNS/sstsmoke_gpu01_*" "$RUNS/sst_gpu01_*" "${@:3}")   # args 3+: extra paths (run_pilot.pbs)
bad=0
for p in "${paths[@]}"; do
    r=$(realpath -m "$p")
    case "$r" in "$BASE"|"$BASE"/*) echo "IN   $r" ;; *) echo "OUT  $r"; bad=1 ;; esac
done
[ $bad = 0 ] && echo "check_paths: all inside $BASE" || echo "check_paths: path outside $BASE"
exit $bad
