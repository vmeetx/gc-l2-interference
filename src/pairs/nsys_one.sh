#!/bin/bash
# PAIRS2 P4: run ONE pairs process under nsys and save kernel names + stream/context.
# usage: nsys_one.sh OUTDIR -- <pairs command...>   |   nsys_one.sh --selftest   (stub nsys, planted failures, no GPU)
# Gap C fix (Veer, 25 Nov; plumbing): it no longer exits 0 on a missing or empty trace. The last line of
# OUTDIR/nsys_profile.log is "NSYS_ONE <STATUS>" and the exit code is:
#   0 OK: the trace has >= 1 kernel row (cuda_gpu_kern_sum) and cuda_gpu_trace has >= 1 row
#   2 NSYS_ABSENT: nsys not on PATH (was: silent exit 0)
#   3 PROFILE_FAILED / NO_TRACE: nsys profile rc != 0, or the .nsys-rep is missing or empty
#   4 STATS_FAILED / EMPTY_TRACE: an nsys stats rc != 0, or a report CSV is missing or has no data row
# Callers: run_pilot.pbs l.64 ignores the rc (unchanged; the status line is in the log); tools/name_gemv.sh checks the CSV.
# NSYS_ONE_NSYS overrides the nsys binary (self-test only).
set -u -o pipefail
NSYS=${NSYS_ONE_NSYS:-nsys}
end() { echo "NSYS_ONE $2" >> "$log"; exit "$1"; }
rows() { [ -s "$1" ] && [ "$(grep -c . "$1")" -gt 1 ]; }   # header + >= 1 data row

if [ "${1:-}" = "--selftest" ]; then
    T=$(mktemp -d "${TMPDIR:-/tmp}/nsys_one_st.XXXXXX"); mkdir -p "$T/bin"; me=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/nsys_one.sh
    cat > "$T/bin/nsys" <<'EOF'
#!/bin/bash
# stub: ST_NSYS = ok | profile_fail | no_rep | stats_fail | empty_kern | empty_trace
m=${ST_NSYS:-ok}; sub=$1; shift; o=""
while [ $# -gt 0 ]; do case "$1" in -o) o=$2; shift 2 ;; --report) r=$2; shift 2 ;; --trace=*|--format) [ "$1" = --format ] && shift; shift ;; --force-overwrite) shift 2 ;; *) break ;; esac; done
case "$sub" in
  profile) [ "$m" = profile_fail ] && exit 1; [ "$m" = no_rep ] || echo rep > "$o.nsys-rep"; exit 0 ;;
  stats) [ "$m" = stats_fail ] && exit 1; f="${o}_$r.csv"; echo "Name,Instances" > "$f"
         [ "$m" = empty_kern ] && [ "$r" = cuda_gpu_kern_sum ] && exit 0; [ "$m" = empty_trace ] && [ "$r" = cuda_gpu_trace ] && exit 0
         echo "k_concurrent_hops_dep,10" >> "$f"; exit 0 ;;
esac
exit 2
EOF
    chmod +x "$T/bin/nsys"; pass=0 fail=0
    for c in "ok 0 OK" "absent 2 NSYS_ABSENT" "profile_fail 3 PROFILE_FAILED" "no_rep 3 NO_TRACE" "stats_fail 4 STATS_FAILED" \
             "empty_kern 4 EMPTY_TRACE" "empty_trace 4 EMPTY_TRACE"; do
        set -- $c; d=$T/$1; nb=$T/bin/nsys; [ "$1" = absent ] && nb=$T/bin/no_such_nsys
        ST_NSYS=$1 NSYS_ONE_NSYS=$nb bash "$me" "$d" -- true > /dev/null 2>&1 < /dev/null; rc=$?
        st=$(tail -1 "$d/nsys_profile.log" 2>/dev/null)
        if [ "$rc" = "$2" ] && [ "$st" = "NSYS_ONE $3" ]; then pass=$((pass + 1)); echo "SELFTEST $1: OK (rc=$rc $st)"
        else fail=$((fail + 1)); echo "SELFTEST $1: WRONG (rc=$rc '$st', want $2 $3)"; fi
    done
    echo "SELFTEST passed $pass, failed $fail"; [ $fail = 0 ] && { echo "SELFTEST PASS"; exit 0; }; echo "SELFTEST FAIL"; exit 1
fi

out=$1; shift; [ "${1:-}" = "--" ] && shift
mkdir -p "$out"; log="$out/nsys_profile.log"; : > "$log"
command -v "$NSYS" > /dev/null 2>&1 || { echo "nsys not on PATH" >> "$log"; end 2 NSYS_ABSENT; }
"$NSYS" profile --trace=cuda --force-overwrite true -o "$out/nsys_one" "$@" >> "$log" 2>&1 || { echo "nsys profile rc=$?" >> "$log"; end 3 PROFILE_FAILED; }
[ -s "$out/nsys_one.nsys-rep" ] || end 3 NO_TRACE
for r in cuda_gpu_kern_sum cuda_gpu_trace; do   # cuda_gpu_trace: Strm, Ctx, Name per kernel
    "$NSYS" stats --report "$r" --format csv -o "$out/nsys" "$out/nsys_one.nsys-rep" > "$out/stats_$r.log" 2>&1 \
        || { echo "nsys stats $r rc=$? (see $out/stats_$r.log)" >> "$log"; end 4 STATS_FAILED; }
    rows "$out/nsys_$r.csv" || { echo "report $r: missing or no data row ($out/nsys_$r.csv)" >> "$log"; end 4 EMPTY_TRACE; }
done
end 0 OK
