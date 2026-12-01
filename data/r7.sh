#!/bin/bash
# r7.sh -- wave-1 (r7.2) session wrapper. Calls rt.sh (85d8e5ca) unchanged; never edits it.
# Lineage: run_gated.sh (19 Oct) -> launch_gpu1.sh (20 Oct: dmon scan, pmon gate, SASS check)
#          -> w50run.sh frozen labels (24 Oct) -> rt.sh (3 Nov: preflight, pmon watcher, selftest, labels).
# Adds what rt.sh and gate_r7.sh do not do: ENFORCED hashes of every wave-1 input (incl. the r7.2 source,
# which gate_r7.sh only prints), a dmon+pmon GPU scan, an independent SASS count (w6 vs r7.2, MEMBAR residual),
# device-level dmon logging (power/clocks/util) for the whole session, nvidia-smi -q snapshots before/after.
# Run inside tmux, inside a PBS job, from ~/w50.
#   r7.sh pick               scan GPUs 0-7 (dmon 3 s + pmon 3 s each, ~1 min); recommends, does not choose
#   r7.sh check G            environment + hash gate for GPU index G; aborts on any mismatch
#   r7.sh sass               SASS opcode counts per kernel, w6 vs r7.2 (after 'gate_r7.sh static' built r7.2)
#   r7.sh go G NAME CMD...   check G -> dmon on -> rt.sh start G NAME CMD... -> dmon off -> post snapshot
# Logs: ~/w50/r7log/<NAME>_<date>/ (pre.txt, dmon.log, rt.out, post.txt, session.txt).
set -u
W=${W:-$HOME/w50}
L=$W/r7log
PREREG=${PREREG:-}
die() { echo "R7 ABORT: $*" >&2; exit 1; }
h16() { sha256sum "$1" 2>/dev/null | cut -c1-16; }
need() { # need FILE EXPECTED_PREFIX  -> abort unless sha256 starts with EXPECTED_PREFIX
    local f=$1 e=$2 g
    [ -f "$f" ] || die "missing $f"
    g=$(h16 "$f")
    [ "${g:0:${#e}}" = "$e" ] && echo "  ok   $g  $f" || die "$f sha256 $g, expected $e"
}
rec() { [ -f "$1" ] && echo "  rec  $(h16 "$1")  $1" || echo "  --   (absent)          $1"; }

pick() {
    printf "%-3s %-12s %-6s %-7s %-6s %-10s %-6s %-6s %s\n" idx uuid smMax mem_MiB smMHz idle apps own active_pids
    local g sm uuid mem clk idle apps own act p n fa rec_list=""
    for g in 0 1 2 3 4 5 6 7; do
        sm=$(nvidia-smi dmon -i "$g" -s u -d 1 -c 3 2>/dev/null \
             | awk '!/^#/ && NF>=2 && $2 ~ /^[0-9]+$/ { if ($2+0 > m) m = $2+0 } END { print m+0 }')
        read -r uuid mem clk <<<"$(nvidia-smi -i "$g" --query-gpu=uuid,memory.used,clocks.sm \
             --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | tr ',' ' ')"
        [ -n "${uuid:-}" ] || continue
        idle=$(nvidia-smi -i "$g" --query-gpu=clocks_event_reasons.gpu_idle --format=csv,noheader 2>/dev/null | tr -d ' ')
        apps=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
        own=0; for p in $apps; do [ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" = "$USER" ] && own=$((own+1)); done
        act=$(nvidia-smi pmon -i "$g" -s u -c 3 2>/dev/null | awk '!/^#/ && NF>=5 && $2 ~ /^[0-9]+$/ {
                  if (($4 != "-" && $4+0 > 0) || ($5 != "-" && $5+0 > 0)) a[$2] = 1 }
              END { for (p in a) printf "%s ", p }')
        n=$(echo "$apps" | grep -c .)
        fa=0; for p in $act; do [ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" = "$USER" ] || fa=$((fa+1)); done
        printf "%-3s %-12s %-6s %-7s %-6s %-10s %-6s %-6s %s\n" "$g" "${uuid:0:12}" "$sm" "$mem" "$clk" "${idle:-?}" "$n" "$own" "${act:--}"
        [ "$sm" = 0 ] && [ "$fa" = 0 ] && [ "$own" = 0 ] && [ "$mem" -lt 70000 ] 2>/dev/null && rec_list="$rec_list $g"
    done
    echo "candidates (SM 0 in 3 dmon samples, no active foreign PID in 3 pmon samples, none of yours, <70 GB used):${rec_list:- none}"
    echo "idle column: 'Active' means the driver reports the GPU idle. Sleeping tenants (apps>0, no activity) give TENANT_IDLE labels."
}

check() {
    local G=${1:?usage: r7.sh check G} u mig nv
    echo "== r7 check  $(date '+%F %T %Z')  host=$(hostname -s)  job=${PBS_JOBID:-none}  G=$G"
    [ -n "${PBS_JOBID:-}" ] || die "not inside a PBS job"
    case $(hostname -s) in gpu01|gpu02) ;; *) die "host $(hostname -s) is not gpu01/gpu02" ;; esac
    pgrep -a nvidia-cuda-mps >/dev/null && die "MPS daemon is running: $(pgrep -a nvidia-cuda-mps)"
    echo "  ok   MPS off"
    # Scoped to GPU G and with the wrapper command lines (rt.sh/r7.sh, this shell, its parent) excluded,
    # so 'r7.sh go' cannot trip on itself. rt.sh preflight repeats this as the authoritative check.
    local uu mine p c
    uu=$(nvidia-smi -i "$G" --query-gpu=uuid --format=csv,noheader 2>/dev/null) || die "nvidia-smi cannot see GPU $G"
    mine=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null \
           | awk -F'[,[:space:]]+' -v u="$uu" '$2==u && $1 ~ /^[0-9]+$/ {print $1}' \
           | while read -r p; do
               { [ "$p" = "$$" ] || [ "$p" = "$PPID" ]; } && continue
               [ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" = "$USER" ] || continue
               c=$(ps -o args= -p "$p" 2>/dev/null)
               echo "$c" | grep -qE 'rt\.sh|r7\.sh' && continue
               echo "$p $c"
             done)
    [ -z "$mine" ] || die "one of your processes is already on GPU $G: $mine"
    echo "  ok   none of your processes on GPU $G"
    u=$(nvidia-smi -i "$G" --query-gpu=uuid --format=csv,noheader 2>/dev/null) || die "nvidia-smi cannot see GPU $G"
    mig=$(nvidia-smi -i "$G" --query-gpu=mig.mode.current --format=csv,noheader 2>/dev/null | tr -d ' ')
    case $mig in Disabled|"[N/A]") echo "  ok   MIG $mig" ;; *) die "MIG mode on GPU $G is '$mig'" ;; esac
    nvidia-smi -i "$G" --query-gpu=name,uuid,driver_version,compute_mode,persistence_mode,clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu,memory.used \
        --format=csv 2>/dev/null | sed 's/^/  /'
    nv=$(nvcc --version 2>/dev/null | grep -o 'V[0-9.]*' | head -1)
    [ "${nv#V12.8}" != "$nv" ] && echo "  ok   nvcc $nv" || echo "  WARN nvcc '${nv:-not on PATH}' (w6 was built with 12.8; gate_r7.sh build needs nvcc)"
    command -v cuobjdump >/dev/null && echo "  ok   cuobjdump on PATH" || echo "  WARN cuobjdump not on PATH (r7.sh sass and gate u1-u3 need it)"
    command -v gawk >/dev/null && echo "  ok   gawk" || die "gawk missing (rt.sh labels need it)"
    echo "-- enforced hashes"
    need "$W/rt.sh"                     85d8e5cabe3854f0
    need "$W/w6"                        b6f47d55
    need "$W/w50run2.sh"                7e512680
    need "$W/h100_verify_rev17w_r7_2.cu" 16dc746e1ddac3d3
    need "$W/h100_verify_rev17w.cu"     12c922919f6c51da
    need "$W/h100_verify_rev17w_r6.cu"  12c922919f6c51da
    echo "-- recorded hashes (compare with the laptop tag checkout <DRIVE>\\mnt\\d\\w1_tag)"
    rec "$W/gate_r7.sh"; rec "$W/autorun2.sh"; rec "$W/argsets_w1.txt"; rec "$W/test_autorun2.sh"
    rec "$W/h100_verify_rev17w_r7_2"; rec "$W/gate_r7/w6_frozen"
    for f in "$W/rt.sh" "$W/gate_r7.sh" "$W/autorun2.sh" "$W/test_autorun2.sh" "$W/w50run2.sh"; do
        [ -f "$f" ] || continue; bash -n "$f" || die "syntax error in $f"
        grep -q $'\r' "$f" && die "$f has CRLF line endings"
    done
    echo "  ok   bash -n and no CRLF on all scripts"
    if [ -n "$PREREG" ]; then
        [ "$PREREG" = a1add21 ] && echo "  ok   PREREG=$PREREG (tag r7.2-wave1)" || echo "  WARN PREREG=$PREREG is not a1add21 (tag r7.2-wave1)"
    else
        echo "  WARN PREREG not set (go refuses to start without it)"
    fi
    echo "-- disk"; df -h "$W" | tail -1 | sed 's/^/  /'
    echo "-- nvidia-smi -q snapshot (CLOCK PERFORMANCE POWER TEMPERATURE ECC) saved next to this output when run via go"
    echo "== r7 check PASS for GPU $G ($u)"
}

sass() {
    local b6=$W/w6 b7=$W/h100_verify_rev17w_r7_2 b k op c6 c7 bad=0
    [ -x "$b7" ] || die "r7.2 binary $b7 not built yet: run 'bash $W/gate_r7.sh static' first"
    command -v cuobjdump >/dev/null || die "cuobjdump not on PATH (load the CUDA module)"
    mkdir -p "$L"
    for b in "$b6" "$b7"; do cuobjdump -sass "$b" > "$L/sass_$(basename "$b").txt" 2>&1 || die "cuobjdump failed on $b"; done
    cnt() { awk -v k="$2" -v op="$3" '/Function :/ { on = (index($0, k) > 0) } on && index($0, op) > 0 { n++ } END { print n+0 }' "$1"; }
    fn()  { grep -c "Function :.*$2" "$1"; }
    printf "%-18s %-18s %6s %6s\n" kernel opcode w6 r7.2
    for k in k_concurrent_hops k_stressor; do
        [ "$(fn "$L/sass_h100_verify_rev17w_r7_2.txt" "$k")" -ge 1 ] || { echo "  r7.2 has no kernel named $k"; bad=1; continue; }
        for op in LDG.E.STRONG.GPU LDG.E.STRONG.SYS LDG STG ATOM RED MEMBAR CCTL CS2R; do
            c6=$(cnt "$L/sass_w6.txt" "$k" "$op"); c7=$(cnt "$L/sass_h100_verify_rev17w_r7_2.txt" "$k" "$op")
            printf "%-18s %-18s %6s %6s%s\n" "$k" "$op" "$c6" "$c7" "$([ "$c6" != "$c7" ] && echo '   <- differs')"
        done
    done
    echo "MEMBAR in victim/stressor (Behind Bars residual check, report): w6 $(cnt "$L/sass_w6.txt" k_concurrent_hops MEMBAR)/$(cnt "$L/sass_w6.txt" k_stressor MEMBAR), r7.2 $(cnt "$L/sass_h100_verify_rev17w_r7_2.txt" k_concurrent_hops MEMBAR)/$(cnt "$L/sass_h100_verify_rev17w_r7_2.txt" k_stressor MEMBAR)"
    echo "REPORT only: gate_r7.sh u1-u3 is the authoritative SASS gate. A 'differs' row is a question for that gate's output, not a verdict."
    [ $bad = 0 ] || die "kernel missing from r7.2"
}

dmonsum() { # summarise dmon over samples where SM util >= 50 (our kernels running)
    awk '/^#/ && /pclk/ && !h { s = $0; sub(/^#/, "", s); n = split(s, a, " "); for (i = 1; i <= n; i++) c[a[i]] = i; h = 1; next }
         /^#/ { next }
         h && c["sm"] && $(c["sm"]) ~ /^[0-9]+$/ { t++; if ($(c["sm"]) + 0 >= 50) { b++; p = $(c["pclk"]) + 0; w = $(c["pwr"]) + 0
                  if (!mn || p < mn) mn = p; if (p > mx) mx = p; if (w > wm) wm = w } }
         END { if (!h) { print "dmon: no header parsed"; exit }
               printf "dmon: %d samples, %d with SM>=50%%: pclk %d-%d MHz, max power %d W%s\n", t, b, mn, mx, wm,
                      (mx - mn > 15 ? "   <- SM clock moved under load; report clock per point" : "") }' "$1"
}

go() {
    [ $# -ge 3 ] || die "usage: PREREG=<commit> r7.sh go G NAME CMD..."
    local G=$1 N=$2 D U DP rc; shift 2
    [ -n "$PREREG" ] || die "set PREREG=<commit> (wave 1: a1add21)"
    D=$L/${N}_$(date +%Y%m%d_%H%M%S); mkdir -p "$D"
    check "$G" 2>&1 | tee "$D/pre.txt"; [ "${PIPESTATUS[0]}" -eq 0 ] || die "check failed, see $D/pre.txt"
    nvidia-smi -i "$G" -q -d CLOCK,PERFORMANCE,POWER,TEMPERATURE,ECC > "$D/pre_q.txt" 2>&1
    U=$(nvidia-smi -i "$G" --query-gpu=uuid --format=csv,noheader)
    nvidia-smi dmon -i "$U" -s pucm -d 1 -o DT > "$D/dmon.log" 2>&1 &
    DP=$!
    trap 'kill $DP 2>/dev/null' EXIT INT TERM
    echo "R7 $N: G=$G uuid=$U PREREG=$PREREG log=$D cmd=$*" | tee "$D/session.txt"
    ( export G PREREG; bash "$W/rt.sh" start "$G" "$N" "$@" ) 2>&1 | tee "$D/rt.out"
    rc=${PIPESTATUS[0]}
    kill $DP 2>/dev/null; wait $DP 2>/dev/null
    nvidia-smi -i "$G" -q -d CLOCK,PERFORMANCE,POWER,TEMPERATURE,ECC > "$D/post_q.txt" 2>&1
    dmonsum "$D/dmon.log" | tee -a "$D/session.txt"
    grep -h -E 'CLEAN|TENANT_IDLE|CONTAMINATED|UNWATCHED' "$D/rt.out" | tail -5 | sed 's/^/label: /' | tee -a "$D/session.txt"
    echo "R7 $N done rc=$rc  log=$D" | tee -a "$D/session.txt"
    return "$rc"
}

mkdir -p "$L"
case "${1:-}" in
    pick)  pick ;;
    check) [ $# -eq 2 ] || die "usage: r7.sh check G"; check "$2" ;;
    sass)  sass ;;
    go)    shift; go "$@" ;;
    *)     sed -n '2,15p' "$0"; exit 1 ;;
esac
