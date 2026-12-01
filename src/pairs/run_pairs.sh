#!/usr/bin/env bash
# run_pairs.sh -- PAIRS1 batch runner (prereg docs/prereg/PAIRS1_2026-11-05.md; README.md here).
#   bash run_pairs.sh --tag TAG --budget-hours H [--smoke] [--bin PATH]
#   bash run_pairs.sh --fake-test          (GPU-free self-test against fake_pairs.sh)
# TAG must contain the short hostname. The budget counts from runner start. Cells are the CELL lines
# of README.md. PAIRS_* environment variables are test hooks only (the fake test sets them).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TAG="" BUDGET_H="" SMOKE=0 FAKETEST=0 BIN="./pairs" PLAN=pairs1
while [ $# -gt 0 ]; do
    case "$1" in
        --tag) TAG=${2-}; shift 2 ;;
        --budget-hours) BUDGET_H=${2-}; shift 2 ;;
        --smoke) SMOKE=1; shift ;;
        --bin) BIN=${2-}; shift 2 ;;
        --fake-test) FAKETEST=1; shift ;;
        --plan) PLAN=${2-}; shift 2 ;;
        *) echo "run_pairs: unknown argument $1" >&2; exit 2 ;;
    esac
done

NVSMI=${PAIRS_NVSMI:-nvidia-smi}
NVSMI_TO=${PAIRS_NVSMI_TO:-30}
nvq() {   # one-shot nvidia-smi/NVML call with a timeout: on a hang, fail loud (NVSMI_TIMEOUT) and stop the runner
    timeout "$NVSMI_TO" "$@"; local r=$?
    if [ $r = 124 ]; then echo "FATAL NVSMI_TIMEOUT after ${NVSMI_TO}s: $*" >&2; kill -TERM $$ 2>/dev/null; exit 9; fi
    return $r
}
# pick_choose "idx:uuid:fres"... -> "idx uuid KIND": first candidate with no resident process (NO_RESIDENT) wins over
# a TENANT_IDLE one (idle foreign context resident; it holds the SM clock at 1980 MHz, a GPU with none sits at 345 MHz).
pick_choose() {
    local c t=""
    for c in "$@"; do
        if [ "${c##*:}" = 0 ]; then local r=${c%:*}; echo "${r%%:*} ${r#*:} NO_RESIDENT"; return 0; fi
        [ -z "$t" ] && t=$c
    done
    [ -n "$t" ] && { local r=${t%:*}; echo "${r%%:*} ${r#*:} TENANT_IDLE"; return 0; }
    return 1
}
RUNS_ROOT=${PAIRS_RUNS_ROOT:-$HOME/w50/pairs/runs}
TIMEOUT_S=${PAIRS_TIMEOUT_S:-300}
PICK_S=${PAIRS_PICK_S:-60}
RETRY_S=${PAIRS_RETRY_S:-300}
RETRY_MAX_S=${PAIRS_RETRY_MAX_S:-1000000000}   # no-idle-GPU re-checks run up to the budget cap
MIN_FREE_MB=${PILOT_MIN_FREE_MB:-8192}   # pick gate: candidate needs memory.free >= this (MiB) at selection

LABEL_PAD_S=${PAIRS_LABEL_PAD_S:-10}   # label window: [process start - 10 s, process end + 10 s] (card 14i)
QUIET_S=${PAIRS_QUIET_S:-30}           # foreign silence required before the next process
QUIET_MAX_S=${PAIRS_QUIET_MAX_S:-600}  # longest wait for it, then re-pick
CYCLES_MAX=${PAIRS_CYCLES_MAX:-100000}
CELLS_RE=${PAIRS_CELLS_RE:-.}
README=${PAIRS_README:-$HERE/README.md}
# SST plan (docs/prereg/SST_2026-11-06.md): cells from sst_cells.md, 16 processes per cell (cycles), smoke = every cell x 2
case "$PLAN" in
    pairs1) ;;
    sst) README=${PAIRS_README:-$HERE/sst_cells.md}; if [ "$SMOKE" = 1 ]; then CYCLES_MAX=${PAIRS_CYCLES_MAX:-2}; SMOKE=0; else CYCLES_MAX=${PAIRS_CYCLES_MAX:-16}; fi ;;
    pilot) README=${PAIRS_README:-$HERE/pilot_cells.md}; CYCLES_MAX=${PAIRS_CYCLES_MAX:-8} ;;   # PAIRS2 pilot: no gates
    pilotcal) README=${PAIRS_README:-$HERE/pilot_cal_cells.md}; CYCLES_MAX=1 ;;   # PAIRS2 CTA calibration: no gates
    *) echo "run_pairs: --plan must be pairs1, sst, pilot or pilotcal" >&2; exit 2 ;;
esac
ME=${USER:-$(id -un)}
HOST_S=$(hostname -s 2>/dev/null || hostname)
ORIG_CVD=${CUDA_VISIBLE_DEVICES-<unset>}
up_s() { awk '{printf "%d", $1}' /proc/uptime; }   # whole seconds since boot: the budget clock (never steps)
T0=$(up_s)   # budget clock: runner start, so the initial GPU wait and any re-pick count against --budget-hours

# =============================================================================================
# fake test (no GPU): run this runner against fake_pairs.sh in each FAKE mode, check the records
# =============================================================================================
fake_test() {
    local root; root=$(mktemp -d "${TMPDIR:-/tmp}/pairs_fake.XXXXXX")
    local stub=$root/nvidia-smi
    cat > "$stub" <<'STUB'
#!/usr/bin/env bash
# nvidia-smi stand-in: GPU 0 busy in dmon (sm 30), GPU 1 idle (busy too with STUB_ALLBUSY=1).
# Per-GPU pmon (-i) windows: see the counters below.
ts() { date +'%Y%m%d %H:%M:%S'; }
case " $* " in
    *" --query-gpu=index,memory.free "*) echo "0, ${STUB_FREE0:-81000}"; echo "1, ${STUB_FREE1:-81000}" ;;
    *" --query-gpu=index,clocks.sm "*) echo "0, 345"; echo "1, 1980" ;;
    *" --query-gpu="*) echo "0, GPU-00000000-0000-0000-0000-fake00000000"; echo "1, GPU-11111111-1111-1111-1111-fake11111111" ;;
    *" pmon "*)
        gi=""; set -- "$@"; while [ $# -gt 0 ]; do [ "$1" = -i ] && gi=$2; shift; done
        # per-GPU windows (-i) are counted in STUB_STATE: the first STUB_CONTAM_N show a foreign busy
        # process, the first STUB_NOHDR_N print no header (STUB_CONTAM=1: every window contaminated)
        n=0
        if [ -n "$gi" ] && [ -n "${STUB_STATE-}" ]; then n=$(cat "$STUB_STATE" 2>/dev/null || echo 0); echo $((n + 1)) > "$STUB_STATE"; fi
        contam=0; nohdr=0
        if [ -n "$gi" ] && { [ "${STUB_CONTAM:-0}" = 1 ] || [ "$n" -lt "${STUB_CONTAM_N:-0}" ]; }; then contam=1; fi
        if [ -n "$gi" ] && [ "$n" -lt "${STUB_NOHDR_N:-0}" ]; then nohdr=1; fi
        if [ $nohdr = 0 ]; then
            echo "#Date       Time        gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command"
            echo "#YYYYMMDD   HH:MM:SS    Idx           #    C/G      %      %      %      %      %      %    name"
        fi
        while :; do
            for g in ${gi:-0 1}; do
                op=""; [ "${STUB_PMON_OWN:-0}" = 1 ] && for q in $(pgrep -f "fake_pairs.*${PAIRS_RUNS_ROOT:-/nonexistent}/" 2>/dev/null); do [ "$(cat /proc/$q/comm 2>/dev/null)" != timeout ] && op=$q; done
                if [ -n "$op" ]; then echo " $(ts)    $g     $op     C     40      9      -      -      -      -    fake_pairs"   # our own busy pid
                elif [ $contam = 1 ]; then echo " $(ts)    $g     424242     C     37      5      -      -      -      -    tenant"
                else echo " $(ts)    $g          -     -      -      -      -      -      -      -    -"; fi
            done
            sleep 1
        done ;;
    *" dmon "*)
        echo "#Date       Time        gpu    pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk"
        echo "#YYYYMMDD   HH:MM:SS    Idx      W      C      C      %      %      %      %      %      %    MHz    MHz"
        # STUB_SWAP_FILE: once it exists, GPU 1 is busy and GPU 0 idle (a re-pick moves to GPU 0)
        while :; do
            s0=30 s1=0
            [ "${STUB_ALLBUSY:-0}" = 1 ] && s1=30
            if [ -n "${STUB_SWAP_FILE-}" ] && [ -e "$STUB_SWAP_FILE" ]; then s0=0 s1=30; fi
            echo " $(ts)      0     70     40      -     $s0      5      0      0      0      0   2619   1980"
            echo " $(ts)      1     70     40      -     $s1      0      0      0      0      0   2619   1980"
            sleep 1
        done ;;
    *) echo "stub nvidia-smi: unsupported $*" >&2; exit 1 ;;
esac
STUB
    chmod +x "$stub"
    local fw=$root/fake_gpuwatch   # watcher stand-in: heartbeats every 100 ms, pauses while <file>.pause exists
    cat > "$fw" <<'FW'
#!/usr/bin/env bash
out="" gpus="0,1"
# monotonic stand-in: seconds since boot from /proc/uptime (10 ms resolution), the same clock --now-mono prints
mono() { awk '{printf "%.0f\n", $1 * 1e9}' /proc/uptime; }
while [ $# -gt 0 ]; do
    case "$1" in --out) out=$2; shift 2 ;; --gpus) gpus=$2; shift 2 ;; --interval-ms) shift 2 ;; --probe) echo "PROBE OK fake"; exit 0 ;;
                 --now-mono) mono; exit 0 ;; *) shift ;; esac
done
trap 'echo "STOP $(date +%s%N) $(mono)" >> "$out"; exit 0' TERM INT
echo "START $(date +%s%N) driver=fake nvml=fake devices=2 interval_ms=100 pid=$$ uid=$(id -u) mono=$(mono)" >> "$out"
for g in ${gpus//,/ }; do echo "GPU $g GPU-fake-$g fake" >> "$out"; done
i=0
while :; do
    if [ ! -e "$out.pause" ]; then
        w=$(date +%s%N); m=$(mono); echo "HB $w $m" >> "$out"
        if [ $((i % 10)) = 0 ]; then for g in ${gpus//,/ }; do echo "RESCHK $w $g 0 $m" >> "$out"; done; fi
    fi
    i=$((i + 1))
    sleep 0.1 & wait $!
done
FW
    chmod +x "$fw"
    # wallstep (4b 16a): a PATH shim for `date`; once the step file exists, epoch formats run 2 s behind
    mkdir -p "$root/shim"
    cat > "$root/shim/date" <<'SHIM'
#!/usr/bin/env bash
real=${REAL_DATE:?}
if [ -n "${FAKE_WALLSTEP_FILE-}" ] && [ -e "$FAKE_WALLSTEP_FILE" ]; then
    case "$*" in
        +%s%N) echo $(( $("$real" +%s%N) - 2000000000 )); exit 0 ;;
        +%s) echo $(( $("$real" +%s) - 2 )); exit 0 ;;
    esac
fi
exec "$real" "$@"
SHIM
    chmod +x "$root/shim/date"
    local real_date; real_date=$(command -v date)
    local cells='^(sens_copy16_stream48|matched_copy16_small_off|real_gemm512_gateup1_off|sampler_chase100)$'
    local fails=() m
    # pickpref: a GPU with no resident process wins over a TENANT_IDLE one, in either order; TENANT_IDLE only as fallback
    [ "$(pick_choose 0:GPU-a:1 1:GPU-b:0)" = "1 GPU-b NO_RESIDENT" ] || fails+=("pickpref: no-resident GPU 1 not preferred over TENANT_IDLE GPU 0")
    [ "$(pick_choose 0:GPU-a:0 1:GPU-b:2)" = "0 GPU-a NO_RESIDENT" ] || fails+=("pickpref: first no-resident GPU not picked")
    [ "$(pick_choose 0:GPU-a:3)" = "0 GPU-a TENANT_IDLE" ] || fails+=("pickpref: TENANT_IDLE fallback not picked/logged")
    pick_choose > /dev/null && fails+=("pickpref: empty candidate list picked something")
    # run_fake name FAKE cycles cells_re pad [VAR=value ...]   (extra env for fake_pairs.sh / the stub)
    run_fake() {
        local name=$1 fk=$2 cy=$3 re=$4 pad=$5; shift 5
        mkdir -p "$root/state_$name"
        env -u CUDA_VISIBLE_DEVICES FAKE="$fk" FAKE_STATE_DIR="$root/state_$name" STUB_STATE="$root/state_$name/stub" \
            PAIRS_NVSMI="$stub" PAIRS_GPUWATCH="$fw" PAIRS_RUNS_ROOT="$root/runs_$name" \
            PAIRS_LABEL_PAD_S="$pad" PAIRS_QUIET_S=3 PAIRS_QUIET_MAX_S=30 \
            PAIRS_TIMEOUT_S=3 PAIRS_PICK_S=2 PAIRS_RETRY_S=1 PAIRS_RETRY_MAX_S=3 \
            PAIRS_CYCLES_MAX="$cy" PAIRS_CELLS_RE="$re" PAIRS_README="$README" "$@" \
            bash "$HERE/run_pairs.sh" --tag "fake_$HOST_S" --budget-hours 1 --bin "$HERE/fake_pairs.sh" > "$root/$name.out" 2>&1
        echo $?
    }
    # check name expected_status rc [cell exempt from the status check]; sets CB to the batch dir
    CB=""
    check() {
        local name=$1 want=$2 rc=$3 ex=${4-} b idx bad nst
        CB=""
        b=$(ls -d "$root/runs_$name"/fake_* 2>/dev/null | head -1)
        idx=$b/index.csv
        if [ -z "$b" ] || [ ! -s "$idx" ]; then fails+=("$name: no batch dir / index.csv (runner rc=$rc; see $root/$name.out)"); return; fi
        case "$b" in *_g1_*) ;; *) fails+=("$name: picked $(basename "$b"), expected GPU 1 (GPU 0 busy in dmon)") ;; esac
        [ -s "$b/select.txt" ] || fails+=("$name: select.txt missing")
        [ -s "$b/DONE.txt" ] || fails+=("$name: DONE.txt missing")
        bad=$(awk -F, -v w="$want" -v ex="$ex" 'NR>1 && $1!=ex && $8!=w && $8!="SKIPPED" {print $3"="$8}' "$idx" | head -3)
        [ -z "$bad" ] || fails+=("$name: rows not $want: $bad")
        nst=$(awk -F, -v w="$want" 'NR>1 && $8==w' "$idx" | wc -l)
        [ "$nst" -gt 0 ] || fails+=("$name: no row with status $want")
        CB=$b
    }
    rows() { awk -F, -v c="$2" -v y="$3" 'NR>1 && $1==c && (y=="" || $2==y)' "$1/index.csv" | wc -l; }
    local r b
    # ok: 3 cycles, every process OK
    r=$(run_fake ok ok 3 "$cells" 0); check ok OK "$r"; b=$CB
    if [ -n "$b" ]; then
        [ "$r" = 0 ] || fails+=("ok: runner rc=$r")
        [ -s "$b/PILOT_REPORT.txt" ] || fails+=("ok: PILOT_REPORT.txt missing after 3 cycles")
        # per (cell, cycle): exactly one final row, any extra rows only documented reruns (CONTAMINATED / UNWATCHED)
        local okc
        okc=$(awk -F, 'NR > 1 { k = $1 "," $2; n[k]++; if ($5 != "CONTAMINATED" && $5 != "UNWATCHED") { fin[k]++; if ($8 != "OK") nok[k]++ } }
                  END { g = 0; for (k in n) { g++; if (fin[k] != 1 || nok[k]) bad = bad " " k } printf "%d%s\n", g, bad }' "$b/index.csv")
        case "$okc" in "16") ;; *) fails+=("ok: expected 16 (cell,cycle) groups with one final OK row each, got $okc") ;; esac
        grep -q "SKIPPED" "$b/index.csv" && fails+=("ok: a cell was skipped with a valid pair.json")
        grep -q "reason=CYCLES_MAX" "$b/DONE.txt" || fails+=("ok: DONE.txt reason not CYCLES_MAX")
        [ -s "$b/pair.json" ] || fails+=("ok: batch pair.json missing")
    fi
    # assert: every process exits 3; gate verdicts still come from their own lines (G2 PASS, G11 PASS, pair valid)
    r=$(run_fake assert assert 3 "$cells" 0); check assert ASSERT_FAIL "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q '^matched_copy16_small_off,1,.*SKIPPED' "$b/index.csv" && fails+=("assert: pair cell skipped although pair.json says valid")
        grep -q 'G2_FAIL\|G11_FAIL' "$b/index.csv" && fails+=("assert: gate flags set although the verdict lines say PASS")
        [ -s "$b/PILOT_REPORT.txt" ] || fails+=("assert: PILOT_REPORT.txt missing")
        grep -q "reason=GLOBAL_STOP" "$b/DONE.txt" || fails+=("assert: DONE.txt reason not GLOBAL_STOP (100% assert failures)")
    fi
    # g11: gate_isolation verdict FAIL -> slowdown cells flagged, stop after cycle 1
    r=$(run_fake g11 ok 3 "$cells" 0 FAKE_G11=FAIL); check g11 OK "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q "reason=G11_FAIL" "$b/DONE.txt" || fails+=("g11: DONE.txt reason not G11_FAIL")
        awk -F, 'NR>1 && $2>1' "$b/index.csv" | grep -q . && fails+=("g11: ran past cycle 1 after G11 FAIL")
        grep -q '^sens_copy16_stream48,1,.*G11_FAIL' "$b/index.csv" || fails+=("g11: slowdown cell sens not flagged G11_FAIL")
        grep -q '^real_gemm512_gateup1_off,1,.*G11_FAIL' "$b/index.csv" || fails+=("g11: slowdown cell real not flagged G11_FAIL")
        grep -q '^sampler_chase100,1,.*G11_FAIL' "$b/index.csv" && fails+=("g11: sampler cell wrongly flagged G11_FAIL")
        grep -q 'G2_FAIL' "$b/index.csv" && fails+=("g11: G2_FAIL flag with G2 passing")
    fi
    # drift4 (4b, 16c): 4% clock drift is descriptive -> process kept (OK) and the drift logged
    r=$(run_fake drift4 ok 1 '^sens_copy16_stream48$' 0 FAKE_DRIFT=4 FAKE_DRIFT_MODE=sens); check drift4 OK "$r"; b=$CB
    if [ -n "$b" ]; then
        d=$(awk -F, '$1=="sens_copy16_stream48"{print $3; exit}' "$b/index.csv")
        grep -q '^INFO CLOCK_DRIFT .*drift=0.0400' "$b/$d/asserts.txt" 2>/dev/null || fails+=("drift4: drift value not logged")
        grep -q "GLOBAL_STOP" "$b/DONE.txt" && fails+=("drift4: drift caused a stop")
    fi
    # drift12 (4b, 16c): 12% drift = timer fault -> that process excluded (G7 FAIL), not rerun, batch continues
    r=$(run_fake drift12 ok 2 '^sens_copy16_stream48$' 0 FAKE_DRIFT=12 FAKE_DRIFT_MODE=sens); check drift12 OK "$r" sens_copy16_stream48; b=$CB
    if [ -n "$b" ]; then
        grep -q '^sens_copy16_stream48,1,[^,]*,3,[^,]*,[^,]*,[^,]*,ASSERT_FAIL,' "$b/index.csv" || fails+=("drift12: 12% drift not excluded")
        d=$(awk -F, '$1=="sens_copy16_stream48"{print $3; exit}' "$b/index.csv")
        grep -q '^FAIL G7_CLOCK_DRIFT' "$b/$d/asserts.txt" 2>/dev/null || fails+=("drift12: no G7 FAIL line")
        grep -q '^sens_copy16_stream48,1,[^,]*_a2,' "$b/index.csv" && fails+=("drift12: excluded process was rerun")
        grep -q "reason=CYCLES_MAX" "$b/DONE.txt" || fails+=("drift12: batch did not continue (DONE $(head -1 "$b/DONE.txt"))")
    fi
    # wallstep (4b 16a): the wall clock steps back 2 s mid-process -> duration and label still right (monotonic)
    mkdir -p "$root/state_wallstep"
    r=$(run_fake wallstep ok 1 '^sens_copy16_stream48$' 1 FAKE_WATCH=wallstep FAKE_WATCH_MODE=sens FAKE_WATCH_N=1 \
        FAKE_WALLSTEP_FILE="$root/state_wallstep/stepped" REAL_DATE="$real_date" PATH="$root/shim:$PATH")
    check wallstep OK "$r"; b=$CB
    if [ -n "$b" ]; then
        [ -e "$root/state_wallstep/stepped" ] || fails+=("wallstep: the wall clock was never stepped")
        local wrow wdur
        wrow=$(awk -F, '$1=="sens_copy16_stream48" && $2==1' "$b/index.csv" | head -1)
        wdur=$(cut -d, -f6 <<< "$wrow")
        awk -v d="$wdur" 'BEGIN { exit !(d >= 0.4 && d < 2.0) }' || fails+=("wallstep: duration $wdur s not the ~0.5 s the process ran")
        [ "$(cut -d, -f5 <<< "$wrow")" = CLEAN ] || fails+=("wallstep: label $(cut -d, -f5 <<< "$wrow"), expected CLEAN")
        grep -q '^sens_copy16_stream48,1,[^,]*_a2,' "$b/index.csv" && fails+=("wallstep: process rerun after the wall step")
        awk '$1 == "HB" { if (p && $2 + 0 < p - 1e9) back = 1; p = $2 + 0 } END { exit !back }' "$b/gpuwatch.txt" ||
            fails+=("wallstep: watcher wall time never went backwards (shim not in effect)")
    fi
    # nosleep (4b, 16a): no sleep between processes; labels still come out right from the watcher afterwards
    r=$(run_fake nosleep ok 2 "$cells" 1 FAKE_WATCH=burst FAKE_WATCH_MODE=sampler FAKE_WATCH_N=1); check nosleep OK "$r"; b=$CB
    if [ -n "$b" ]; then
        # every label must equal the 14i rule applied to the watcher file: CONTAMINATED iff a foreign burst sample
        # lies in [start - 1 s, end + 1 s] (neighbours of the burst process are contaminated too: no gaps, 16a)
        local lbad
        lbad=$(awk 'FNR == NR { if ($1 ~ /^[0-9]+$/ && $4 == 424242) bt[++nb] = $10 + 0; next }
                  / cell=/ && / ts_ns=/ { for (i = 1; i <= NF; i++) { if ($i ~ /^cell=/) c = substr($i, 6); if ($i ~ /^ts_ns=/) t0 = substr($i, 7) + 0
                                                         if ($i ~ /^te_ns=/) t1 = substr($i, 7) + 0; if ($i ~ /^label=/) l = substr($i, 7) }
                      want = "CLEAN"; for (k = 1; k <= nb; k++) if (bt[k] >= t0 - 1e9 && bt[k] <= t1 + 1e9) want = "CONTAMINATED"
                      n++; if (l != want) bad = bad " " c ":" l "!=" want }
                  END { if (nb == 0) bad = " no-burst-in-watcher"; printf "%d%s\n", n, bad }' "$b/gpuwatch.txt" "$b/runner.log")
        case "$lbad" in *" "*) fails+=("nosleep: labels disagree with the watcher rule:${lbad#* }") ;; esac
        grep -q '^sampler_chase100,1,[^,]*_a1,[^,]*,CONTAMINATED,' "$b/index.csv" || fails+=("nosleep: the burst process not CONTAMINATED")
        [ "$(awk -F, 'NR>1 && $5=="CONTAMINATED" && $9 > 1' "$b/index.csv" | wc -l)" = 0 ] || fails+=("nosleep: a rerun was CONTAMINATED")
        local gaps
        gaps=$(awk '/ cell=/ && / ts_ns=/ {
                c = ""; t0 = 0; t1 = 0; lab = ""; cy = ""
                for (i = 1; i <= NF; i++) { if ($i ~ /^cycle=/) cy = substr($i, 7); if ($i ~ /^cell=/) c = substr($i, 6); if ($i ~ /^ts_ns=/) t0 = substr($i, 7) + 0
                                             if ($i ~ /^te_ns=/) t1 = substr($i, 7) + 0; if ($i ~ /^label=/) lab = substr($i, 7) }
                gate = (c ~ /^gate_/ || c == "footprint_sweep")
                # same cycle only: the end-of-cycle drain waits for the last labels (G11 / pilot decisions)
                if (!gate && pe > 0 && !pcont && cy == pcy) { n++; g = (t0 - pe) / 1e9; if (g > 1.0) bad = bad " " c ":" g }
                if (!gate) { pe = t1; pcy = cy; pcont = (lab == "CONTAMINATED") } else pe = 0 }
            END { printf "%d%s\n", n, bad }' "$b/runner.log")
        case "$gaps" in
            *" "*) fails+=("nosleep: a pause > 1 s between processes:${gaps#* }") ;;
            0|"") fails+=("nosleep: no consecutive non-gate processes to check") ;;
        esac
    fi
    # crash: no gate verdicts -> G2 FAIL, G11 FAIL, pair invalid
    r=$(run_fake crash crash 3 "$cells" 0); check crash CUDA_ERROR "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q '^matched_copy16_small_off,1,.*SKIPPED' "$b/index.csv" || fails+=("crash: pair cell not skipped without a pair.json verdict")
        grep -q '^real_gemm512_gateup1_off,1,.*G2_FAIL;G11_FAIL' "$b/index.csv" || fails+=("crash: cuBLAS slowdown cell not flagged G2_FAIL;G11_FAIL")
        grep -q "reason=G11_FAIL" "$b/DONE.txt" || fails+=("crash: no G11 verdict did not stop after cycle 1")
    fi
    r=$(run_fake hang hang 1 "$cells" 0); check hang TIMEOUT "$r"
    r=$(run_fake nodir nodir 1 "$cells" 0); check nodir NO_OUTPUT "$r"
    # watcher labels (card 14i), each injected into the first process (gate_cublas, attempt 1) only:
    # (a) a 300 ms foreign burst -> CONTAMINATED, rerun CLEAN, next process waits for foreign silence
    r=$(run_fake wburst ok 1 '^sens_copy16_stream48$' 1 FAKE_WATCH=burst FAKE_WATCH_N=1); check wburst OK "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q '^gate_cublas,1,[^,]*_a1,[^,]*,CONTAMINATED,' "$b/index.csv" || fails+=("wburst: foreign burst not labelled CONTAMINATED")
        grep -q '^gate_cublas,1,[^,]*_a2,[^,]*,CLEAN,' "$b/index.csv" || fails+=("wburst: no CLEAN rerun after CONTAMINATED")
        [ "$(awk -F, 'NR>1 && $5=="CONTAMINATED"' "$b/index.csv" | wc -l)" = 1 ] || fails+=("wburst: the burst leaked into other process windows")
        grep -q "waiting for .* of foreign silence" "$b/runner.log" || fails+=("wburst: no wait for foreign silence before the next process")
    fi
    # (b) a foreign resident pid with zero samples -> TENANT_IDLE, not rerun
    r=$(run_fake widle ok 1 '^sens_copy16_stream48$' 1 FAKE_WATCH=idle FAKE_WATCH_N=1); check widle OK "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q '^gate_cublas,1,[^,]*_a1,[^,]*,TENANT_IDLE,' "$b/index.csv" || fails+=("widle: idle foreign resident not labelled TENANT_IDLE")
        grep -q '^gate_cublas,1,[^,]*_a2,' "$b/index.csv" && fails+=("widle: TENANT_IDLE process was rerun")
    fi
    # (c) our own pid busy -> CLEAN
    r=$(run_fake wown ok 1 '^sens_copy16_stream48$' 1 FAKE_WATCH=own FAKE_WATCH_N=1); check wown OK "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q '^gate_cublas,1,[^,]*_a1,[^,]*,CLEAN,' "$b/index.csv" || fails+=("wown: own busy pid not labelled CLEAN")
        grep -q '^gate_cublas,1,[^,]*_a2,' "$b/index.csv" && fails+=("wown: CLEAN process was rerun")
    fi
    # (d) a 3 s watcher gap inside the window -> UNWATCHED, rerun
    r=$(run_fake wgap ok 1 '^sens_copy16_stream48$' 1 FAKE_WATCH=gap FAKE_WATCH_N=1 PAIRS_TIMEOUT_S=10); check wgap OK "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q '^gate_cublas,1,[^,]*_a1,[^,]*,UNWATCHED,' "$b/index.csv" || fails+=("wgap: 3 s watcher gap not labelled UNWATCHED")
        grep -q '^gate_cublas,1,[^,]*_a2,[^,]*,CLEAN,' "$b/index.csv" || fails+=("wgap: no CLEAN rerun after UNWATCHED")
    fi
    # contam: foreign bursts in 3 consecutive processes -> 3 reruns, GPU re-pick, gates rerun
    r=$(run_fake contam ok 1 '^sens_copy16_stream48$' 1 FAKE_WATCH=burst FAKE_WATCH_N=3); check contam OK "$r"; b=$CB
    if [ -n "$b" ]; then
        [ "$(awk -F, 'NR>1 && $5=="CONTAMINATED"' "$b/index.csv" | wc -l)" = 3 ] || fails+=("contam: expected 3 CONTAMINATED rows")
        grep -q '^gate_cublas,1,[^,]*_a4,' "$b/index.csv" || fails+=("contam: gate_cublas has no 4th attempt")
        grep -q '_a5,' "$b/index.csv" && fails+=("contam: more than 3 reruns")
        grep -q "REPICK" "$b/runner.log" || fails+=("contam: no GPU re-pick after 3 consecutive CONTAMINATED")
        grep -q "REGATE 1" "$b/runner.log" || fails+=("contam: gates not rerun after the re-pick")
        [ "$(rows "$b" footprint_sweep 1)" = 2 ] || fails+=("contam: footprint_sweep not rerun after the re-pick")
        [ "$(rows "$b" gate_isolation 1)" = 2 ] || fails+=("contam: gate_isolation not rerun after the re-pick")
        [ "$(rows "$b" gate_primary 1)" = 1 ] || fails+=("contam: gate_primary rerun (should not be)")
    fi
    # nogpu: both GPUs busy -> NO_IDLE_GPU, still a batch dir with DONE.txt
    r=$(run_fake nogpu ok 1 "$cells" 0 STUB_ALLBUSY=1)
    b=$(ls -d "$root/runs_nogpu"/fake_*_gnone_* 2>/dev/null | head -1)
    [ "$r" = 5 ] || fails+=("nogpu: runner rc=$r, expected 5")
    if [ -z "$b" ] || ! grep -q "reason=NO_IDLE_GPU" "$b/DONE.txt" 2>/dev/null; then fails+=("nogpu: no DONE.txt with reason NO_IDLE_GPU"); fi
    # sigterm: TERM to the runner while a process runs -> child killed, DONE.txt reason SIGNAL_TERM.
    # Only recorded PIDs are checked or killed: the hang child's pid file and the watcher's START line.
    mkdir -p "$root/state_sig"
    env -u CUDA_VISIBLE_DEVICES FAKE=hang FAKE_STATE_DIR="$root/state_sig" PAIRS_NVSMI="$stub" PAIRS_GPUWATCH="$fw" PAIRS_LABEL_PAD_S=0 \
        PAIRS_RUNS_ROOT="$root/runs_sig" PAIRS_TIMEOUT_S=60 PAIRS_PICK_S=2 \
        PAIRS_RETRY_S=1 PAIRS_RETRY_MAX_S=3 PAIRS_CYCLES_MAX=1 PAIRS_CELLS_RE="$cells" PAIRS_README="$README" \
        bash "$HERE/run_pairs.sh" --tag "fake_$HOST_S" --budget-hours 1 --bin "$HERE/fake_pairs.sh" > "$root/sig.out" 2>&1 &
    local sp=$! t hp wp
    for t in $(seq 1 40); do [ -s "$root/state_sig/hang.pid" ] && break; sleep 0.5; done
    sleep 1; kill -TERM "$sp"; wait "$sp"; r=$?
    b=$(ls -d "$root/runs_sig"/fake_* 2>/dev/null | head -1)
    [ "$r" = 143 ] || fails+=("sigterm: runner rc=$r, expected 143")
    grep -q "reason=SIGNAL_TERM" "$b/DONE.txt" 2>/dev/null || fails+=("sigterm: no DONE.txt with reason SIGNAL_TERM")
    sleep 1
    hp=$(cat "$root/state_sig/hang.pid" 2>/dev/null)
    if [ -z "$hp" ]; then fails+=("sigterm: hang child never started")
    elif kill -0 "$hp" 2>/dev/null; then fails+=("sigterm: fake child $hp still running"); kill -KILL "$hp" 2>/dev/null; fi
    wp=$(sed -n 's/^START .* pid=\([0-9]*\) .*/\1/p' "$b/gpuwatch.txt" 2>/dev/null | head -1)
    if [ -n "$wp" ] && kill -0 "$wp" 2>/dev/null; then fails+=("sigterm: watcher $wp still running"); kill -KILL "$wp" 2>/dev/null; fi
    grep -q "^STOP" "$b"/gpuwatch.txt 2>/dev/null || fails+=("sigterm: watcher not stopped by the EXIT trap")
    # live (14j): a cuBLAS co block with 0 GEMMs in the hp span -> the process fails GEMM_LIVENESS and is excluded
    r=$(run_fake live ok 1 '^real_gemm512_gateup1_off$' 0 FAKE_LIVENESS=real); check live OK "$r" real_gemm512_gateup1_off; b=$CB
    if [ -n "$b" ]; then
        grep -q '^real_gemm512_gateup1_off,1,[^,]*,3,[^,]*,[^,]*,[^,]*,ASSERT_FAIL,' "$b/index.csv" || fails+=("live: liveness failure not recorded as ASSERT_FAIL (excluded)")
        d=$(awk -F, '$1=="real_gemm512_gateup1_off"{print $3; exit}' "$b/index.csv")
        grep -q '^FAIL GEMM_LIVENESS' "$b/$d/asserts.txt" 2>/dev/null || fails+=("live: GEMM_LIVENESS line missing")
    fi
    # struct (14k): a gate with a structural FAIL and a PASS verdict line -> rerun, verdict taken from the rerun
    r=$(run_fake struct ok 1 '^sens_copy16_stream48$' 0 FAKE_STRUCT_ONCE=gate_cublas); check struct OK "$r" gate_cublas; b=$CB
    if [ -n "$b" ]; then
        [ "$(rows "$b" gate_cublas 1)" = 2 ] || fails+=("struct: gate_cublas not rerun after a structural FAIL")
        grep -q "gate gate_cublas: structural FAIL" "$b/runner.log" || fails+=("struct: structural FAIL not logged")
        grep -q "gates (cycle 1): G2=PASS" "$b/runner.log" || fails+=("struct: G2 verdict not taken from the clean rerun")
    fi
    # regate (14i-b): 3 contaminated attempts of a non-gate cell -> re-pick -> the 3 gates run before its 4th attempt
    r=$(run_fake regate ok 1 '^sens_copy16_stream48$' 1 FAKE_WATCH=burst FAKE_WATCH_MODE=sens FAKE_WATCH_N=3); check regate OK "$r"; b=$CB
    if [ -n "$b" ]; then
        local ord
        ord=$(awk -F, 'NR>1 {split($3, p, "_"); a = p[length(p)]; printf "%s:%s ", $1, a}' "$b/index.csv")
        case "$ord" in
            *"sens_copy16_stream48:a3 gate_cublas:a1 gate_isolation:a1 footprint_sweep:a1 sens_copy16_stream48:a4"*) ;;
            *) fails+=("regate: gates did not run between the re-pick and the cell's next attempt ($ord)") ;;
        esac
    fi
    # repickstop: pilot plan (no gate cells), foreign activity longer than QUIET_MAX_S -> re-pick -> DONE REPICK_STOP, rc 0
    grep "^CELL sens_copy16_stream48 " "$README" > "$root/pilot_rs.md"
    mkdir -p "$root/state_repickstop"
    env -u CUDA_VISIBLE_DEVICES FAKE=ok FAKE_STATE_DIR="$root/state_repickstop" STUB_STATE="$root/state_repickstop/stub" \
        PAIRS_NVSMI="$stub" PAIRS_GPUWATCH="$fw" PAIRS_RUNS_ROOT="$root/runs_repickstop" PAIRS_LABEL_PAD_S=1 PAIRS_QUIET_S=30 PAIRS_QUIET_MAX_S=1 \
        PAIRS_TIMEOUT_S=3 PAIRS_PICK_S=2 PAIRS_RETRY_S=1 PAIRS_RETRY_MAX_S=3 PAIRS_CYCLES_MAX=3 PAIRS_README="$root/pilot_rs.md" \
        FAKE_WATCH=burst FAKE_WATCH_N=1 \
        bash "$HERE/run_pairs.sh" --plan pilot --tag "fake_$HOST_S" --budget-hours 1 --bin "$HERE/fake_pairs.sh" > "$root/repickstop.out" 2>&1
    r=$?
    b=$(ls -d "$root/runs_repickstop"/fake_*_g[0-9]* 2>/dev/null | head -1)
    [ "$r" = 0 ] || fails+=("repickstop: rc=$r, expected 0")
    grep -q "reason=REPICK_STOP" "$b/DONE.txt" 2>/dev/null || fails+=("repickstop: DONE reason not REPICK_STOP ($(grep -o 'reason=[^ ]*' "$b/DONE.txt" 2>/dev/null))")
    grep -q "EXIT_UNEXPECTED" "$b/DONE.txt" 2>/dev/null && fails+=("repickstop: EXIT_UNEXPECTED")
    grep -q "REGATE" "$b/runner.log" 2>/dev/null && fails+=("repickstop: REGATE attempted in a pilot batch")
    [ -s "$b/PILOT_REPORT.txt" ] || fails+=("repickstop: no PILOT_REPORT.txt")
    # between (14i-b): foreign activity between two processes -> the next one waits for foreign silence, then runs CLEAN
    r=$(run_fake between ok 1 '^sens_copy16_stream48$' 1 FAKE_WATCH=between FAKE_WATCH_MODE=gate_cublas FAKE_WATCH_N=1 PAIRS_LABEL_PAD_S=0)
    check between OK "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q "waiting for 3s of foreign silence" "$b/runner.log" || fails+=("between: no wait for foreign silence")
        [ "$(awk -F, 'NR>1 && $5=="CONTAMINATED"' "$b/index.csv" | wc -l)" = 0 ] || fails+=("between: a process was labelled CONTAMINATED")
        local tw
        tw=$(awk '$1 ~ /^[0-9]+$/ && $4 == 434343 {t = $10} END {printf "%.0f", t + 0}' "$b/gpuwatch.txt")
        [ -n "$tw" ] && [ "$tw" != 0 ] || fails+=("between: foreign samples not in the watcher file")
    fi
    # ownexit (4c 17c): our own pid seen with uid -1 while running and after it exited -> still own: CLEAN, no rerun,
    # no wait for foreign silence
    r=$(run_fake ownexit ok 1 '^sens_copy16_stream48$' 1 FAKE_WATCH=ownexit FAKE_WATCH_N=1); check ownexit OK "$r"; b=$CB
    if [ -n "$b" ]; then
        local opid
        opid=$(awk -F, '$1=="gate_cublas" && $3 ~ /_a1$/ {print $11; exit}' "$b/index.csv")
        [ -n "$opid" ] || fails+=("ownexit: no pid recorded in index.csv")
        grep -q "^OWN $opid " "$b/own_pids.txt" 2>/dev/null || fails+=("ownexit: pid $opid not in own_pids.txt")
        [ "$(awk -v p="$opid" '$1 ~ /^[0-9]+$/ && $4 == p && $5 == -1 && $9 == 0' "$b/gpuwatch.txt" | wc -l)" -ge 1 ] ||
            fails+=("ownexit: no uid -1 sample of the exited pid in the watcher file (scenario not injected)")
        [ "$(awk -v p="$opid" '$1 ~ /^[0-9]+$/ && $4 == p && $5 == -1 && $9 != 0' "$b/gpuwatch.txt" | wc -l)" -ge 1 ] ||
            fails+=("ownexit: no uid -1 sample of the running pid in the watcher file")
        grep -q '^gate_cublas,1,[^,]*_a1,[^,]*,CLEAN,' "$b/index.csv" || fails+=("ownexit: own pid with uid -1 not labelled CLEAN")
        grep -q '^gate_cublas,1,[^,]*_a2,' "$b/index.csv" && fails+=("ownexit: own process rerun")
        grep -q "of foreign silence" "$b/runner.log" && fails+=("ownexit: own samples made the runner wait for foreign silence")
        [ "$(awk -F, 'NR>1 && $5=="CONTAMINATED"' "$b/index.csv" | wc -l)" = 0 ] || fails+=("ownexit: a process labelled CONTAMINATED")
    fi
    # pmonown: our own pid busy (sm>0) in pmon -> annotation must not be CONTAMINATED (pmon_label matches own_pids.txt)
    r=$(run_fake pmonown ok 1 '^sens_copy16_stream48$' 1 STUB_PMON_OWN=1); check pmonown OK "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -qs "fake_pairs" "$b"/pmon/*.txt || fails+=("pmonown: own busy pid not injected into pmon")
        grep -q "(pmon: CONTAMINATED)" "$b/runner.log" && fails+=("pmonown: own pid annotated pmon: CONTAMINATED")
        grep -Eq "\(pmon: (CLEAN|TENANT_IDLE)\)" "$b/runner.log" || fails+=("pmonown: no CLEAN/TENANT_IDLE pmon annotation")
    fi
    # relabel (4c 17c): a process launched on GPU 1, still unlabelled when the quiet gate re-picks GPU 0 -> labelled
    # against GPU 1 (its foreign tenant: CONTAMINATED), with GPU 1's uuid and index in index.csv
    mkdir -p "$root/state_relabel"
    r=$(run_fake relabel ok 1 '^(sens_copy16_stream48|sens_copy8_stream48)$' 1 FAKE_WATCH=leave FAKE_WATCH_MODE=sens FAKE_WATCH_N=1 \
        STUB_SWAP_FILE="$root/state_relabel/swap" PAIRS_QUIET_MAX_S=2)
    check relabel OK "$r"; b=$CB
    if [ -n "$b" ]; then
        local frow
        frow=$(awk -F, 'NR>1 && $1 ~ /^sens_/ {print; exit}' "$b/index.csv")
        grep -q "REPICK -> gpu 0" "$b/runner.log" || fails+=("relabel: no re-pick to GPU 0 (scenario not reached)")
        [ "$(cut -d, -f5 <<< "$frow")" = CONTAMINATED ] || fails+=("relabel: first sens process label $(cut -d, -f5 <<< "$frow"), expected CONTAMINATED (judged on GPU 1)")
        [ "$(cut -d, -f13 <<< "$frow")" = 1 ] || fails+=("relabel: first sens process gpu_index $(cut -d, -f13 <<< "$frow"), expected 1")
        case "$(cut -d, -f7 <<< "$frow")" in *1111*) ;; *) fails+=("relabel: first sens process gpu_uuid not GPU 1's") ;; esac
        [ "$(awk -F, 'NR>1 && $1=="gate_cublas" && $7 ~ /0000/' "$b/index.csv" | wc -l)" -ge 1 ] || fails+=("relabel: gates not rerun on GPU 0")
    fi
    # dutyagg (4c 17a): a duty-25 cuBLAS process with two thin co blocks and a valid aggregate -> kept (OK, no rerun)
    r=$(run_fake dutyagg ok 1 '^real_copy16_gateup1_off_duty25$' 0 FAKE_DUTYAGG=real); check dutyagg OK "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q '^real_copy16_gateup1_off_duty25,1,[^,]*_a1,0,[^,]*,[^,]*,[^,]*,OK,' "$b/index.csv" || fails+=("dutyagg: thin-block process not kept")
        grep -q '^real_copy16_gateup1_off_duty25,1,[^,]*_a2,' "$b/index.csv" && fails+=("dutyagg: process rerun")
        d=$(awk -F, '$1=="real_copy16_gateup1_off_duty25"{print $3; exit}' "$b/index.csv")
        grep -q '^PASS GEMM_LIVENESS process: aggregate' "$b/$d/asserts.txt" 2>/dev/null || fails+=("dutyagg: no per-process liveness line")
    fi
    # canary (4c 17b): canary span ratio 1.05 with the right SM ids -> descriptive, process kept
    r=$(run_fake canary ok 1 '^real_gemm512_gateup1_off$' 0 FAKE_CANARY105=real); check canary OK "$r"; b=$CB
    if [ -n "$b" ]; then
        d=$(awk -F, '$1=="real_gemm512_gateup1_off"{print $3; exit}' "$b/index.csv")
        grep -q '^INFO CANARY_SPAN .*ratio=1.0500' "$b/$d/asserts.txt" 2>/dev/null || fails+=("canary: span ratio not logged")
        grep -q '^FAIL' "$b/$d/asserts.txt" 2>/dev/null && fails+=("canary: a FAIL line with the span ratio at 1.05")
        grep -q '^real_gemm512_gateup1_off,1,[^,]*_a1,0,[^,]*,[^,]*,[^,]*,OK,' "$b/index.csv" || fails+=("canary: process not kept")
    fi
    # SST (3 cases): --plan sst cell list runs whole; twin cells run without a valid pair.json; bad --plan rejected
    r=$(run_fake sstall ok 1 . 0 PAIRS_README="$HERE/sst_cells.md"); check sstall OK "$r"; b=$CB
    if [ -n "$b" ]; then
        n=$(awk -F, 'NR>1 && $8=="OK" && $1!~/^(gate_|footprint_sweep)/{print $1}' "$b/index.csv" | sort -u | wc -l)
        [ "$n" = "$(grep -c '^CELL ' "$HERE/sst_cells.md" | awk '{print $1-4}')" ] || fails+=("sstall: $n SST cells OK, expected all")
    fi
    r=$(run_fake sstnopair ok 1 '^matched_copy12_(small|large)_t16_40$' 0 PAIRS_README="$HERE/sst_cells.md" FAKE_PAIR_INVALID=1); check sstnopair OK "$r"; b=$CB
    if [ -n "$b" ]; then
        grep -q ',SKIPPED,' "$b/index.csv" && fails+=("sstnopair: a twin cell was skipped for an invalid pair.json")
        [ "$(rows "$b" matched_copy12_large_t16_40 1)" -ge 1 ] || fails+=("sstnopair: twin cell did not run")
    fi
    bash "$HERE/run_pairs.sh" --plan bogus --tag x >/dev/null 2>&1; r=$?
    [ "$r" = 2 ] || fails+=("sstplan: --plan bogus rc=$r, expected 2")
    if [ ${#fails[@]} -eq 0 ]; then
        echo "FAKE_TEST_PASS (cases ok assert g11 drift4 drift12 wallstep nosleep crash hang nodir wburst widle wown wgap contam nogpu sigterm live struct regate between ownexit pmonown repickstop relabel dutyagg canary sstall sstnopair sstplan; work dir $root)"
        return 0
    fi
    echo "FAKE_TEST_FAIL (work dir $root)"
    for m in "${fails[@]}"; do echo "  - $m"; done
    return 1
}
if [ "$FAKETEST" = 1 ]; then fake_test; exit $?; fi

# =============================================================================================
# validation
# =============================================================================================
die() { echo "run_pairs: $*" >&2; exit 2; }
[ -n "$TAG" ] || die "--tag required"
case "$TAG" in *"$HOST_S"*) ;; *) die "--tag $TAG must contain the short hostname $HOST_S" ;; esac
[ "$SMOKE" = 1 ] && [ -z "$BUDGET_H" ] && BUDGET_H=1   # --smoke defaults to a 1 h budget
[[ "$BUDGET_H" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--budget-hours must be a number"
[ -f "$BIN" ] || die "binary $BIN not found"
[ -f "$README" ] || die "README $README not found (cell list)"
case "$BIN" in *.sh) RUNCMD=(bash "$BIN") ;; *) RUNCMD=("$BIN") ;; esac
# 14h: toolchain record; every shared library of the binary must resolve
NVCC_PATH=$(command -v nvcc 2>/dev/null || echo "<nvcc not on PATH>")
LDD_OUT="(script: no ldd)"
case "$BIN" in
    *.sh) ;;
    *) LDD_OUT=$(ldd "$BIN" 2>&1)
       if grep -q "not found" <<< "$LDD_OUT"; then
           echo "run_pairs: $BIN has unresolved libraries (load the cuda/12.8 module):" >&2
           grep "not found" <<< "$LDD_OUT" >&2
           exit 6
       fi ;;
esac
BUDGET_S=$(awk -v h="$BUDGET_H" 'BEGIN{printf "%d", h*3600}')
BINHASH=$(sha256sum "$BIN" | cut -c1-16)

mapfile -t CELL_LINES < <(tr -d '\r' < "$README" | grep '^CELL ' | sed 's/^CELL //')
[ ${#CELL_LINES[@]} -gt 0 ] || die "no CELL lines in $README"
declare -A CELL_ARGS
CELL_ORDER=()
for l in "${CELL_LINES[@]}"; do n=${l%% *}; CELL_ARGS[$n]=${l#* }; CELL_ORDER+=("$n"); done
GATES=(gate_cublas gate_isolation gate_primary footprint_sweep)
is_gate() { case "$1" in gate_cublas|gate_isolation|gate_primary|footprint_sweep) return 0 ;; esac; return 1; }
needs_pair() { [[ " ${CELL_ARGS[$1]} " =~ " --be "(small|large)" " ]] && [[ ! " ${CELL_ARGS[$1]} " =~ " --twin-sizes " ]]; }   # SST F5 twins need no pair.json
uses_cublas() { [[ " ${CELL_ARGS[$1]} " =~ " --hp gemm512 "|" --be "(gateup[0-9]+|down[0-9]+|gemm4096|prefill_gateup)" " ]]; }
is_slowdown() { [[ " ${CELL_ARGS[$1]} " =~ " --mode "(sens|matched|real)" " ]]; }

PRELOG=$(mktemp "${TMPDIR:-/tmp}/run_pairs_prelog.XXXXXX")
LOG=$PRELOG
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

# =============================================================================================
# nvidia-smi parsing (columns located by header names)
# =============================================================================================
# hdrcols FILE col... : print the named columns of every data line; the header is the first '#'
# line that names "gpu". Prints nothing (and exits 1) when no header was found.
hdrcols() {
    local f=$1; shift
    awk -v want="$*" '
        BEGIN { nw = split(want, w, " ") }
        /^#/ { if (!h && $0 ~ /gpu/) { l = $0; sub(/^#[ \t]*/, "", l); n = split(l, f, " ")
                   for (i = 1; i <= n; i++) c[f[i]] = i
                   for (j = 1; j <= nw; j++) if (!(w[j] in c)) bad = 1
                   h = 1 }
               next }
        h && !bad && NF > 0 { s = ""; for (j = 1; j <= nw; j++) s = s (j > 1 ? " " : "") $(c[w[j]]); print s }
        END { exit (h && !bad) ? 0 : 1 }' "$f"
}
declare -A OWNER
# owner_of PID: owner user name, cached by pid + process start time (/proc/<pid>/stat field 22) so a reused
# pid never inherits a cached owner (14i-b); empty when the process cannot be seen (treated as foreign).
owner_of() {
    local p=$1 st k
    st=$(sed 's/^.*) //' "/proc/$p/stat" 2>/dev/null | awk '{print $20}')
    [ -n "$st" ] || { echo ""; return; }
    k="$p:$st"
    if [ -z "${OWNER[$k]+x}" ]; then OWNER[$k]=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' '); fi
    echo "${OWNER[$k]}"
}
# pmon_label FILE -> CLEAN | TENANT_IDLE | CONTAMINATED | UNLABELED (no pmon header)
pmon_label() {
    local f=$1 rows gpu pid sm mem o foreign=0 busy=0
    rows=$(hdrcols "$f" gpu pid sm mem) || { echo UNLABELED; return; }
    while read -r gpu pid sm mem; do
        [ -z "$pid" ] || [ "$pid" = "-" ] && continue
        # own = pid launched by this runner (own_pids.txt col 2), not owner_of: the pid is dead by label time
        [ -n "$OWN_FILE" ] && awk -v p="$pid" '$1 == "OWN" && $2 == p {f = 1} END {exit !f}' "$OWN_FILE" 2>/dev/null && continue
        foreign=1
        [ "$sm" = "-" ] && sm=0; [ "$mem" = "-" ] && mem=0
        if [ "${sm%%.*}" -gt 0 ] 2>/dev/null || [ "${mem%%.*}" -gt 0 ] 2>/dev/null; then busy=1; fi
    done <<< "$rows"
    if [ $busy = 1 ]; then echo CONTAMINATED; elif [ $foreign = 1 ]; then echo TENANT_IDLE; else echo CLEAN; fi
}

# ---- NVML watcher (card section 14i) -------------------------------------------------------
# One gpuwatch for the whole batch, started before GPU selection, stopped in the EXIT trap. Its file is
# the tenant record: samples "wall_ns gpu uuid pid uid sm mem ts_us", "RESIDENT wall gpu pid uid mem",
# "RESCHK wall gpu n", "HB wall", "ERR wall gpu call msg".
GPUWATCH=${PAIRS_GPUWATCH:-} WATCH_FILE="" WATCH_PID="" WATCH_GPUS="" MY_UID=$(id -u)
# CLOCK_MONOTONIC ns, the clock of every label window, duration and gap (4b 16a): the same clock gpuwatch stamps
mono_ns() { "$GPUWATCH" --now-mono; }
build_gpuwatch() {
    [ -n "$GPUWATCH" ] && return 0                       # test hook: a stand-in watcher
    # built unconditionally into this process's own temp dir: no mtime test (files come from hosts with skewed clocks)
    # and no shared output (concurrent runners in one deploy dir used to clobber $HERE/gpuwatch). Gated jobs pass
    # PAIRS_GPUWATCH (built per job by run_gated.pbs) and never reach this.
    local src=$HERE/gpuwatch.c bd bin nv cuda inc
    bd=$(mktemp -d "${TMPDIR:-/tmp}/gpuwatch.XXXXXX") || { echo "run_pairs: cannot make a gpuwatch build dir" >&2; exit 6; }
    bin=$bd/gpuwatch
    {
        nv=$(command -v nvcc 2>/dev/null)
        if [ -n "$nv" ]; then cuda=$(dirname "$(dirname "$nv")"); else cuda=${CUDA_HOME:-/usr/local/cuda}; fi
        inc=$cuda/include
        [ -f "$inc/nvml.h" ] || { echo "run_pairs: cannot build gpuwatch: nvml.h not found under $inc (put nvcc on PATH or set CUDA_HOME)" >&2; exit 6; }
        if ! gcc -O2 "$src" -I"$inc" -lnvidia-ml -o "$bin" 2> "$bd/gpuwatch_build.log" &&
           ! gcc -O2 "$src" -I"$inc" -L"$cuda/lib64/stubs" -lnvidia-ml -o "$bin" 2>> "$bd/gpuwatch_build.log"; then
            echo "run_pairs: cannot build gpuwatch (see $bd/gpuwatch_build.log)" >&2; exit 6
        fi
    }
    GPUWATCH=$bin
}
start_watch() {   # FILE GPUS(comma list)
    WATCH_FILE=$1 WATCH_GPUS=$2
    local probe
    probe=$(nvq "$GPUWATCH" --probe --gpus "$WATCH_GPUS" 2>&1)
    if [ $? -ne 0 ]; then
        echo "run_pairs: gpuwatch cannot open NVML or sample processes on GPUs $WATCH_GPUS:" >&2
        echo "$probe" >&2
        exit 6
    fi
    "$GPUWATCH" --out "$WATCH_FILE" --interval-ms 100 --gpus "$WATCH_GPUS" < /dev/null > /dev/null 2>&1 &
    WATCH_PID=$!
    log "gpuwatch started pid=$WATCH_PID gpus=$WATCH_GPUS file=$WATCH_FILE; probe: $(echo "$probe" | tr '\n' '|')"
    CLK_PIDS=""
}
start_clkwatch() {   # GPU: T1 fast clock sampler (gpuwatch --clk-us) on the hp GPU only, when PAIRS_CLKWATCH_US is set.
    # Started after the pick: one sampler instead of one per GPU (job has ncpus=4); other GPUs keep the 100 ms watcher.
    [ -n "${PAIRS_CLKWATCH_US:-}" ] || return 0
    "$GPUWATCH" --out "$WATCH_FILE.clk$1" --clk-us "$PAIRS_CLKWATCH_US" --gpus "$1" < /dev/null > /dev/null 2>&1 &
    CLK_PIDS="$!"
    log "clkwatch started pid=$CLK_PIDS gpu=$1 clk_us=$PAIRS_CLKWATCH_US file=$WATCH_FILE.clk$1"
}
watch_alive() {
    [ -n "$WATCH_PID" ] && kill -0 "$WATCH_PID" 2>/dev/null && return 0
    log "gpuwatch not running: restarting it (the gap makes affected processes UNWATCHED)"
    "$GPUWATCH" --out "$WATCH_FILE" --interval-ms 100 --gpus "$WATCH_GPUS" < /dev/null > /dev/null 2>&1 &
    WATCH_PID=$!
}
stop_watch() {
    local p; for p in ${CLK_PIDS:-}; do kill -TERM "$p" 2>/dev/null; wait "$p" 2>/dev/null; done; CLK_PIDS=""
    [ -n "$WATCH_PID" ] || return 0
    kill -TERM "$WATCH_PID" 2>/dev/null; wait "$WATCH_PID" 2>/dev/null; WATCH_PID=""
}
watch_size() { stat -c %s "$WATCH_FILE" 2>/dev/null || echo 0; }
# 17c: own processes. Every process the runner launches records "OWN pid starttime gpu ts_ns te_ns uuid" in
# OWN_FILE (pid and /proc start time written by the launch wrapper itself). A watcher sample or RESIDENT line is
# own if its pid is one of those and its start time matches, or its start time is unreadable (0: the process has
# exited) and it lies in [ts - 1 s, te + 5 s] of that process. Own whatever uid is reported (NVML / /proc may give
# -1 after exit); uid -1 stays foreign for every other pid.
OWN_FILE=""
OWN_AWK='
function own_load(f,   l, a, n, p, j) {
    if (f == "") return
    while ((getline l < f) > 0) {
        n = split(l, a, " ")
        if (a[1] != "OWN" || n < 6) continue
        p = a[2]; j = ++own_c[p]; own_st[p, j] = a[3] + 0; own_ts[p, j] = a[5] + 0; own_te[p, j] = a[6] + 0
    }
    close(f)
}
function is_own(pid, st, t,   j, n) {
    n = own_c[pid] + 0
    for (j = 1; j <= n; j++) {
        if (st + 0 != 0 && st + 0 == own_st[pid, j]) return 1
        if (st + 0 == 0 && t >= own_ts[pid, j] - 1e9 && t <= own_te[pid, j] + 5e9) return 1
    }
    return 0
}
BEGIN { own_load(ownf) }
'
# watch_eval GPU FROM_NS TO_NS [BYTE_OFFSET] -> one line:
#   fbusy=N fres=N own_res=N maxgap_ms=X err=N first=<foreign busy detail>
# fbusy: foreign samples (uid != ours, -1 = foreign) with sm>0 or mem>0 and sample time in [FROM, TO];
# fres: foreign resident pids or foreign zero samples in the window; maxgap: largest heartbeat gap
# inside the window, including the window edges; err: NVML errors for that GPU in the window.
watch_eval() {
    local gpu=$1 from=$2 to=$3 off=${4:-0}
    tail -c +$((off + 1)) "$WATCH_FILE" 2>/dev/null | awk -v g="$gpu" -v from="$from" -v to="$to" -v me="$MY_UID" -v ownf="$OWN_FILE" "$OWN_AWK"'
        function sub_ns(a, b) { return (a - b) / 1e6 }   # ms
        $1 == "HB" { w = $3 + 0
                     if (w >= from && w <= to) { if (prev == "") gap = sub_ns(w, from); else if (sub_ns(w, prev) > gap) gap = sub_ns(w, prev); prev = w }
                     else if (w > to && !closed) { if (prev == "") gap = sub_ns(to, from); else if (sub_ns(to, prev) > gap) gap = sub_ns(to, prev); closed = 1 }
                     next }
        $1 == "RESIDENT" { if ($3 == g && $8 + 0 >= from && $8 + 0 <= to) { if ($5 == me || is_own($4, $7, $8 + 0)) own++; else fr[$4] = 1 } next }
        $1 == "ERR" { if (($3 == g || $3 == -1) && $5 + 0 >= from && $5 + 0 <= to) err++; next }
        $1 ~ /^[0-9]+$/ && NF >= 10 { if ($2 != g) next
                     t = $10 + 0   # sample time, monotonic
                     if (t < from || t > to) next
                     if ($5 == me || is_own($4, $9, t)) next   # 17c: our launched pids are own whatever uid is reported
                     if ($6 + 0 > 0 || $7 + 0 > 0) { fb++; if (first == "") first = "pid=" $4 ",uid=" $5 ",sm=" $6 ",mem=" $7 }
                     else fr[$4] = 1
                     next }
        END { if (!closed) { if (prev == "") gap = sub_ns(to, from); else if (sub_ns(to, prev) > gap) gap = sub_ns(to, prev) }
              nf = 0; for (p in fr) nf++
              printf "fbusy=%d fres=%d own_res=%d maxgap_ms=%.0f err=%d first=%s\n", fb, nf, own, gap, err, (first == "" ? "-" : first) }'
}
# label from a watch_eval line (card section 14i; CONTAMINATED wins, then UNWATCHED)
watch_label() {
    local e=$1 fb fr gap er
    fb=$(sed -n 's/.*fbusy=\([0-9]*\).*/\1/p' <<< "$e"); fr=$(sed -n 's/.*fres=\([0-9]*\).*/\1/p' <<< "$e")
    gap=$(sed -n 's/.*maxgap_ms=\([0-9]*\).*/\1/p' <<< "$e"); er=$(sed -n 's/.* err=\([0-9]*\).*/\1/p' <<< "$e")
    if [ "${fb:-0}" -gt 0 ]; then echo CONTAMINATED
    elif [ "${gap:-999999}" -gt 2000 ] || [ "${er:-0}" -gt 0 ]; then echo UNWATCHED
    elif [ "${fr:-0}" -gt 0 ]; then echo TENANT_IDLE
    else echo CLEAN; fi
}

# eligible_gpus FILE: "idx uuid" lines of the GPUs the scheduler exposes (original CUDA_VISIBLE_DEVICES)
eligible_gpus() {
    local allowed="" idx uuid
    if [ "$ORIG_CVD" != "<unset>" ] && [ -n "$ORIG_CVD" ]; then allowed=",$ORIG_CVD,"; fi
    local q; q=$(nvq "$NVSMI" --query-gpu=index,uuid --format=csv,noheader 2>/dev/null) || return $?
    echo "$q" | while IFS=', ' read -r idx uuid; do
        [ -z "$idx" ] && continue
        if [ -n "$allowed" ] && [[ "$allowed" != *",$idx,"* ]] && [[ "$allowed" != *",$uuid,"* ]]; then
            echo "SKIP $idx $uuid"; continue
        fi
        # PAIRS_PIN_GPU (29 Nov; D1 preflight and DIAG_D1): "N" or a UUID = only that GPU; "!N" = any GPU but N.
        # The pick's idle checks still apply to the remaining GPU(s); unset = unchanged.
        case "${PAIRS_PIN_GPU:-}" in
            "") ;;
            !*) [ "$idx" = "${PAIRS_PIN_GPU#!}" ] || [ "$uuid" = "${PAIRS_PIN_GPU#!}" ] && { echo "SKIP $idx $uuid (PAIRS_PIN_GPU=$PAIRS_PIN_GPU)"; continue; } ;;
            *) [ "$idx" = "$PAIRS_PIN_GPU" ] || [ "$uuid" = "$PAIRS_PIN_GPU" ] || { echo "SKIP $idx $uuid (PAIRS_PIN_GPU=$PAIRS_PIN_GPU)"; continue; } ;;
        esac
        echo "$idx $uuid"
    done
}

# gpu_pick DIR: PICK_S seconds of watcher data + dmon; candidate = no foreign sample with sm/mem > 0,
# no pid of ours resident, no watcher gap/error, dmon sm max 0 (valid: none of our processes run on it).
# Lowest index. Sets G and UUID; appends every GPU's reasons to DIR/select.txt (and runner.log).
G="" UUID=""
gpu_pick() {
    local d=$1 p2 idx uuid reason dm cand="" e from to cands=()
    mkdir -p "$d"
    local stamp; stamp=$(date +%Y%m%d_%H%M%S)
    eligible_gpus > "$d/gpus_$stamp.txt"
    [ -s "$d/gpus_$stamp.txt" ] || { echo "$stamp query-gpu failed" >> "$d/select.txt"; return 1; }
    watch_alive
    from=$(mono_ns)
    timeout "$PICK_S" "$NVSMI" dmon -s puc -d 1 -o DT > "$d/pick_dmon_$stamp.txt" 2>&1 & p2=$!
    wait $p2 2>/dev/null
    to=$(mono_ns)
    sleep 1.5   # 17d: let the watcher write its samples up to 'to' (NVML sample lag up to 0.8 s)
    local mf nmem=0; mf=$(nvq "$NVSMI" --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null)
    {
        echo "== pick $stamp (window ${PICK_S}s) original CUDA_VISIBLE_DEVICES=$ORIG_CVD uid=$MY_UID"
        dm=$(hdrcols "$d/pick_dmon_$stamp.txt" gpu sm) || dm=""
        while read -r idx uuid rest; do
            [ -z "$idx" ] && continue
            if [ "$idx" = SKIP ]; then case "$rest" in *PAIRS_PIN_GPU*) echo "gpu $uuid $rest : not eligible (pinned away)" ;; *) echo "gpu $uuid $rest : not in original CUDA_VISIBLE_DEVICES" ;; esac; continue; fi
            reason=""
            local mx; mx=$(awk -v g="$idx" '$1==g { v=($2=="-")?0:$2+0; if (v>m) m=v; n++ } END { if (!n) print "none"; else print m+0 }' <<< "$dm")
            if [ "$mx" = none ]; then reason="no dmon samples"
            elif [ "$mx" != 0 ]; then reason="dmon sm max $mx"; fi
            e=$(watch_eval "$idx" "$from" "$to")
            local fb gap er own fr
            fr=$(sed -n 's/.*fres=\([0-9]*\).*/\1/p' <<< "$e")
            fb=$(sed -n 's/.*fbusy=\([0-9]*\).*/\1/p' <<< "$e"); gap=$(sed -n 's/.*maxgap_ms=\([0-9]*\).*/\1/p' <<< "$e")
            er=$(sed -n 's/.* err=\([0-9]*\).*/\1/p' <<< "$e"); own=$(sed -n 's/.*own_res=\([0-9]*\).*/\1/p' <<< "$e")
            [ "${fb:-0}" -gt 0 ] && reason="${reason:+$reason; }foreign samples with sm/mem>0: $fb ($(sed -n 's/.*first=\(.*\)/\1/p' <<< "$e"))"
            [ "${own:-0}" -gt 0 ] && reason="${reason:+$reason; }a pid of ours is resident"
            [ "${gap:-999999}" -gt 2000 ] && reason="${reason:+$reason; }watcher gap ${gap} ms"
            [ "${er:-0}" -gt 0 ] && reason="${reason:+$reason; }watcher NVML errors: $er"
            local fm; fm=$(awk -F', *' -v g="$idx" '$1==g && $2 ~ /^[0-9]+$/ {print $2; f=1} END {if (!f) print "NA"}' <<< "$mf")
            echo "gpu $idx free_mb=$fm (PILOT_MIN_FREE_MB=$MIN_FREE_MB)"
            if [ "$fm" = NA ] || [ "$fm" -lt "$MIN_FREE_MB" ]; then
                [ -z "$reason" ] && nmem=$((nmem + 1))   # idle in every other respect: memory is the only blocker
                reason="${reason:+$reason; }memory.free ${fm} MiB < PILOT_MIN_FREE_MB=${MIN_FREE_MB}"
            fi
            echo "gpu $idx $uuid : ${reason:-CANDIDATE} [watch $e]"
            [ -z "$reason" ] && cands+=("$idx:$uuid:${fr:-0}")
        done < "$d/gpus_$stamp.txt"
        local ch=""; ch=$(pick_choose "${cands[@]}") && cand=${ch% *}
        if [ -n "$cand" ]; then
            local clk; clk=$(nvq "$NVSMI" --query-gpu=index,clocks.sm --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v g="${cand%% *}" '$1==g {print $2}')
            echo "PICK ${cand}"; echo "PICK_KIND ${ch##* } gpu ${cand%% *} clocks.sm=${clk:-NA} MHz at pick (candidates: ${cands[*]})"
        else echo "PICK none"; fi
        echo "$nmem" > "$d/.memonly"
    } >> "$d/select.txt"
    PICK_MEMONLY=0; [ -z "$cand" ] && [ "$(cat "$d/.memonly")" -gt 0 ] && PICK_MEMONLY=1
    sed -n "/^== pick $stamp/,\$p" "$d/select.txt" | while IFS= read -r l; do log "select: $l"; done
    [ -n "$cand" ] || return 1
    G=${cand%% *}; UUID=${cand#* }
    LAST_FOREIGN_NS=0 WATCH_SCAN_OFF=$(watch_size)
    return 0
}
pick_wait() {   # re-check every RETRY_S, never past the budget (BUDGET_S from T0) or RETRY_MAX_S
    local d=$1 t1; t1=$(up_s)
    while :; do
        gpu_pick "$d" && return 0
        if [ $(( $(up_s) - t1 )) -ge "$RETRY_MAX_S" ]; then return 1; fi
        if [ $(( $(up_s) - T0 + RETRY_S )) -ge "$BUDGET_S" ]; then log "pick wait stopped: budget"; return 1; fi
        log "no idle GPU; re-check in ${RETRY_S}s"
        sleep "$RETRY_S"
    done
}
# quiet_gate: if the watcher has shown foreign activity on our GPU at any time since the last check,
# wait for QUIET_S of foreign silence (max QUIET_MAX_S, then re-pick and rerun the gates). 0 ok, 9 no GPU.
LAST_FOREIGN_NS=0 WATCH_SCAN_OFF=0
quiet_gate() {
    local t1 now newest logged=0
    t1=$(up_s)
    while :; do
        watch_alive
        newest=$(tail -c +$((WATCH_SCAN_OFF + 1)) "$WATCH_FILE" 2>/dev/null | awk -v g="$G" -v me="$MY_UID" -v ownf="$OWN_FILE" "$OWN_AWK"'
            $1 ~ /^[0-9]+$/ && NF >= 10 && $2 == g && $5 != me && ($6 + 0 > 0 || $7 + 0 > 0) && !is_own($4, $9, $10 + 0) { t = $10 + 0; if (t > m) m = t }
            END { printf "%.0f\n", m + 0 }')
        WATCH_SCAN_OFF=$(watch_size)
        [ "${newest:-0}" -gt "$LAST_FOREIGN_NS" ] 2>/dev/null && LAST_FOREIGN_NS=$newest
        now=$(mono_ns)
        if [ "$LAST_FOREIGN_NS" = 0 ] || [ $(( (now - LAST_FOREIGN_NS) / 1000000000 )) -ge "$QUIET_S" ]; then return 0; fi
        if [ $logged = 0 ]; then
            log "foreign activity on gpu $G (last sample $(( (now - LAST_FOREIGN_NS) / 1000000 )) ms ago): waiting for ${QUIET_S}s of foreign silence"
            logged=1
        fi
        if [ $(( $(up_s) - t1 )) -ge "$QUIET_MAX_S" ]; then
            log "no ${QUIET_S}s of foreign silence on gpu $G within ${QUIET_MAX_S}s: REPICK"
            PREV_GPU="$G $UUID"
            if ! pick_wait "$BATCH/pick"; then log "NO_IDLE_GPU on re-pick"; NO_GPU=1; return 9; fi
            log "REPICK -> gpu $G $UUID; gates will be rerun on it before the next cell"
            REGATE=1
            return 0
        fi
        sleep 1
    done
}

# =============================================================================================
# process execution
# =============================================================================================
PREV_GPU=""
SEQ=0 MAXDUR=0 CONSEC=0 LAST_SUB="" LAST_STATUS="" LAST_LABEL="" LAST_RC=0 BUDGET_HIT=0 REGATE=0 CHILD_PID=""
status_of() {   # rc dir
    local rc=$1 d=$2
    case $rc in
        124|137) echo TIMEOUT ;;
        0) if [ -s "$d/results.csv" ] && [ -s "$d/meta.json" ]; then echo OK; else echo NO_OUTPUT; fi ;;
        2) echo USAGE ;;
        3) if grep -qs 'INSUFFICIENT_MEM need=' "$(dirname "$d")/logs/$(basename "$d").log"; then echo MEM_FAIL; else echo ASSERT_FAIL; fi ;;   # pairs.cu --mem-check refusal
        4) echo CUDA_ERROR ;;
        6) echo LT_UNAVAILABLE ;;   # pairs --lt-algo index >= returnedResults (exit 6): not a crash, no retry, outside the GLOBAL_STOP fraction
        *) echo CRASH ;;
    esac
}
INDEX_HEADER="cell,cycle,subdir,exit_code,label,duration_s,gpu_uuid,status,attempt,flags,pid,proc_starttime,gpu_index"
index_row() { echo "$1,$2,$3,$4,$5,$6,$7,$8,$9,${10},${11-},${12-},${13-}" >> "$BATCH/index.csv"; }
LABEL_LAG_NS=1500000000   # 17d: labels no earlier than end + LABEL_PAD_S + 1.5 s (NVML sample lag up to 0.8 s)
# ---- processes and deferred labels (amendment 4b, 16a) ---------------------------------------
# No sleep around processes: gpuwatch records continuously, so a process is labelled afterwards from the
# watcher window [start - LABEL_PAD_S, end + LABEL_PAD_S] once that window has passed; the next process starts
# immediately (our own uid is never foreign). launch_proc runs one process and queues it; finalize_ready
# labels queued processes in launch order, writes their index rows, and queues reruns (CONTAMINATED or
# UNWATCHED, up to 3 reruns; 3 consecutive -> GPU re-pick, then the gates rerun before any further attempt).
P_N=0 P_HEAD=0
declare -a P_NAME P_CYC P_FL P_ATT P_SUB P_RC P_TS P_TE P_OFF P_PM P_G P_UUID P_PID P_PST
declare -a R_NAME R_CYC R_FL R_ATT
R_HEAD=0 R_N=0
declare -a SNAP_T SNAP_O
snap_off() {   # T_S -> byte offset of the watcher file at the latest snapshot taken at or before T_S
    local t=$1 i
    for ((i = ${#SNAP_T[@]} - 1; i >= 0; --i)); do
        if [ "${SNAP_T[$i]}" -le "$t" ]; then echo "${SNAP_O[$i]}"; return; fi
    done
    echo 0
}
# launch_proc NAME CYCLE FLAGS ATTEMPT [EXTRA_ARGS...] -> 0 launched and queued, 9 budget exhausted / no GPU
launch_proc() {
    local name=$1 cyc=$2 flags=$3 attempt=$4; shift 4
    local extra="$*" sub pm pmp ts te rc a now
    now=$(up_s)
    if [ $(( now - T0 + MAXDUR )) -gt "$BUDGET_S" ]; then BUDGET_HIT=1; return 9; fi
    quiet_gate || return 9
    # a re-pick (quiet gate or an earlier label) reruns the gates before any further non-gate attempt
    if [ "$REGATE" = 1 ] && [ "$flags" != gate ] && [ "$flags" != smoke ]; then
        regate_if_needed "$cyc" || return 9
        flags=$(cell_flags "$name")
    fi
    SNAP_T+=("$(( $(mono_ns) / 1000000000 ))"); SNAP_O+=("$(watch_size)")
    SEQ=$((SEQ + 1))
    sub=$(printf '%04d_%s_c%d_a%d' "$SEQ" "$name" "$cyc" "$attempt")
    pm=$BATCH/pmon/$sub.txt
    "$NVSMI" pmon -i "$G" -s u -d 1 -o DT < /dev/null > "$pm" 2>&1 & pmp=$!   # secondary record only
    a=${CELL_ARGS[$name]//@PAIR@/$BATCH/pair.json}
    ts=$(mono_ns)   # CLOCK_MONOTONIC (16a): durations and label windows never see a wall step
    # 17c: the wrapper records its own pid and /proc start time (field 22; comm "bash" has no spaces), then execs
    # the binary, which keeps that pid and start time
    local pidf=$BATCH/logs/$sub.pid ppid="" pst="" lg=$G lu=$UUID
    # shellcheck disable=SC2086,SC2016
    CUDA_VISIBLE_DEVICES=$UUID PAIRS_ORIG_CVD=$ORIG_CVD PAIRS_WATCH_FILE=$WATCH_FILE PAIRS_GPU_INDEX=$G \
        timeout -k 10 "$TIMEOUT_S" bash -c 'echo "$$ $(cut -d" " -f22 /proc/$$/stat)" > "$0"; exec "$@"' "$pidf" "${RUNCMD[@]}" $a $extra \
        --out "$BATCH/$sub" --binhash "$BINHASH" --cell "$name" < /dev/null > "$BATCH/logs/$sub.log" 2>&1 &
    CHILD_PID=$!
    wait "$CHILD_PID"; rc=$?   # background + wait so a TERM/INT trap runs at once
    CHILD_PID=""
    te=$(mono_ns)
    [ -s "$pidf" ] && read -r ppid pst < "$pidf"
    [ -n "$ppid" ] && echo "OWN $ppid ${pst:-0} $lg $ts $te $lu" >> "$OWN_FILE"
    kill "$pmp" 2>/dev/null   # not waited on: pmon may take up to its 1 s interval to exit (reaped at EXIT)
    local wall=$(( (te - ts) / 1000000000 + 1 ))
    [ "$wall" -gt "$MAXDUR" ] && MAXDUR=$wall
    P_NAME[$P_N]=$name P_CYC[$P_N]=$cyc P_FL[$P_N]=$flags P_ATT[$P_N]=$attempt P_SUB[$P_N]=$sub P_RC[$P_N]=$rc
    P_TS[$P_N]=$ts P_TE[$P_N]=$te P_PM[$P_N]=$pm P_G[$P_N]=$lg P_UUID[$P_N]=$lu P_PID[$P_N]=$ppid P_PST[$P_N]=$pst
    P_OFF[$P_N]=$(snap_off $(( ts / 1000000000 - LABEL_PAD_S - 1 )))
    P_N=$((P_N + 1))
    return 0
}
# finalize_ready [force]: label every queued process whose window has passed (force: wait for each), in
# launch order. Sets LAST_* to the last one labelled. Reruns of gate/smoke processes are left to their caller.
finalize_ready() {
    local force=${1:-0} i st e lab plab dur rdy now
    while [ "$P_HEAD" -lt "$P_N" ]; do
        i=$P_HEAD
        rdy=$(( P_TE[i] + LABEL_PAD_S * 1000000000 + LABEL_LAG_NS ))   # 17d: + 1.5 s, NVML sample lag
        now=$(mono_ns)
        if [ "$now" -lt "$rdy" ]; then
            [ "$force" = 1 ] || return 0
            sleep "$(awk -v d=$((rdy - now)) 'BEGIN{printf "%.3f", d / 1e9}')"
        fi
        P_HEAD=$((P_HEAD + 1))
        st=$(status_of "${P_RC[i]}" "$BATCH/${P_SUB[i]}")
        # 17c: judged against the GPU the process ran on (recorded at launch), not the current one
        e=$(watch_eval "${P_G[i]}" $(( P_TS[i] - LABEL_PAD_S * 1000000000 )) $(( P_TE[i] + LABEL_PAD_S * 1000000000 )) "${P_OFF[i]}")
        echo "$e" > "$BATCH/logs/${P_SUB[i]}.watch"
        lab=$(watch_label "$e")
        plab=$(pmon_label "${P_PM[i]}")
        dur=$(awk -v a="${P_TS[i]}" -v b="${P_TE[i]}" 'BEGIN{printf "%.2f", (b - a) / 1e9}')
        index_row "${P_NAME[i]}" "${P_CYC[i]}" "${P_SUB[i]}" "${P_RC[i]}" "$lab" "$dur" "${P_UUID[i]}" "$st" "${P_ATT[i]}" "${P_FL[i]}" \
            "${P_PID[i]}" "${P_PST[i]}" "${P_G[i]}"
        log "cell=${P_NAME[i]} cycle=${P_CYC[i]} attempt=${P_ATT[i]} rc=${P_RC[i]} status=$st label=$lab (pmon: $plab) dur=${dur}s ts_ns=${P_TS[i]} te_ns=${P_TE[i]} gpu=${P_G[i]} pid=${P_PID[i]} watch[$e]"
        LAST_SUB=${P_SUB[i]} LAST_STATUS=$st LAST_LABEL=$lab LAST_RC=${P_RC[i]}
        if [ "$lab" = CONTAMINATED ] || [ "$lab" = UNWATCHED ]; then
            CONSEC=$((CONSEC + 1))
            if [ $CONSEC -ge 3 ]; then
                log "REPICK after $CONSEC consecutive CONTAMINATED/UNWATCHED processes (was gpu $G $UUID)"
                PREV_GPU="$G $UUID"
                if ! pick_wait "$BATCH/pick"; then log "NO_IDLE_GPU on re-pick"; NO_GPU=1; return 9; fi
                log "REPICK -> gpu $G $UUID; gates will be rerun on it before any further attempt"
                CONSEC=0
                REGATE=1
            fi
            if [ "${P_FL[i]}" != gate ] && [ "${P_FL[i]}" != smoke ] && [ "${P_ATT[i]}" -le 3 ]; then
                R_NAME[$R_N]=${P_NAME[i]} R_CYC[$R_N]=${P_CYC[i]} R_ATT[$R_N]=$(( P_ATT[i] + 1 ))
                R_N=$((R_N + 1))
            fi
        else
            CONSEC=0
        fi
    done
    return 0
}
# run_cell NAME CYCLE FLAGS [EXTRA_ARGS...]: synchronous (gates, smoke): launch, wait for its own label,
# rerun while CONTAMINATED/UNWATCHED (up to 3 reruns). 0 done, 9 budget exhausted / no GPU.
run_cell() {
    local name=$1 cyc=$2 flags=$3 attempt=1; shift 3
    while :; do
        launch_proc "$name" "$cyc" "$flags" "$attempt" "$@" || return 9
        finalize_ready 1 || return 9
        if [ "$LAST_LABEL" = CONTAMINATED ] || [ "$LAST_LABEL" = UNWATCHED ]; then
            if [ $attempt -le 3 ]; then attempt=$((attempt + 1)); continue; fi
        fi
        return 0
    done
}
cell_flags() {   # NAME -> flags from the current gate verdicts
    local fl=""
    uses_cublas "$1" && [ "$G2" = FAIL ] && fl=G2_FAIL
    is_slowdown "$1" && [ "$G11" = FAIL ] && fl=${fl:+$fl;}G11_FAIL
    echo "$fl"
}
# service: label what is ready, then run queued reruns (gates first after a re-pick). 0 ok, 9 stop.
service() {
    local j
    while :; do
        finalize_ready 0 || return 9
        [ "$R_HEAD" -lt "$R_N" ] || return 0
        regate_if_needed "${R_CYC[$R_HEAD]}" || return 9
        j=$R_HEAD; R_HEAD=$((R_HEAD + 1))
        if needs_pair "${R_NAME[j]}" && [ "$PAIR_VALID" = 0 ]; then
            index_row "${R_NAME[j]}" "${R_CYC[j]}" "-" "-" "-" "0" "$UUID" SKIPPED "${R_ATT[j]}" PAIR_INVALID; continue
        fi
        launch_proc "${R_NAME[j]}" "${R_CYC[j]}" "$(cell_flags "${R_NAME[j]}")" "${R_ATT[j]}" || return 9
    done
}
# drain everything queued (end of a cycle or of the batch)
drain_all() {   # launch every queued rerun back to back, then wait for the remaining labels; repeat
    while [ "$P_HEAD" -lt "$P_N" ] || [ "$R_HEAD" -lt "$R_N" ]; do
        service || return 9
        [ "$R_HEAD" -lt "$R_N" ] && continue
        finalize_ready 1 || return 9
    done
    return 0
}

shuffled() {   # seed name...
    local seed=$1; shift
    printf '%s\n' "$@" | awk -v s="$seed" 'BEGIN { srand(s) } { printf "%.12f\t%s\n", rand(), $0 }' | sort -k1,1 | cut -f2-
}
NO_GPU=0 G2=UNKNOWN G11=UNKNOWN PAIR_VALID=0

# A gate run with a structural FAIL (14k: G4, SM ids disjoint, SPLIT_A, SPLIT_B): its verdict does not count.
structural_fail() { grep -Eq '^FAIL (G4_OVERLAP|SMIDS_DISJOINT|SPLIT_A|SPLIT_B)( |$)' "$1/asserts.txt" 2>/dev/null; }
# run_gate NAME CYCLE: up to 3 attempts while the run has a structural FAIL (14k); contamination is retried
# inside run_cell. G7 no longer triggers a gate rerun (4b, 16c). Sets GATE_SUB to the attempt whose verdict
# counts ("" = no verdict -> FAIL).
GATE_SUB=""
run_gate() {
    local name=$1 cyc=$2 k
    GATE_SUB=""
    for k in 1 2 3; do
        run_cell "$name" "$cyc" gate || return 9
        if [ "$LAST_LABEL" = CONTAMINATED ] || [ "$LAST_LABEL" = UNWATCHED ]; then
            log "gate $name: still $LAST_LABEL after reruns: no verdict"; return 0
        fi
        if structural_fail "$BATCH/$LAST_SUB"; then
            log "gate $name: structural FAIL ($(grep -Em1 '^FAIL (G4_OVERLAP|SMIDS_DISJOINT|SPLIT_A|SPLIT_B)' "$BATCH/$LAST_SUB/asserts.txt" | cut -c1-80)): verdict not counted (attempt $k of 3)$( [ $k -lt 3 ] && echo ', rerun')"; continue
        fi
        GATE_SUB=$LAST_SUB
        return 0
    done
    log "gate $name: structural failure on all 3 attempts: no verdict"
    return 0
}
# verdict DIR GATE -> PASS | FAIL, from the gate's own INFO <GATE>_GATE_PASS/FAIL line (not the exit status)
verdict() {
    local d=$1 gname=$2
    [ -n "$d" ] || { echo FAIL; return; }
    if grep -q "^INFO ${gname}_GATE_PASS" "$BATCH/$d/asserts.txt" 2>/dev/null; then echo PASS; else echo FAIL; fi
}
# run_gates CYCLE WITH_PRIMARY: the gates in order; sets G2, G11, PAIR_VALID and the batch pair.json.
run_gates() {
    local cyc=$1 prim=$2 s2 s11 sp sf
    run_gate gate_cublas "$cyc" || return 9; s2=$GATE_SUB; G2=$(verdict "$s2" G2)
    run_gate gate_isolation "$cyc" || return 9; s11=$GATE_SUB; G11=$(verdict "$s11" G11)
    if [ "$prim" = 1 ]; then run_gate gate_primary "$cyc" || return 9; sp=$GATE_SUB; fi
    run_gate footprint_sweep "$cyc" || return 9; sf=$GATE_SUB
    PAIR_VALID=0
    if [ -n "$sf" ] && [ -s "$BATCH/$sf/pair.json" ]; then
        cp "$BATCH/$sf/pair.json" "$BATCH/pair.json"
        grep -Eq '"valid":[[:space:]]*true' "$BATCH/pair.json" && PAIR_VALID=1
    else
        rm -f "$BATCH/pair.json"
    fi
    {
        echo "== gates cycle $cyc gpu $G $UUID $(date '+%F %T')"
        echo "G2 $G2 (${s2:-no verdict}: $(grep -m1 '^INFO G2_GATE' "$BATCH/$s2/asserts.txt" 2>/dev/null))"
        echo "G11 $G11 (${s11:-no verdict}: $(grep -m1 '^INFO G11_GATE' "$BATCH/$s11/asserts.txt" 2>/dev/null))"
        [ "$prim" = 1 ] && echo "G2b ${sp:-no verdict}: $(cat "$BATCH/$sp/gate.txt" 2>/dev/null | head -1)"
        echo "pair.json valid=$PAIR_VALID (${sf:-no verdict})"
    } >> "$BATCH/gates.txt"
    log "gates (cycle $cyc): G2=$G2 G11=$G11 pair_valid=$PAIR_VALID"
    return 0
}
count_rows() {   # max_cycle status-regex -> count of rows
    awk -F, -v c="$1" -v re="$2" 'NR>1 && $2>=1 && $2<=c && $8 ~ re' "$BATCH/index.csv" | wc -l
}
g7_fails() {
    local n=0 sub
    for sub in $(awk -F, 'NR>1 && $2>=1 && $2<=3 && $8!="SKIPPED" {print $3}' "$BATCH/index.csv"); do
        grep -q '^FAIL G7_CLOCK_DRIFT' "$BATCH/$sub/asserts.txt" 2>/dev/null && n=$((n + 1))
    done
    echo $n
}
pilot_report() {
    local tot crash asrt tmo cont g7
    tot=$(count_rows 3 '^(OK|ASSERT_FAIL|MEM_FAIL|CUDA_ERROR|CRASH|TIMEOUT|NO_OUTPUT|USAGE)$')
    crash=$(count_rows 3 '^(CUDA_ERROR|CRASH|TIMEOUT|NO_OUTPUT)$')
    asrt=$(count_rows 3 '^(ASSERT_FAIL|MEM_FAIL)$')   # MEM_FAIL was ASSERT_FAIL: stop rule unchanged
    tmo=$(count_rows 3 '^TIMEOUT$')
    cont=$(awk -F, 'NR>1 && $2>=1 && $2<=3 && $5=="CONTAMINATED"' "$BATCH/index.csv" | wc -l)
    g7=$(g7_fails)
    {
        echo "PILOT_REPORT cycles 1-3  batch $(basename "$BATCH")  binhash $BINHASH"
        echo "== gates"; cat "$BATCH/gates.txt"
        echo "== pair.json"; grep -E '"(valid|small_MiB|large_MiB|throttled|small_throttle_cyc|large_throttle_cyc|rate_ratio|ks_distance|ks_flag)"' "$BATCH/pair.json" 2>/dev/null
        echo "== counts (processes in cycles 1-3, SKIPPED excluded)"
        echo "processes=$tot crash=$crash (incl timeout=$tmo) assert_fail=$asrt contaminated=$cont drift_gt10pct_excluded=$g7"
        awk -F, 'NR>1 && $2>=1 && $2<=3 { n[$8]++ } END { for (k in n) printf "status %s %d\n", k, n[k] }' "$BATCH/index.csv" | sort
        awk -F, 'NR>1 && $2>=1 && $2<=3 { n[$5]++ } END { for (k in n) printf "label %s %d\n", k, n[k] }' "$BATCH/index.csv" | sort
        echo "== per-cell durations (s)"
        awk -F, 'NR>1 && $2>=1 && $2<=3 && $8!="SKIPPED" { d[$1] = d[$1] " " $6 } END { for (k in d) print k ":" d[k] }' "$BATCH/index.csv" | sort
    } > "$BATCH/PILOT_REPORT.txt"
    log "PILOT_REPORT written: processes=$tot crash=$crash assert=$asrt g7=$g7"
    # global stop rule (card section 6)
    # T-build: a batch of only SMOKE_ cells fails by design (planted checks): exempt from GLOBAL_STOP, logged
    if [ "${SMOKE_ONLY:-0}" = 1 ] && [ $(( 100 * (crash + asrt) )) -gt $(( 20 * tot )) ]; then log "GLOBAL_STOP_EXEMPT smoke-only batch crash+assert $((crash + asrt))/$tot"; fi
    if [ "${SMOKE_ONLY:-0}" != 1 ] && [ "$tot" -gt 0 ] && [ $(( 100 * (crash + asrt) )) -gt $(( 20 * tot )) ]; then STOP_REASON="GLOBAL_STOP crash+assert $((crash + asrt))/$tot > 20%"; return 1; fi
    # 4b (16c): no clock-drift stop; drift > 10% (timer fault) only excludes the process (G7 FAIL)
    return 0
}
DONE_WRITTEN=0 CYCLES_DONE=0 STOP_REASON="" BATCH=""
write_done() {
    local reason=$1
    [ -s "$BATCH/index.csv" ] || echo "$INDEX_HEADER" > "$BATCH/index.csv"
    {
        echo "DONE reason=$reason"
        echo "tag=$TAG batch=$(basename "$BATCH") binhash=$BINHASH gpu=${G:-none} ${UUID:-}"
        echo "elapsed_s=$(( $(up_s) - T0 )) budget_s=$BUDGET_S max_process_wall_s=$MAXDUR cycles_completed=$CYCLES_DONE"
        echo "processes=$(awk -F, 'NR>1 && $8!="SKIPPED"' "$BATCH/index.csv" | wc -l) skipped=$(awk -F, 'NR>1 && $8=="SKIPPED"' "$BATCH/index.csv" | wc -l)"
        awk -F, 'NR>1 { n[$8]++ } END { for (k in n) printf "status %s %d\n", k, n[k] }' "$BATCH/index.csv" | sort
        awk -F, 'NR>1 && $8!="SKIPPED" { n[$5]++ } END { for (k in n) printf "label %s %d\n", k, n[k] }' "$BATCH/index.csv" | sort
        # watcher versions and the measured driver sampling interval per GPU (card 14i)
        [ -n "$WATCH_FILE" ] && grep -h '^START\|^SAMPLE_PERIOD_US' "$WATCH_FILE" 2>/dev/null | sed 's/^/gpuwatch /'
    } > "$BATCH/DONE.txt"
    DONE_WRITTEN=1
    log "DONE reason=$reason"
}
# DONE.txt on every exit path: normal, NO_IDLE_GPU, errors and signals (TERM from PBS walltime, INT).
on_signal() {
    STOP_REASON="SIGNAL_$1"
    log "received SIG$1; stopping"
    [ -n "$CHILD_PID" ] && kill -TERM "$CHILD_PID" 2>/dev/null
    if [ "$1" = TERM ]; then exit 143; else exit 130; fi
}
on_exit() {
    local rc=$?
    stop_watch
    # every remaining child (pmon, timeout + pairs, sleeps): TERM by parent pid, then reap
    pkill -TERM -P $$ 2>/dev/null
    wait 2>/dev/null
    if [ "$DONE_WRITTEN" = 0 ] && [ -n "$BATCH" ] && [ -d "$BATCH" ]; then write_done "${STOP_REASON:-EXIT_UNEXPECTED rc=$rc}"; fi
    finish_watch_file
}
# Pick files move into the batch; the watcher file stays where the watcher writes it (a stand-in may reopen it
# by path), with $BATCH/gpuwatch.txt as a symlink, and moves in once the watcher has stopped.
keep_watch_file() {
    local x
    for x in "$PICKTMP"/*; do
        case "$x" in "$WATCH_FILE"|"$WATCH_FILE".clk*) ;; *) mv "$x" "$BATCH/pick/" ;; esac   # T1 .clk files stay with the watcher file
    done
    ln -sfn "$WATCH_FILE" "$BATCH/gpuwatch.txt"
}
finish_watch_file() {
    [ -n "$BATCH" ] && [ -d "$BATCH" ] && [ -f "$WATCH_FILE" ] || return 0
    rm -f "$BATCH/gpuwatch.txt"
    local c; for c in "$WATCH_FILE".clk*; do [ -f "$c" ] && mv "$c" "$BATCH/gpuwatch.txt.${c##*.}"; done   # top level: t1_score globs $BATCH/*.clk*
    mv "$WATCH_FILE" "$BATCH/gpuwatch.txt" && rmdir "$PICKTMP" 2>/dev/null
}
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT
trap on_exit EXIT

# =============================================================================================
# main
# =============================================================================================
mkdir -p "$RUNS_ROOT" || die "cannot create $RUNS_ROOT"
PICKTMP=$(mktemp -d "$RUNS_ROOT/.pick_${TAG}.XXXXXX")
log "run_pairs start tag=$TAG budget_h=$BUDGET_H bin=$BIN binhash=$BINHASH smoke=$SMOKE host=$HOST_S original_CUDA_VISIBLE_DEVICES=$ORIG_CVD"
log "toolchain: command -v nvcc = $NVCC_PATH"
while IFS= read -r l; do log "ldd $BIN: $l"; done <<< "$LDD_OUT"
build_gpuwatch
WGPUS=$(eligible_gpus | awk '$1 != "SKIP" {printf "%s%s", (n++ ? "," : ""), $1}')
[ -n "$WGPUS" ] || die "no GPU visible (nvidia-smi --query-gpu, original CUDA_VISIBLE_DEVICES=$ORIG_CVD)"
start_watch "$PICKTMP/gpuwatch.txt" "$WGPUS"
if ! pick_wait "$PICKTMP"; then
    BATCH=$RUNS_ROOT/${TAG}_gnone_$(date +%Y%m%d_%H%M)
    [ -e "$BATCH" ] && BATCH=${BATCH}_$$
    mkdir -p "$BATCH/pick"
    [ -n "${PAIRS_BATCH_FILE:-}" ] && echo "$BATCH" >> "$PAIRS_BATCH_FILE"   # exact handoff to run_gated.pbs (no mtime lookup)
    keep_watch_file
    cp "$BATCH/pick/select.txt" "$BATCH/select.txt" 2>/dev/null
    cat "$PRELOG" > "$BATCH/runner.log"; rm -f "$PRELOG"; LOG=$BATCH/runner.log
    if [ "${PICK_MEMONLY:-0}" = 1 ]; then   # last pick: some GPU idle but below PILOT_MIN_FREE_MB, none qualified
        log "NO_GPU_MEM: no GPU with memory.free >= ${MIN_FREE_MB} MiB (PILOT_MIN_FREE_MB) after ${RETRY_MAX_S}s (or budget); see select.txt"
        write_done NO_GPU_MEM; echo NO_GPU_MEM; exit 7
    fi
    log "NO_IDLE_GPU after ${RETRY_MAX_S}s (or budget)"
    write_done NO_IDLE_GPU
    echo NO_IDLE_GPU
    exit 5
fi
BATCH=$RUNS_ROOT/${TAG}_g${G}_$(date +%Y%m%d_%H%M)
[ -e "$BATCH" ] && BATCH=${BATCH}_$$
mkdir -p "$BATCH/logs" "$BATCH/pmon" "$BATCH/pick"
[ -n "${PAIRS_BATCH_FILE:-}" ] && echo "$BATCH" >> "$PAIRS_BATCH_FILE"   # exact handoff to run_gated.pbs (no mtime lookup)
OWN_FILE=$BATCH/own_pids.txt; : > "$OWN_FILE"   # 17c: every launched pid, start time, GPU, monotonic start/end
keep_watch_file
cp "$BATCH/pick/select.txt" "$BATCH/select.txt"
cat "$PRELOG" > "$BATCH/runner.log"; rm -f "$PRELOG"; LOG=$BATCH/runner.log
log "picked gpu $G $UUID; batch $BATCH; every process runs with CUDA_VISIBLE_DEVICES=$UUID"
start_clkwatch "$G"
echo "$INDEX_HEADER" > "$BATCH/index.csv"

if [ "$SMOKE" = 1 ]; then
    SMOKE_CELLS=(gate_cublas gate_isolation gate_primary footprint_sweep sens_copy16_stream48 matched_copy16_large_real
                 real_gemm512_gateup1_off sampler_chase100 persist_P24 onset_gateup1)
    CELL_ARGS[real_gemm512_gateup1_off]="${CELL_ARGS[real_gemm512_gateup1_off]} --duty 50"
    reasons=()
    case "$BIN" in *.sh) ;; *)   # 14j liveness rule on synthetic intervals
        st=$("$BIN" --selftest 2>&1); strc=$?; echo "$st" >> "$LOG"   # lint: keep the selftest rc
        [ $strc = 0 ] || reasons+=("pairs --selftest rc=$strc")
        grep -q "^SELFTEST PASS" <<< "$st" || reasons+=("pairs --selftest: $(grep -m1 '^FAIL|^SELFTEST' <<< "$st")") ;;
    esac
    for c in "${SMOKE_CELLS[@]}"; do
        [ -n "${CELL_ARGS[$c]+x}" ] || { reasons+=("$c: not in README"); continue; }
        if [ "$c" = matched_copy16_large_real ] && [ ! -s "$BATCH/pair.json" ]; then
            fs=$(awk -F, '$1=="footprint_sweep"{s=$3}END{print s}' "$BATCH/index.csv")
            cp "$BATCH/$fs/pair.json" "$BATCH/pair.json" 2>/dev/null || { reasons+=("$c: no pair.json from footprint_sweep"); continue; }
        fi
        run_cell "$c" 0 smoke --reps 2 || { reasons+=("$c: budget exhausted"); break; }
        [ "$LAST_STATUS" = OK ] || reasons+=("$c: $LAST_STATUS ($BATCH/$LAST_SUB, $(grep -m1 '^FAIL' "$BATCH/$LAST_SUB/asserts.txt" 2>/dev/null))")
    done
    ft=$(bash "$HERE/run_pairs.sh" --fake-test 2>&1); ftrc=$?
    echo "$ft" >> "$LOG"
    [ $ftrc = 0 ] || reasons+=("fake test: $(echo "$ft" | tr '\n' ' ')")
    if [ ${#reasons[@]} -eq 0 ]; then write_done SMOKE_PASS; echo "SMOKE_PASS ($BATCH)"; exit 0; fi
    write_done SMOKE_FAIL
    echo "SMOKE_FAIL ($BATCH)"; for r in "${reasons[@]}"; do echo "  - $r"; done
    exit 1
fi

NONGATE=()
for c in "${CELL_ORDER[@]}"; do is_gate "$c" || { [[ "$c" =~ $CELLS_RE ]] && NONGATE+=("$c"); }; done
# T1-T4 (2026-11-28): run_pairs.sh exits 0 on GLOBAL_STOP by itself; only run_gated.pbs maps STOPPED to exit 3.
# So a T1-T4 cell (name T1_..T4_) is refused unless run_gated.pbs launched this runner (PAIRS_VIA_GATED=1).
for c in "${NONGATE[@]}"; do [[ "$c" =~ ^T[1-4]_ ]] && [ "${PAIRS_VIA_GATED:-0}" != 1 ] && die "cell $c is a T1-T4 cell: run it only through run_gated.pbs (GLOBAL_STOP exit mapping)"; done
SMOKE_ONLY=1; for c in "${NONGATE[@]}"; do [[ "$c" == SMOKE_* ]] || SMOKE_ONLY=0; done; [ ${#NONGATE[@]} -gt 0 ] || SMOKE_ONLY=0
[ "$SMOKE_ONLY" = 1 ] && log "SMOKE_ONLY batch: GLOBAL_STOP exempt (smoke_check decides)"
log "cells: ${#NONGATE[@]} non-gate (+${#GATES[@]} gates in cycle 1: ${GATES[*]})"
REGATES=0
# After a mid-batch re-pick: gate_cublas, gate_isolation, footprint_sweep again on the new GPU (amendment 3a).
regate_if_needed() {   # cycle -> 0 ok, 9 stop
    # pilot batches (no gate cell in the cell set) must stay on one GPU: a re-pick stops the batch cleanly
    if [ "$REGATE" = 1 ] && [ -z "${CELL_ARGS[gate_cublas]+x}${CELL_ARGS[gate_isolation]+x}${CELL_ARGS[footprint_sweep]+x}" ]; then
        REGATE=0
        STOP_REASON="REPICK_STOP old_gpu=${PREV_GPU// /:} new_gpu=$G:$UUID (no gate cells: a pilot batch stays on one GPU)"
        log "$STOP_REASON"
        return 9
    fi
    while [ "$REGATE" = 1 ]; do
        REGATE=0
        REGATES=$((REGATES + 1))
        if [ $REGATES -gt 3 ]; then STOP_REASON="REGATE_LIMIT more than 3 GPU re-picks needed gates rerun"; return 9; fi
        log "REGATE $REGATES: rerunning gate_cublas, gate_isolation, footprint_sweep on gpu $G $UUID"
        run_gates "$1" 0 || return 9
    done
    return 0
}
cyc=0
while [ $cyc -lt "$CYCLES_MAX" ]; do
    cyc=$((cyc + 1))
    seed=$(od -An -N4 -tu4 /dev/urandom | tr -d ' ')
    echo "cycle $cyc seed $seed start $(date '+%F %T')" >> "$BATCH/cycles.txt"
    log "cycle $cyc seed $seed"
    if [ $cyc = 1 ] && [[ "$PLAN" != pilot* ]]; then run_gates 1 1; fi
    [ $BUDGET_HIT = 1 ] || [ $NO_GPU = 1 ] && break
    while read -r c; do
        [ -z "$c" ] && continue
        service || break     # labels that are ready, and queued reruns
        regate_if_needed "$cyc" || break
        if needs_pair "$c" && [ $PAIR_VALID = 0 ]; then
            index_row "$c" "$cyc" "-" "-" "-" "0" "$UUID" SKIPPED 0 PAIR_INVALID
            echo "cycle $cyc $c skipped: pair.json invalid" >> "$BATCH/skipped.txt"
            continue
        fi
        launch_proc "$c" "$cyc" "$(cell_flags "$c")" 1 || break   # 16a: next process starts right away
    done < <(shuffled "$seed" "${NONGATE[@]}")
    [ $BUDGET_HIT = 1 ] || [ $NO_GPU = 1 ] || [ -n "$STOP_REASON" ] && break
    drain_all || break   # labels of the last processes, and their reruns
    [ $BUDGET_HIT = 1 ] || [ $NO_GPU = 1 ] || [ -n "$STOP_REASON" ] && break
    CYCLES_DONE=$cyc
    echo "cycle $cyc end $(date '+%F %T')" >> "$BATCH/cycles.txt"
    if [ "$G11" = FAIL ]; then
        STOP_REASON="G11_FAIL partition isolation gate failed: stop after cycle $cyc (card 13)"; break
    fi
    if [ $cyc = 3 ]; then pilot_report || break; fi
done
finalize_ready 1   # label every process already run, whatever stopped the batch
if [[ "$STOP_REASON" == REPICK_STOP* ]] && [ ! -s "$BATCH/PILOT_REPORT.txt" ]; then   # keep the stop reason
    keep=$STOP_REASON; pilot_report || log "PILOT_REPORT_FAIL rc=$? (stop reason $keep kept; batch exits STOPPED)"; STOP_REASON=$keep
fi
if [ -n "$STOP_REASON" ]; then write_done "$STOP_REASON"
elif [ $NO_GPU = 1 ]; then write_done NO_IDLE_GPU
elif [ $BUDGET_HIT = 1 ]; then write_done BUDGET
else write_done CYCLES_MAX; fi
exit 0
