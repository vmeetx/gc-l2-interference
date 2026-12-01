#!/usr/bin/env bash
# fake_pairs.sh -- GPU-free stand-in for ./pairs, used by `bash run_pairs.sh --fake-test`.
# Accepts pairs' arguments. FAKE selects the behaviour:
#   ok     write the same files pairs writes (meta.json, results.csv, asserts.txt, gate.txt / pair.json /
#          samples.csv by mode) and exit 0
#   assert same files, asserts.txt gets a FAIL line, exit 3
#   crash  asserts.txt gets a FAIL CUDA line, exit 4
#   hang   create --out, then sleep far past any runner timeout
#   nodir  exit 0 without creating anything
set -u
out="" mode="" cell="" binhash=""
while [ $# -gt 0 ]; do
    case "$1" in
        --tiny) shift ;;
        --out) out=$2; shift 2 ;;
        --mode) mode=$2; shift 2 ;;
        --cell) cell=$2; shift 2 ;;
        --binhash) binhash=$2; shift 2 ;;
        --*) [ $# -ge 2 ] || { echo "fake_pairs: $1 needs a value" >&2; exit 2; }; shift 2 ;;
        *) echo "fake_pairs: bad argument $1" >&2; exit 2 ;;
    esac
done
[ -n "$out" ] && [ -n "$mode" ] && [ -n "$binhash" ] || { echo "fake_pairs: --mode --out --binhash required" >&2; exit 2; }
f=${FAKE:-ok}
# FAKE_OK_MODES: space-separated modes that behave as FAKE=ok; FAKE_G11=PASS|FAIL: gate_isolation's verdict
case " ${FAKE_OK_MODES-} " in *" $mode "*) f=ok ;; esac
[ "$f" = nodir ] && exit 0
[ -e "$out" ] && { echo "fake_pairs: --out $out exists" >&2; exit 2; }
mkdir -p "$out" || exit 2
# FAKE_WATCH=burst|idle|own|gap: watcher events written into the runner's watcher file (PAIRS_WATCH_FILE, GPU
# PAIRS_GPU_INDEX) during the first FAKE_WATCH_N runs (counted in FAKE_STATE_DIR):
#   burst = 300 ms of foreign samples with sm>0; idle = a foreign resident pid with zero samples;
#   own = our own pid busy; gap = the watcher paused for 3 s; between = foreign samples 0.2-0.5 s after this
#   process exits (between two processes); wallstep = the (shimmed) wall clock steps back 2 s mid-process;
#   ownexit = our pid with uid -1 during and after the run; leave = a foreign tenant for 6 s + dmon swap (re-pick).
#   FAKE_WATCH_MODE limits the scenario to runs of that mode.
if [ -n "${FAKE_WATCH-}" ] && [ -n "${PAIRS_WATCH_FILE-}" ] && { [ -z "${FAKE_WATCH_MODE-}" ] || [ "$mode" = "$FAKE_WATCH_MODE" ]; }; then
    cnt_f=${FAKE_STATE_DIR:-/tmp}/watch_count
    c=$(cat "$cnt_f" 2>/dev/null || echo 0)
    if [ "$c" -lt "${FAKE_WATCH_N:-1}" ]; then
        echo $((c + 1)) > "$cnt_f"
        W=$PAIRS_WATCH_FILE gi=${PAIRS_GPU_INDEX:-0}
        mono() { awk '{printf "%.0f\n", $1 * 1e9}' /proc/uptime; }   # the fake watcher's monotonic clock
        case "$FAKE_WATCH" in
            burst) for k in 1 2 3; do t=$(date +%s%N); echo "$t $gi GPU-fake-$gi 424242 99999 37 5 $((t / 1000)) 0 $(mono)" >> "$W"; sleep 0.1; done ;;
            idle) t=$(date +%s%N)
                  echo "RESIDENT $t $gi 424242 99999 1048576 0 $(mono)" >> "$W"
                  echo "$t $gi GPU-fake-$gi 424242 99999 0 0 $((t / 1000)) 0 $(mono)" >> "$W" ;;
            own) for k in 1 2 3; do t=$(date +%s%N); echo "$t $gi GPU-fake-$gi $$ $(id -u) 80 40 $((t / 1000)) 0 $(mono)" >> "$W"; sleep 0.1; done
                 echo "RESIDENT $(date +%s%N) $gi $$ $(id -u) 1048576 0 $(mono)" >> "$W" ;;
            gap) touch "$W.pause"; sleep 3; rm -f "$W.pause" ;;
            wallstep) sleep 0.2; touch "${FAKE_WALLSTEP_FILE:?}"; sleep 0.3 ;;   # the shimmed wall clock steps back 2 s here
            between) ( sleep 0.2; for k in 1 2 3; do t=$(date +%s%N); echo "$t $gi GPU-fake-$gi 434343 99999 25 3 $((t / 1000)) 0 $(mono)" >> "$W"; sleep 0.1; done ) < /dev/null > /dev/null 2>&1 & ;;
            # ownexit (17c): our own pid busy with uid -1 (unknown owner) while it runs (start time readable) and
            # again 0.3-0.6 s after it exited (start time 0, as gpuwatch writes for a pid that is gone)
            ownexit) st=$(cut -d" " -f22 /proc/$$/stat)
                     for k in 1 2; do t=$(date +%s%N); echo "$t $gi GPU-fake-$gi $$ -1 60 30 $((t / 1000)) $st $(mono)" >> "$W"; sleep 0.1; done
                     ( sleep 0.3; for k in 1 2 3; do t=$(date +%s%N); echo "$t $gi GPU-fake-$gi $$ -1 50 20 $((t / 1000)) 0 $(mono)" >> "$W"; sleep 0.1; done ) < /dev/null > /dev/null 2>&1 & ;;
            # leave (17c): a foreign tenant busy on this GPU for 6 s from now, and the stub's dmon swaps (this GPU
            # busy, the other idle) so the quiet gate re-picks the other GPU while this process is still unlabelled
            leave) touch "${STUB_SWAP_FILE:?}"
                   ( for k in $(seq 1 30); do t=$(date +%s%N); echo "$t $gi GPU-fake-$gi 454545 99999 30 4 $((t / 1000)) 0 $(mono)" >> "$W"; sleep 0.2; done ) < /dev/null > /dev/null 2>&1 & ;;
        esac
    fi
fi
if [ "$f" = hang ]; then echo $$ > "${FAKE_STATE_DIR:-/tmp}/hang.pid"; exec sleep 100000; fi   # same pid after exec

printf '{\n  "fake": true,\n  "mode": "%s",\n  "cell": "%s",\n  "binhash": "%s",\n  "gpu_uuid": "%s",\n  "prereg": {"binding":"c0a49bf","amendment4c":"cbcf3ba","amendment4b_16a":"6c2267c","amendment4b":"b8ca746","amendment4":"104829f","amendment3_14i":"c558c60","amendment3":"efa806c","amendment2":"2383da9","amendment1":"a8f7e06","card":"c1ac7ba"}\n}\n' \
    "$mode" "$cell" "$binhash" "${CUDA_VISIBLE_DEVICES-}" > "$out/meta.json"
printf 'cell,mode,block,phase,hp_ms_median,be_gbps,overlap,miss_frac\n%s,%s,0,solo,0.1,,,\n' "$cell" "$mode" > "$out/results.csv"
echo "PASS FAKE_STARTUP" > "$out/asserts.txt"
# a crash happens before any verdict: no gate line, gate.txt or pair.json
[ "$f" = crash ] || case "$mode" in
    gate_cublas) echo "G2 PASS fake" > "$out/gate.txt"; echo "INFO G2_GATE_PASS fake" >> "$out/asserts.txt" ;;
    gate_isolation) echo "G11 ${FAKE_G11:-PASS} slowdown=0.0100 fake" > "$out/gate.txt"
                    echo "INFO G11_GATE_${FAKE_G11:-PASS} slowdown=0.0100 fake" >> "$out/asserts.txt" ;;
    gate_primary) echo "G2b DESCRIPTIVE fake" > "$out/gate.txt" ;;
    footprint_sweep)
        printf '{\n  "valid": %s,\n  "small_bytes": 2097152,\n  "large_bytes": 33554432,\n  "small_throttle_cyc": 0,\n  "large_throttle_cyc": 0\n}\n' "$([ "${FAKE_PAIR_INVALID:-0}" = 1 ] && echo false || echo true)" > "$out/pair.json"
        echo "PAIR VALID fake" > "$out/gate.txt" ;;
    sampler|persist|onset) printf 'rep,hop,smid,lat_cyc,t_ns,line_offset_bytes,class\n0,0,0,250,0,0,hit\n' > "$out/samples.csv" ;;
esac
# FAKE_DRIFT=PCT (FAKE_DRIFT_MODE limits it to one mode): clock drift of PCT % is logged; above 10% it is a G7
# FAIL (timer fault, 4b 16c) and the process exits 3.
if [ -n "${FAKE_DRIFT-}" ] && { [ -z "${FAKE_DRIFT_MODE-}" ] || [ "$mode" = "$FAKE_DRIFT_MODE" ]; }; then
    dv=$(awk -v p="$FAKE_DRIFT" 'BEGIN{printf "%.4f", p / 100}')
    echo "INFO CLOCK_DRIFT cyc_per_ns start=1.70 end=1.70 drift=$dv (fake)" >> "$out/asserts.txt"
    if [ "$FAKE_DRIFT" -gt 10 ]; then echo "FAIL G7_CLOCK_DRIFT drift=$dv (fake)" >> "$out/asserts.txt"; exit 3; fi
    echo "PASS G7_CLOCK_DRIFT drift=$dv (fake)" >> "$out/asserts.txt"
fi
# FAKE_STRUCT_ONCE=MODE: the first run of MODE keeps its verdict line but has a structural FAIL (14k), exit 3.
if [ -n "${FAKE_STRUCT_ONCE-}" ] && [ "$mode" = "$FAKE_STRUCT_ONCE" ] && [ ! -e "${FAKE_STATE_DIR:-/tmp}/struct_$mode" ]; then
    touch "${FAKE_STATE_DIR:-/tmp}/struct_$mode"
    echo "FAIL SMIDS_DISJOINT A=8 B=12 shared=1 (fake)" >> "$out/asserts.txt"
    exit 3
fi
# FAKE_LIVENESS=MODE: runs of MODE have a cuBLAS co block that fails the 14j rule (excluded), exit 3.
if [ -n "${FAKE_LIVENESS-}" ] && [ "$mode" = "$FAKE_LIVENESS" ]; then
    printf '%s,%s,1,co,0.1,,0.99,
' "$cell" "$mode" >> "$out/results.csv"
    echo "FAIL GEMM_LIVENESS block=1 be_busy_frac=0.0000 realised_on_frac=0.9500 (need >= 0.8x) gemms_overlapping_span=0 (fake)" >> "$out/asserts.txt"
    exit 3
fi
# FAKE_DUTYAGG=MODE (17a): a duty-25 cuBLAS process with two thin co blocks (each with a GEMM in its span) and a
# valid per-process aggregate: kept, exit 0.
if [ -n "${FAKE_DUTYAGG-}" ] && [ "$mode" = "$FAKE_DUTYAGG" ]; then
    printf '%s,%s,1,co,0.1,,0.99,\n%s,%s,3,co,0.1,,0.99,\n%s,%s,5,co,0.1,,0.99,\n' "$cell" "$mode" "$cell" "$mode" "$cell" "$mode" >> "$out/results.csv"
    for blk in "1 0.1667" "3 0.3333" "5 0.1667"; do set -- $blk
        echo "PASS GEMM_LIVENESS_BLOCK block=$1 gemms_overlapping_span=1 (need >= 1; busy judged per process, 17a) be_busy_frac=$2 (fake)" >> "$out/asserts.txt"
    done
    echo "PASS GEMM_LIVENESS process: aggregate be_busy_frac=0.2222 over 3 co blocks, realised_on_frac=0.2500 (need >= 0.8x), every block has a GEMM in its span=1 (17a) (fake)" >> "$out/asserts.txt"
fi
# FAKE_CANARY105=MODE (17b): canary span ratio 1.05 with A's SM ids: descriptive INFO, process kept, exit 0.
if [ -n "${FAKE_CANARY105-}" ] && [ "$mode" = "$FAKE_CANARY105" ]; then
    echo "PASS CANARY_SMIDS solo: 40 SMs span_ns=5000000; with be: 40 SMs span_ns=5250000 ratio=1.0500; A has 40 SMs (fake)" >> "$out/asserts.txt"
    echo "INFO CANARY_SPAN solo: 40 SMs span_ns=5000000; with be: 40 SMs span_ns=5250000 ratio=1.0500; A has 40 SMs (descriptive, amendment 4c 17b) (fake)" >> "$out/asserts.txt"
fi
case "$f" in
    ok) exit 0 ;;
    assert) echo "FAIL FAKE_ASSERT injected" >> "$out/asserts.txt"; exit 3 ;;
    crash) echo "FAIL CUDA fake_pairs.sh:0 injected -> fake crash" >> "$out/asserts.txt"; exit 4 ;;
    *) echo "fake_pairs: unknown FAKE=$f" >&2; exit 2 ;;
esac
