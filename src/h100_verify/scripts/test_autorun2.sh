#!/bin/bash
# test_autorun2.sh -- R19: autorun2.sh against stubs, no GPU. Usage: bash test_autorun2.sh
# Stubs on PATH: nvidia-smi (uuid / index / topo -m / pmon), hostname. A fake w50run2.sh ("one NAME NODE CMD...")
# runs a fake binary that echoes its args, prints the r7 stdout lines its flags imply, and writes out/victim_path.u32.
# victim_path contents are deterministic strings, so the expected prefixes are passed through AUTORUN2_EXPECT
# (real chain hashes cannot be forged). Scenarios: A main batch (14 runs, 7 sets, one seed2 run without its
# chain_seed line), B TAG without the hostname, C one CONTAMINATED run re-run, D two INVALID in a row -> stop.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
AR=$HERE/autorun2.sh
T=$(mktemp -d); FB=$T/fakebin; mkdir -p "$FB"
fails=0
check() { if eval "$2"; then echo "  PASS $1"; else echo "  FAIL $1"; fails=$((fails + 1)); fi; }

cat > "$FB/hostname" <<'EOF'
#!/bin/bash
echo gpu01
EOF
cat > "$FB/nvidia-smi" <<'EOF'
#!/bin/bash
g=0; for ((k = 1; k <= $#; k++)); do [ "${!k}" = -i ] && { n=$((k + 1)); g=${!n}; }; done
case " $* " in
  *" --query-gpu=uuid "*)  echo "GPU-fake-$g" ;;
  *" --query-gpu=index "*) seq 0 7 ;;
  *" topo -m "*)
    printf '\033[4m\tGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\033[0m\n'
    for i in 0 1 2 3 4 5 6 7; do printf 'GPU%d\tX\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\tNV18\t%s\t%d\t\tN/A\n' "$i" "$([ $i -lt 4 ] && echo 0-47 || echo 48-95)" "$([ $i -lt 4 ] && echo 0 || echo 1)"; done ;;
  *" pmon "*)
    echo "# Date       Time        gpu         pid   type     sm    mem    enc    dec    command"
    echo "# YYYYMMDD   HH:MM:SS    Idx           #    C/G      %      %      %      %    name"
    s=0; while :; do for i in $(seq 0 7); do [ "$g" != 0 ] || [ " $* " != *" -i "* ] || true
      if [ " $* " = *" -i "* ] && [ "$i" != "$g" ]; then continue; fi
      echo "20261103   12:00:$(printf %02d $((s % 60)))    $i          -     -      -      -      -      -    -"; done; s=$((s + 1)); sleep 0.2; done ;;
  *) exit 0 ;;
esac
EOF
cat > "$T/w50run2.sh" <<'EOF'
#!/bin/bash
# fake w50run.sh-style runner: one NAME NODE CMD...
[ "$1" = one ] || exit 2; name=$2 node=$3; shift 3
B=$W/one_batch_$(date +%Y%m%d_%H%M%S); mkdir -p "$B"; d=$B/$name; mkdir "$d" || exit 1
( cd "$d" && "$@" > stdout.log 2>&1 ); rc=$?
lab=CLEAN; [ -n "${FAKE_CONTAM_ONCE:-}" ] && [ -f "$FAKE_CONTAM_ONCE" ] && { lab=CONTAMINATED; rm -f "$FAKE_CONTAM_ONCE"; }
echo "$name bin=$(sha256sum "$1" | cut -c1-16) gpu=${G:-0} node=$node rc=$rc pid=1 wall=0s $lab samples=1/1 active=[]" | tee "$d/RUN"
EOF
cat > "$T/h100fake" <<'EOF'
#!/bin/bash
echo "[rev17w] SRC_SHA=fake args: $*"
seed= pe=0 st=0 ts=0
while [ $# -gt 0 ]; do case "$1" in
  --chain-seed) seed=$2; shift ;; --flag-poll-every) pe=$2; shift ;; --stressor-stamp-every) st=$2; shift ;; --ts-atomics-off) ts=1 ;;
esac; shift; done
if [ -n "$seed" ]; then
  drop=0; if [ "$seed" = 2 ] && [ -n "${FAKE_DROP_SEED2:-}" ] && [ -f "$FAKE_DROP_SEED2" ]; then
    n=$(cat "$FAKE_DROP_SEED2"); [ "$n" -gt 0 ] && { drop=1; echo $((n - 1)) > "$FAKE_DROP_SEED2"; }; fi
  [ "$drop" = 1 ] || echo "chain_seed: victim=$seed stressor=default"
fi
if [ "$pe$st$ts" != 000 ]; then
  echo "stressor_variant: k_stressor_x  stamp_every=$st  flag_poll_every=$pe  ts_atomics_off=$ts  flag_offset=0"
  [ "$ts" = 1 ] && echo "ts_atomics: per_thread_store"
fi
mkdir -p out; printf 'chain-%s' "${seed:-default}" > out/victim_path.u32
echo "label,stressor_mb,hop,lat_cyc_raw" > out/evict_curve.csv
EOF
chmod +x "$FB"/* "$T/w50run2.sh" "$T/h100fake"
export PATH="$FB:$PATH" W=$T/w50 RUNNER=$T/w50run2.sh GATE_SECS=1 WAIT_STEP=1 WAIT_MAX=1
mkdir -p "$W"
h() { printf 'chain-%s' "$1" | sha256sum | cut -c1-8; }
export AUTORUN2_EXPECT="def=$(h default),1=$(h 1),2=$(h 2),3=$(h 3)"
BH=$(sha256sum "$T/h100fake" | cut -c1-16)
ARGS=$HERE/argsets_w1.txt
echo "bash $BASH_VERSION; temp $T"

echo "== A: 14 runs over the 7 sets of argsets_w1.txt, one seed2 run without its chain_seed line"
echo 1 > "$T/drop"
A=$(FAKE_DROP_SEED2=$T/drop bash "$AR" --tag w1gpu01 --bin "$T/h100fake" --binhash "$BH" --argsets "$ARGS" --runs 14 --gpu 7 --shuffle-seed 5 2> "$T/A.err" | tail -1)
R=$A/runs.txt
check "batch completed (exit 0, batch dir $A)" '[ -n "$A" ] && [ -f "$R" ]'
check "batch dir named \${TAG}_g7_*" 'case "$(basename "$A")" in w1gpu01_g7_*) true ;; *) false ;; esac'
check "14 runs in runs.txt" '[ "$(tail -n +2 "$R" | wc -l)" = 14 ]'
check "each of the 7 sets exactly twice" '[ "$(tail -n +2 "$R" | cut -f2 | sort | uniq -c | awk "\$1 == 2" | wc -l)" = 7 ]'
check "exactly one INVALID, a seed2 run missing its chain_seed line" '[ "$(tail -n +2 "$R" | awk -F"\t" "\$9 == \"INVALID\"" | wc -l)" = 1 ] && tail -n +2 "$R" | awk -F"\t" "\$9 == \"INVALID\"" | grep -q "seed2.*missing .chain_seed: victim=2"'
check "13 VERIFIED" '[ "$(tail -n +2 "$R" | awk -F"\t" "\$9 == \"VERIFIED\"" | wc -l)" = 13 ]'
check "runs.txt lists exactly the launched run dirs" 'diff <(tail -n +2 "$R" | cut -f1 | sort) <(find "$W" -mindepth 2 -maxdepth 2 -type d -path "$W/one_batch_*" | sort) > /dev/null'
check "empty-CONTAM path completed (0 contaminated attempts logged)" 'grep -q "contaminated attempts: 0" "$A/batch.log"'
check "UUID and NUMA node logged at start" 'grep -q "GPU 7  UUID GPU-fake-7  NUMA node 1" "$A/batch.log"'
check "per-cycle shuffle logged" '[ "$(grep -c "order:" "$A/batch.log")" = 2 ]'
check "nothing written to \$W directly except batch and one_batch dirs" '[ -z "$(find "$W" -maxdepth 1 -type f)" ]'

echo "== B: TAG without the hostname"
bash "$AR" --tag w1other --bin "$T/h100fake" --binhash "$BH" --argsets "$ARGS" --runs 1 --gpu 7 > "$T/B.out" 2>&1; rc=$?
check "refused (exit $rc)" '[ "$rc" != 0 ] && grep -q "does not contain this host" "$T/B.out"'

echo "== C: one CONTAMINATED run is re-run"
printf 'def|--stop-flag-device\n' > "$T/one.txt"; touch "$T/contam"
C=$(FAKE_CONTAM_ONCE=$T/contam bash "$AR" --tag c1gpu01 --bin "$T/h100fake" --binhash "$BH" --argsets "$T/one.txt" --runs 1 --gpu 7 2> /dev/null | tail -1)
check "two attempts: CONTAMINATED then VERIFIED (_r2)" '[ "$(tail -n +2 "$C/runs.txt" | cut -f9 | tr "\n" " ")" = "CONTAMINATED VERIFIED " ] && tail -1 "$C/runs.txt" | cut -f1 | grep -q "_r2$"'

echo "== D: two INVALID in a row stop the batch"
printf 'seed2|--stop-flag-device --chain-seed 2\n' > "$T/s2.txt"; echo 5 > "$T/drop"
D=$(FAKE_DROP_SEED2=$T/drop bash "$AR" --tag d1gpu01 --bin "$T/h100fake" --binhash "$BH" --argsets "$T/s2.txt" --runs 5 --gpu 7 2> /dev/null | tail -1)
check "stopped after 2 runs" '[ "$(tail -n +2 "$D/runs.txt" | wc -l)" = 2 ] && grep -q "STOP: 2 INVALID runs in a row" "$D/batch.log"'

echo "== result: $fails failed"; [ "$fails" = 0 ] && rm -rf "$T"
exit "$fails"
