#!/bin/bash
# run_gated.sh CELLS PREREG_ID NODE   (login node, run inside a deploy dir made by tools/deploy.sh)
#   One registered batch with every existing gate wired: preflight here, one PBS job (run_gated.pbs) on NODE, the registered
#   scorer at job end, MANIFEST.txt per batch. Plumbing only (DR50): it chains existing pieces and changes no gate's decision.
# run_gated.sh --selftest   : dry run, no GPU, no PBS; planted failures (see selftest()). Log: stdout.
# Preflight (each failure stops with "PREFLIGHT FAIL <step>: <why>", exit 2, and a FAILED line in the MANIFEST):
#   P0 short node name; P1 deploy dir: COMMIT, pairs2_<C>.tgz, x_<C>/;  P3 prereg id in the registry (gives scorer + SUMS);
#   P4 scorer: deployed copy identical to the archived one, its sha256 listed in the archived SHA256SUMS, sha256sum -c passes;
#   P6 no job of ours queued/running on NODE (two of our jobs would contend on one node).
# Non-blocking log lines only (DR75, 2026-11-29: provenance-by-timing is no longer a goal; the cluster has no git):
#   commit/archive name (WARN if another pairs2_*.tgz sits in the deploy dir), prereg present in the archive, cells file
#   identical to an archived one. Measurement gates (GPU pick, tenant labels, SASS, selftests, NVML, smoke) live in
#   run_gated.pbs / run_pairs.sh and are unchanged.
# Env (tests/site): GATED_REGISTRY, GATED_QSTAT, GATED_QSUB, GATED_WALLTIME (00:35:00), GATED_SELECT
#   (select=1:ncpus=4:ngpus=1:mem=16gb), plus everything run_gated.pbs reads (passed with qsub -v).
set -u -o pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)

pf_fail() { echo "FAILED PREFLIGHT $1: $2" >> "$M"; echo "PREFLIGHT FAIL $1: $2" >&2; exit 2; }
pf_ok() { echo "PREFLIGHT $1 OK $2" >> "$M"; }

preflight_and_submit() {
    local CELLS=$1 PID=$2 NODE=$3 BASE C X TGZ CID line PREREG SCORER SUMS sc ss hs cf jobs
    BASE=$(pwd -P); G=$(mktemp -d "$BASE/gated_$(date +%Y%m%d_%H%M%S)_XXXX") || { echo "cannot make a gated_* dir in $BASE" >&2; exit 2; }
    M="$G/MANIFEST.txt"
    { echo "MANIFEST run_gated  cells=$CELLS prereg=$PID"; echo "created $(date -u +%FT%TZ) by run_gated.sh sha256 $(sha256sum "$HERE/run_gated.sh" | cut -c1-16)"; } > "$M"
    # P0 node name (Veer, 25 Nov): only a short node name gpuNN is accepted; it is the only host identifier written to files
    case "$NODE" in gpu[0-9][0-9]) pf_ok P0 "node=$NODE" ;; *) pf_fail P0 "node must be a short node name gpuNN (got a different form)" ;; esac
    # P1
    C=$(cat "$BASE/COMMIT" 2>/dev/null) || C=""; [ -n "$C" ] || pf_fail P1 "no COMMIT file in $BASE"
    TGZ="$BASE/pairs2_$C.tgz"; X="$BASE/x_$C"
    [ -s "$TGZ" ] || pf_fail P1 "missing $TGZ"; [ -d "$X" ] || pf_fail P1 "missing $X (run tools/deploy.sh first)"
    pf_ok P1 "commit=$C"
    # commit/archive: log only (P2 removed, DR75)
    local other; other=$(cd "$BASE" && ls pairs2_*.tgz 2>/dev/null | grep -vx "pairs2_$C.tgz" | tr '\n' ' ')
    echo "commit $C archive=pairs2_$C.tgz (from deploy's COMMIT/READY)" >> "$M"
    [ -n "$other" ] && echo "WARN archive: other archives in the deploy dir disagree with COMMIT $C: $other" >> "$M"
    # P3
    line=$(awk -F'\t' -v id="$PID" '$1 == id' "${GATED_REGISTRY:-$HERE/gated_registry.tsv}")
    [ -n "$line" ] || pf_fail P3 "prereg id $PID not in the registry"
    PREREG=$(echo "$line" | cut -f2); SCORER=$(echo "$line" | cut -f3); SUMS=$(echo "$line" | cut -f4)
    pf_ok P3 "id=$PID scorer=$SCORER"
    if [ -s "$X/$PREREG" ]; then echo "prereg_sha256 $(sha256sum "$X/$PREREG" | cut -c1-64) $PREREG" >> "$M"
    else echo "WARN prereg: $PREREG not in the archive (log only, DR75)" >> "$M"; fi
    # P4
    sc="$BASE/$(basename "$SCORER")"
    [ -s "$sc" ] || pf_fail P4 "deployed scorer $sc missing"
    cmp -s "$sc" "$X/$SCORER" || pf_fail P4 "deployed scorer differs from the archived $SCORER"
    ss=$(sha256sum "$sc" | cut -c1-64)
    awk -v h="$ss" -v b="$(basename "$SCORER")" '{ n = $2; sub(/^\*/, "", n); k = split(n, p, "/") } $1 == h && p[k] == b { f = 1 } END { exit !f }' \
        "$X/$SUMS" || pf_fail P4 "scorer sha256 $ss not in $SUMS"
    ( cd "$X/$(dirname "$SUMS")" && sha256sum -c --quiet "$(basename "$SUMS")" ) > "$G/sums_check.out" 2>&1 \
        || ( cd "$X" && sha256sum -c --quiet "$SUMS" ) > "$G/sums_check.out" 2>&1 || pf_fail P4 "sha256sum -c $SUMS failed"
    pf_ok P4 "scorer=$SCORER sha256=$ss"; echo "scorer_sha256 $ss" >> "$M"
    # cells: must exist (the job needs it); archive identity is log only (P5 removed, DR75)
    [ -s "$BASE/$CELLS" ] || pf_fail CELLS "cells file $CELLS missing in $BASE"
    cf=$(find "$X" -type f -name "$(basename "$CELLS")" | while read -r f; do cmp -s "$f" "$BASE/$CELLS" && echo "$f"; done | head -1)
    if [ -n "$cf" ]; then echo "cells ${cf#$X/} sha256=$(sha256sum "$BASE/$CELLS" | cut -c1-16)" >> "$M"
    else echo "WARN cells: $CELLS not identical to any archived file sha256=$(sha256sum "$BASE/$CELLS" | cut -c1-16) (log only, DR75)" >> "$M"; fi
    # P6
    jobs=$("${GATED_QSTAT:-qstat}" -u "${USER:-$(id -un)}" -n -1 2>"$G/qstat.err"); [ $? = 0 ] || pf_fail P6 "qstat failed (see $G/qstat.err)"
    echo "$jobs" | awk -v n="$NODE" 'NR > 0 && $0 ~ ("(^|[ /+])" n "([/ ]|$)") && $0 ~ / [QRHE] /' | grep -q . \
        && pf_fail P6 "a job of ours is queued or running on $NODE"
    pf_ok P6 "no job of ours on $NODE"
    # submit exactly one job
    local JID
    JID=$("${GATED_QSUB:-qsub}" -l "${GATED_SELECT:-select=1:ncpus=4:ngpus=1:mem=16gb}:host=$NODE" -l "walltime=${GATED_WALLTIME:-00:35:00}" \
        -v "GATED_DIR=$G,GATED_CELLS=$CELLS,GATED_PREREG=$PID,GATED_NODE=$NODE,GATED_SCORER=$(basename "$SCORER"),GATED_CYCLES=${GATED_CYCLES:-8},GATED_BUDGET_S=${GATED_BUDGET_S:-1200},GATED_PIN_GPU=${GATED_PIN_GPU:-},GATED_PREFLIGHT=${GATED_PREFLIGHT:-},GATED_PF_UNFIT_CONTINUE=${GATED_PF_UNFIT_CONTINUE:-}" "$HERE/run_gated.pbs" 2> "$G/qsub.err")
    [ $? = 0 ] && [ -n "$JID" ] || pf_fail SUBMIT "qsub failed (see $G/qsub.err)"
    JID=${JID%%.*}   # job number only (the server suffix is a cluster host name)
    echo "SUBMITTED job=$JID node=$NODE" >> "$M"; echo "SUBMITTED $JID  manifest $M"
}

# ---------------------------------------------------------------- dry-run self-test (no GPU, no PBS) ------------
selftest() {
    local T fails=() pass=0 REALHOST
    REALHOST=$(hostname -s)   # the real name, read before the stub hostname shadows it; must appear in no output file
    T=$(mktemp -d "${TMPDIR:-/tmp}/gated_st.XXXXXX")
    mkrepo() {   # build a mini committed repo + deploy dir like tools/deploy.sh makes; echo the deploy dir
        local R=$T/repo_$1 B=$T/dep_$1 C
        mkdir -p "$R/docs/prereg" "$R/analysis/t" "$R/src/pairs" "$B"
        echo "TEST prereg" > "$R/docs/prereg/T_2026.md"   # no .ots: OpenTimestamps dropped (DR74)
        printf '#!/usr/bin/env python3\nimport sys,os\nif sys.argv[1:]==["--selftest"]: sys.exit(0)\nprint("VERDICT TEST_PASS batch", os.path.basename(sys.argv[1]))\nsys.exit(int(os.environ.get("ST_SCORER_RC","0")))\n' > "$R/analysis/t/t_score.py"
        echo "CELL c1 --mode pilot --hp copy16 --be none" > "$R/src/pairs/t_cells.md"
        (cd "$R" && sha256sum analysis/t/t_score.py > analysis/t/SHA256SUMS)
        (cd "$R" && git init -q && git add -A && git -c user.email=st@x -c user.name=st commit -qm st) || return 1
        C=$(git -C "$R" rev-parse --short=7 HEAD)
        git -C "$R" archive -o "$B/pairs2_$C.tgz" HEAD || return 1
        mkdir -p "$B/x_$C" && tar -xzf "$B/pairs2_$C.tgz" -C "$B/x_$C"
        cp "$R/analysis/t/t_score.py" "$R/src/pairs/t_cells.md" "$B/"; echo "$C" > "$B/COMMIT"
        for f in run_gated.pbs check_paths.sh preflight_d1_cells.md; do cp "$HERE/$f" "$B/"; done
        cp "$( [ -f "$HERE/d1_busy.py" ] && echo "$HERE/d1_busy.py" || echo "$HERE/../../analysis/diag/d1_busy.py")" "$B/"
        printf 'T\tdocs/prereg/T_2026.md\tanalysis/t/t_score.py\tanalysis/t/SHA256SUMS\n' > "$T/registry_$1.tsv"
        echo "$B"
    }
    # stubs
    mkdir -p "$T/bin"
    cat > "$T/bin/qstat" <<'EOF'
#!/bin/bash
[ -n "${ST_OWNJOB:-}" ] && echo "123.pbs  me  gpu  gated  4242  1  4  16gb 00:35 R 00:01   $ST_OWNJOB/0*4"
exit 0
EOF
    cat > "$T/bin/qsub" <<'EOF'
#!/bin/bash
# runs the job script synchronously with the -v variables, as PBS would on the node; prints a job id
v=""; while [ $# -gt 1 ]; do case "$1" in -v) v=$2; shift 2 ;; -l) shift 2 ;; *) shift ;; esac; done
env $(echo "$v" | tr ',' ' ') PBS_JOBID=st.1 PBS_O_WORKDIR="$PWD" bash "$1" > "$PWD/job_stdout.txt" 2>&1; echo $? > "$PWD/job_rc.txt"
echo st.1
EOF
    cat > "$T/bin/nvidia-smi" <<'EOF'
#!/bin/bash
case "$*" in *power.limit*) [ "${ST_NVSMI_HANG:-0}" = 1 ] && exec sleep 3600; echo "0, 700.00 W, 700.00 W"; exit 0 ;; esac   # job-start power-limit line
case "$*" in *index,uuid*) printf '0, GPU-aaaaaaaa-0000\n1, GPU-deadbeef-0000-1111\n2, GPU-cccccccc-0000\n'; exit 0 ;; esac   # visible GPUs
[ "${ST_SIDECAR_EMPTY:-0}" = 1 ] && exit 0
echo "timestamp, uuid, power.draw [W], clocks.sm [MHz], clocks_throttle_reasons.active"
while true; do echo "2026/11/25 00:00:00.000, GPU-deadbeef-0000, 70 W, 1980 MHz, 0x0"; sleep 0.1; done
EOF
    cat > "$T/bin/fake_runner.sh" <<'EOF'
#!/bin/bash
# stands in for run_pairs.sh --plan pilot: writes a batch dir like the runner does (ST_* plant failures)
tag=""; while [ $# -gt 0 ]; do case "$1" in --tag) tag=$2; shift 2 ;; *) shift ;; esac; done
if [ "$(basename "${PAIRS_README:-}")" = preflight_d1_cells.md ]; then   # D1 preflight run: one process, 3 co blocks
  b=$PAIRS_RUNS_ROOT/${tag}_g1_x; mkdir -p "$b/0001_pf"; echo "$b" >> "$PAIRS_BATCH_FILE"
  [ "${ST_PF_NOOUT:-0}" = 1 ] && { echo "runner started" > "$b/runner.log"; exit 0; }
  echo "picked gpu 1 GPU-deadbeef-0000-1111 pin=${PAIRS_PIN_GPU:-none}" > "$b/runner.log"
  printf 'cell,subdir,label,status\nPF_p_gu1,0001_pf,CLEAN,OK\n' > "$b/index.csv"
  bad=0; [ "${PAIRS_D1_STALL_US:-0}" -gt 0 ] 2>/dev/null && [ "${ST_PF_PLANT_DEAD:-0}" != 1 ] && bad=1; [ "${ST_PF_UNFIT:-0}" = 1 ] && bad=1
  if [ $bad = 1 ]; then printf 'block,phase,be_busy_frac\n1,co,0.0000\n2,co,0.3100\n3,co,0.9200\n' > "$b/0001_pf/results.csv"
    printf 'FAIL GEMM_LIVENESS block=1 be_busy_frac=0.0000\nFAIL GEMM_LIVENESS block=2 be_busy_frac=0.3100\n' > "$b/0001_pf/asserts.txt"
  else printf 'block,phase,be_busy_frac\n1,co,0.9300\n2,co,0.9100\n3,co,0.9200\n' > "$b/0001_pf/results.csv"
    printf 'PASS GEMM_LIVENESS block=1\n' > "$b/0001_pf/asserts.txt"; fi
  echo "DONE reason=CYCLES_MAX" > "$b/DONE.txt"; exit 0
fi
[ -n "${ST_WANT_PIN:-}" ] && [ "${PAIRS_PIN_GPU:-}" != "$ST_WANT_PIN" ] && exit 9   # the batch must run on the preflight's GPU
b=$PAIRS_RUNS_ROOT/${tag}_g1_$(date +%Y%m%d_%H%M%S); mkdir -p "$b/0001_c1_c1_a1"
[ "${ST_NO_BATCHFILE:-0}" = 1 ] || echo "$b" >> "$PAIRS_BATCH_FILE"
[ "${ST_DUP_BATCHFILE:-0}" = 1 ] && echo "$b" >> "$PAIRS_BATCH_FILE"
if [ "${ST_DECOY_NEWER:-0}" = 1 ]; then   # an older batch whose mtime is newer (login-node write, clock skew): must not be picked
  d=$PAIRS_RUNS_ROOT/${tag}_g9_decoy; mkdir -p "$d"; echo "picked gpu 9 GPU-deadbeef-9999" > "$d/runner.log"; echo "DONE reason=CYCLES_MAX" > "$d/DONE.txt"
  cp "$0" "$d/index.csv" 2>/dev/null; touch -d "+1 hour" "$d"; fi
[ "${ST_NO_PICK:-0}" = 1 ] || echo "picked gpu 1 GPU-deadbeef-0000-1111" > "$b/runner.log"
[ "${ST_NO_PICK:-0}" = 1 ] && echo "runner started" > "$b/runner.log"
[ "${ST_NO_WATCH:-0}" = 1 ] || echo "WATCH 1 sample" > "$b/gpuwatch.txt"   # the runner's real name (run_pairs.sh l.1079)
L2=TENANT_IDLE; [ "${ST_BAD_LABEL:-0}" = 1 ] && L2=FOO
if [ "${ST_EMPTY_INDEX:-0}" = 1 ]; then : > "$b/index.csv"; else
  printf 'cell,cycle,proc,start,label,dur,uuid,status,rc,note\nc1,1,1,0,CLEAN,1,GPU-deadbeef,OK,0,\nc1,2,2,0,%s,1,GPU-deadbeef,OK,0,\n' "$L2" > "$b/index.csv"; fi
[ "${ST_RUNNER_SETS_EMPTY:-0}" = 1 ] && export PAIRS_D1_STALL_US=""   # a launch that hands processes the variable set to ""
# as pairs.cu (meta d1_stall): set=true whenever the variable EXISTS in the process env, whatever its value (empty included)
ds='{"set":false}'; [ -n "${PAIRS_D1_STALL_US+x}" ] && ds='{"set":true,"us":'"$(( ${PAIRS_D1_STALL_US:-0} + 0 ))"'}'
[ "${ST_STALL_META:-0}" = 1 ] && ds='{"set":true,"us":2000}'   # a real cell with the stall env set
if [ "${ST_META_NO_STALL:-0}" = 1 ]; then printf '{\n  "warmup": {"settled":true}\n}\n' > "$b/0001_c1_c1_a1/meta.json"   # field missing
else printf '{\n  "warmup": {"settled":true},\n  "d1_stall": %s,\n  "asserts_fail": 0\n}\n' "$ds" > "$b/0001_c1_c1_a1/meta.json"; fi   # pairs.cu write_meta format
[ -n "${ST_PICK_IDX:-}" ] && echo "picked gpu $ST_PICK_IDX GPU-deadbeef-0000-111$ST_PICK_IDX" > "$b/runner.log"
if [ "${ST_DONE_EMPTY:-0}" = 1 ]; then echo "DONE" > "$b/DONE.txt"; else echo "DONE reason=${ST_DONE:-CYCLES_MAX}" > "$b/DONE.txt"; fi
exit "${ST_RUNNER_RC:-0}"
EOF
    cat > "$T/bin/fake_bin.sh" <<'EOF'
#!/bin/bash
exit 0
EOF
    cat > "$T/bin/hostname" <<'EOF'
#!/bin/bash
echo "${ST_HOST:-gpu01}"
EOF
    cat > "$T/bin/sass_diff_stub.sh" <<'EOF'
#!/bin/bash
# stands in for sass_diff.sh; ST_SASS_NOIDENT=1: rc 0 but no "identical" line
[ "${ST_SASS_NOIDENT:-0}" = 1 ] && { echo "sass_diff: new function _Z21k_concurrent_hops_dep (stub)"; exit 0; }
echo "SASS k_concurrent_hops_dep: identical (42 lines) (stub)"; exit 0
EOF
    cat > "$T/bin/cuobjdump_stub" <<'EOF'
#!/bin/bash
# stands in for cuobjdump -sass BIN; ST_SASS_EMPTY=1: rc 0, empty dump
[ "${ST_SASS_EMPTY:-0}" = 1 ] && exit 0
printf '\tFunction : k_stub\n        /*0000*/  MOV R1, c[0x0][0x28] ;\n'; exit 0
EOF
    chmod +x "$T/bin/"*
    # scenario NAME EXPECT [VAR=val...]; EXPECT = 'pf:<step>' or a job rc, optionally '~ERE' that must match the preflight
    # output (pf) or the MANIFEST (job), so each scenario shows that the planted gate, not another one, fired
    scen() {
        local name=$1 want=$2 B out rc got pat="" w; shift 2
        case "$want" in *~*) pat=${want#*~}; w=${want%%~*} ;; *) w=$want ;; esac
        B=$(mkrepo "$name") || { fails+=("$name: could not build the test repo"); return; }
        out=$(cd "$B" && env "$@" PATH="$T/bin:$PATH" GATED_REGISTRY="$T/registry_$name.tsv" GATED_FAKE=1 \
              GATED_FAKE_BIN="$T/bin/fake_bin.sh" GATED_RUNNER="$T/bin/fake_runner.sh" GATED_SASS_STUB=1 GATED_QSTAT="$T/bin/qstat" \
              GATED_QSUB="$T/bin/qsub" GATED_NVSMI="$T/bin/nvidia-smi" GATED_NVSMI_TO=3 GATED_BUDGET_S=5 \
              GATED_SASS_DIFF="$T/bin/sass_diff_stub.sh" GATED_CUOBJDUMP="$T/bin/cuobjdump_stub" \
              bash "$HERE/run_gated.sh" t_cells.md T gpu01 2>&1); rc=$?
        case "$w" in
            pf:*) if [ $rc = 2 ] && echo "$out" | grep -q "PREFLIGHT FAIL ${w#pf:}" && { [ -z "$pat" ] || echo "$out" | grep -qE "$pat"; }
                  then got=ok; else got="rc=$rc out=$(echo "$out" | tail -1)"; fi ;;
            *) local jr; jr=$(cat "$B/job_rc.txt" 2>/dev/null || echo none)
               if [ "$jr" = "$w" ] && { [ -z "$pat" ] || grep -qE "$pat" "$B"/gated_*/MANIFEST.txt; }; then got=ok
               else got="job rc=$jr want $want; $(grep -h 'FAILED\|STOPPED' "$B"/gated_*/MANIFEST.txt | head -2 | tr '\n' ' ')"; fi ;;
        esac
        # identifiers: no full GPU UUID in power.csv and no pid line in the MANIFEST, on every scenario that ran the job
        if [ "$got" = ok ] && [ -z "${GATED_ST_NOCUT:-}" ] && ! echo "$@" | grep -q GATED_ST_NOCUT; then
            grep -qE 'GPU-[0-9a-fA-F]{8}-' "$B"/gated_*/power.csv 2>/dev/null && got="full GPU UUID in power.csv"
            grep -qiE '\bpid\b' "$B"/gated_*/MANIFEST.txt 2>/dev/null && got="pid in MANIFEST"
            grep -rqiF "$REALHOST" "$B"/gated_* "$B"/runs 2>/dev/null && got="machine hostname written to an output file"
        fi
        if [ "$got" = ok ]; then pass=$((pass + 1)); echo "SELFTEST $name: OK ($(echo "$out" "$(cat "$B"/gated_*/MANIFEST.txt 2>/dev/null)" | grep -m1 -E 'PREFLIGHT FAIL|FAILED|STOPPED|RESULT' ))"
        else fails+=("$name: $got"); echo "SELFTEST $name: WRONG ($got)"; fi
        [ "$name" = happy ] && { echo "---- happy-path MANIFEST ----"; cat "$B"/gated_*/MANIFEST.txt; echo "----"; }
    }
    scen happy '0~^sass_sha256 [0-9a-f]{64}$'
    scen own_job_on_node pf:P6 ST_OWNJOB=gpu01
    scen node_name_not_short 'pf:P0~short node name' ST_NODE_OVERRIDE=node-long.example
    scen p1_incomplete_deploy 'pf:P1~missing .*x_' ST_P1_NOX=1
    scen archive_disagree_warns_only '0~^WARN archive: other archives' ST_BAD_COMMIT=1
    scen p3_id_not_in_registry 'pf:P3~not in the registry' ST_UNKNOWN_ID=1
    scen prereg_missing_warns_only '0~^WARN prereg' ST_NO_PREREG=1
    scen p4_scorer_differs_from_archive 'pf:P4~differs from the archived' ST_SCORER_DIFF=1
    scen scorer_not_in_sums 'pf:P4~not in' ST_TAMPER_SCORER=1
    scen cells_diff_warns_only '0~^WARN cells' ST_CELLS_DIFF=1
    scen wrong_host '1~^FAILED host is not the requested node gpu02 \(actual name not recorded\)' ST_NODE_OVERRIDE=gpu02
    scen sass_no_identical_line "1~^FAILED GATE_SKIPPED sass_diff: no 'identical' line" ST_SASS_NOIDENT=1
    scen sass_empty_hash '1~^FAILED GATE_SKIPPED sass_sha256: cuobjdump rc=0, dump 0B' ST_SASS_EMPTY=1
    scen empty_index '1~FAILED empty or missing output index.csv' ST_EMPTY_INDEX=1
    scen sidecar_empty '1~FAILED empty or missing output power.csv' ST_SIDECAR_EMPTY=1
    scen nvsmi_hang_fails_loud '1~FAILED NVSMI_TIMEOUT power_limit' ST_NVSMI_HANG=1
    scen uuid_not_cut '1~FAILED power.csv still holds full GPU UUIDs' GATED_ST_NOCUT=1
    scen gate_skipped_pick '1~GATE_SKIPPED gpu_pick' ST_NO_PICK=1
    scen watcher_missing '1~GATE_SKIPPED nvml_watcher' ST_NO_WATCH=1
    scen labels_invalid '1~GATE_SKIPPED labels' ST_BAD_LABEL=1
    scen done_reason_empty '1~FAILED DONE.txt has no reason' ST_DONE_EMPTY=1
    scen hidden_scorer_rc '1~FAILED step scorer rc=2' ST_SCORER_RC=2
    scen hidden_runner_rc '1~FAILED step run_pairs rc=4' ST_RUNNER_RC=4
    scen batch_file_missing '1~FAILED BATCH_UNKNOWN: batch_path.txt has 0 line' ST_NO_BATCHFILE=1
    scen batch_file_ambiguous '1~FAILED BATCH_UNKNOWN: batch_path.txt has 2 line' ST_DUP_BATCHFILE=1
    # D1 preflight gate (29 Nov): a cells file with a --be gateup cell runs the clean + planted-stall preflight first
    scen pf_not_applicable '0~^PREFLIGHT d1 not_applicable'
    scen pf_pass_pins_batch '0~^PREFLIGHT PASS gpu=deadbeef clean: procs=1 blocks=3 min=0.9100 median=0.9200 fail_liveness=0 \| plant tripped: fail_liveness=2' ST_D1CELL=1 ST_WANT_PIN=GPU-deadbeef-0000-1111
    scen pf_node_unfit '3~^PREFLIGHT NODE_UNFIT min=0.0000 median=0.3100 fail_liveness=2 gpu=deadbeef' ST_D1CELL=1 ST_PF_UNFIT=1
    scen pf_node_unfit_no_batch '3~^RESULT failed=0 stopped=NODE_UNFIT' ST_D1CELL=1 ST_PF_UNFIT=1 ST_RUNNER_RC=4
    scen pf_plant_not_tripped '1~^FAILED PREFLIGHT_PLANT_NOT_TRIPPED' ST_D1CELL=1 ST_PF_PLANT_DEAD=1
    scen pf_no_output '1~^FAILED PREFLIGHT_NO_OUTPUT clean' ST_D1CELL=1 ST_PF_NOOUT=1
    scen pf_diag_skipped '0~^PREFLIGHT d1 not_applicable' ST_D1CELL=1 GATED_PREFLIGHT=0
    scen pf_unfit_continue_diag_smoke '0~^PREFLIGHT NODE_UNFIT .*recorded, not gating' ST_D1CELL=1 ST_PF_UNFIT=1 GATED_PF_UNFIT_CONTINUE=1
    scen stall_set_in_real_cell_fails '1~^FAILED D1_STALL_SET_IN_REAL_RUN set=1' ST_STALL_META=1
    scen stall_unset_recorded '0~^d1_stall STALL meta=1 unset=1 set=0 not_recorded=0'   # meta.json in the real binary's '  "key": value' format
    # 54be32c: run_gated.pbs launched the batch with PAIRS_D1_STALL_US="" and pairs.cu counts an existing-but-empty variable as set.
    # The batch is now launched through 'env -u PAIRS_D1_STALL_US'; the fake runner records it as pairs.cu does.
    scen stall_exported_value_still_unset '0~^d1_stall STALL meta=1 unset=1 set=0' PAIRS_D1_STALL_US=5000
    scen stall_exported_empty_still_unset '0~^d1_stall STALL meta=1 unset=1 set=0' PAIRS_D1_STALL_US=
    scen stall_empty_in_launch_fails '1~^FAILED D1_STALL_SET_IN_REAL_RUN set=1 not_recorded=0 of 1' ST_RUNNER_SETS_EMPTY=1
    scen stall_not_recorded_fails '1~^FAILED D1_STALL_SET_IN_REAL_RUN set=0 not_recorded=1 of 1' ST_META_NO_STALL=1
    scen visible_gpus_recorded '0~^visible_gpus CUDA_VISIBLE_DEVICES=.* device_count=3 indices=\[0 1 2\]'
    scen visible_narrowed_by_cvd '0~device_count=1 indices=\[1\]' CUDA_VISIBLE_DEVICES=1
    scen pin_unavailable '1~^FAILED DIAG_PIN_UNAVAILABLE pin=7 visible=\[0 1 2\]' GATED_PIN_GPU=7
    scen pin_not_in_cvd '1~^FAILED DIAG_PIN_UNAVAILABLE pin=2 visible=\[1\]' GATED_PIN_GPU=2 CUDA_VISIBLE_DEVICES=1
    scen pin_ok '0~^pin_gpu 1 ' GATED_PIN_GPU=1
    scen pin_away_ok '0~^pin_gpu !2 ' GATED_PIN_GPU='!2'
    scen pin_mismatch_fails '1~^FAILED DIAG_PIN_MISMATCH batch ran on gpu 1, pin 2' GATED_PIN_GPU=2
    scen pin_away_mismatch_fails '1~^FAILED DIAG_PIN_MISMATCH batch ran on gpu 2, pin !2' GATED_PIN_GPU='!2' ST_PICK_IDX=2
    scen newer_decoy_not_picked '0~^batch gated_gpu01_g1_[0-9]{8}_[0-9]{6}$' ST_DECOY_NEWER=1
    # STOPPED overrides the scorer (Veer, 25 Nov): the stub scorer prints a PASS verdict; the job must still exit 3 and
    # the only verdict line must carry the STOPPED prefix
    scen global_stop_overrides_pass '3~^verdict STOPPED batch \(GLOBAL_STOP.*\): VERDICT TEST_PASS' ST_DONE="GLOBAL_STOP crash+assert 9/30 > 20%"
    scen global_stop_result '3~^RESULT failed=0 stopped=GLOBAL_STOP' ST_DONE="GLOBAL_STOP crash+assert 9/30 > 20%"
    # concurrent_jobs_share_deploy_dir: gpu01 and gpu02 jobs run at once in ONE deploy dir (as on the cluster); each
    # builds its own gpuwatch (slow stub gcc, 1 s) into its own gated_* dir. Both must finish clean with distinct bins.
    local Bc; Bc=$(mkrepo conc) || return 1
    mkdir -p "$T/cuda/include" && : > "$T/cuda/include/nvml.h"
    printf '#!/bin/bash\no=""; while [ $# -gt 0 ]; do [ "$1" = -o ] && o=$2; shift; done\nsleep 1; printf "#!/bin/bash\\necho gw\\n" > "$o" && chmod +x "$o"\n' > "$T/bin/gcc_stub"
    printf '#!/bin/bash\nprintf "\\tlibnvidia-ml.so.1 => /lib64/libnvidia-ml.so.1 (0x0)\\n"\n' > "$T/bin/ldd_stub"
    chmod +x "$T/bin/gcc_stub" "$T/bin/ldd_stub"
    local nd
    for nd in gpu01 gpu02; do
        ( cd "$Bc" && env ST_HOST=$nd PATH="$T/bin:$PATH" GATED_REGISTRY="$T/registry_conc.tsv" GATED_FAKE=1 \
              GATED_FAKE_BIN="$T/bin/fake_bin.sh" GATED_RUNNER="$T/bin/fake_runner.sh" GATED_SASS_STUB=1 GATED_QSTAT="$T/bin/qstat" \
              GATED_QSUB="$T/bin/qsub" GATED_NVSMI="$T/bin/nvidia-smi" GATED_NVSMI_TO=3 GATED_BUDGET_S=5 \
              GATED_SASS_DIFF="$T/bin/sass_diff_stub.sh" GATED_CUOBJDUMP="$T/bin/cuobjdump_stub" \
              GATED_GPUWATCH_STUB=1 GATED_GCC="$T/bin/gcc_stub" GATED_LDD="$T/bin/ldd_stub" GATED_CUDA_DIR="$T/cuda" \
              bash "$HERE/run_gated.sh" t_cells.md T $nd > "$T/conc_$nd.out" 2>&1 ) &
    done
    wait
    local cm cn=0 cok=0 cbins=""
    for cm in "$Bc"/gated_*/MANIFEST.txt; do
        [ -f "$cm" ] || continue; cn=$((cn + 1))
        grep -q '^RESULT failed=0 stopped=none' "$cm" && grep -q '^gpuwatch_build ok link=system_libnvidia-ml' "$cm" \
            && grep -q '^gpuwatch_ldd .*libnvidia-ml' "$cm" && cok=$((cok + 1))
        cbins="$cbins $(sed -n 's/^gpuwatch_build ok .* bin=//p' "$cm")"
    done
    local nb; nb=$(for x in $cbins; do [ -x "$x" ] && echo "$x"; done | sort -u | wc -l)
    if [ "$cn" = 2 ] && [ "$cok" = 2 ] && [ "$nb" = 2 ]; then pass=$((pass + 1)); echo "SELFTEST concurrent_jobs_share_deploy_dir: OK (2 jobs clean, 2 distinct per-job gpuwatch)"
    else fails+=("concurrent_jobs_share_deploy_dir: manifests=$cn clean=$cok distinct_bins=$nb"); echo "SELFTEST concurrent_jobs_share_deploy_dir: WRONG (manifests=$cn clean=$cok bins=$nb)"; fi
    echo "SELFTEST passed $pass, failed ${#fails[@]}"
    if [ ${#fails[@]} = 0 ]; then echo "SELFTEST PASS"; return 0; fi
    printf 'FAIL: %s\n' "${fails[@]}"; echo "SELFTEST FAIL"; return 1
}

if [ "${1:-}" = "--selftest" ]; then selftest; exit $?; fi
[ $# = 3 ] || { echo "usage: run_gated.sh CELLS PREREG_ID NODE | --selftest" >&2; exit 2; }
# test-only plants (consumed by the self-test scenarios; they act on the test deploy dir only)
if [ "${GATED_FAKE:-0}" = 1 ]; then
    C0=$(cat COMMIT); mkdir -p st_moved
    [ "${ST_TAMPER_SCORER:-0}" = 1 ] && { echo "# tampered" >> t_score.py; cp t_score.py "x_$C0/analysis/t/t_score.py"; }
    [ "${ST_BAD_COMMIT:-0}" = 1 ] && cp "pairs2_$C0.tgz" pairs2_0000000.tgz   # a stale archive beside the deployed one
    [ "${ST_P1_NOX:-0}" = 1 ] && mv "x_$C0" st_moved/
    [ "${ST_UNKNOWN_ID:-0}" = 1 ] && sed -i 's/^T\t/U\t/' "$GATED_REGISTRY"
    [ "${ST_NO_PREREG:-0}" = 1 ] && mv "x_$C0/docs/prereg/T_2026.md" st_moved/
    [ "${ST_SCORER_DIFF:-0}" = 1 ] && echo "# deployed copy edited" >> t_score.py
    [ "${ST_CELLS_DIFF:-0}" = 1 ] && echo "CELL c2 --mode pilot" >> t_cells.md
    [ "${ST_D1CELL:-0}" = 1 ] && echo "CELL d1 --mode pilot --hp copy64 --duty 100 --be gateup1" >> t_cells.md
    [ -n "${ST_NODE_OVERRIDE:-}" ] && set -- "$1" "$2" "$ST_NODE_OVERRIDE"
fi
preflight_and_submit "$1" "$2" "$3"
