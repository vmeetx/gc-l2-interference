#!/bin/bash
# autorun2.sh -- interleaved argument-set batches through w50run2.sh, with post-run verification.
# Written 2026-11-03 from the 3 Nov report's design (sec. 5). The cluster's autorun.sh (1187bdd8) is NOT in the
# repo: its pre-run gate, busy-wait, rescan, 2-fails-stop and CONTAMINATED re-run are re-implemented here from
# their description only. Compare with autorun.sh before treating the two as equivalent. Not run on a GPU yet;
# tested only against stubs (test_autorun2.sh).
#
# Usage: autorun2.sh --tag TAG --bin PATH --binhash HASH16 --argsets FILE --runs N [--gpu G | --census SECS] [--shuffle-seed K]
#   TAG must contain this host's short name. Batch dir: $W/${TAG}_g${G}_YYYYmmdd_HHMM (census, gate samples,
#   batch.log, runs.txt). Each argsets line is "tag|args"; '#' starts a comment; blank lines are skipped. Every run
#   gets: --victim-mb 20 --w50-only --w50-log --w50-repeat 1 --outdir out, plus its set's args.
#   Order: the sets are cycled, reshuffled every cycle with a logged seed. Run name ${TAG}_NNN_${settag}.
# Env (tuning and tests): W (~/w50), RUNNER ($W/w50run2.sh), GATE_SECS (10), WAIT_STEP (30), WAIT_MAX (1800),
#   AUTORUN2_EXPECT ("def=xxxxxxxx,1=...,2=...,3=..." overrides the expected victim_path prefixes).
set -u
W=${W:-$HOME/w50}
RUNNER=${RUNNER:-$W/w50run2.sh}
GATE_SECS=${GATE_SECS:-10}; WAIT_STEP=${WAIT_STEP:-30}; WAIT_MAX=${WAIT_MAX:-1800}
TAG= BIN= BINHASH= ARGSETS= RUNS= GPU= CENSUS= SEED=
die() { echo "autorun2: $*" >&2; exit 1; }
while [ $# -gt 0 ]; do
    case "$1" in
        --tag) TAG=$2; shift 2 ;;            --bin) BIN=$2; shift 2 ;;
        --binhash) BINHASH=$2; shift 2 ;;    --argsets) ARGSETS=$2; shift 2 ;;
        --runs) RUNS=$2; shift 2 ;;          --gpu) GPU=$2; shift 2 ;;
        --census) CENSUS=$2; shift 2 ;;      --shuffle-seed) SEED=$2; shift 2 ;;
        *) die "unknown argument $1" ;;
    esac
done
[ -n "$TAG" ] && [ -n "$BIN" ] && [ -n "$BINHASH" ] && [ -n "$ARGSETS" ] && [ -n "$RUNS" ] || die "missing a required argument (see header)"
[ -n "$GPU" ] && [ -n "$CENSUS" ] && die "give --gpu or --census, not both"
[ -z "$GPU" ] && [ -z "$CENSUS" ] && die "give --gpu G or --census SECS"
case "$RUNS" in ''|*[!0-9]*) die "--runs must be a positive integer" ;; esac
[ "$RUNS" -ge 1 ] || die "--runs must be >= 1"
HOST=$(hostname -s 2>/dev/null || hostname); HOST=${HOST%%.*}
case "$TAG" in *"$HOST"*) ;; *) die "TAG '$TAG' does not contain this host's name '$HOST'; refusing" ;; esac
[ -x "$BIN" ] || die "binary $BIN not executable"
[ "$(sha256sum "$BIN" | cut -c1-16)" = "$BINHASH" ] || die "binary $BIN sha256 $(sha256sum "$BIN" | cut -c1-16) != --binhash $BINHASH"
[ -f "$RUNNER" ] || die "runner $RUNNER not found"
[ -f "$ARGSETS" ] || die "argsets file $ARGSETS not found"
SEED=${SEED:-$(date +%s)}
COMMON=(--victim-mb 20 --w50-only --w50-log --w50-repeat 1 --outdir out)

# ── argument sets ─────────────────────────────────────────────────────────────────────────
STAGS=(); SARGS=()
while IFS= read -r line || [ -n "$line" ]; do
    line=${line%%#*}; line=$(echo "$line" | sed -E 's/^[[:space:]]+|[[:space:]]+$//g')
    [ -z "$line" ] && continue
    case "$line" in *"|"*) ;; *) die "argsets line without '|': $line" ;; esac
    t=${line%%|*}; a=${line#*|}
    echo "$t" | grep -qE '^[A-Za-z0-9_-]+$' || die "bad set tag '$t'"
    echo " $a " | grep -qE ' --chain-seed 0 | --w50-realloc | --victim-mb ' && die "set '$t': --chain-seed 0, --w50-realloc and --victim-mb are not allowed"
    STAGS+=("$t"); SARGS+=("$a")
done < "$ARGSETS"
L=${#STAGS[@]}; [ "$L" -ge 1 ] || die "no argument sets in $ARGSETS"

# expected victim_path prefixes (V = 20): default chain, and seeds 1-3 (predict_chain_hash.cpp / gate U0)
declare -A EXP=([def]=89ac2cae [1]=76d452bb [2]=53954bc0 [3]=1155cae5)
if [ -n "${AUTORUN2_EXPECT:-}" ]; then
    IFS=, read -r -a kv <<< "$AUTORUN2_EXPECT"
    for p in ${kv[@]+"${kv[@]}"}; do EXP[${p%%=*}]=${p#*=}; done
fi
argval() { echo " $2 " | sed -nE "s/.* $1 ([^ ]+) .*/\1/p"; }   # argval FLAG "args" -> value or empty
hasflag() { echo " $2 " | grep -q " $1 "; }

# ── GPU helpers ───────────────────────────────────────────────────────────────────────────
uuid_of() { nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr -d ' '; }
numa_of() {   # NUMA Affinity column of `nvidia-smi topo -m` for GPU $1 (tab-separated; ANSI codes stripped)
    nvidia-smi topo -m 2>/dev/null | awk -F'\t' -v g="GPU$1" '
        { gsub(/\033\[[0-9;]*m/, "") }
        !c && /NUMA Affinity/ { for (i = 1; i <= NF; i++) { f = $i; gsub(/^ +| +$/, "", f); if (f == "NUMA Affinity") c = i }; next }
        c { r = $1; gsub(/^ +| +$/, "", r); if (r == g) { v = $c; gsub(/^ +| +$/, "", v); print v; exit } }'
}
busy_secs() {   # busy_secs PMONFILE GPU -> seconds in which any process on that GPU had sm>0 or mem>0
    awk -v G="$2" '$1 !~ /^#/ && NF >= 7 && $3 == G && $4 != "-" && (($6 != "-" && $6+0 > 0) || ($7 != "-" && $7+0 > 0)) { t[$2] = 1 }
        END { n = 0; for (k in t) n++; print n }' "$1"
}
census() {   # census SECS OUTFILE -> prints the lowest-index GPU with no activity, or nothing
    local out=$2 g best=""
    timeout "$1" nvidia-smi pmon -s u -d 1 -o DT > "$out.pmon" 2>&1
    for g in $(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' '); do
        local b; b=$(busy_secs "$out.pmon" "$g"); echo "GPU $g: $b s busy of $1 s" >> "$out"
        [ -z "$best" ] && [ "$b" = 0 ] && best=$g
    done
    echo "$best"
}

# ── batch setup ───────────────────────────────────────────────────────────────────────────
TMPC=""
if [ -n "$CENSUS" ]; then
    TMPC=$(mktemp "${TMPDIR:-/tmp}/autorun2_census.XXXXXX")
    GPU=$(census "$CENSUS" "$TMPC"); [ -n "$GPU" ] || die "census: no idle GPU (see $TMPC)"
fi
case "$GPU" in ''|*[!0-9]*) die "GPU index '$GPU' is not numeric" ;; esac
B=$W/${TAG}_g${GPU}_$(date +%Y%m%d_%H%M)
mkdir -p "$B" || die "cannot create $B"
[ -n "$TMPC" ] && { mv "$TMPC" "$B/census.txt"; mv "$TMPC.pmon" "$B/census_pmon.log"; }
log() { echo "$(date +%T) $*" | tee -a "$B/batch.log"; }
NODE=$(numa_of "$GPU"); echo "$NODE" | grep -qE '^[0-9]+$' || die "NUMA Affinity for GPU $GPU is '$NODE' (not numeric)"
UUID=$(uuid_of "$GPU")
printf 'run_dir\tset\targs\tbin_hash\tgpu_uuid\tstart\tend\tlabel\tstatus\treason\n' > "$B/runs.txt"
log "batch $B  host=$HOST  bin=$BIN ($BINHASH)  runner=$RUNNER ($(sha256sum "$RUNNER" | cut -c1-8))  runs=$RUNS  sets=$L  shuffle_seed=$SEED"
log "ASSUMPTION: $RUNNER has w50run.sh's 'one NAME NODE CMD...' interface (w50run2.sh is not in the repo)"
log "GPU $GPU  UUID $UUID  NUMA node $NODE"
for k in $(seq 0 $((L - 1))); do log "set ${STAGS[$k]}: ${SARGS[$k]}"; done

# ── pre-run gate: idle sample, busy-wait, rescan (census mode only) ───────────────────────
gate() {   # returns 0 when $GPU is idle (possibly after waiting or switching), 1 otherwise
    local f="$B/gate_$1.pmon" waited=0 b
    while :; do
        timeout "$GATE_SECS" nvidia-smi pmon -i "$GPU" -s u -d 1 -o DT > "$f" 2>&1
        b=$(busy_secs "$f" "$GPU"); [ "$b" = 0 ] && return 0
        [ "$waited" -ge "$WAIT_MAX" ] && break
        log "gate $1: GPU $GPU busy ($b s of $GATE_SECS s); waiting ${WAIT_STEP}s"; sleep "$WAIT_STEP"; waited=$((waited + WAIT_STEP))
    done
    if [ -n "$CENSUS" ]; then
        local g; g=$(census "$CENSUS" "$B/rescan_$1.txt")
        if [ -n "$g" ]; then
            local n; n=$(numa_of "$g")
            echo "$n" | grep -qE '^[0-9]+$' || { log "rescan: GPU $g NUMA '$n' not numeric"; return 1; }
            GPU=$g; NODE=$n; UUID=$(uuid_of "$GPU"); log "rescan: switched to GPU $GPU  UUID $UUID  NUMA node $NODE"; return 0
        fi
    fi
    return 1
}

# ── post-run verification ─────────────────────────────────────────────────────────────────
verify() {   # verify RUNDIR "args" -> prints a reason on mismatch, nothing when VERIFIED
    local d=$1 a=$2 o=$1/stdout.log why=() s p t st exp got rb
    s=$(argval --chain-seed "$a")
    exp=${EXP[${s:-def}]-}
    got=$( [ -f "$d/out/victim_path.u32" ] && sha256sum "$d/out/victim_path.u32" | cut -c1-8 )
    [ -n "$exp" ] || why+=("no expected victim_path for seed '$s'")
    [ -n "$exp" ] && [ "$got" != "$exp" ] && why+=("victim_path ${got:-missing} != $exp")
    if [ -n "$s" ]; then grep -q "^chain_seed: victim=$s " "$o" || why+=("missing 'chain_seed: victim=$s' line")
    else grep -q '^chain_seed:' "$o" && why+=("unexpected chain_seed line"); fi
    p=$(argval --flag-poll-every "$a"); st=$(argval --stressor-stamp-every "$a"); t=0; hasflag --ts-atomics-off "$a" && t=1
    if [ -n "$p$st" ] || [ "$t" = 1 ]; then
        local v; v=$(grep -m1 '^stressor_variant:' "$o")
        echo "$v" | grep -q 'k_stressor_x' || why+=("missing 'stressor_variant: k_stressor_x' line")
        echo "$v" | grep -q "flag_poll_every=${p:-0} " || why+=("stressor_variant lacks flag_poll_every=${p:-0}")
        echo "$v" | grep -q "stamp_every=${st:-0} " || why+=("stressor_variant lacks stamp_every=${st:-0}")
        echo "$v" | grep -q "ts_atomics_off=$t " || why+=("stressor_variant lacks ts_atomics_off=$t")
        [ "$t" = 1 ] && ! grep -q '^ts_atomics: per_thread_store' "$o" && why+=("missing 'ts_atomics:' line")
    else
        grep -qE '^(stressor_variant:|ts_atomics:)' "$o" && why+=("unexpected stressor_variant/ts_atomics line")
    fi
    [ "$(sha256sum "$BIN" | cut -c1-16)" = "$BINHASH" ] || why+=("binary hash changed")
    rb=$(grep -o 'bin=[0-9a-f]*' "$d/RUN" 2>/dev/null | head -1 | cut -d= -f2)
    [ -z "$rb" ] || [ "$rb" = "$BINHASH" ] || why+=("RUN bin=$rb != $BINHASH")
    [ ${#why[@]} -gt 0 ] && { local IFS=';'; echo "${why[*]}"; }
    return 0
}

# ── main loop ─────────────────────────────────────────────────────────────────────────────
ORDER=(); gate_fails=0; invalid_run=0; CONTAM=(); i=0
while [ "$i" -lt "$RUNS" ]; do
    if [ $((i % L)) -eq 0 ]; then   # new cycle: reshuffle (Fisher-Yates on bash RANDOM, seeded per cycle)
        RANDOM=$((SEED + i / L)); ORDER=(); for k in $(seq 0 $((L - 1))); do ORDER+=("$k"); done
        for ((k = L - 1; k > 0; k--)); do j=$((RANDOM % (k + 1))); x=${ORDER[$k]}; ORDER[$k]=${ORDER[$j]}; ORDER[$j]=$x; done
        log "cycle $((i / L + 1)) order: $(for k in ${ORDER[@]+"${ORDER[@]}"}; do printf '%s ' "${STAGS[$k]}"; done)"
    fi
    k=${ORDER[$((i % L))]}; i=$((i + 1)); st=${STAGS[$k]}; sa=${SARGS[$k]}
    read -r -a extra <<< "$sa"
    attempt=1
    while :; do
        if ! gate "$i.$attempt"; then
            gate_fails=$((gate_fails + 1)); log "run $i: pre-run gate failed ($gate_fails in a row)"
            [ "$gate_fails" -ge 2 ] && { log "STOP: 2 consecutive gate failures"; break 2; }
            continue
        fi
        gate_fails=0
        name=${TAG}_$(printf %03d "$i")_${st}; [ "$attempt" -gt 1 ] && name=${name}_r$attempt
        marker="$B/.launch_$i.$attempt"; touch -d '1 second ago' "$marker" 2>/dev/null || touch "$marker"
        t0=$(date +%F_%T)
        log "run $i ($name) GPU $GPU: ${COMMON[*]} $sa"
        G=$GPU bash "$RUNNER" one "$name" "$NODE" "$BIN" "${COMMON[@]}" ${extra[@]+"${extra[@]}"} </dev/null >> "$B/runner.log" 2>&1
        t1=$(date +%F_%T)
        d=$(find "$W" -mindepth 2 -maxdepth 2 -type d -name "$name" -path "$W/one_batch_*" -newer "$marker" 2>/dev/null | sort | tail -1)
        label=$( [ -n "$d" ] && grep -oE 'CONTAMINATED(\+UNWATCHED)?|TENANT_IDLE(\+UNWATCHED)?|CLEAN(\+UNWATCHED)?' "$d/RUN" 2>/dev/null | head -1 )
        if [ -z "$d" ]; then status=INVALID; reason="no run directory found for $name"
        elif ! grep -q ' rc=0 ' "$d/RUN" 2>/dev/null; then status=INVALID; reason="nonzero rc: $(head -c 200 "$d/RUN" 2>/dev/null)"
        elif [ -z "$label" ]; then status=INVALID; reason="RUN has no contamination label"
        else reason=$(verify "$d" "$sa"); [ -z "$reason" ] && status=VERIFIED || status=INVALID; fi
        case "$label" in CONTAMINATED*) status=CONTAMINATED; CONTAM+=("$name") ;; esac
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${d:-NONE}" "$st" "${COMMON[*]} $sa" "$BINHASH" "$UUID" "$t0" "$t1" "${label:-NONE}" "$status" "${reason:-}" >> "$B/runs.txt"
        log "run $i ($name): $status ${label:-NONE} ${reason:-}"
        if [ "$status" = CONTAMINATED ] && [ "$attempt" -lt 3 ]; then attempt=$((attempt + 1)); continue; fi
        break
    done
    if [ "$status" = INVALID ]; then
        invalid_run=$((invalid_run + 1)); [ "$invalid_run" -ge 2 ] && { log "STOP: 2 INVALID runs in a row"; break; }
    else invalid_run=0; fi
done
log "done: $(($(wc -l < "$B/runs.txt") - 1)) attempts in runs.txt; contaminated attempts: ${#CONTAM[@]} ${CONTAM[@]+"${CONTAM[*]}"}"
log "summary: $(tail -n +2 "$B/runs.txt" | cut -f9 | sort | uniq -c | tr '\n' ' ')"
echo "$B"
