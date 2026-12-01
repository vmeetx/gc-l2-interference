#!/bin/bash
# REPO HEADER. Purpose: STEP E of the rev17w task -- batch runner for h100_verify_rev17w W50
# collection: UUID-based GPU selection, a numactl arm, a per-process pmon watchdog (round 6,
# F91), and a sha256 manifest. Run:
#   bash run_w50.sh <gpu_uuid> <n_runs> <repeats> <outroot> [near|far|none]
# Supersedes: run_w50.sh (round-4: --outdir conflict, F88; round-5: device-presence-only
# watchdog, replaced in round 6 because it could not tell an idle resident tenant from an
# active one, F91).
# Nothing here is hand-patched on the cluster -- every command is chained in this file.
set -euo pipefail

# rev17w round 6, STEP 5: standalone parser test mode, so the pmon-parsing fix can be run
# directly against real pmon.log files without going through a whole batch. Usage:
#   run_w50.sh --test-parser <pmon.log> <our_pid>
# Prints tenant_active_samples=N and own_active_samples=M; exits before touching GPU_UUID/etc.
if [ "${1:-}" == "--test-parser" ]; then
    LOG="${2:?usage: run_w50.sh --test-parser <pmon.log> <our_pid>}"
    OURPID="${3:?usage: run_w50.sh --test-parser <pmon.log> <our_pid>}"
    DATA_LINE='NF >= 7 && ($4 ~ /^[0-9]+$/ || $4 == "-")'
    tenant_active=$(awk -v me="$OURPID" '
        '"$DATA_LINE"' && $4 != "-" && $4 != me {
            sm=$6; mem=$7
            if ((sm ~ /^[0-9]+$/ && sm+0 > 0) || (mem ~ /^[0-9]+$/ && mem+0 > 0)) c++
        } END{print c+0}' "$LOG")
    own_active=$(awk -v me="$OURPID" '
        '"$DATA_LINE"' && $4 == me {
            sm=$6; mem=$7
            if ((sm ~ /^[0-9]+$/ && sm+0 > 0) || (mem ~ /^[0-9]+$/ && mem+0 > 0)) c++
        } END{print c+0}' "$LOG")
    # FIX (round 7): MPS detection, same substring test label_run uses.
    mps_seen=$(awk ''"$DATA_LINE"' && tolower($NF) ~ /mps/ { c++ } END{print c+0}' "$LOG")
    echo "tenant_active_samples=$tenant_active"
    echo "own_active_samples=$own_active"
    echo "mps_seen_samples=$mps_seen"
    if [ "$mps_seen" -gt 0 ]; then echo "label=MPS_ON"
    elif [ "$tenant_active" -gt 0 ]; then echo "label=CONTAMINATED"
    else echo "label=CLEAN_or_TENANT_IDLE (see tenant_active_samples)"
    fi
    exit 0
fi

GPU_UUID="${1:?usage: run_w50.sh <gpu_uuid> <n_runs> <repeats> <outroot> [near|far|none]}"
N_RUNS="${2:?usage: run_w50.sh <gpu_uuid> <n_runs> <repeats> <outroot> [near|far|none]}"
REPEATS="${3:?usage: run_w50.sh <gpu_uuid> <n_runs> <repeats> <outroot> [near|far|none]}"
OUTROOT="${4:?usage: run_w50.sh <gpu_uuid> <n_runs> <repeats> <outroot> [near|far|none]}"
NUMA_ARM="${5:-none}"
case "$NUMA_ARM" in near|far|none) ;; *) echo "NUMA arm must be near|far|none, got: $NUMA_ARM" >&2; exit 1;; esac

BIN="${W50_BIN:-./h100_verify_rev17w}"
WATCHDOG_MARGIN="${W50_WATCHDOG_MARGIN:-10}"        # seconds of pmon run before launch / after exit
WATCHDOG_DENSITY_MIN="${W50_WATCHDOG_DENSITY_MIN:-0.9}"  # min fraction of expected 1 Hz samples

[ -x "$BIN" ] || { echo "ABORT: $BIN not found or not executable (compile it first)" >&2; exit 1; }
mkdir -p "$OUTROOT"
MANIFEST="$OUTROOT/MANIFEST.tsv"
[ -f "$MANIFEST" ] || printf "run_dir\tfile\tsha256\n" > "$MANIFEST"

# FIX (round 5, item 3): select by UUID, not CUDA index -- nvidia-smi's own index order can
# differ from CUDA's (CUDA_DEVICE_ORDER defaults to FASTEST_FIRST, not PCI bus order), so an
# index chosen by reading nvidia-smi may not name the GPU CUDA_VISIBLE_DEVICES=<that index>
# would select. A UUID has no such ambiguity -- both tools resolve it to the same physical GPU.
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

# FIX (round 5, item 4): near/far derived from the live CPU Affinity / NUMA Affinity column of
# `nvidia-smi topo -m` for this GPU's row, never hard-coded. Preference order:
#   1. the "NUMA Affinity" column, if nvidia-smi's version prints one (gives the node id directly)
#   2. the "CPU Affinity" cpu-list column, mapped to a node via /sys/devices/system/node/node*/cpulist
# "far" is any other online node (lowest-numbered one that isn't "near"); "none" means no numactl.
derive_numa_nodes() {
    local uuid="$1"
    local idx
    idx=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null \
          | awk -F', *' -v u="$uuid" '$2==u{print $1}')
    if [ -z "$idx" ]; then
        echo "WARN: could not resolve UUID $uuid to a GPU index via nvidia-smi; numactl arm disabled" >&2
        echo "none none"; return
    fi
    local topo
    topo=$(nvidia-smi topo -m 2>/dev/null)
    local row
    row=$(echo "$topo" | awk -v g="GPU${idx}" '$1==g')
    local near=""
    # Try a "NUMA Affinity" style column: topo -m's header names vary by driver version, so
    # look for a bare small integer as the LAST whitespace-separated field on the GPU's row
    # first (recent nvidia-smi appends NUMA node there); fall back to the CPU-list column.
    near=$(echo "$row" | awk '{print $NF}')
    if ! [[ "$near" =~ ^[0-9]+$ ]]; then
        # CPU Affinity column (a cpu range like "0-31,64-95"): take its first CPU and map via sysfs.
        local cpurange first_cpu
        cpurange=$(echo "$row" | grep -oE '[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*' | head -1)
        first_cpu=$(echo "$cpurange" | cut -d, -f1 | cut -d- -f1)
        near=""
        if [ -n "$first_cpu" ]; then
            for nd in /sys/devices/system/node/node*/cpulist; do
                [ -f "$nd" ] || continue
                local node_num
                node_num=$(basename "$(dirname "$nd")" | sed 's/node//')
                if grep -qE "(^|,)$first_cpu(-|,|\$)" "$nd" 2>/dev/null; then near="$node_num"; break; fi
            done
        fi
    fi
    if [ -z "$near" ]; then
        echo "WARN: could not derive a NUMA node for GPU index $idx; numactl arm disabled" >&2
        echo "none none"; return
    fi
    local far=""
    for nd in /sys/devices/system/node/node*; do
        [ -d "$nd" ] || continue
        local n
        n=$(basename "$nd" | sed 's/node//')
        if [ "$n" != "$near" ]; then far="$n"; break; fi
    done
    [ -z "$far" ] && far="$near"   # single-NUMA-node machine: far degenerates to near
    echo "$near $far"
}

read -r NEAR_NODE FAR_NODE <<< "$(derive_numa_nodes "$GPU_UUID")"
case "$NUMA_ARM" in
    near) NUMACTL_PREFIX="numactl --cpunodebind=$NEAR_NODE --membind=$NEAR_NODE" ;;
    far)  NUMACTL_PREFIX="numactl --cpunodebind=$FAR_NODE --membind=$FAR_NODE" ;;
    none) NUMACTL_PREFIX="" ;;
esac
if [ "$NUMA_ARM" != "none" ] && ! command -v numactl >/dev/null 2>&1; then
    echo "ABORT: numactl requested ($NUMA_ARM) but numactl is not on PATH" >&2
    exit 1
fi

gpu_snapshot() {
    # Whole-device context (not the contamination check itself -- see watchdog below).
    local out="$1"
    nvidia-smi --query-gpu=utilization.gpu,memory.used,clocks.sm,temperature.gpu,power.draw \
        --format=csv,noheader --id="$GPU_UUID" 2>/dev/null > "$out" || true
}

# FIX (round 6, F91): per-process activity, not device-wide presence. A single long-running
# `nvidia-smi pmon -s u -d 1 -o DT` gives one row per (tick, process) with that process's own
# sm%/mem% utilization, which is what actually distinguishes "a foreign PID is resident but
# idle" (TENANT_IDLE -- not a problem) from "a foreign PID is resident AND active" (CONTAMINATED
# -- is a problem). The query-compute-apps presence check this replaces could not tell those
# apart; F91 showed that distinction is necessary on this node. One pmon process covers the
# whole window (launch-side sleep below, not a polling loop), measured on the cluster at
# ~0.97 samples/s for a single GPU.
start_pmon() {
    local log="$1"
    nvidia-smi pmon -i "$GPU_UUID" -s u -d 1 -o DT > "$log" 2>/dev/null &
    echo $!
}

# FIX (round 6, STEP 5): pmon re-prints its header mid-file periodically (every ~25 samples on
# this driver). The ORIGINAL guard (`!/^#/`) only catches a repeated header line if it actually
# starts with "#" -- a units/legend line that doesn't (observed on the cluster, F91) slips
# through and, having a non-numeric, non-"-" value in the pid column, used to risk being
# miscounted. DATA_LINE is the real fix: require column 4 (pid) to be either a digit string or
# "-", which is false for ANY header/legend text regardless of a leading "#". This is the ONLY
# line every pipeline below was changed to add; "-" in sm/mem already meant "no sample for this
# metric" in the original foreign_active test (the numeric regex `sm+0>0` is already false for
# "-"), so that half of the bug report was already correct and is unchanged here.
DATA_LINE='NF >= 7 && ($4 ~ /^[0-9]+$/ || $4 == "-")'

# FIX (round 7): under MPS, the nvidia-cuda-mps-server process is what pmon shows holding SM
# activity -- client processes' real work gets attributed to the SERVER's PID, not the client's
# own. This means pmon CANNOT distinguish "a real foreign tenant is active" from "MPS clients
# (possibly including nothing foreign at all) are doing normal, expected work" once MPS is
# running -- the attribution is structurally blind, not a bug to work around numerically.
# Detected by command name (last field), not by type column (driver-version-dependent): the
# literal substring "mps" in any data line's command identifies the MPS control/server process.
MPS_LINE='tolower($NF) ~ /mps/'

# Label a completed run from its pmon log against [t0, t1] (t0=launch, t1=exit; the log itself
# spans [t0-WATCHDOG_MARGIN, t1+WATCHDOG_MARGIN] by construction -- see the launch sequence).
# Column layout for `-o DT`: date time gpu pid type sm mem enc dec jpg ofa command.
# pid "-" = an idle tick with no process row, not foreign and not ours.
# Never aborts the batch on a grep/awk that finds nothing (item 6, still true here): every
# pipeline below either feeds `|| true` / is itself inside an `if`, or a bare awk whose own
# "no matching line" case is simply an empty variable, not a nonzero exit under pipefail
# (awk exits 0 when it reaches EOF normally, matched or not).
label_run() {
    local log="$1" our_pid="$2" t0="$3" t1="$4"
    if [ ! -s "$log" ]; then echo "UNWATCHED"; return; fi

    local mps_seen
    mps_seen=$(awk ''"$DATA_LINE"' && '"$MPS_LINE"' { c++ } END{print c+0}' "$log")

    local foreign_active foreign_any distinct_samples
    foreign_active=$(awk -v me="$our_pid" '
        '"$DATA_LINE"' && $4 != "-" && $4 != me {
            sm=$6; mem=$7
            if ((sm ~ /^[0-9]+$/ && sm+0 > 0) || (mem ~ /^[0-9]+$/ && mem+0 > 0)) c++
        } END{print c+0}' "$log")
    foreign_any=$(awk -v me="$our_pid" '
        '"$DATA_LINE"' && $4 != "-" && $4 != me { c++ } END{print c+0}' "$log")
    distinct_samples=$(awk ''"$DATA_LINE"' {print $1" "$2}' "$log" | sort -u | wc -l)

    local expected=$(( (t1 - t0) + 2 * WATCHDOG_MARGIN ))
    local min_samples
    min_samples=$(awk -v e="$expected" -v f="$WATCHDOG_DENSITY_MIN" 'BEGIN{printf "%d", e*f}')

    local base
    if [ "$mps_seen" -gt 0 ]; then
        # MPS present: pmon attribution is blind (see comment above). Do NOT compute
        # CONTAMINATED/TENANT_IDLE/CLEAN from foreign_active/foreign_any -- under MPS those
        # numbers reflect the MPS server's own aggregate, not a real foreign PID's behavior,
        # and would misreport (this is exactly the real false-CONTAMINATED case). The numeric-
        # PID guard (DATA_LINE) is unchanged and still applies to this count.
        base="MPS_ON"
    elif [ "$foreign_active" -gt 0 ]; then base="CONTAMINATED"
    elif [ "$foreign_any" -gt 0 ]; then base="TENANT_IDLE"
    else base="CLEAN"
    fi
    if [ "$distinct_samples" -lt "$min_samples" ]; then
        echo "${base}+UNWATCHED"
    else
        echo "$base"
    fi
}

i=0
SRC_SHA_FULL=$(sha256sum h100_verify_rev17w.cu 2>/dev/null | cut -d' ' -f1 || echo "unknown")
while [ "$i" -lt "$N_RUNS" ]; do
    i=$((i+1))
    rundir="$OUTROOT/run_$(date +%s)_${i}"
    mkdir -p "$rundir"
    # FIX (round 5, item 1): the binary refuses an existing --outdir. rundir itself already
    # exists by the time we get here (mkdir -p above, to hold ancillary files); the binary's
    # OWN output directory must be a not-yet-existing subdirectory of it.
    hdir="$rundir/out"

    gpu_snapshot "$rundir/pre.gpu.csv"

    # FIX (round 5, item 5): written BEFORE launch -- binary sha256, source sha256, argv, UUID,
    # numactl args, and a full clock snapshot.
    {
        echo "binary_sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
        echo "source_sha256=$SRC_SHA_FULL"
        echo "gpu_uuid=$GPU_UUID"
        echo "numa_arm=$NUMA_ARM near_node=$NEAR_NODE far_node=$FAR_NODE"
        echo "numactl_prefix=${NUMACTL_PREFIX:-<none>}"
        echo "argv=--victim-mb 20 --w50-only --w50-log --w50-repeat $REPEATS --w50-realloc --outdir $hdir --output-prefix cal"
    } > "$rundir/PREFLIGHT"
    nvidia-smi -q -d CLOCK --id="$GPU_UUID" > "$rundir/pre.clocks.txt" 2>/dev/null || true

    echo "$(date): run $i/$N_RUNS starting on GPU $GPU_UUID (numa=$NUMA_ARM) -> $rundir"
    PMON_PID=$(start_pmon "$rundir/pmon.log")
    sleep "$WATCHDOG_MARGIN"   # pmon running for WATCHDOG_MARGIN s before launch, per spec

    T0=$(date +%s)
    set +e
    # shellcheck disable=SC2086
    $NUMACTL_PREFIX "$BIN" --victim-mb 20 --w50-only --w50-log \
        --w50-repeat "$REPEATS" --w50-realloc \
        --outdir "$hdir" --output-prefix cal \
        > "$rundir/stdout.log" 2> "$rundir/stderr.log" &
    OUR_PID=$!
    wait "$OUR_PID"
    RC=$?
    T1=$(date +%s)
    set -e
    echo "$RC" > "$rundir/EXIT_CODE"

    sleep "$WATCHDOG_MARGIN"   # pmon running for WATCHDOG_MARGIN s after exit, per spec
    kill "$PMON_PID" 2>/dev/null || true
    wait "$PMON_PID" 2>/dev/null || true

    gpu_snapshot "$rundir/post.gpu.csv"
    nvidia-smi -q -d CLOCK --id="$GPU_UUID" > "$rundir/post.clocks.txt" 2>/dev/null || true

    LABEL=$(label_run "$rundir/pmon.log" "$OUR_PID" "$T0" "$T1")
    echo "$LABEL" > "$rundir/CONTAMINATION_LABEL"
    echo "$(date): run $i label=$LABEL rc=$RC"

    if [ "$RC" -ne 0 ]; then
        echo "$(date): run $i exited rc=$RC -- see $rundir/stderr.log" | tee -a "$OUTROOT/skipped.log"
    fi

    find "$rundir" -type f ! -name "$(basename "$MANIFEST")" -print0 \
        | xargs -0 sha256sum \
        | awk -v d="$rundir" 'BEGIN{OFS="\t"}{print d, $2, $1}' >> "$MANIFEST"

    echo "$(date): run $i done, rc=$RC, label=$LABEL, manifest updated"
done

echo "=== all $N_RUNS runs attempted on GPU $GPU_UUID (numa=$NUMA_ARM); see $OUTROOT/skipped.log, $MANIFEST ==="
