#!/bin/bash
# test_preflight_gpu.sh -- laptop test for the GPU-scoped "processes of yours" preflight check.
# No GPU, no cluster: nvidia-smi and ps are stubs on PATH. The block under test is CUT OUT OF rt.sh
# (and r7.sh) by line markers, so the test cannot drift from the shipped code.
# Scenario: one node, two fake streams, GPU 0 (pid 4001) and GPU 1 (pid 4002), both $USER.
#   preflight 0 with only the GPU-1 stream  -> PASS   (foreign GPU ignored)
#   preflight 1 with only the GPU-0 stream  -> PASS
#   preflight 0 with the GPU-0 stream       -> FAIL   (second stream on the same GPU)
#   preflight 1 with the GPU-1 stream       -> FAIL
#   wrapper command lines (rt.sh/r7.sh) and this shell / its parent -> never counted
# Usage: bash src/h100_verify/scripts/test_preflight_gpu.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
USER=${USER:-${USERNAME:-testuser}}
U0=GPU-00000000-1111-2222-3333-000000000000
U1=GPU-00000000-1111-2222-3333-111111111111
pass=0; fail=0
chk() { # chk NAME EXPECT_RC ACTUAL_RC OUTPUT
    if [ "$2" = "$3" ]; then pass=$((pass+1)); echo "  ok   $1 (rc=$3)"
    else fail=$((fail+1)); echo "  FAIL $1: expected rc=$2 got rc=$3"; echo "$4" | sed 's/^/       /'; fi; }

# ── the block under test, cut out of the real scripts ─────────────────────────────────────
cut_block() { # cut_block FILE FIRST_SUBSTR LAST_SUBSTR  (literal, not regex)
    awk -v a="$2" -v b="$3" 'index($0,a) {on=1} on {print} on && index($0,b) {exit}' "$1"
}
RT_BLOCK=$(cut_block "$HERE/rt.sh" 'U=$(nvidia-smi -i "$G" --query-gpu=uuid' 'no processes of yours on GPU')
R7_BLOCK=$(cut_block "$HERE/r7.sh" 'uu=$(nvidia-smi -i "$G" --query-gpu=uuid' 'none of your processes on GPU')
[ -n "$RT_BLOCK" ] || { echo "FAIL: could not cut the block out of rt.sh"; exit 1; }
[ -n "$R7_BLOCK" ] || { echo "FAIL: could not cut the block out of r7.sh"; exit 1; }
echo "block under test: rt.sh $(echo "$RT_BLOCK" | wc -l) lines, r7.sh $(echo "$R7_BLOCK" | wc -l) lines"

# ── stubs ─────────────────────────────────────────────────────────────────────────────────
mkdir -p "$T/bin"
cat > "$T/bin/nvidia-smi" <<'EOF'
#!/bin/bash
# stub: --query-gpu=uuid -i G  ->  that GPU's UUID;  --query-compute-apps=pid,gpu_uuid  ->  $APPS
g=""; for a in "$@"; do [ "$prev" = "-i" ] 2>/dev/null && g=$a; prev=$a; done
case "$*" in
  *--query-gpu=uuid*) case "$g" in 0) echo "$STUB_U0";; 1) echo "$STUB_U1";; *) exit 1;; esac ;;
  *--query-compute-apps=pid,gpu_uuid*) printf '%s' "${APPS:-}" ;;
  *) exit 1 ;;
esac
EOF
cat > "$T/bin/ps" <<'EOF'
#!/bin/bash
# stub: ps -o user= -p PID and ps -o args= -p PID, from $PSTAB ("pid|user|args" per line)
w=""; p=""
while [ $# -gt 0 ]; do case $1 in -o) w=$2; shift 2;; -p) p=$2; shift 2;; *) shift;; esac; done
printf '%s\n' "${PSTAB:-}" | awk -F'|' -v p="$p" -v w="$w" '$1==p {print (w ~ /^user/ ? $2 : $3)}'
EOF
chmod +x "$T/bin/nvidia-smi" "$T/bin/ps"

run() { # run BLOCK G  -> runs the block with the stubs; rc 1 = the check failed
    local blk=$1 g=$2
    PATH="$T/bin:$PATH" STUB_U0=$U0 STUB_U1=$U1 APPS="$APPS" PSTAB="$PSTAB" USER="$USER" \
    bash -c 'set -u
             G=$1
             fail(){ echo "FAIL: $*"; exit 1; }
             die(){  echo "ABORT: $*"; exit 1; }
             ok(){   echo "ok   $*"; }
             local() { :; }
             '"$blk" _ "$g" 2>&1
}

me=$USER
echo
echo "-- two fake streams on one node: pid 4001 on GPU 0, pid 4002 on GPU 1, both $me"
APPS="4001, $U0
4002, $U1"
PSTAB="4001|$me|./w6 --victim-mb 20
4002|$me|./w6 --victim-mb 20"
for blk_name in rt r7; do
    eval "blk=\$${blk_name^^}_BLOCK"
    o=$(run "$blk" 0); chk "$blk_name: GPU 0 busy with your stream -> fail" 1 $? "$o"
    o=$(run "$blk" 1); chk "$blk_name: GPU 1 busy with your stream -> fail" 1 $? "$o"
done

echo
echo "-- only the GPU-1 stream: preflight for GPU 0 must pass (the other GPU is not ours to gate)"
APPS="4002, $U1"
PSTAB="4002|$me|./w6 --victim-mb 20"
for blk_name in rt r7; do
    eval "blk=\$${blk_name^^}_BLOCK"
    o=$(run "$blk" 0); chk "$blk_name: GPU 0 free while GPU 1 busy -> pass" 0 $? "$o"
    o=$(run "$blk" 1); chk "$blk_name: GPU 1 still busy -> fail" 1 $? "$o"
done

echo
echo "-- only the GPU-0 stream: mirror image"
APPS="4001, $U0"
PSTAB="4001|$me|./w6 --victim-mb 20"
for blk_name in rt r7; do
    eval "blk=\$${blk_name^^}_BLOCK"
    o=$(run "$blk" 1); chk "$blk_name: GPU 1 free while GPU 0 busy -> pass" 0 $? "$o"
    o=$(run "$blk" 0); chk "$blk_name: GPU 0 still busy -> fail" 1 $? "$o"
done

echo
echo "-- another user's stream on GPU 0 is not 'yours': the check must pass (the census gates tenants)"
APPS="4001, $U0"
PSTAB="4001|someoneelse|./their_job"
for blk_name in rt r7; do
    eval "blk=\$${blk_name^^}_BLOCK"
    o=$(run "$blk" 0); chk "$blk_name: foreign user on GPU 0 -> pass" 0 $? "$o"
done

echo
echo "-- wrapper command lines on GPU 0 are excluded, so 'r7.sh go' cannot trip on itself"
APPS="4001, $U0
4002, $U0"
PSTAB="4001|$me|bash /home/<user>/w50/rt.sh start 0 w1 bash autorun2.sh
4002|$me|bash /home/<user>/w50/r7.sh go 0 w1 bash autorun2.sh"
for blk_name in rt r7; do
    eval "blk=\$${blk_name^^}_BLOCK"
    o=$(run "$blk" 0); chk "$blk_name: only rt.sh/r7.sh wrappers on GPU 0 -> pass" 0 $? "$o"
done

echo
echo "-- no compute apps at all"
APPS=""
PSTAB=""
for blk_name in rt r7; do
    eval "blk=\$${blk_name^^}_BLOCK"
    o=$(run "$blk" 0); chk "$blk_name: empty compute-apps list -> pass" 0 $? "$o"
done

echo
echo "== result: $pass passed, $fail failed"
[ "$fail" = 0 ] || exit 1
