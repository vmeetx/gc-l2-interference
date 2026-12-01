#!/bin/bash
# gate_r7_3.sh -- gate_r7.sh (tag r7.2-wave1, unit tests U0-U7 for h100_verify_rev17w_r7_2.cu) plus the
# r7.3 additions: build3, U8, U9, U10 for h100_verify_rev17w_r7_3.cu (branch r7.3).
# Written 2026-11-03; NOT RUN by its author. Every test prints "U<n> PASS|FAIL|REPORT ..." and the
# script stops at the first FAIL (exit 1).
#
# Frozen build flags, used by EVERY nvcc call below:
#   nvcc -O2 -arch=sm_90 -lcuda -std=c++17 -DNO_GREEN
# (The 3 Nov audit's known-bad recipe used -O3 without -lcuda -std=c++17: wrong, fixed here.)
# r6's own header suggests -O3, so U1a first checks that the frozen flags reproduce the deployed w6.
#
# Modes:
#   u0               LAPTOP, no GPU: build analysis/w50_place/predict_chain_hash.cpp with g++, check hashes
#                    (run from the repository: bash src/h100_verify/scripts/gate_r7.sh u0)
#   build            CLUSTER, no GPU: build h100_verify_rev17w_r7_2, w6_frozen (r6 rebuilt), kb1, kb2
#   u1 | u2 | u3     CLUSTER, no GPU: SASS gates against the deployed ~/w50/w6
#   u4 | u5 | u6 | u7  CLUSTER, GPU: runs through $RUNNER one (default ~/w50/w50run2.sh), on GPU index G (default 0)
#   static           build u1 u2 u3          gpu   u4 u5 u6 u7          all   static gpu
#   build3           CLUSTER, no GPU: build h100_verify_rev17w_r7_3 and h100_verify_rev17w_r7_3_cublas (r7.3)
#   u10              CLUSTER, no GPU: every w6 kernel's SASS identical in both r7.3 builds
#   u8 | u9          CLUSTER, GPU: fma vs no-aggressor control; chase_real vs default w6 (s arm)
#   static3          build3 u10              gpu3  u8 u9
# Cluster layout (W, default ~/w50): w6, w50run2.sh, h100_verify_rev17w.cu (r6), h100_verify_rev17w_r7_2.cu,
#   h100_verify_rev17w_r7_3.cu.
# RUNNER must hash to 7e512680 (w50run2.sh, the F124 awk fix; w50run.sh's labeller crashes on gpu01).
# Gate work files and state: $W/gate_r7/.
set -u
W=${W:-$HOME/w50}
GPU=${G:-0}
GD=$W/gate_r7
FLAGS="-O2 -arch=sm_90 -lcuda -std=c++17 -DNO_GREEN"
R6_SRC=$W/h100_verify_rev17w.cu
R72_SRC=$W/h100_verify_rev17w_r7_2.cu
R72_BIN=$W/h100_verify_rev17w_r7_2
R73_SRC=$W/h100_verify_rev17w_r7_3.cu
R73_BIN=$W/h100_verify_rev17w_r7_3
R73C_BIN=$W/h100_verify_rev17w_r7_3_cublas
FLAGS_CUBLAS="-O2 -arch=sm_90 -lcuda -std=c++17 -DNO_GREEN -DWITH_CUBLAS -lcublas"
W6_BIN=$W/w6
RUNNER=${RUNNER:-$W/w50run2.sh}
TAG=$(date +%m%d%H%M)
U=-

fail()   { echo "U$U FAIL $*" >&2; exit 1; }   # stderr: also visible when called inside $(run ...)
sha16()  { sha256sum "$1" | cut -c1-16; }

# Runner check for every cluster mode (u0 runs on the laptop, where no runner exists; help needs none).
case "${1:-help}" in
    u0|help|-h|--help) ;;
    *) [ -f "$RUNNER" ] && [ "$(sha256sum "$RUNNER" | cut -c1-8)" = 7e512680 ] \
           || { echo "ABORT: runner $RUNNER missing or sha256 not 7e512680 (w50run2.sh, F124 fix)" >&2; exit 1; } ;;
esac

# ── U0: chain predictor (laptop) ───────────────────────────────────────────────────────────
u0() {
    U=0
    local here src t out p
    here=$(cd "$(dirname "$0")" && pwd)
    src=$here/../../../analysis/w50_place/predict_chain_hash.cpp
    [ -f "$src" ] || fail "predictor source not found at $src"
    t=$(mktemp -d)
    g++ -O2 -std=c++17 "$src" -o "$t/pch" || fail "g++ build failed"
    out=$("$t/pch" --out "$t/d.u32") || fail "predictor exited non-zero"
    echo "$out" | grep -q "SELF-TEST PASS" || fail "glibc self-test did not pass"
    p=$(echo "$out" | awk '/^prefix /{print $2}')
    [ "$p" = 89ac2cae ] || fail "default V=20 prefix $p, expected 89ac2cae"
    echo "   default: $p  ($(echo "$out" | grep -o 'draws_before_victim=[0-9]*'))"
    for pair in 1:76d452bb 2:53954bc0 3:1155cae5; do
        p=$("$t/pch" --chain-seed "${pair%%:*}" --out "$t/s.u32" | awk '/^prefix /{print $2}')
        echo "   --chain-seed ${pair%%:*}: $p (expected ${pair#*:})"
        [ "$p" = "${pair#*:}" ] || fail "chain-seed ${pair%%:*} prefix $p, expected ${pair#*:}"
    done
    out=$("$t/pch" --xor-kb 4 --out "$t/x.u32")
    p=$(echo "$out" | awk '/^prefix /{print $2}'); local lp; lp=$(echo "$out" | awk '/^logical_prefix /{print $2}')
    echo "   --xor-kb 4: physical $p (expected 10eb04ba), logical $lp (expected 89ac2cae)"
    [ "$p" = 10eb04ba ] && [ "$lp" = 89ac2cae ] || fail "xor-kb 4 prediction mismatch"
    rm -rf "$t"
    echo "U0 PASS default 89ac2cae; seeds 1/2/3 = 76d452bb/53954bc0/1155cae5; xor-kb 4 physical 10eb04ba"
}

# ── build (cluster, no GPU) ────────────────────────────────────────────────────────────────
build() {
    U=build
    mkdir -p "$GD"
    for f in "$R6_SRC" "$R72_SRC"; do [ -f "$f" ] || fail "missing source $f"; done
    [ "$(sha16 "$R6_SRC")" = 12c922919f6c51da ] || fail "r6 source hash $(sha16 "$R6_SRC") != 12c922919f6c51da"
    echo "   r7.2 source sha256 $(sha16 "$R72_SRC")"
    nvcc $FLAGS -DSRC_SHA="\"$(sha16 "$R72_SRC")\"" "$R72_SRC" -o "$R72_BIN" || fail "nvcc r7.2"
    nvcc $FLAGS -DSRC_SHA="\"$(sha16 "$R6_SRC")\"" "$R6_SRC" -o "$GD/w6_frozen" || fail "nvcc w6_frozen"
    # known-bads, each one source substitution inside exactly one kernel, built from the r7.2 source
    sed '/^__global__ void k_concurrent_hops(/,/^}/ s/idx = ldcg(arr + idx % n);/idx = ldcg(arr + (idx ^ 1u) % n);/' \
        "$R72_SRC" > "$GD/kb1.cu"
    [ "$(grep -c '(idx ^ 1u) % n' "$GD/kb1.cu")" = 1 ] || fail "kb1 substitution did not apply exactly once"
    sed '/^__global__ void k_stressor(/,/^}/ s/atomicMax(ts_out + 1, gt1);/atomicMax(ts_out + 1, gt1 + 1);/' \
        "$R72_SRC" > "$GD/kb2.cu"
    [ "$(grep -c 'atomicMax(ts_out + 1, gt1 + 1);' "$GD/kb2.cu")" = 1 ] || fail "kb2 substitution did not apply exactly once"
    nvcc $FLAGS -DSRC_SHA="\"kb1\"" "$GD/kb1.cu" -o "$GD/kb1" || fail "nvcc kb1"
    nvcc $FLAGS -DSRC_SHA="\"kb2\"" "$GD/kb2.cu" -o "$GD/kb2" || fail "nvcc kb2"
    rm -f "$GD"/*.sass
    echo "build PASS r7.2 $(sha16 "$R72_BIN"), w6_frozen $(sha16 "$GD/w6_frozen"), kb1, kb2 (flags: $FLAGS)"
}

# ── build3: r7.3, plain and cuBLAS (cluster, no GPU) ───────────────────────────────────────
build3() {
    U=build3
    mkdir -p "$GD"
    [ -f "$R73_SRC" ] || fail "missing source $R73_SRC"
    echo "   r7.3 source sha256 $(sha16 "$R73_SRC")"
    nvcc $FLAGS -DSRC_SHA="\"$(sha16 "$R73_SRC")\"" "$R73_SRC" -o "$R73_BIN" || fail "nvcc r7.3"
    nvcc $FLAGS_CUBLAS -DSRC_SHA="\"$(sha16 "$R73_SRC")\"" "$R73_SRC" -o "$R73C_BIN" || fail "nvcc r7.3 cuBLAS"
    rm -f "$GD"/r73*.sass
    echo "build3 PASS r7.3 $(sha16 "$R73_BIN"), r7.3_cublas $(sha16 "$R73C_BIN") (flags: $FLAGS / $FLAGS_CUBLAS)"
}

# ── SASS helpers ───────────────────────────────────────────────────────────────────────────
sass() { [ -s "$GD/$1.sass" ] || cuobjdump -sass "$2" > "$GD/$1.sass" || fail "cuobjdump $2"; }
fns()  { grep -oE 'Function : [^ ]+' "$GD/$1.sass" | awk '{print $3}' | sort -u; }
fx()   { awk -v k="$2" '/Function :/{p=($3==k)} p' "$GD/$1.sass" | grep -oE '/\*[0-9a-f]{4}\*/[^;]*;' | sed -E 's#^/\*[0-9a-f]{4}\*/ *##'; }
ops()  { fx "$1" "$2" | awk '{print ($1 ~ /^@/) ? $2 : $1}'; }
# compare REF NEW -> $GD/cmp_REF_NEW.txt, one "STATUS function" line per REF function
compare() {
    local f o="$GD/cmp_$1_$2.txt"; : > "$o"
    while read -r f; do
        if [ -z "$(fx "$2" "$f")" ]; then echo "MISSING $f"
        elif diff -q <(fx "$1" "$f") <(fx "$2" "$f") >/dev/null; then echo "IDENTICAL $f"
        elif diff -q <(ops "$1" "$f") <(ops "$2" "$f") >/dev/null; then echo "SKELETON-ONLY $f"
        else echo "DIFFERENT $f"; fi
    done < <(fns "$1") >> "$o"
    grep -vc '^IDENTICAL' "$o"
}
needbins() { for b in "$W6_BIN" "$R72_BIN" "$GD/w6_frozen" "$@"; do [ -x "$b" ] || fail "missing binary $b (run: build)"; done; }

u1() {
    U=1; needbins
    sass w6 "$W6_BIN"; sass w6f "$GD/w6_frozen"; sass r72 "$R72_BIN"
    local n; n=$(compare w6 w6f)
    [ "$n" = 0 ] || fail "U1a frozen flags do NOT reproduce the deployed w6 ($n functions differ; $GD/cmp_w6_w6f.txt). Find w6's real build line (r6 header says -O3) before gating anything against it"
    echo "   U1a frozen flags reproduce the deployed w6: all $(wc -l < "$GD/cmp_w6_w6f.txt") functions IDENTICAL"
    n=$(compare w6 r72)
    [ "$n" = 0 ] || { grep -v '^IDENTICAL' "$GD/cmp_w6_r72.txt"; fail "$n w6 functions not IDENTICAL in r7.2"; }
    comm -13 <(fns w6) <(fns r72) > "$GD/new_functions.txt"
    sed 's/^/   new: /' "$GD/new_functions.txt"
    local nn sx; nn=$(wc -l < "$GD/new_functions.txt"); sx=$(grep -c 'k_stressor_x' "$GD/new_functions.txt")
    [ "$nn" = 10 ] && [ "$sx" = 7 ] && grep -q k_gt_marker "$GD/new_functions.txt" && grep -q k_copy_f4 "$GD/new_functions.txt" \
        && grep -q k_fma_loop "$GD/new_functions.txt" || fail "expected exactly 10 new functions (7 k_stressor_x, k_gt_marker, k_copy_f4, k_fma_loop), got $nn"
    echo "U1 PASS all $(wc -l < "$GD/cmp_w6_r72.txt") w6 functions IDENTICAL in r7.2; 10 new functions as expected"
}

u2() {
    U=2; needbins
    sass w6 "$W6_BIN"; sass r72 "$R72_BIN"
    local f a b bad=0
    cnt() { ops "$1" "$2" | grep -E '^(LDG|STG|RED|REDG|ATOM|ATOMG|CS2R|S2UR|S2R)' | sort | uniq -c | awk '{printf "%s=%s ",$2,$1}'; }
    while read -r f; do
        a=$(cnt w6 "$f"); b=$(cnt r72 "$f")
        printf "   %-70.70s %s\n" "$f" "${a:-(none)}"
        [ "$a" = "$b" ] || { echo "     r7.2: ${b:-(none)}"; bad=$((bad + 1)); }
    done < <(fns w6)
    [ "$bad" = 0 ] || fail "$bad kernels with different memory/clock op counts"
    echo "U2 PASS LDG/STG/RED/ATOM/clock-read counts identical for every w6 kernel"
}

u3() {
    U=3; needbins "$GD/kb1" "$GD/kb2"
    sass w6 "$W6_BIN"; sass kb1 "$GD/kb1"; sass kb2 "$GD/kb2"
    local n d
    n=$(compare w6 kb1); d=$(grep -v '^IDENTICAL' "$GD/cmp_w6_kb1.txt")
    [ "$n" = 1 ] && echo "$d" | grep -q 'k_concurrent_hops' || { echo "$d"; fail "kb1 must differ in exactly k_concurrent_hops (got $n)"; }
    echo "   kb1: $d"
    n=$(compare w6 kb2); d=$(grep -v '^IDENTICAL' "$GD/cmp_w6_kb2.txt")
    [ "$n" = 1 ] && echo "$d" | grep -q '_Z10k_stressorP' || { echo "$d"; fail "kb2 must differ in exactly k_stressor (got $n)"; }
    echo "   kb2: $d"
    echo "U3 PASS each known-bad is caught on exactly its kernel"
}

u10() {
    U=10
    for b in "$W6_BIN" "$R73_BIN" "$R73C_BIN"; do [ -x "$b" ] || fail "missing binary $b (run: build3)"; done
    sass w6 "$W6_BIN"; sass r73 "$R73_BIN"; sass r73c "$R73C_BIN"
    local n x
    for x in r73 r73c; do
        n=$(compare w6 "$x")
        [ "$n" = 0 ] || { grep -v '^IDENTICAL' "$GD/cmp_w6_$x.txt"; fail "$n w6 functions not IDENTICAL in $x"; }
        echo "   $x: all $(wc -l < "$GD/cmp_w6_$x.txt") w6 functions IDENTICAL; new: $(comm -13 <(fns w6) <(fns "$x") | wc -l)"
    done
    local v vr; v=$(fns w6 | grep 'k_concurrent_hops' | head -1); vr=$(fns r73 | grep 'k_concurrent_hops_rs' | head -1)
    [ -n "$vr" ] || fail "k_concurrent_hops_rs not found in r7.3"
    echo "   REPORT k_concurrent_hops_rs vs k_concurrent_hops opcode diff (expected: + globaltimer read, + STG.E.64.STRONG.SYS, + MEMBAR/fence, + null check):"
    diff <(ops w6 "$v" | sort | uniq -c) <(ops r73 "$vr" | sort | uniq -c) | grep -E '^[<>]' | sed 's/^/      /'
    echo "U10 PASS every w6 kernel's SASS identical in r7.3 and in the WITH_CUBLAS build"
}

# ── GPU runs ───────────────────────────────────────────────────────────────────────────────
write_py() {
mkdir -p "$GD"
cat > "$GD/gate_r7.py" <<'PY'
"""gate_r7.py -- read-only evaluation of gate run directories (stdlib only)."""
import array, hashlib, os, re, statistics as S, sys
HIT, STALL = 540, 5000
def sha8(p):
    try: return hashlib.sha256(open(p, "rb").read()).hexdigest()[:8]
    except OSError: return None
def key(l):
    m = re.findall(r"\d+(?:\.\d+)?", l); return None if not m else "%.2f" % float(m[-1])
def curve(d):
    lv, hdr = {}, None
    for line in open(os.path.join(d, "out", "evict_curve.csv")):
        if line.startswith("#"): continue
        p = line.rstrip("\n").split(",")
        if hdr is None:
            hdr = p; iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw"); continue
        k = key(p[iL])
        if k: lv.setdefault(k, {})[int(p[iH])] = int(p[iC])
    return lv
def ev(hops, keep=lambda h: True):
    cs = [c for h, c in hops.items() if h and keep(h) and c <= STALL]
    return sum(c > HIT for c in cs) / len(cs) if cs else None
def w50(lv, keep=lambda h: True):
    pts = [(float(k), ev(lv[k], keep)) for k in sorted(lv, key=float)]
    pts = [(x, y) for x, y in pts if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
def floor25(lv):
    cs = [c for h, c in lv.get("2.50", {}).items() if h and c <= STALL]
    return sum(c >= 900 for c in cs) / len(cs) if cs else None
def bases(d):
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(d, "out", "points.tsv"))]
    i = rows[0].index("victim_base_ptr")
    return sorted({r[i] for r in rows[1:] if len(r) > i})
def cal(d, k):
    try: t = open(os.path.join(d, "out", "calibration.json")).read()
    except OSError: t = ""
    m = re.search(r'"%s"\s*:\s*([-0-9.eE+]+)' % re.escape(k), t)
    if m: return float(m.group(1))
    # Fallback: the same partition-probe numbers as printed to stdout.log (rho_confirm, 4096 hops)
    try: o = open(os.path.join(d, "stdout.log"), errors="replace").read()
    except OSError: return None
    m = re.search(r"Partition probe \(warm_rig\.victim\): near=(\d+) cyc \((\d+)\)", o)
    if m: return float(m.group(1)) if k.endswith("_cyc") else int(m.group(2)) / 4096.0
    m = re.search(r"near-unimodal \(dominant=(\d+) cyc, (\d+)/(\d+) hops\)", o)
    if m: return float(m.group(1)) if k.endswith("_cyc") else int(m.group(2)) / float(m.group(3))
    return None
def info(d):
    lv = curve(d)
    return dict(dir=d, lv=lv, path=sha8(os.path.join(d, "out", "victim_path.u32")),
                plog=sha8(os.path.join(d, "out", "victim_path_logical.u32")), base=bases(d),
                nf=cal(d, "warm_victim_partition_near_frac"), nc=cal(d, "warm_victim_partition_near_cyc"),
                w50=w50(lv), fl=floor25(lv))
f3 = lambda v, d=3: "-" if v is None else ("%.{}f".format(d)) % v
def show(i):
    print("   %-34s path=%s base=%s near_frac=%s near_cyc=%s W50=%s floor2.5=%s" % (os.path.basename(i["dir"]),
          i["path"], ",".join(i["base"]), f3(i["nf"]), f3(i["nc"], 1), f3(i["w50"]), f3(i["fl"], 4)))
def done(u, bad, ok_msg):
    for b in bad: print("   ! " + b)
    print("U%s %s" % (u, "FAIL " + "; ".join(bad) if bad else ok_msg)); sys.exit(1 if bad else 0)

home = lambda c: "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)
cls = lambda r: {h: home(c) for h, c in r["lv"].get("100.00", {}).items() if h and home(c)}
def agree(a, b):
    ca, cb = cls(a), cls(b); hs = [h for h in ca if h in cb]
    return sum(ca[h] == cb[h] for h in hs) / len(hs) if hs else float("nan")

cmd, args = sys.argv[1], sys.argv[2:]
if cmd == "u4":                                   # w6a r72a w6b r72b
    # Criteria calibrated on 6 real w6 s-arm runs (g01s_raw, 29 Oct, gpu5), checked 3 Nov:
    #   victim_base_ptr is a different VA in EVERY process (always 32 MiB aligned) -> VA is REPORT, alignment is gated;
    #   partition-probe near_frac flips 0.59 <-> 1.00 between w6 processes (degenerate k-means) -> REPORT;
    #   per-hop home class at 100 MiB agrees 0.925-0.936 between w6 processes -> the physical-placement test;
    #   W50 (fixed 540 cyc, hops > 0, stalls dropped) spans 17.59-17.91 (0.32 MiB) -> r7.2 within 0.4 MiB of the
    #   same-session w6 mean (a 2-run mean vs single runs; 0.3 would false-fail on ordinary w6 spread).
    R = [info(d) for d in args]; [show(r) for r in R]; bad = []
    w6, r72 = [R[0], R[2]], [R[1], R[3]]
    for r in R:
        n = os.path.basename(r["dir"])
        if r["path"] != "89ac2cae": bad.append("%s victim_path %s != 89ac2cae" % (n, r["path"]))
        if r["fl"] is None: bad.append("%s has no 2.5 MiB data" % n)
        if r["w50"] is None: bad.append("%s has no W50 crossing" % n)
    if all(r["fl"] is not None for r in R):   # 2.5 MiB slow fraction, relative to this session's w6 (GPU-dependent)
        fw = S.mean(r["fl"] for r in w6)
        for r in r72:
            if abs(r["fl"] - fw) > 0.008: bad.append("%s floor2.5 %.4f vs same-session w6 mean %.4f (> .008)" % (os.path.basename(r["dir"]), r["fl"], fw))
    if len({int(b, 16) % (32 << 20) for r in R for b in r["base"]}) != 1:
        bad.append("victim_base_ptr 32 MiB alignment differs: %s" % [r["base"] for r in R])
    noise = agree(w6[0], w6[1])
    print("   per-hop home-class agreement: w6a~w6b %.3f (noise floor)" % noise)
    for r in r72:
        for w in w6:
            a = agree(w, r)
            print("   %s ~ %s %.3f" % (os.path.basename(w["dir"]), os.path.basename(r["dir"]), a))
            if not a >= noise - 0.03: bad.append("placement agreement %.3f < w6 noise floor %.3f - 0.03" % (a, noise))
    if all(r["w50"] is not None for r in R):
        m6 = S.mean(r["w50"] for r in w6)
        for r in r72:
            if abs(r["w50"] - m6) > 0.4: bad.append("%s W50 %.3f vs same-session w6 mean %.3f (> 0.4 MiB)" % (os.path.basename(r["dir"]), r["w50"], m6))
        print("   REPORT W50 w6 mean %.3f, r7.2 mean %.3f (18.24 is B/0's s-arm median under this same fixed-540"
              " definition; A/1 18.02, A/5 17.88 -- compare per GPU)" % (m6, S.mean(r["w50"] for r in r72)))
    print("   REPORT victim_base_ptr (differs per process by design): %s" % [r["base"][0] if r["base"] else None for r in R])
    print("   REPORT partition probe near_frac %s near_cyc %s" % ([f3(r["nf"]) for r in R], [f3(r["nc"], 1) for r in R]))
    done(4, bad, "PASS w6 and r7.2 equivalent on victim path, placement signature, W50, floor and allocation alignment")
if cmd == "u5":                                   # dir:expected ...
    bad, seen = [], {}
    for a in args:
        d, exp = a.rsplit(":", 1); r = info(d); show(r)
        if r["path"] != exp: bad.append("%s victim_path %s != %s" % (os.path.basename(d), r["path"], exp))
        seen.setdefault(exp, set()).add(r["path"])
    for exp, s in seen.items():
        if len(s) != 1: bad.append("same seed gave different prefixes %s" % sorted(s))
    done(5, bad, "PASS seeded victim paths match the predictor, and a repeated seed reproduces")
if cmd == "u6":                                   # base_a base_b xor K
    A, B, X = info(args[0]), info(args[1]), info(args[2]); K = int(args[3]); m = K * 1024 // 4
    [show(r) for r in (A, B, X)]; bad = []
    if X["plog"] != A["path"]: bad.append("XOR run's victim_path_logical %s != no-XOR victim_path %s (remap changed the walk)" % (X["plog"], A["path"]))
    ca, cb, cx = cls(A), cls(B), cls(X)
    both = [h for h in ca if h in cx]; same = [h for h in ca if h in cb]
    if not both: done(6, bad + ["no hops classified at 100 MiB"], "")
    unchanged = sum(ca[h] == cx[h] for h in both) / len(both)
    agree = sum(ca[h] == cb[h] for h in same) / len(same) if same else float("nan")
    L = array.array("I"); L.frombytes(open(os.path.join(args[0], "out", "victim_path.u32"), "rb").read())
    base = int(A["base"][0], 16)
    b15 = {h: ((base + 4 * L[h]) >> 15) & 1 for h in range(1, len(L))}   # bit 15: unchanged by the bit-12 flip
    def chg(bit):
        hs = [h for h in both if b15.get(h) == bit]
        return (sum(ca[h] != cx[h] for h in hs) / len(hs) if hs else float("nan")), len(hs)
    c0, n0 = chg(0); c1, n1 = chg(1)
    print("   hops classified in both: %d  class unchanged: %.3f  (no-XOR repeat agreement, the noise floor: %.3f)" % (len(both), unchanged, agree))
    print("   changed | address bit15=0: %.3f (n=%d)   changed | bit15=1: %.3f (n=%d)   base %% 2MiB = %d" % (c0, n0, c1, n1, base % (2 << 20)))
    # Pre-registered 2026-11-03 (before any r7.2 run): noise-aware bands around the two model predictions.
    tol_hi, tol_lo = min(0.90, agree - 0.05), max(0.10, 1 - agree + 0.05)
    if unchanged <= 0.10: reading = "linear hash containing bit 12 (Fan-like)"
    elif 0.40 <= unchanged <= 0.60 and c0 >= tol_hi and c1 <= tol_lo: reading = "DGNA b13 ^ (b12 & ~b15)"
    else: reading = "neither model"
    for nm, cl in (("no-XOR", A), ("XOR", X)):
        wn = w50(cl["lv"], lambda h: ca.get(h) == "N"); wf = w50(cl["lv"], lambda h: ca.get(h) == "F")
        print("   %-6s per-home W50 (homes from the no-XOR 100 MiB class): N %s  F %s" % (nm, f3(wn, 2), f3(wf, 2)))
        if nm == "no-XOR": base_order = None if wn is None or wf is None else wn < wf
        else: swap = None if wn is None or wf is None or base_order is None else (wn < wf) != base_order
    print("   per-home W50 roles swap: %s" % swap)
    if unchanged > 0.95: bad.append("class unchanged on %.3f > 0.95 of hops: the remap did nothing" % unchanged)
    done(6, bad, "REPORT unchanged=%.3f -> %s (pre-registered bands; physical path %s)" % (unchanged, reading, X["path"]))
if cmd == "u7":                                   # nopad nopad_b pad:P ...
    # victim_base_ptr is a different VA in every process (see u4), so "base differs" proves nothing.
    # A physical move shows as per-hop home-class agreement with the no-pad run falling below the
    # no-pad repeat agreement (noise floor). FAIL only if the pad was not applied at all.
    N, Nb = info(args[0]), info(args[1]); show(N); show(Nb); bad = []
    noise = agree(N, Nb); print("   no-pad repeat agreement (noise floor): %.3f" % noise)
    for a in args[2:]:
        d, P = a.rsplit(":", 1); r = info(d); show(r)
        try: o = open(os.path.join(d, "stdout.log"), errors="replace").read()
        except OSError: o = ""
        m = re.search(r"victim_pad: %s MiB at (0x[0-9a-f]+)" % P, o)
        if not m: bad.append("pad %s MiB: no 'victim_pad:' line in stdout (flag not applied)" % P); continue
        gap = int(r["base"][0], 16) - int(m.group(1), 16) if r["base"] else None
        a_ = agree(N, r)
        print("   pad %s MiB: pad at %s, victim - pad = %s B; agreement with no-pad %.3f (%s); near_frac %s (no pad %s)" % (
              P, m.group(1), gap, a_, "MOVED (below noise floor - 0.03)" if a_ < noise - 0.03 else "not distinguishable from noise",
              f3(r["nf"], 4), f3(N["nf"], 4)))
    done(7, bad, "REPORT pads applied; see per-pad agreement versus the noise floor")
def dose(d):
    try:
        L = [l.rstrip("\n").split("\t") for l in open(os.path.join(d, "out", "dose.tsv"))]
        return [dict(zip(L[0], r)) for r in L[1:]]
    except OSError: return []
def realcheck(d, bad):   # r7.3: every real-path point must have passed the residency handshake
    rows = dose(d); n = os.path.basename(d)
    if not rows: bad.append("%s has no dose.tsv" % n); return
    if any(r.get("residency_ok") != "1" for r in rows): bad.append("%s residency FAIL" % n)
    print("   %s coverage min %.4f, max gap %.1f us, first-launch ratio max %.2f" % (n, min(float(r["coverage"]) for r in rows),
          max(float(r["max_gap_us"]) for r in rows), max(float(r["first_launch_ratio"]) for r in rows)))
if cmd == "u8":                                   # none:dir ... fma:dir ...
    G = {"none": [], "fma": []}; bad = []
    for a in args: k, d = a.split(":", 1); G[k].append(info(d)); realcheck(d, bad)
    lvls = sorted({k for g in G.values() for r in g for k in r["lv"]}, key=float)
    for k in lvls:
        m = {g: S.mean(ev(r["lv"][k]) for r in G[g] if k in r["lv"]) for g in G}
        flag = abs(m["fma"] - m["none"]) > 0.005
        print("   %7s MiB  none %.4f  fma %.4f  diff %+.4f%s" % (k, m["none"], m["fma"], m["fma"] - m["none"], "  > .005" if flag else ""))
        if flag: bad.append("%s MiB: fma - none = %+.4f" % (k, m["fma"] - m["none"]))
    done(8, bad, "PASS fma evicts no more than the no-aggressor control (+/- .005 at every level)")
if cmd == "u9":                                   # w6:dir ... cr:dir ...
    G = {"w6": [], "cr": []}; bad = []
    for a in args:
        k, d = a.split(":", 1); r = info(d); show(r); G[k].append(r)
        if k == "cr": realcheck(d, bad)
    if any(r["w50"] is None for g in G.values() for r in g): bad.append("a run has no W50 crossing")
    else:
        m6, mc = S.mean(r["w50"] for r in G["w6"]), S.mean(r["w50"] for r in G["cr"])
        print("   W50 w6 (s arm) mean %.3f, chase_real mean %.3f, diff %+.3f" % (m6, mc, mc - m6))
        if abs(mc - m6) > 0.4: bad.append("chase_real W50 %.3f vs w6 %.3f (> 0.4 MiB)" % (mc, m6))
    covs = [float(r["coverage"]) for g in G["cr"] for r in dose(g["dir"]) if r.get("coverage")]
    cov_min = min(covs) if covs else -1.0
    print("   chase_real coverage_min %.4f" % cov_min)
    if bad and 0 <= cov_min < 0.9:   # a failure with gaps in the relaunch stream is not a W50 disagreement
        for b in bad: print("   ! " + b)
        print("U9 FAIL (coverage: relaunch gaps) coverage_min %.4f < 0.9: " % cov_min + "; ".join(bad)); sys.exit(1)
    done(9, bad, "PASS chase routed through the real-aggressor path reproduces w6's W50 within 0.4 MiB")
PY
}

state()  { [ -f "$GD/state" ] && grep "^$1=" "$GD/state" | tail -1 | cut -d= -f2-; }
setst()  { echo "$1=$2" >> "$GD/state"; }
run() {   # run NAME BINARY [extra args] -> s arm (--stop-flag-device), prints the run directory
    local name=$1 bin=$2; shift 2
    run_raw "$name" "$bin" --stop-flag-device "$@"
}
run_raw() {   # run_raw NAME BINARY [args] -> no arm flag added (real-aggressor kinds reject --stop-flag-device)
    local name=$1 bin=$2 d; shift 2
    echo "   run $name: $(basename "$bin") $*" >&2
    G=$GPU bash "$RUNNER" one "$name" none "$bin" --victim-mb 20 --w50-only --w50-log --w50-repeat 1 \
        --outdir out "$@" </dev/null >> "$GD/runs.log" 2>&1
    d=$(ls -d "$W"/one_batch_*/"$name" 2>/dev/null | tail -1)
    [ -n "$d" ] && [ -s "$d/out/evict_curve.csv" ] || fail "run $name produced no out/evict_curve.csv (see $GD/runs.log)"
    grep -q " rc=0 " "$d/RUN" || fail "run $name exited non-zero: $(cat "$d/RUN")"
    grep -qE 'CLEAN|TENANT_IDLE|CONTAMINATED' "$d/RUN" || fail "run $name: RUN has no contamination label: $(cat "$d/RUN")"
    ! grep -q CONTAMINATED "$d/RUN" || fail "run $name CONTAMINATED: $(cat "$d/RUN"); rerun on an idle GPU"
    echo "$d"
}
norm() { sed -E 's/0x[0-9a-fA-F]+//g; s/[0-9]+(\.[0-9]+)?//g' "$1" | sort -u; }

u4() {
    U=4; needbins; write_py
    local a b c d x
    a=$(run "s71_u4_w6a_$TAG" "$W6_BIN") || exit 1
    b=$(run "s72_u4_r72a_$TAG" "$R72_BIN") || exit 1
    c=$(run "s73_u4_w6b_$TAG" "$W6_BIN") || exit 1
    d=$(run "s74_u4_r72b_$TAG" "$R72_BIN") || exit 1
    setst U4_R72A "$b"; setst U4_R72B "$d"
    # Some stdout lines change wording per process (partition probe unimodal/bimodal, warm retries), so a full
    # diff false-fails w6 against w6. The default-path property is: r7.2 prints no r7-only line.
    local r7only='^(chain_seed:|dup_first_level:|stressor_variant:|ts_atomics:|stressor_kind|victim_pad|victim_xor|flag_offset:|\[dose\]|\[stamps\]|\[dup-first\]|\[gemv\])'
    for x in "$b" "$d"; do
        ! grep -qE "$r7only" "$x/stdout.log" || fail "r7.2 default run printed an r7-only line: $(grep -m1 -E "$r7only" "$x/stdout.log")"
    done
    echo "   r7.2 default runs print no r7-only line"
    echo "   REPORT normalised-stdout differing lines: w6~w6 $(diff <(norm "$a/stdout.log") <(norm "$c/stdout.log") | grep -cE '^[<>]')," \
         "w6~r7.2 $(diff <(norm "$a/stdout.log") <(norm "$b/stdout.log") | grep -cE '^[<>]') and $(diff <(norm "$c/stdout.log") <(norm "$d/stdout.log") | grep -cE '^[<>]')"
    echo "   REPORT [W50-3way] uses thr_nominal~485-490 cyc (r6:2559/2685/2747-2749); never compare with fixed-540 W50."
    python3 -I "$GD/gate_r7.py" u4 "$a" "$b" "$c" "$d" || exit 1
}
u5() {
    U=5; needbins; write_py
    local s1 s2 s3 s1b
    s1=$(run "s75_u5_seed1_$TAG" "$R72_BIN" --chain-seed 1) || exit 1
    s2=$(run "s76_u5_seed2_$TAG" "$R72_BIN" --chain-seed 2) || exit 1
    s3=$(run "s77_u5_seed3_$TAG" "$R72_BIN" --chain-seed 3) || exit 1
    s1b=$(run "s78_u5_seed1b_$TAG" "$R72_BIN" --chain-seed 1) || exit 1
    python3 -I "$GD/gate_r7.py" u5 "$s1:76d452bb" "$s2:53954bc0" "$s3:1155cae5" "$s1b:76d452bb" || exit 1
}
u6() {
    U=6; needbins; write_py
    local a b x
    a=$(state U4_R72A); b=$(state U4_R72B)
    [ -n "$a" ] && [ -n "$b" ] || { a=$(run "s79_u6_base_$TAG" "$R72_BIN") || exit 1; b=$(run "s80_u6_baseb_$TAG" "$R72_BIN") || exit 1; }
    x=$(run "s81_u6_xor4_$TAG" "$R72_BIN" --victim-xor-kb 4) || exit 1
    python3 -I "$GD/gate_r7.py" u6 "$a" "$b" "$x" 4 || exit 1
}
u7() {
    U=7; needbins; write_py
    local n args=() p d
    local nb
    n=$(state U4_R72A); nb=$(state U4_R72B)
    [ -n "$n" ] && [ -n "$nb" ] || { n=$(run "s82_u7_nopad_$TAG" "$R72_BIN") || exit 1; nb=$(run "s83_u7_nopadb_$TAG" "$R72_BIN") || exit 1; }
    for p in 2 4 8; do d=$(run "s8${p}_u7_pad${p}_$TAG" "$R72_BIN" --victim-pad-mb "$p") || exit 1; args+=("$d:$p"); done
    python3 -I "$GD/gate_r7.py" u7 "$n" "$nb" "${args[@]}" || exit 1
}

needbins3() { for b in "$W6_BIN" "$R73_BIN"; do [ -x "$b" ] || fail "missing binary $b (run: build3)"; done; }
u8() {   # fma negative control vs the no-aggressor control (kind none), both through the real path, interleaved
    U=8; needbins3; write_py
    local a b c d
    a=$(run_raw "s91_u8_none_$TAG" "$R73_BIN" --stressor-kind none) || exit 1
    b=$(run_raw "s92_u8_fma_$TAG" "$R73_BIN" --stressor-kind fma) || exit 1
    c=$(run_raw "s93_u8_noneb_$TAG" "$R73_BIN" --stressor-kind none) || exit 1
    d=$(run_raw "s94_u8_fmab_$TAG" "$R73_BIN" --stressor-kind fma) || exit 1
    python3 -I "$GD/gate_r7.py" u8 "none:$a" "fma:$b" "none:$c" "fma:$d" || exit 1
}
u9() {   # chase_real (w6's k_stressor relaunched through the real path) vs default w6 s arm, interleaved
    U=9; needbins3; write_py
    local a b c d
    a=$(run "s95_u9_w6a_$TAG" "$W6_BIN") || exit 1
    b=$(run_raw "s96_u9_cra_$TAG" "$R73_BIN" --stressor-kind chase_real) || exit 1
    c=$(run "s97_u9_w6b_$TAG" "$W6_BIN") || exit 1
    d=$(run_raw "s98_u9_crb_$TAG" "$R73_BIN" --stressor-kind chase_real) || exit 1
    python3 -I "$GD/gate_r7.py" u9 "w6:$a" "cr:$b" "w6:$c" "cr:$d" || exit 1
}

mode=${1:-help}
case "$mode" in
    u0|build|u1|u2|u3|u4|u5|u6|u7|build3|u8|u9|u10) "$mode" ;;
    static) build && u1 && u2 && u3 ;;
    gpu)    u4 && u5 && u6 && u7 ;;
    all)    build && u1 && u2 && u3 && u4 && u5 && u6 && u7 ;;
    static3) build3 && u10 ;;
    gpu3)    u8 && u9 ;;
    *)      sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' ;;
esac
