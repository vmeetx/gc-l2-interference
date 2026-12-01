#!/usr/bin/env python3
"""T1 scorer (docs/prereg/T1_2026-11-28.md). One batch = one node. Usage: t1_score.py BATCH_DIR | --selftest

Per process (CLEAN or TENANT_IDLE label, never CONTAMINATED/UNWATCHED): drop = 1 - median(clkA_spin_cpn, co) / median(solo).
Per cell: median over processes, 95% percentile bootstrap over processes (B=2000, seed 20261128).
POS (T1_g8k_spin1, cuBLAS gemm8192 on B, duty 100), per node, using the fast NVML log (gpuwatch --clk-us; CLK lines,
  driver update interval U from CLK_STATS median_driver_update_us):
  spin_low = median spin MHz over co blocks < 1980 - 15;  nvml_low = median NVML MHz at co block starts < 1980 - 15;
  agree = in EVERY interval of length U holding >= 1 co block, |mean spin MHz - NVML MHz| <= 15;
  reason = NVML shows a power or thermal reason (0x4 0x8 0x20 0x40 0x80) at >= 1 co block.
  PASS if spin_low and nvml_low and agree and reason; NVML_BLIND if spin_low and not nvml_low (not void);
  NOT_EXERCISED if neither is low (verdict POSITIVE_NOT_EXERCISED (D1 <v>), not void); else VOID (POS).
NEG: P1 solo time spin1/spin0 and D1 co/solo slowdown spin1/spin0, 95% CI inside [0.98, 1.02], else VOID.
FMA (T1_fma_spin1): informative only.
Verdict on T1_d1_spin1: REFUTED if upper < 0.01; SUPPORTED if lower >= 0.01 (plus overlap with [0.066, 0.086]);
else INCONCLUSIVE. Across nodes (prereg): REFUTED on either node refutes.
"""
import csv, glob, os, random, statistics as st, sys

B_BOOT, SEED, STEP = 2000, 20261128, 15.0
CELLS = ["T1_solo_spin0", "T1_solo_spin1", "T1_stream_spin1", "T1_d1_spin0", "T1_d1_spin1", "T1_fma_spin1", "T1_g8k_spin1"]
PT_BITS = 0x4 | 0x8 | 0x20 | 0x40 | 0x80
POOL = ("CLEAN", "TENANT_IDLE")


def fnum(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def ci(vals):
    if len(vals) < 2:
        return (st.median(vals) if vals else float("nan")), float("nan"), float("nan")
    rng = random.Random(SEED)
    bs = sorted(st.median([rng.choice(vals) for _ in vals]) for _ in range(B_BOOT))
    return st.median(vals), bs[int(0.025 * B_BOOT)], bs[int(0.975 * B_BOOT) - 1]


def ratio_ci(A, B):
    if len(A) < 2 or len(B) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(SEED)
    bs = sorted(st.median([rng.choice(A) for _ in A]) / st.median([rng.choice(B) for _ in B]) for _ in range(B_BOOT))
    return st.median(A) / st.median(B), bs[int(0.025 * B_BOOT)], bs[int(0.975 * B_BOOT) - 1]


def read_proc(d):
    p = {"solo_cpn": [], "co_cpn": [], "solo_ms": [], "co_ms": [], "co_pts": [], "all_pts": []}
    for r in csv.DictReader(open(os.path.join(d, "results.csv"))):
        ph = r.get("phase")
        if ph not in ("solo", "co"):
            continue
        c, m, t = fnum(r.get("clkA_spin_cpn")), fnum(r.get("hp_ms_median")), fnum(r.get("mono_hp_start_ns"))
        if c is not None:
            p[ph + "_cpn"].append(c)
            if t is not None:
                p["all_pts"].append((t, 1000.0 * c))
            if ph == "co" and t is not None:
                p["co_pts"].append((t, 1000.0 * c))
        if m is not None:
            p[ph + "_ms"].append(m)
    return p


def read_clk(batch):
    """{gpu_index: ([(mono, mhz, reasons)], U_ns or None)}"""
    out = {}
    for f in glob.glob(os.path.join(batch, "*.clk*")):
        gi = f.rsplit(".clk", 1)[1]
        ser, U = [], None
        for ln in open(f, errors="replace"):
            w = ln.split()
            if len(w) >= 4 and w[0] == "CLK":
                ser.append((int(w[1]), float(w[2]), int(w[3], 16)))
            elif w and w[0] == "CLK_STATS":
                for kv in w[1:]:
                    if kv.startswith("median_driver_update_us="):
                        u = fnum(kv.split("=")[1])
                        U = u * 1000.0 if u else None
        out[gi] = (sorted(ser), U)
    return out


def at(ser, t):
    v = None
    for tt, mhz, rs in ser:
        if tt > t:
            break
        v = (mhz, rs)
    return v


CAL_MIN = 0.95


def calibrate(procs, clk):
    """Absolute spin calibration: per NVML update interval U, mean spin MHz vs NVML SM MHz within one STEP.
    Returns (agree, n_intervals)."""
    agree = n = 0
    for gi, p in procs:
        ser, U = clk.get(gi, ([], None))
        if not ser or not U:
            continue
        bins = {}
        for tt, s in p["all_pts"]:
            bins.setdefault(int(tt // U), []).append((tt, s))
        for pts in bins.values():
            v = at(ser, pts[0][0])
            if v is None:
                continue
            n += 1
            agree += abs(st.mean(s for _, s in pts) - v[0]) <= STEP
    return agree, n


def pos_control(procs, clk, emit):
    """procs: [(gpu_index, proc)] for T1_g8k_spin1."""
    spin, nv, reason, bad_int, n_int = [], [], False, 0, 0
    for gi, p in procs:
        ser, U = clk.get(gi, ([], None))
        if not ser or not U or not p["co_pts"]:
            continue
        for t, s in p["co_pts"]:
            v = at(ser, t)
            if v is None:
                continue
            spin.append(s); nv.append(v[0]); reason |= bool(v[1] & PT_BITS)
        bins = {}
        for t, s in p["co_pts"]:
            bins.setdefault(int(t // U), []).append((t, s))
        for k, pts in bins.items():
            v = at(ser, pts[0][0])
            if v is None:
                continue
            n_int += 1
            if abs(st.mean(s for _, s in pts) - v[0]) > STEP:
                bad_int += 1
    if not spin:
        emit("POS g8k: no co blocks with both spin and NVML -> VOID")
        return "VOID"
    sl, nl = st.median(spin) < 1980 - STEP, st.median(nv) < 1980 - STEP
    emit(f"POS g8k spin_med={st.median(spin):.0f} MHz nvml_med={st.median(nv):.0f} MHz intervals={n_int} disagree={bad_int} "
         f"power_or_thermal_reason={'yes' if reason else 'no'}")
    if not sl and not nl:
        return "NOT_EXERCISED"
    if sl and not nl:
        return "NVML_BLIND"
    if sl and nl and bad_int == 0 and n_int > 0 and reason:
        return "PASS"
    return "VOID"


def score(batch, emit=print):
    idx = list(csv.DictReader(open(os.path.join(batch, "index.csv"))))
    by, excl = {c: [] for c in CELLS}, 0
    for r in idx:
        if r.get("cell") not in by or r.get("status") != "OK":
            continue
        if r.get("label") not in POOL:
            excl += 1
            continue
        d = os.path.join(batch, r["subdir"])
        if os.path.isfile(os.path.join(d, "results.csv")):
            by[r["cell"]].append((r.get("gpu_index", ""), read_proc(d)))
    emit(f"T1 score batch={os.path.basename(os.path.normpath(batch))} pool={'/'.join(POOL)} excluded={excl} B={B_BOOT} seed={SEED}")
    for c in CELLS:
        emit(f"N {c} processes={len(by[c])}")
    P = lambda c: [p for _, p in by[c]]
    drops = lambda c: [1 - st.median(p["co_cpn"]) / st.median(p["solo_cpn"]) for p in P(c) if p["co_cpn"] and p["solo_cpn"]]
    void = []
    clk = read_clk(batch)
    for c in CELLS:
        if not c.endswith("spin1"):
            continue
        a, n = calibrate(by[c], clk)
        f = a / n if n else 0.0
        gate = c != "T1_g8k_spin1"   # g8k agreement is the POS test itself (NVML_BLIND must stay possible)
        emit(f"CAL {c} agree={a}/{n} frac={f:.3f} need>={CAL_MIN} {'gate' if gate else 'info'}")
        if gate and f < CAL_MIN and "CAL" not in void:
            void.append("CAL")
    pos = pos_control(by["T1_g8k_spin1"], clk, emit)
    emit(f"POS result={pos}")
    if pos == "VOID":
        void.append("POS")
    ne, nl, nu = ratio_ci([st.median(p["solo_ms"]) for p in P("T1_solo_spin1") if p["solo_ms"]],
                          [st.median(p["solo_ms"]) for p in P("T1_solo_spin0") if p["solo_ms"]])
    emit(f"NEG solo hp_ms spin1/spin0={ne:.4f} [{nl:.4f}, {nu:.4f}] need inside [0.98, 1.02]")
    if not (nl >= 0.98 and nu <= 1.02):
        void.append("NEG_SOLO")
    sl_ = lambda c: [st.median(p["co_ms"]) / st.median(p["solo_ms"]) for p in P(c) if p["co_ms"] and p["solo_ms"]]
    se, sl, su = ratio_ci(sl_("T1_d1_spin1"), sl_("T1_d1_spin0"))
    emit(f"NEG d1 slowdown spin1/spin0={se:.4f} [{sl:.4f}, {su:.4f}] need inside [0.98, 1.02]")
    if not (sl >= 0.98 and su <= 1.02):
        void.append("NEG_D1")
    for c, tag in (("T1_fma_spin1", "INFO fma"), ("T1_stream_spin1", "INFO stream")):
        a, b, cc = ci(drops(c))
        emit(f"{tag} drop={a:.4f} [{b:.4f}, {cc:.4f}]")
    de, dl, du = ci(drops("T1_d1_spin1"))
    emit(f"T1 d1 drop={de:.4f} [{dl:.4f}, {du:.4f}] overlaps_[0.066,0.086]={'yes' if dl <= 0.086 and du >= 0.066 else 'no'}")
    if void:
        v = "VOID (" + ",".join(void) + ")"
    elif du < 0.01:
        v = "REFUTED"
    elif dl >= 0.01:
        v = "SUPPORTED"
    else:
        v = "INCONCLUSIVE"
    if pos == "NVML_BLIND":
        v += " [NVML_BLIND]"
    if pos == "NOT_EXERCISED" and not void:
        emit("POS not exercised: GEMM 8192 caused no drop. Evidence that NVML can see drops: 9 Nov CONFIRM B n2, our GPU "
             "ee335748 down to 1755 MHz with reason 0x4 x446 (_private/roadmap/TENANT_CLAIMS_2026-11-28.md:26; "
             "w50/pilot_7f2fa3d_gpu02/power.csv)")
        v = f"POSITIVE_NOT_EXERCISED (D1 {v}) [CAL_PASS]"
    emit(f"VERDICT {v} batch {os.path.basename(os.path.normpath(batch))}")
    return v


def selftest():
    import tempfile
    hdr = "cell,cycle,subdir,exit_code,label,duration_s,gpu_uuid,status,attempt,flags,pid,proc_starttime,gpu_index"

    def make(d1_drop, g8k_spin=1650.0, g8k_nvml=1650.0, g8k_reason=0x4, spin_cost=0.0, co_cost=0.0, cal_off=0.0):
        tmp = tempfile.mkdtemp(prefix="t1st_")
        rows, k, rng, t = [], 0, random.Random(1), 10_000_000_000
        clk = [f"CLK {t - 1} 1980 0x0"]
        for c in CELLS:
            for j in range(8):
                k += 1
                sub = f"p{k}"
                os.makedirs(os.path.join(tmp, sub))
                drop = {"T1_d1": d1_drop, "T1_fma": 0.0, "T1_stream": 0.02}.get(c[:6] if c.startswith("T1_d1") else c[:7], 0.0)
                if c.startswith("T1_d1"): drop = d1_drop
                with open(os.path.join(tmp, sub, "results.csv"), "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["block", "phase", "hp_ms_median", "clkA_spin_cpn", "mono_hp_start_ns"])
                    for b in range(16):
                        co = bool(b & 1) and not c.startswith("T1_solo")
                        e = 1 + rng.gauss(0, 0.002)
                        cost = (spin_cost if c.endswith("spin1") else 0) + (co_cost if (c.endswith("spin1") and co) else 0)
                        t += 50_000_000
                        if c == "T1_g8k_spin1":
                            cpn = (g8k_spin if co else 1980.0) / 1000.0
                            if co:
                                clk.append(f"CLK {t - 1000} {g8k_nvml:.0f} 0x{g8k_reason:x}")
                                clk.append(f"CLK {t + 20_000_000} 1980 0x0")
                        else:
                            cpn = 1.98 * (1 - (drop if co else 0)) * e
                            if c.endswith("spin1"):   # NVML sees the true clock; cal_off plants a spin/NVML offset
                                clk.append(f"CLK {t - 1000} {1000 * cpn + (cal_off if c == 'T1_d1_spin1' else 0):.0f} 0x0")
                                clk.append(f"CLK {t + 20_000_000} 1980 0x0")
                        w.writerow([b, "co" if co else "solo", f"{0.17 * (1.9 if co else 1.0) * (1 + cost) * e:.6f}",
                                    f"{cpn:.6f}" if c.endswith("spin1") else "", t])
                rows.append(f"{c},1,{sub},0,TENANT_IDLE,1,GPU-x,OK,1,,{1000 + k},{k},0")
        open(os.path.join(tmp, "index.csv"), "w").write(hdr + "\n" + "\n".join(rows) + "\n")
        open(os.path.join(tmp, "gpuwatch.txt.clk0"), "w").write(
            "\n".join(clk) + "\nCLK_STATS polls=1 changes=1 change_rate_hz=1 median_call_us=5 median_driver_update_us=10000\n")
        return tmp

    q = lambda s: None
    cases = [("supported, POS pass", make(0.07), "SUPPORTED"),
             ("PLANTED refuted 0.2%", make(0.002), "REFUTED"),
             ("PLANTED POS disagreement (spin 1650, NVML 1800)", make(0.07, g8k_nvml=1800.0), "VOID (POS)"),
             ("PLANTED POS no power/thermal reason", make(0.07, g8k_reason=0x0), "VOID (POS)"),
             ("POS NVML blind (spin 1650, NVML 1980)", make(0.07, g8k_nvml=1980.0, g8k_reason=0x0), "SUPPORTED [NVML_BLIND]"),
             ("POS not exercised (spin and NVML 1980)", make(0.07, g8k_spin=1980.0, g8k_nvml=1980.0, g8k_reason=0x0),
              "POSITIVE_NOT_EXERCISED (D1 SUPPORTED) [CAL_PASS]"),
             ("PLANTED not exercised + D1 no drop", make(0.0, g8k_spin=1980.0, g8k_nvml=1980.0, g8k_reason=0x0),
              "POSITIVE_NOT_EXERCISED (D1 REFUTED) [CAL_PASS]"),
             ("PLANTED spin miscalibrated vs NVML by 50 MHz in d1", make(0.07, cal_off=50.0), "VOID (CAL)"),
             ("PLANTED NVML drops, spin does not", make(0.07, g8k_spin=1980.0, g8k_nvml=1650.0), "VOID (POS)"),
             ("PLANTED spin perturbs solo P1 +5%", make(0.07, spin_cost=0.05), "VOID (NEG_SOLO)"),
             ("PLANTED spin changes D1 harm +5%", make(0.07, co_cost=0.05), "VOID (NEG_D1)")]
    bad = 0
    for name, d, want in cases:
        got = score(d, emit=q)
        ok = got == want
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} t1 selftest: {name}: got {got!r} want {want!r}")
    print(f"T1_SELFTEST {'FAIL' if bad else 'PASS'} ({len(cases)} cases)")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    if len(sys.argv) != 2:
        sys.exit("usage: t1_score.py BATCH_DIR | --selftest")
    v = score(sys.argv[1])
    sys.exit(0 if not v.startswith("VOID") else 2)
