#!/usr/bin/env python3
# rw_score.py <batch> [<batch node 2>] | --selftest   (stdlib only)
# RW / GAP, implements docs/prereg/RW_2026-11-09.md incl. Amendment 2 (conservation premise check, self-measured K).
# The Amendment-1 Kingman probe fit and the straight-line Rr are printed as DESCRIPTIVE only. Reuses analysis/pairs4/pairs4_score.py (read_proc, slope, ci).
import csv, json, math, os, random, statistics, sys, tempfile

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, "..", "pairs4")):
    if os.path.isfile(os.path.join(_p, "pairs4_score.py")) and _p not in sys.path: sys.path.insert(0, _p)
import pairs4_score as P4

B_BOOT, SEED = 10000, 1
CTL_MAX, AXIS_TOL, MIN_PROCS, RR_MAX, G_MIN = 0.002, 0.02, 5, 1.5, 2.0
CELLS = ["rw_g_ctl", "rw_g_str", "rw_g_gu", "rw_p_str", "rw_p_gu", "rw_p_ctl"]
CTLS = ("rw_g_ctl", "rw_p_ctl")
SAT_FRAC, H_MAX = 0.85, 1.5   # Amendment 2: saturation threshold (x B_peak); hidden-traffic factor limit
B_PEAK, HP_BYTES, RHO_MAX = 3.35e12, 37748736, 0.95   # B/s; gemm512 DRAM bytes per call (36 MiB); rho_g limit
GEMM = ("rw_g_ctl", "rw_g_str", "rw_g_gu")
SCORER_COMMIT = None
MEMFAIL = {}   # cell -> processes with runner status MEM_FAIL (named in void reasons only)


class Bad(Exception): pass
def fin(x): return isinstance(x, (int, float)) and math.isfinite(x)
def fmt(x): return "NA" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))
def mean(v):
    v = [x for x in v if x is not None]
    return statistics.fmean(v) if v else None


def load(batch):
    root = os.path.normpath(os.path.join(batch, "..", ".."))
    cp = os.path.join(root, "COMMIT")
    commit = open(cp).read().strip() if os.path.isfile(cp) else None
    idx = list(csv.DictReader(open(os.path.join(batch, "index.csv"))))
    stray = sorted({r["cell"] for r in idx} - set(CELLS))
    if stray: raise Bad(f"cells not in rw_cells.md: {stray[:5]}")
    if commit != SCORER_COMMIT: raise Bad(f"deploy COMMIT {commit} != scorer COMMIT {SCORER_COMMIT}")
    kept = sorted({r["label"] for r in idx if r["label"] != "CONTAMINATED"})
    pool = "CLEAN" if "CLEAN" in kept else (kept[0] if kept else "NONE")
    by = {}
    MEMFAIL.clear()
    for r in idx:
        if r.get("status") == "MEM_FAIL": MEMFAIL[r["cell"]] = MEMFAIL.get(r["cell"], 0) + 1
        if r["label"] != pool: continue
        d = os.path.join(batch, r["subdir"])
        if not os.path.isfile(os.path.join(d, "results.csv")): continue
        p = P4.read_proc(d)
        rows = list(csv.DictReader(open(os.path.join(d, "results.csv"))))
        summ = [x for x in rows if x.get("phase") == "summary"]
        k = P4.fnum(summ[-1].get("clock_ratio_A")) if summ else None
        p["kappa"] = k
        p["smem"] = p["s1"] + 1 - 1 / k if fin(p["s1"]) and fin(k) and k else None
        p["gbps"] = mean([P4.fnum(x.get("be_gbps")) for x in rows if x.get("phase") == "co"])   # GB/s (1e9 B/s)
        lp = os.path.join(d, "launches.csv"); sm = []
        if os.path.isfile(lp):
            sb = {x.get("block") for x in rows if x.get("phase") == "solo"}
            sm = [P4.fnum(x.get("hp_ms")) for x in csv.DictReader(open(lp)) if x.get("phase") == "solo" and x.get("block") in sb]
        p["solo_ms"] = mean(sm)   # axis-1 solo time per call (ms)
        try:
            meta = json.load(open(os.path.join(d, "meta.json"))); hp = meta.get("hp") if isinstance(meta.get("hp"), dict) else {}
        except (OSError, ValueError): hp = {}
        p["arr"] = P4.fnum(hp.get("bytes_per_array"))   # copy probe: per call reads one array and writes the other
        by.setdefault(r["cell"], []).append(p)
    return commit, pool, by


def gates(by, rng):
    reasons = []
    for c in CELLS:
        ps = by.get(c, [])
        if len(ps) < MIN_PROCS: reasons.append(f"{c}: {len(ps)} valid processes < {MIN_PROCS}" + (f" (MEM_FAIL x{MEMFAIL[c]})" if MEMFAIL.get(c) else "")); continue
        if any(p["g7"] for p in ps): reasons.append(f"{c}: G7_CLOCK_DRIFT"); continue
        a1, a2 = mean([p["s1"] for p in ps]), mean([p["s2"] for p in ps])
        if not (fin(a1) and fin(a2)): reasons.append(f"{c}: axis NA ax1={fmt(a1)} ax2={fmt(a2)}"); continue
        if c in CTLS:
            if abs(a1) > CTL_MAX or abs(a2) > CTL_MAX: reasons.append(f"{c}: |s| ax1={fmt(a1)} ax2={fmt(a2)} > {CTL_MAX}")
            pts = [(p["start"], p["s2"]) for p in ps if p["start"] is not None and p["s2"] is not None]
            lo, hi = P4.ci([P4.slope([rng.choice(pts) for _ in pts]) for _ in range(B_BOOT)] if len(pts) >= 3 else [])
            if not (lo is not None and lo <= 0 <= hi): reasons.append(f"{c}: drift slope CI [{fmt(lo)},{fmt(hi)}] excludes 0 or NA")
        elif abs(a1 - a2) / (1 + a2) > AXIS_TOL: reasons.append(f"{c}: axis gate ax1={fmt(a1)} ax2={fmt(a2)}")
    return reasons


def f(r): return r / (1 - r)
def finv(y): return y / (1 + y)


def stats(by):
    """Amendment 1. Returns a dict; any undefined quantity stays None."""
    sm = lambda c: mean([p["smem"] for p in by[c]])
    s = lambda c: mean([p["s1"] for p in by[c]])
    o = dict.fromkeys(("G", "Rr", "Rr_lin", "Rs", "Rg", "Bp", "Bh", "a", "rho_s", "rho_g", "K", "Gadj"))
    try:
        o["G"] = sm("rw_g_gu") / sm("rw_g_str")
        o["Rr_lin"] = (s("rw_p_gu") - s("rw_p_ctl")) / (s("rw_p_str") - s("rw_p_ctl"))
        o["Rs"] = mean([p["gbps"] for p in by["rw_p_str"]]) * 1e9                                       # B/s
        o["Bp"] = mean([2 * p["arr"] / (p["solo_ms"] * 1e-3) for p in by["rw_p_ctl"] if fin(p["arr"]) and fin(p["solo_ms"]) and p["solo_ms"] > 0])
        o["Bh"] = HP_BYTES / (mean([p["solo_ms"] for c in GEMM for p in by[c]]) * 1e-3)
        rho_d = (o["Rs"] + o["Bp"]) / B_PEAK
        if not 0 < rho_d < 1: return o
        o["a"] = s("rw_p_str") / f(rho_d)
        Rx = lambda sx: finv(sx / o["a"]) * B_PEAK - o["Bp"]   # inverse of s = a rho/(1-rho), rho = (R + Bp)/B_peak
        o["Rg"] = Rx(s("rw_p_gu")); Rs_k = Rx(s("rw_p_str"))     # Rs_k == Rs (fit point)
        o["Rr"] = o["Rg"] / Rs_k
        o["rho_s"] = (Rs_k + o["Bh"]) / B_PEAK; o["rho_g"] = (o["Rg"] + o["Bh"]) / B_PEAK
        if not (0 < o["rho_s"] < 1 and 0 < o["rho_g"] < 1): return o
        o["K"] = f(o["rho_g"]) / f(o["rho_s"]); o["Gadj"] = o["G"] / o["K"]
    except (TypeError, ZeroDivisionError, ValueError):
        pass
    return o


def decide(by):
    """Amendment 2 decision quantities (B/s); None where undefined."""
    s2 = lambda c: mean([p["s2"] for p in by[c]])
    sm = lambda c: mean([p["smem"] for p in by[c]])
    nb = lambda c: mean([p["gbps"] for p in by[c]])
    o = dict.fromkeys(("Bp", "Bp_s", "Bp_g", "Bnb_s", "Bnb_g", "T_s", "T_g", "C", "h", "Bh", "rho_s", "rho_g", "G", "K", "Gadj"))
    try:
        o["Bp"] = mean([2 * p["arr"] / (p["solo_ms"] * 1e-3) for p in by["rw_p_ctl"] if fin(p["arr"]) and fin(p["solo_ms"]) and p["solo_ms"] > 0])
        o["Bp_s"] = o["Bp"] / (1 + s2("rw_p_str")); o["Bp_g"] = o["Bp"] / (1 + s2("rw_p_gu"))   # probe co-run rate
        o["Bnb_s"] = nb("rw_p_str") * 1e9; o["Bnb_g"] = nb("rw_p_gu") * 1e9                       # nominal bytes
        o["T_s"] = o["Bp_s"] + o["Bnb_s"]; o["T_g"] = o["Bp_g"] + o["Bnb_g"]; o["C"] = o["T_s"]
        o["h"] = (o["C"] - o["Bp_g"]) / o["Bnb_g"]
    except (TypeError, ZeroDivisionError, ValueError): pass
    try:
        o["G"] = sm("rw_g_gu") / sm("rw_g_str")
        o["Bh"] = HP_BYTES / (mean([p["solo_ms"] for c in GEMM for p in by[c]]) * 1e-3)
        o["rho_s"] = (nb("rw_g_str") * 1e9 + o["Bh"]) / B_PEAK; o["rho_g"] = (nb("rw_g_gu") * 1e9 + o["Bh"]) / B_PEAK
        if 0 < o["rho_s"] < 1 and 0 < o["rho_g"] < 1:
            o["K"] = f(o["rho_g"]) / f(o["rho_s"]); o["Gadj"] = o["G"] / o["K"]
    except (TypeError, ZeroDivisionError, ValueError): pass
    return o


def score(batch, out=print, nboot=None):
    rng = random.Random(SEED)
    global B_BOOT
    if nboot: B_BOOT = nboot
    try: commit, pool, by = load(batch)
    except Bad as e: out(f"PROVENANCE FAIL: {e}"); return 2, None
    out(f"batch {batch} commit={commit} pool={pool}")
    for c in CELLS:
        ps = by.get(c, [])
        out(f"  {c}: n={len(ps)} s1={fmt(mean([p['s1'] for p in ps]))} s2={fmt(mean([p['s2'] for p in ps]))} "
            f"kappa={fmt(mean([p['kappa'] for p in ps]))} s_mem={fmt(mean([p['smem'] for p in ps]))} be_gbps={fmt(mean([p['gbps'] for p in ps]))}")
    reasons = gates(by, rng)
    if reasons:
        out(f"VOID: {reasons}"); out("VERDICT INCONCLUSIVE"); return 0, "INCONCLUSIVE"
    o, k1 = decide(by), stats(by)
    dk = ("T_s", "T_g", "C", "h", "G", "K", "Gadj", "rho_s", "rho_g")
    kk = ("Rs", "Rg", "Rr", "Rr_lin")
    bs = {k: [] for k in dk + kk}
    for _ in range(B_BOOT):
        bb = {c: [rng.choice(by[c]) for _ in by[c]] for c in CELLS}
        ob, kb = decide(bb), stats(bb)
        for k in dk:
            if fin(ob[k]): bs[k].append(ob[k])
        for k in kk:
            if fin(kb[k]): bs[k].append(kb[k])
    ci = {k: P4.ci(bs[k]) for k in bs}
    sc = lambda x, d: x / d if fin(x) else x
    L = lambda src, k, d=1.0, u="": f"{k}={fmt(sc(src[k], d))}{u} [{fmt(sc(ci[k][0], d))},{fmt(sc(ci[k][1], d))}]"
    T = lambda k: L(o, k, 1e12, " TB/s")
    out(f"B_peak={B_PEAK / 1e12} TB/s  B_probe_solo={fmt(sc(o['Bp'], 1e12))} TB/s  B_hp_solo={fmt(sc(o['Bh'], 1e12))} TB/s")
    out(f"premise: B_p'(str)={fmt(sc(o['Bp_s'], 1e12))} B_nb(str)={fmt(sc(o['Bnb_s'], 1e12))} B_p'(gu)={fmt(sc(o['Bp_g'], 1e12))} B_nb(gu)={fmt(sc(o['Bnb_g'], 1e12))} TB/s")
    out("  ".join([T("T_s"), T("T_g"), T("C"), L(o, "h")]))
    out("  ".join([L(o, "G"), L(o, "K"), L(o, "Gadj"), L(o, "rho_s"), L(o, "rho_g")]))
    out("DESCRIPTIVE (Amendment 1 Kingman probe fit, not decided on): " + "  ".join(
        [L(k1, "Rs", 1e12, " TB/s"), L(k1, "Rg", 1e12, " TB/s"), L(k1, "Rr"), L(k1, "Rr_lin") + " (straight line)"]))
    sat = SAT_FRAC * B_PEAK
    pneed, gneed = ("T_s", "T_g", "C", "h"), ("G", "rho_s", "rho_g", "K", "Gadj")
    if not all(fin(o[k]) for k in pneed):
        out("premise INCONCLUSIVE: non-finite " + " ".join(f"{k}={fmt(o[k])}" for k in pneed if not fin(o[k]))); v = "INCONCLUSIVE"
    elif o["T_s"] < sat or o["T_g"] < sat:
        out(f"premise INCONCLUSIVE: total below {SAT_FRAC} x B_peak = {sat / 1e12:.4f} TB/s"); v = "INCONCLUSIVE"
    elif o["h"] >= H_MAX: v = "PREMISE_FAILED"
    elif not all(fin(o[k]) for k in gneed):
        out("non-finite: " + " ".join(f"{k}={fmt(o[k])}" for k in gneed if not fin(o[k]))); v = "INCONCLUSIVE"
    elif o["rho_g"] >= RHO_MAX: out(f"rho_g={fmt(o['rho_g'])} >= {RHO_MAX}"); v = "INCONCLUSIVE"
    elif o["Gadj"] < G_MIN: v = "GAP_SMALL"
    else: v = "GAP_STANDS"
    out(f"VERDICT {v}")
    return 0, v


# ---- selftest: synthetic batches on the real results/launches schema ----
def _proc(d, cell, s, kappa, gbps, start, nan=False, solo_ms=1.0):
    os.makedirs(d)
    meta = {"start_wall_ns": start, "cell": cell}
    if cell.startswith("rw_p_"): meta["hp"] = {"name": "copy64", "kind": "copy", "bytes_per_array": 67108864}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    hdr = open(os.path.join(_here, "..", "pairs4", "fixtures", "pairs4_results_header.csv")).readline().strip().split(",") \
        if os.path.isfile(os.path.join(_here, "..", "pairs4", "fixtures", "pairs4_results_header.csv")) else \
        open(os.path.join(_here, "fixtures", "pairs4_results_header.csv")).readline().strip().split(",")
    co_ms = float("nan") if nan else solo_ms * (1.0 + s)
    with open(os.path.join(d, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr, extrasaction="ignore"); w.writeheader()
        for b, ph, ms in ((0, "solo", solo_ms), (1, "co", co_ms), (2, "co", co_ms)):
            w.writerow({"cell": cell, "block": b, "phase": ph, "n_launch": 10, "t_hp_start_ns": 0,
                        "t_hp_stop_ns": int(ms * 1e7) if fin(ms) else 0, "be_gbps": gbps if ph == "co" else "", "be_valid": 1})
        w.writerow({"cell": cell, "block": 3, "phase": "summary", "slowdown": s, "clock_ratio_A": kappa})
    with open(os.path.join(d, "launches.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["block", "phase", "hp_ms"])
        for b, ph, ms in ((0, "solo", solo_ms), (1, "co", co_ms), (2, "co", co_ms)):
            for _ in range(10): w.writerow([b, ph, ms])


def _batch(tmp, spec, commit="TEST", extra=None):
    root = tempfile.mkdtemp(dir=tmp); batch = os.path.join(root, "runs", "pilot_x_g0")
    os.makedirs(batch); open(os.path.join(root, "COMMIT"), "w").write(commit)
    rows, rnd = [], random.Random(7)
    for c in CELLS + ([extra] if extra else []):
        s, kappa, gbps = spec.get(c, (0.0, 1.0, 0.0))
        n = 4 if spec.get("_short") == c else 6
        for i in range(n):
            sub = f"{c}_{i}"; e = rnd.uniform(-1e-4, 1e-4) if c in CTLS else rnd.uniform(-0.002, 0.002)
            _proc(os.path.join(batch, sub), c, s + e if fin(s) else s, kappa, gbps, 1000 * i + rnd.randint(0, 999), nan=not fin(s),
                  solo_ms=spec.get("_psolo", PSOLO) if c.startswith("rw_p_") else spec.get("_gsolo", 1.0))
            rows.append({"cell": c, "label": "CLEAN", "subdir": sub, "cycle": i + 1, "exit_code": "0"})
    with open(os.path.join(batch, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "label", "subdir", "cycle", "exit_code"]); w.writeheader(); w.writerows(rows)
    return batch


PSOLO = 2 * 67108864 / 1.0e12 * 1e3   # ms


def selftest():
    global SCORER_COMMIT
    SCORER_COMMIT = "TEST"
    tmp = tempfile.mkdtemp()
    # Amendment 2 fixture. Probe solo PSOLO -> B_probe_solo = 2 x 64 MiB / t = 1.0e12 B/s. Probe cells: str s=0.5,
    # be 2300 GB/s -> T_s = 0.667 + 2.300 = 2.967 TB/s (>= 0.85 x 3.35 = 2.8475); gu s=0.6 -> B_p' = 0.625, be 2342 GB/s
    # -> T_g = 2.967, h = (2.967 - 0.625)/2.342 = 1.00. gemm512 solo 1 ms -> B_hp_solo = 0.0377 TB/s; g_str be 1200 GB/s
    # -> rho_s = 0.3695; g_gu be 2097.6 GB/s -> rho_g = 0.6374, K = 3.00. G = s_mem(gu)/s_mem(str) (kappa 1).
    base = {"rw_p_str": (0.50, 1.0, 2300.0), "rw_p_gu": (0.60, 1.0, 2342.0), "rw_g_str": (0.10, 1.0, 1200.0)}
    G14 = (1.40, 1.0, 2097.6); G5 = (0.50, 1.0, 2097.6)
    # h = 1.6 needs the probe to dominate (T_g by nominal bytes must still be >= 0.85 peak): B_probe_solo = 2.5e12,
    # str s=0.1 be 1227 -> T_s = 3.500; gu s=0.3 -> B_p' = 1.923, be 980 -> T_g = 2.903, h = (3.500-1.923)/0.980 = 1.61
    hi = {"_psolo": 2 * 67108864 / 2.5e12 * 1e3, "rw_p_str": (0.10, 1.0, 1227.0), "rw_p_gu": (0.30, 1.0, 980.0)}
    cases = [
        ("h = 1.0 -> not PREMISE_FAILED; G=14, K=3 -> GAP_STANDS", dict(base, rw_g_gu=G14), 0, "GAP_STANDS"),
        ("G=5, K=3 -> GAP_SMALL", dict(base, rw_g_gu=G5), 0, "GAP_SMALL"),
        ("h = 1.6 -> PREMISE_FAILED", dict(base, rw_g_gu=G14, **hi), 0, "PREMISE_FAILED"),
        ("total below 0.85 x peak -> premise INCONCLUSIVE", dict(base, rw_g_gu=G14, rw_p_str=(0.50, 1.0, 1500.0)), 0, "INCONCLUSIVE"),
        ("rho_g >= 0.95 -> INCONCLUSIVE", dict(base, rw_g_gu=(1.40, 1.0, 3200.0)), 0, "INCONCLUSIVE"),
        ("NaN -> INCONCLUSIVE", dict(base, rw_g_gu=(1.40, float("nan"), 2097.6)), 0, "INCONCLUSIVE"),
        ("voided cell (4 procs)", dict(base, rw_g_gu=G14, _short="rw_g_gu"), 0, "INCONCLUSIVE"),
        ("voided control |s|", dict(base, rw_g_gu=G14, rw_g_ctl=(0.01, 1.0, 0.0)), 0, "INCONCLUSIVE"),
    ]
    ok = True
    for name, spec, ec, want in cases:
        lines = []
        rc, v = score(_batch(tmp, spec), out=lines.append, nboot=200)
        good = rc == ec and v == want; ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: rc={rc} verdict={v}")
        if not good: print("\n".join(lines))
    for name, kw in (("stray cell -> exit 2", {"extra": "ca_gemm512_ctl"}), ("commit mismatch -> exit 2", {"commit": "OTHER"})):
        rc, v = score(_batch(tmp, dict(base, rw_g_gu=G14), **kw), out=lambda s: None, nboot=50)
        good = rc == 2; ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: rc={rc}")
    for name, vs, want in (("cross: both GAP_STANDS -> CONFIRMED", ["GAP_STANDS", "GAP_STANDS"], "CONFIRMED"),
                           ("cross: any GAP_SMALL -> NOT CONFIRMED", ["GAP_STANDS", "GAP_SMALL"], "NOT CONFIRMED"),
                           ("cross: GAP_STANDS + INCONCLUSIVE -> ONE-NODE", ["GAP_STANDS", "INCONCLUSIVE"], "ONE-NODE")):
        good = cross(vs) == want; ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}")
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


def cross(vs):
    if len(vs) < 2: return f"single node: {vs[0]}"
    if all(v == "GAP_STANDS" for v in vs): return "CONFIRMED"
    if "GAP_SMALL" in vs: return "NOT CONFIRMED"
    if "GAP_STANDS" in vs: return "ONE-NODE"
    return "INCONCLUSIVE"


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: sys.exit(selftest())
    if len(sys.argv) not in (2, 3): print("usage: rw_score.py <batch> [<batch node 2>] | --selftest"); sys.exit(1)
    cp = os.path.join(_here, "COMMIT")
    SCORER_COMMIT = open(cp).read().strip() if os.path.isfile(cp) else None
    res = [score(b) for b in sys.argv[1:]]
    if any(rc == 2 for rc, _ in res): sys.exit(2)
    print(f"CROSS-NODE: {cross([v for _, v in res])}")
