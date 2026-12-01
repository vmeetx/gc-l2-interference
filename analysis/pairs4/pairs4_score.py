#!/usr/bin/env python3
# pairs4_score.py BATCH_DIR | --selftest   (stdlib only; python3 -I safe)
# PAIRS4b scorer: docs/prereg/PAIRS4b_2026-11-08.md (on top of PAIRS4_2026-11-08.md + Amendments 1-2).
# Estimand: MEAN per-launch time on both clocks (axis 1 CUDA events, axis 2 globaltimer spans); median = sensitivity only.
import csv, json, os, random, statistics, sys

B_BOOT, SEED = 10000, 1
CELLS = ["pr_P1_P2", "pr_P1_D1", "pr_P1_D2", "pr_P2_D1", "pr_P2_D2", "pr_D2_D1"]
# prereg Matchings: (a) {P1,D1}+{P2,D2}; (b) {P1,P2}+{D1,D2}; (c) {P1,D2}+{P2,D1}. Sequential = 4.
MATCHINGS = {"a": ("pr_P1_D1", "pr_P2_D2"), "b": ("pr_P1_P2", "pr_D2_D1"), "c": ("pr_P1_D2", "pr_P2_D1")}
C_SEQ = 4.0
R_COMP = "a"
# Frozen s-hat by cell (protected s, neighbour s), PAIRS4b: mean-based, from job 45972.
SHAT = {"pr_P1_P2": (0.122, 0.123), "pr_P1_D1": (0.939, 0.162), "pr_P1_D2": (0.488, 0.178),
        "pr_P2_D1": (1.102, 0.203), "pr_P2_D2": (0.530, 0.175), "pr_D2_D1": (1.006, 0.294)}
PRED_C = {"a": 2.9697, "b": 2.7718, "c": 3.0170}   # asserted to 3 decimals
EXPLORATORY = ["pr_D1_D2"]          # outside the decision: both sides' s and their ratio
ANCHOR = ("pr_P1_D1", 0.90, 1.02)   # PAIRS4b: protected s on axis 2, else VOID
CTL_MAX = 0.002                     # |ctl_none s| (Amendment 1), else VOID
AXIS_TOL = 0.02
D_MIN = 0.05


def T(s_hp, s_be):
    if s_hp is None or s_be is None: return None
    a, b = 1 + max(s_hp, s_be), 1 + min(s_hp, s_be)
    return 1 + b - b / a


def Cof(S):  # S: cell -> (s_hp, s_be) or missing; returns matching -> C or None
    C = {}
    for k, pair in MATCHINGS.items():
        ts = [T(*S[c]) if c in S else None for c in pair]
        C[k] = None if None in ts else sum(ts)
    return C


R_OURS = min(Cof(SHAT), key=lambda k: Cof(SHAT)[k])


def fnum(x):
    try:
        v = float(x); return v if v == v else None
    except (TypeError, ValueError):
        return None


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def read_proc(d):
    m = json.load(open(os.path.join(d, "meta.json")))
    rows = list(csv.DictReader(open(os.path.join(d, "results.csv"))))
    co = [r for r in rows if r.get("phase") == "co" and r.get("be_valid", "1") not in ("0", "false", "False")]
    solo = [r for r in rows if r.get("phase") == "solo"]
    span = lambda r: (fnum(r.get("t_hp_stop_ns")) or 0) - (fnum(r.get("t_hp_start_ns")) or 0)
    ss, cs = med([span(r) for r in solo if span(r) > 0]), med([span(r) for r in co if span(r) > 0])   # median (sensitivity)
    def mean_span(rs):   # axis 2: sum of globaltimer spans / launches
        rs = [r for r in rs if span(r) > 0 and fnum(r.get("n_launch"))]
        n = sum(fnum(r["n_launch"]) for r in rs); return sum(span(r) for r in rs) / n if n else None
    blk = {"co": {r["block"] for r in co}, "solo": {r["block"] for r in solo}}
    ev = {"co": [], "solo": []}
    lp = os.path.join(d, "launches.csv")
    if os.path.isfile(lp):
        for r in csv.DictReader(open(lp)):
            ph = r.get("phase"); v = fnum(r.get("hp_ms"))
            if ph in ev and r.get("block") in blk[ph] and v is not None: ev[ph].append(v)
    e_s, e_c = (statistics.fmean(ev[k]) if ev[k] else None for k in ("solo", "co"))   # axis 1: sum of event times / launches
    g_s, g_c = mean_span(solo), mean_span(co)
    sr = fnum((m.get("be_solo") or {}).get("gemms_per_s")) if isinstance(m.get("be_solo"), dict) else None
    cr = med([fnum(r.get("be_gemms_per_s")) for r in co])
    ap = os.path.join(d, "asserts.txt")
    g7 = os.path.isfile(ap) and any(l.startswith("FAIL G7_CLOCK_DRIFT") for l in open(ap))
    summ = [r for r in rows if r.get("phase") == "summary"]   # real schema: per-process slowdown (CUDA events) on the summary row
    return {"s1": e_c / e_s - 1 if e_s and e_c else None, "s2": g_c / g_s - 1 if g_s and g_c else None,
            "s1m": fnum(summ[-1].get("slowdown")) if summ else None, "s2m": cs / ss - 1 if ss and cs else None,
            "sbe": sr / cr - 1 if sr and cr else None, "start": fnum(m.get("start_wall_ns")), "g7": g7}


def slope(pts):
    if len(pts) < 3: return None
    t0 = min(t for t, _ in pts); xs = [(t - t0) / 3.6e12 for t, _ in pts]; ys = [y for _, y in pts]
    mx, my = statistics.fmean(xs), statistics.fmean(ys); sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else None


def ci(v):
    v = sorted(x for x in v if x is not None)
    return (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]) if len(v) >= 20 else (None, None)


# Drift gate v2 (MECH Amendment 4; prospective, used by mech_score.py only; slope()/ci() and their callers unchanged).
# OLS slope of s on start time (hours) with a t-based 95% CI (df = n-2). VOID only if the CI excludes 0 AND the projected
# drift |slope| x batch duration (hours) > MAG (0.002, the control |s| bar).
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def drift_gate_v2(pts, dur_h, mag=0.002):
    """pts = [(start_ns, s)]; dur_h = batch duration in hours. Returns dict slope, lo, hi (per hour), drift, void."""
    pts = [(t, y) for t, y in pts if t is not None and y is not None]
    n = len(pts)
    if n < 3: return {"slope": None, "lo": None, "hi": None, "drift": None, "void": True, "why": f"n={n} < 3"}
    t0 = min(t for t, _ in pts); xs = [(t - t0) / 3.6e12 for t, _ in pts]; ys = [y for _, y in pts]
    mx, my = statistics.fmean(xs), statistics.fmean(ys); sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0: return {"slope": None, "lo": None, "hi": None, "drift": None, "void": True, "why": "no time spread"}
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    rss = sum((y - my - b * (x - mx)) ** 2 for x, y in zip(xs, ys))
    se = (rss / (n - 2) / sxx) ** 0.5; t = _T975[n - 3] if n - 2 <= 30 else 1.96
    lo, hi = b - t * se, b + t * se; drift = abs(b) * dur_h
    return {"slope": b, "lo": lo, "hi": hi, "drift": drift, "void": (lo > 0 or hi < 0) and drift > mag, "why": ""}


def f(x): return "NA" if x is None else f"{x:.4f}"


def score(batch, out=print):
    rng = random.Random(SEED)
    idx = list(csv.DictReader(open(os.path.join(batch, "index.csv"))))
    labels = {r["subdir"]: r["label"] for r in idx}
    kept_lab = sorted({l for l in labels.values() if l != "CONTAMINATED"})
    pool = "CLEAN" if "CLEAN" in kept_lab else (kept_lab[0] if kept_lab else "NONE")   # never pool CLEAN with TENANT_IDLE
    by, n_contam, n_other = {}, 0, 0
    for r in idx:
        d = os.path.join(batch, r["subdir"])
        if r["label"] == "CONTAMINATED": n_contam += 1; continue
        if r["label"] != pool: n_other += 1; continue
        if not os.path.isfile(os.path.join(d, "results.csv")): continue
        by.setdefault(r["cell"], []).append(read_proc(d))
    out(f"PAIRS4 score batch={os.path.basename(os.path.normpath(batch))} GPU label={pool} (labels seen {kept_lab}) "
        f"excluded CONTAMINATED={n_contam} other-label={n_other}  B={B_BOOT} seed={SEED}")
    Cp = Cof(SHAT)
    out("predicted C: " + " ".join(f"{k}={Cp[k]:.4f}" for k in MATCHINGS) + f"  R_ours={R_OURS}  R_comp={R_COMP}")
    void_cells = sorted(c for c in CELLS if any(p["g7"] for p in by.get(c, [])))
    live = [c for c in CELLS if c not in void_cells and by.get(c)]

    def medS(sample, ax):
        return {c: (med([p["s1" if ax == 1 else "s2"] for p in sample[c]]), med([p["sbe"] for p in sample[c]])) for c in live}

    def Dof(C):
        return None if C.get(R_COMP) is None or C.get(R_OURS) is None else (C[R_COMP] - C[R_OURS]) / C[R_COMP]

    S = {ax: medS(by, ax) for ax in (1, 2)}
    C = {ax: Cof({c: v for c, v in S[ax].items() if None not in v}) for ax in (1, 2)}
    D = {ax: Dof(C[ax]) for ax in (1, 2)}
    boots = {1: [], 2: []}
    ctl = [(p["start"], p["s1"]) for p in by.get("ctl_none", []) if p["start"] is not None and p["s1"] is not None]
    sl_b = []
    for _ in range(B_BOOT):
        smp = {c: [rng.choice(by[c]) for _ in by[c]] for c in live}
        for ax in (1, 2):
            Sb = medS(smp, ax); boots[ax].append(Dof(Cof({c: v for c, v in Sb.items() if None not in v})))
        if len(ctl) >= 3: sl_b.append(slope([rng.choice(ctl) for _ in ctl]))
    Dci = {ax: ci(boots[ax]) for ax in (1, 2)}
    out("cell | n | void | hp s ax1 (mean) | hp s ax2 (mean) | be s | s-hat (hp,be) | |ax1-ax2|/(1+ax2) | median ax1 | median ax2")
    axis_ok = True
    for c in CELLS + ["ctl_none"]:
        ps = by.get(c, [])
        a1, a2, b = med([p["s1"] for p in ps]), med([p["s2"] for p in ps]), med([p["sbe"] for p in ps])
        dd = abs(a1 - a2) / (1 + a2) if a1 is not None and a2 is not None else None   # timer check
        if c in live and (dd is None or dd > AXIS_TOL): axis_ok = False
        sh = SHAT.get(c); out(f"{c} | {len(ps)} | {int(c in void_cells)} | {f(a1)} | {f(a2)} | {f(b)} | "
                              f"{'-' if not sh else f'({sh[0]:.3f},{sh[1]:.3f})'} | {f(dd)} | "
                              f"{f(med([p['s1m'] for p in ps]))} | {f(med([p['s2m'] for p in ps]))}")
    for c in EXPLORATORY:
        ps = by.get(c, []); a2, b = med([p["s2"] for p in ps]), med([p["sbe"] for p in ps])
        out(f"EXPLORATORY {c} n={len(ps)} protected s ax1={f(med([p['s1'] for p in ps]))} ax2={f(a2)} neighbour s={f(b)} "
            f"ratio protected/neighbour={f(a2 / b if a2 is not None and b else None)}  (outside the decision)")
    for ax in (1, 2):
        valid = {k: v for k, v in C[ax].items() if v is not None}; valid["seq"] = C_SEQ
        cs = min(valid.values())
        out(f"axis{ax} C_meas: " + " ".join(f"{k}={f(C[ax][k])}" for k in MATCHINGS) + f" seq={C_SEQ:.4f}  "
            f"M*={min(valid, key=valid.get)}  regret R_comp={f(C[ax][R_COMP] / cs - 1 if C[ax][R_COMP] else None)} "
            f"R_ours={f(C[ax][R_OURS] / cs - 1 if C[ax][R_OURS] else None)}  D={f(D[ax])} CI [{f(Dci[ax][0])},{f(Dci[ax][1])}]")
    win = lambda ax, sgn: D[ax] is not None and Dci[ax][0] is not None and sgn * D[ax] >= D_MIN and (Dci[ax][0] > 0 or Dci[ax][1] < 0)
    dec = {ax: None if D[ax] is None else ("R_ours" if win(ax, 1) else "R_comp" if win(ax, -1) else "tie") for ax in (1, 2)}
    same_dec = dec[1] == dec[2]   # Amendment 2 (i): replaces 'same matching ranking on both axes'
    anc = med([p["s2"] for p in by.get(ANCHOR[0], [])]) if ANCHOR[0] in live else None   # axis 2
    ctlm = med([p["s1"] for p in by.get("ctl_none", [])])
    sl = slope(ctl); slo, shi = ci(sl_b)
    gates = {"anchor": anc is not None and ANCHOR[1] <= anc <= ANCHOR[2],
             "ctl": ctlm is not None and abs(ctlm) <= CTL_MAX,
             "axis": axis_ok and same_dec,
             "drift": slo is not None and slo <= 0 <= shi}
    out(f"GATES anchor {ANCHOR[0]} s={f(anc)} in [{ANCHOR[1]},{ANCHOR[2]}]:{int(gates['anchor'])}  ctl_none s={f(ctlm)} |s|<={CTL_MAX}:"
        f"{int(gates['ctl'])}  axis(|d|<={AXIS_TOL}, decision ax1={dec[1]} ax2={dec[2]} same={int(same_dec)}):{int(gates['axis'])}  "
        f"drift slope={f(sl)}/h CI [{f(slo)},{f(shi)}]:{int(gates['drift'])}  G7-voided cells={void_cells or 'none'}")
    if not all(gates.values()): verdict = "VOID"
    elif D[1] is None or D[2] is None: verdict = "NA (a rule's matching needs a voided/missing cell)"
    else: verdict = dec[1]
    out(f"WINNER: {verdict}")
    return {"verdict": verdict, "C": C, "D": D, "void_cells": void_cells, "gates": gates}


def selftest():
    """Fixtures: REAL results.csv and index.csv headers from pilot_83e7f82 (fixtures/pairs4_*_header.csv)."""
    import tempfile
    here = os.path.dirname(os.path.abspath(__file__))
    rh = open(os.path.join(here, "fixtures", "pairs4_results_header.csv")).readline().strip().split(",")
    ih = open(os.path.join(here, "fixtures", "pairs4_index_header.csv")).readline().strip().split(",")
    lh = open(os.path.join(here, "fixtures", "pairs4_launches_header.csv")).readline().strip().split(",")
    assert {"block", "phase", "hp_ms"} <= set(lh)
    assert {"cell", "phase", "slowdown", "t_hp_start_ns", "t_hp_stop_ns", "be_valid", "be_gemms_per_s"} <= set(rh)
    assert {"cell", "subdir", "label"} <= set(ih)
    Cp = Cof(SHAT); checks = [(f"predicted C {k}={PRED_C[k]:.3f}", abs(Cp[k] - PRED_C[k]) < 5e-4) for k in MATCHINGS]
    checks.append(("R_ours=b", R_OURS == "b"))

    def build(truth, g7=(), tag=""):
        rng = random.Random(7); tmp = tempfile.mkdtemp(prefix="p4st_" + tag); i = 0; idx = []
        for c, (shp, sbe) in list(truth.items()) + [("ctl_none", (0.0, None))]:
            for j in range(6):
                i += 1; sub = f"{i:04d}_{c}_c{j + 1}_a1"; d = os.path.join(tmp, sub); os.makedirs(d)
                lab = "CONTAMINATED" if (c == "pr_P1_D1" and j == 5) else "TENANT_IDLE"
                idx.append({**{k: "" for k in ih}, "cell": c, "cycle": j + 1, "subdir": sub, "label": lab, "status": "OK"})
                json.dump({"cell": c, "start_wall_ns": 1794120905909076135 + i * 2 * 10 ** 9,
                           "be_solo": {"gbps": 1.0, "gemms_per_s": 1000.0 if sbe is not None else None}}, open(os.path.join(d, "meta.json"), "w"))
                open(os.path.join(d, "asserts.txt"), "w").write(("FAIL" if c in g7 and j == 0 else "PASS") + " G7_CLOCK_DRIFT drift=0\n")
                lf = open(os.path.join(d, "launches.csv"), "w", newline=""); lw = csv.DictWriter(lf, fieldnames=lh); lw.writeheader()
                with open(os.path.join(d, "results.csv"), "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=rh); w.writeheader(); t = 0
                    hs = 5.0 if lab == "CONTAMINATED" else shp   # contaminated process must be ignored
                    for b in range(16):
                        co = b % 2 == 1; e = rng.gauss(0, 0.0005); dur = 1e6 * (1 + (hs + e if co else 0))
                        for k in range(20): lw.writerow({**{x: "" for x in lh}, "block": b, "phase": "co" if co else "solo", "launch": k,
                                                         "hp_ms": f"{dur / 20 / 1e6 * (1 + rng.gauss(0, 0.001)):.6f}"})
                        w.writerow({**{k: "" for k in rh}, "cell": c, "block": b, "phase": "co" if co else "solo", "n_launch": 20,
                                    "t_hp_start_ns": t, "t_hp_stop_ns": int(t + dur),
                                    "be_valid": 1, "be_gemms_per_s": f"{1000.0 / (1 + sbe):.3f}" if co and sbe is not None else ""})
                        t += int(dur) + 1000
                    w.writerow({**{k: "" for k in rh}, "cell": c, "phase": "summary", "slowdown": f"{hs + rng.gauss(0, 0.0005):.6f}", "be_valid": 1})
                lf.close()
        with open(os.path.join(tmp, "index.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ih); w.writeheader(); w.writerows(idx)
        lines = []; return score(tmp, out=lines.append)

    r = build(SHAT, tag="win"); checks.append(("win for (b): R_ours", r["verdict"] == "R_ours"))
    flat = {c: ((0.95, 0.0) if c == "pr_P1_D1" else (0.30, 0.30)) for c in CELLS}
    flat["pr_P2_D2"] = (0.30, 0.0); flat["pr_P1_P2"] = (0.95, 0.0)   # C(a) == C(b) -> D = 0
    r = build(flat, tag="tie"); checks.append(("tie", r["verdict"] == "tie"))
    r = build({**SHAT, "pr_P1_D1": (0.80, 0.00)}, tag="void"); checks.append(("void: anchor out of range", r["verdict"] == "VOID"))
    r = build(SHAT, g7=("pr_P2_D2",), tag="g7")
    checks.append(("G7 voids pr_P2_D2 only; C(a) NA; C(b) live", r["void_cells"] == ["pr_P2_D2"] and r["C"][1]["a"] is None
                   and r["C"][1]["b"] is not None and r["verdict"].startswith("NA")))
    for name, ok in checks: print(("PASS " if ok else "FAIL ") + "selftest " + name)
    allok = all(ok for _, ok in checks); print("SELFTEST " + ("PASS" if allok else "FAIL") + f" ({len(checks)} checks)")
    return 0 if allok else 1


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest": sys.exit(selftest())
    if len(sys.argv) != 2: sys.exit("usage: pairs4_score.py BATCH_DIR | --selftest")
    score(sys.argv[1])
