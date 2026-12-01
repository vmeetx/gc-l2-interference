#!/usr/bin/env python3
# mech_score.py [--feasibility] <batch> | --selftest   (stdlib only)
# MECH Phase 1 + Amendment 1, implements docs/prereg/MECH_2026-11-10.md (T0 gate; H1 by plateau test in arm K
# (hp gemm512) and yield test in arm Y (hp copy64) over u x --be-ctas; GEMV share descriptive).
# Reuses analysis/pairs4/pairs4_score.py (read_proc: both-clock mean estimand, G7; slope; ci).
import csv, json, math, os, random, statistics, sys, tempfile

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, "..", "pairs4")):
    if os.path.isfile(os.path.join(_p, "pairs4_score.py")) and _p not in sys.path: sys.path.insert(0, _p)
import pairs4_score as P4

B_BOOT, SEED = 10000, 1
CTL_MAX, AXIS_TOL, MIN_PROCS = 0.002, 0.02, 5
B_PEAK, SAT_FRAC = 3.35e12, 0.85
T0_SHARE, T0_TOT = (0.45, 0.55), (0.9, 1.1)
US, CTAS, THREADS = (1, 4, 8), (64, 128, 256), 256   # Amendment 1 grid; kStreamThreads
B_HP, PLAT_TOL, PAIR_TOL, RHO_MAX = 0.44e12, 0.05, 0.10, 0.95   # B_hp: P1 minimum-traffic bound (not measured)
GRID = [(u, c) for u in US for c in CTAS] + [(4, 512), (8, 512)]   # Amendment 3: plateau extension
def cn(arm, u, c): return f"mech_{arm}_u{u}_c{c}"
DEPTH = {cn(a, u, c): c * THREADS * u for a in "ky" for u, c in GRID}
T1REF = cn("y", 8, 128)   # the original T1 u=8 config (copy64 vs stream256, --be-ctas 128, split 40/92)
FAM = {"t0": ("mech_t0_ctl", ["mech_t0_cc"]),
       "k": ("mech_k_ctl", [cn("k", u, c) for u, c in GRID]),
       "y": ("mech_y_ctl", [cn("y", u, c) for u, c in GRID]),
       "g": ("mech_g_ctl", ["mech_g_gu"])}
CELLS = [c for ctl, xs in FAM.values() for c in [ctl] + xs]
SCORER_COMMIT = None
MEMFAIL, LTUN = {}, {}
DUR_H = [0.0]   # batch duration in hours (max - min process start), set by load()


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
    if stray: raise Bad(f"cells not in mech_cells.md: {stray[:5]}")
    if commit != SCORER_COMMIT: raise Bad(f"deploy COMMIT {commit} != scorer COMMIT {SCORER_COMMIT}")
    kept = sorted({r["label"] for r in idx if r["label"] != "CONTAMINATED"})
    pool = "CLEAN" if "CLEAN" in kept else (kept[0] if kept else "NONE")
    by = {}; MEMFAIL.clear(); LTUN.clear()
    for r in idx:
        st = r.get("status", "")
        if st == "MEM_FAIL": MEMFAIL[r["cell"]] = MEMFAIL.get(r["cell"], 0) + 1
        if st == "LT_UNAVAILABLE" or r.get("exit_code") == "6": LTUN[r["cell"]] = LTUN.get(r["cell"], 0) + 1; continue
        if r["label"] != pool: continue
        d = os.path.join(batch, r["subdir"])
        if not os.path.isfile(os.path.join(d, "results.csv")): continue
        p = P4.read_proc(d)
        rows = list(csv.DictReader(open(os.path.join(d, "results.csv"))))
        p["gbps"] = mean([P4.fnum(x.get("be_gbps")) for x in rows if x.get("phase") == "co"])   # GB/s, nominal bytes
        sb = {x.get("block") for x in rows if x.get("phase") == "solo"}
        lp = os.path.join(d, "launches.csv")
        p["solo_ms"] = mean([P4.fnum(x.get("hp_ms")) for x in csv.DictReader(open(lp)) if x.get("phase") == "solo" and x.get("block") in sb]) \
            if os.path.isfile(lp) else None
        m = {}
        try:
            m = json.load(open(os.path.join(d, "meta.json"))); hp = m.get("hp") if isinstance(m.get("hp"), dict) else {}
        except (OSError, ValueError): hp = {}
        p["arr"] = P4.fnum(hp.get("bytes_per_array"))
        bs = m.get("be_solo") if isinstance(m, dict) and isinstance(m.get("be_solo"), dict) else {}
        p["solo_gbps"] = P4.fnum(bs.get("gbps"))   # be alone on partition B, this cell's u / --be-ctas (pairs.cu:1435-1441)
        by.setdefault(r["cell"], []).append(p)
    st = [p["start"] for ps in by.values() for p in ps if p["start"] is not None]
    DUR_H[0] = (max(st) - min(st)) / 3.6e12 if st else 0.0
    return commit, pool, by


def why(c): return "".join(f" ({k} x{d[c]})" for k, d in (("MEM_FAIL", MEMFAIL), ("LT_UNAVAILABLE", LTUN)) if d.get(c))


def gates(by, cells, ctl, rng):   # rng kept for signature; drift uses v2 (no bootstrap)
    reasons = []
    for c in cells:
        ps = by.get(c, [])
        if len(ps) < MIN_PROCS: reasons.append(f"{c}: {len(ps)} valid processes < {MIN_PROCS}{why(c)}"); continue
        if any(p["g7"] for p in ps): reasons.append(f"{c}: G7_CLOCK_DRIFT"); continue
        a1, a2 = mean([p["s1"] for p in ps]), mean([p["s2"] for p in ps])
        if not (fin(a1) and fin(a2)): reasons.append(f"{c}: axis NA ax1={fmt(a1)} ax2={fmt(a2)}"); continue
        if c == ctl:
            if abs(a1) > CTL_MAX or abs(a2) > CTL_MAX: reasons.append(f"{c}: |s| ax1={fmt(a1)} ax2={fmt(a2)} > {CTL_MAX}")
            pts = [(p["start"], p["s2"]) for p in ps if p["start"] is not None and p["s2"] is not None]
            dv = P4.drift_gate_v2(pts, DUR_H[0])   # Amendment 4: t-CI excludes 0 AND |slope| x batch hours > 0.002
            if dv["void"]: reasons.append(f"{c}: drift v2 slope={fmt(dv['slope'])}/h CI [{fmt(dv['lo'])},{fmt(dv['hi'])}] "
                                          f"projected drift={fmt(dv['drift'])} > 0.002 {dv['why']}")
        elif abs(a1 - a2) / (1 + a2) > AXIS_TOL: reasons.append(f"{c}: axis gate ax1={fmt(a1)} ax2={fmt(a2)}")
    return reasons


def cellq(by, ctl, c):
    """B_probe_solo from the family control; B_p' = B_probe_solo / (1 + s_total_ax2); share = B_nb / (B_nb + B_p')."""
    try:
        bp = mean([2 * p["arr"] / (p["solo_ms"] * 1e-3) for p in by[ctl] if fin(p["arr"]) and fin(p["solo_ms"]) and p["solo_ms"] > 0])
        bpp = bp / (1 + mean([p["s2"] for p in by[c]]))
        bnb = mean([p["gbps"] for p in by[c]]) * 1e9
        tot = bpp + bnb
        return {"Bp": bp, "Bpp": bpp, "Bnb": bnb, "tot": tot, "share": bnb / tot}
    except (TypeError, ZeroDivisionError, ValueError, KeyError):
        return {"Bp": None, "Bpp": None, "Bnb": None, "tot": None, "share": None}


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for t in range(i, j + 1): r[o[t]] = (i + j) / 2
        i = j + 1
    return r


def spearman(xs, ys):
    if len(xs) < 3: return None
    rx, ry = ranks(xs), ranks(ys); mx, my = mean(rx), mean(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx, syy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else None


def sign_p(n_plus, n):
    """Exact two-sided binomial sign test, p = 0.5."""
    if n == 0: return None
    k = min(n_plus, n - n_plus)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cellm(by, c):
    ps = by.get(c, [])
    solo = mean([p["solo_gbps"] for p in ps if fin(p["solo_gbps"])])
    co = mean([p["gbps"] for p in ps if fin(p["gbps"])])
    return {"solo": solo, "co": co, "s": mean([p["s2"] for p in ps]), "yield": co / solo if fin(co) and fin(solo) and solo else None}


def kval(q):
    """Arm K only: k = s_mem / (rho/(1-rho)), rho = (B_nb_solo + B_hp) / B_peak; UNDEFINED if rho >= RHO_MAX."""
    if not (fin(q["solo"]) and fin(q["s"])): return None, None
    rho = (q["solo"] * 1e9 + B_HP) / B_PEAK
    return rho, (q["s"] / (rho / (1 - rho)) if rho < RHO_MAX else "UNDEFINED")


def stats(by, plat=()):
    o = {"t0": cellq(by, "mech_t0_ctl", "mech_t0_cc"), "g": cellq(by, "mech_g_ctl", "mech_g_gu"), "ref": cellq(by, "mech_y_ctl", T1REF)}
    for u in US: o[f"yc128_u{u}"] = cellq(by, "mech_y_ctl", cn("y", u, 128))
    o["t0_ratio"] = o["t0"]["tot"] / o["ref"]["tot"] if fin(o["t0"]["tot"]) and fin(o["ref"]["tot"]) and o["ref"]["tot"] else None
    ss = [mean([p["s2"] for p in by.get(c, [])]) for c in plat]
    o["rho_s"] = spearman([DEPTH[c] for c in plat], ss) if all(fin(x) for x in ss) else None
    return o


# Amendment 2: per-test verdicts (a direction opposite to H1's prediction counts as REJECTED) and the overall truth table
OPP = "REJECTED (opposite direction)"
TEST_V = {"POSITIVE": "SUPPORTED", "CI_INCLUDES_0": "REJECTED", "NEGATIVE": OPP,
          "FALLS_WITH_DEPTH": "SUPPORTED", "NO_TREND": "REJECTED", "RISES_WITH_DEPTH": OPP, "INCONCLUSIVE": "INCONCLUSIVE"}
H1_TABLE = {("SUPPORTED", "SUPPORTED"): "H1_SUPPORTED", ("SUPPORTED", "INCONCLUSIVE"): "H1_SUPPORTED",
            ("SUPPORTED", "REJECTED"): "H1_MIXED",
            ("REJECTED", "REJECTED"): "H1_REJECTED", ("REJECTED", "INCONCLUSIVE"): "INCONCLUSIVE",
            ("REJECTED", "SUPPORTED"): "H1_MIXED",
            ("INCONCLUSIVE", "SUPPORTED"): "H1_SUPPORTED_YIELD_ONLY",
            ("INCONCLUSIVE", "REJECTED"): "INCONCLUSIVE", ("INCONCLUSIVE", "INCONCLUSIVE"): "INCONCLUSIVE"}


def feasibility(batch, out=print):
    """Smoke batches: wall time, be_solo, plateau-cell count, OK/fail, control |s| and clock/axis gates only.
    Prints no s_mem, k, yield, share or H1 field (Amendment 2: smoke outcome fields are never read)."""
    try: commit, pool, by = load(batch)
    except Bad as e: out(f"PROVENANCE FAIL: {e}"); return 2
    idx = list(csv.DictReader(open(os.path.join(batch, "index.csv"))))
    out(f"FEASIBILITY batch {batch} commit={commit} pool={pool} (no outcome fields)")
    tot = 0.0
    for c in CELLS:
        rs = [r for r in idx if r["cell"] == c]
        ds = [P4.fnum(r.get("duration_s")) for r in rs]; ds = [d for d in ds if fin(d)]; tot += sum(ds)
        ok = sum(1 for r in rs if r.get("exit_code") == "0" and r.get("status", "OK") == "OK")
        sol = mean([p["solo_gbps"] for p in by.get(c, []) if fin(p["solo_gbps"])])
        ps = by.get(c, []); g7 = sum(1 for p in ps if p["g7"])
        line = f"  {c}: procs ok={ok} fail={len(rs) - ok} valid={len(ps)} wall_s=[{' '.join(f'{d:.1f}' for d in ds)}] be_solo={fmt(sol)} GB/s G7={g7}"
        if ps:
            a1, a2 = mean([p["s1"] for p in ps]), mean([p["s2"] for p in ps])
            if c.endswith("_ctl"): line += f" ctl|s| ax1={fmt(abs(a1) if fin(a1) else None)} ax2={fmt(abs(a2) if fin(a2) else None)} {'OK' if fin(a1) and fin(a2) and max(abs(a1), abs(a2)) <= CTL_MAX else 'FAIL'}"
            else: line += f" axis_gate={'PASS' if fin(a1) and fin(a2) and abs(a1 - a2) / (1 + a2) <= AXIS_TOL else 'FAIL'}"
        out(line)
    ks = [mean([p["solo_gbps"] for p in by.get(c, []) if fin(p["solo_gbps"])]) for c in FAM["k"][1]]; ks = [x for x in ks if fin(x)]
    mx = max(ks, default=None)
    out(f"plateau cells (arm K solo B_nb >= {1 - PLAT_TOL:.2f} x max {fmt(mx)} GB/s): {sum(1 for x in ks if mx and x >= (1 - PLAT_TOL) * mx)}")
    out(f"total process wall time {tot:.1f} s over {len(idx)} processes")
    return 0


def score(batch, out=print, nboot=None):
    global B_BOOT
    if nboot: B_BOOT = nboot
    rng = random.Random(SEED)
    try: commit, pool, by = load(batch)
    except Bad as e: out(f"PROVENANCE FAIL: {e}"); return 2, None
    out(f"batch {batch} commit={commit} pool={pool} B_peak={B_PEAK / 1e12} TB/s B_hp(P1 bound, not measured)={B_HP / 1e12} TB/s")
    void = {f: gates(by, [ctl] + xs, ctl, rng) for f, (ctl, xs) in FAM.items()}
    for f, r in void.items():
        if r: out(f"VOID family {f}: {r}")
    T = lambda x: fmt(x / 1e12) if fin(x) else "NA"
    sat = lambda q: fin(q["tot"]) and q["tot"] >= SAT_FRAC * B_PEAK
    # per-cell table (both arms); rho and k in arm K only
    cm = {c: cellm(by, c) for c in FAM["k"][1] + FAM["y"][1]}
    for arm in "ky":
        for c in FAM[arm][1]:
            q = cm[c]; line = f"  {c}: depth={DEPTH[c]} solo_B_nb={fmt(q['solo'])} co_B_nb={fmt(q['co'])} GB/s yield={fmt(q['yield'])}"
            if arm == "k":
                q["rho"], q["k"] = kval(q)
                line += f" P1_s_mem={fmt(q['s'])} rho={fmt(q['rho'])} k={fmt(q['k'])}"
            out(line)
    # plateau set: arm K cells with solo B_nb within 5% of the arm maximum (point estimates, fixed across bootstrap)
    ks = [c for c in FAM["k"][1] if fin(cm[c]["solo"])]
    mx = max((cm[c]["solo"] for c in ks), default=None)
    plat = [c for c in ks if mx and cm[c]["solo"] >= (1 - PLAT_TOL) * mx]
    o = stats(by, plat)
    bs = {k: [] for k in ("t0_share", "t0_ratio", "g_share", "rho_s")}
    for _ in range(B_BOOT):
        ob = stats({c: [rng.choice(by[c]) for _ in by[c]] for c in CELLS if by.get(c)}, plat)
        for k, v in (("t0_share", ob["t0"]["share"]), ("t0_ratio", ob["t0_ratio"]), ("g_share", ob["g"]["share"]), ("rho_s", ob["rho_s"])):
            if fin(v): bs[k].append(v)
    ci = {k: P4.ci(v) for k, v in bs.items()}
    for nm in ("t0", "ref", "g"):
        q = o[nm]
        out(f"  {nm}: B_probe_solo={T(q['Bp'])} B_p'={T(q['Bpp'])} B_nb={T(q['Bnb'])} total={T(q['tot'])} TB/s share={fmt(q['share'])}"
            f"{'' if sat(q) else '  UNSATURATED (< 0.85 x B_peak)'}")
    # T0 gate: total ratio against the original T1 u=8 config, now mech_y_u8_c128
    q = o["t0"]
    if void["t0"] or void["y"] or not (sat(q) and sat(o["ref"]) and fin(q["share"]) and fin(o["t0_ratio"])): t0 = "INCONCLUSIVE"
    elif T0_SHARE[0] <= q["share"] <= T0_SHARE[1] and T0_TOT[0] <= o["t0_ratio"] <= T0_TOT[1]: t0 = "PASS"
    else: t0 = "FAIL"
    out(f"T0 GATE: share={fmt(q['share'])} [{fmt(ci['t0_share'][0])},{fmt(ci['t0_share'][1])}] total/total({T1REF})={fmt(o['t0_ratio'])} "
        f"[{fmt(ci['t0_ratio'][0])},{fmt(ci['t0_ratio'][1])}] -> {t0}")
    # (a) plateau test, arm K
    lo, hi = ci["rho_s"]
    ndep = len({DEPTH[c] for c in plat})   # Amendment 3: ties take average ranks; < 3 distinct depths -> INCONCLUSIVE
    if t0 != "PASS" or void["k"] or len(plat) < 3 or ndep < 3 or lo is None or not fin(o["rho_s"]): pa = "INCONCLUSIVE"
    else: pa = "POSITIVE" if lo > 0 else ("CI_INCLUDES_0" if hi >= 0 else "NEGATIVE")
    pv_a = TEST_V[pa]
    out(f"H1_PLATEAU: plateau cells (solo B_nb >= {1 - PLAT_TOL:.2f} x max {fmt(mx)} GB/s) n={len(plat)} distinct depths={ndep} {plat}; "
        f"Spearman(depth, s_mem)={fmt(o['rho_s'])} [{fmt(lo)},{fmt(hi)}] {pa} -> {pv_a}")
    # (b) yield test, arm Y: pairs with solo B_nb within 10% (of the larger) and different depth
    ys = [c for c in FAM["y"][1] if fin(cm[c]["solo"]) and fin(cm[c]["yield"])]
    npl = nmi = nti = 0
    for i, a in enumerate(ys):
        for b in ys[i + 1:]:
            sa, sb = cm[a]["solo"], cm[b]["solo"]
            if DEPTH[a] == DEPTH[b] or abs(sa - sb) > PAIR_TOL * max(sa, sb): continue
            d, s = (a, b) if DEPTH[a] > DEPTH[b] else (b, a)   # d = deeper
            if cm[d]["yield"] < cm[s]["yield"]: npl += 1
            elif cm[d]["yield"] > cm[s]["yield"]: nmi += 1
            else: nti += 1
    n = npl + nmi; pv = sign_p(npl, n)
    if t0 != "PASS" or void["y"] or pv is None: pb = "INCONCLUSIVE"
    elif pv < 0.05: pb = "FALLS_WITH_DEPTH" if npl > nmi else "RISES_WITH_DEPTH"
    else: pb = "NO_TREND"
    pv_b = TEST_V[pb]
    out(f"H1_YIELD: pairs n={n} (+{npl} deeper-lower / -{nmi}, ties {nti} dropped) exact sign-test p={fmt(pv)} {pb} -> {pv_b}"
        f"  [pairs share cells: not independent, p is nominal]")
    h1 = H1_TABLE[(pv_a.split(" ")[0], pv_b.split(" ")[0])]
    out(f"H1: plateau={pv_a} yield={pv_b} -> {h1}")
    # descriptive: GEMV share on the arm-Y --be-ctas 128 curve (the original T1 config, u 1/4/8)
    g = o["g"]["share"]; curve = [(math.log2(u), o[f"yc128_u{u}"]["share"]) for u in US]; pos = "NA"
    if fin(g) and all(fin(y) for _, y in curve):
        if g <= min(y for _, y in curve): pos = "at or below the u=1 share"
        elif g >= max(y for _, y in curve): pos = "at or above the largest curve share"
        else:
            for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
                if min(y0, y1) <= g <= max(y0, y1) and y1 != y0: pos = f"u_equiv ~ {2 ** (x0 + (g - y0) / (y1 - y0) * (x1 - x0)):.2f}"; break
    gv = "INCONCLUSIVE" if (void["g"] or not sat(o["g"]) or t0 != "PASS") else "reported"
    out(f"  DESCRIPTIVE GEMV (gateup1) share={fmt(g)} [{fmt(ci['g_share'][0])},{fmt(ci['g_share'][1])}] on the arm-Y c128 curve: {pos} ({gv})")
    out(f"VERDICTS T0={t0} H1_PLATEAU={pv_a} H1_YIELD={pv_b} H1={h1}")
    return 0, {"T0": t0, "H1_PLATEAU": pv_a, "H1_YIELD": pv_b, "H1": h1, "G": gv, "cells": cm}


# ---- selftest: synthetic batches on the real results/launches schema ----
PSOLO = 2 * 64e6 / 2.0e12 * 1e3   # ms: copy64 probe solo rate 2.0 TB/s (2 x 64 MB per call)


def _proc(d, cell, s, gbps, start, nan=False, solo=None):
    os.makedirs(d)
    m = {"start_wall_ns": start, "cell": cell, "hp": {"name": "copy64", "kind": "copy", "bytes_per_array": 64000000}}
    if solo is not None: m["be_solo"] = {"gbps": solo, "gemms_per_s": None}
    json.dump(m, open(os.path.join(d, "meta.json"), "w"))
    fx = next(os.path.join(p, "pairs4_results_header.csv") for p in (os.path.join(_here, "..", "pairs4", "fixtures"), os.path.join(_here, "fixtures"))
              if os.path.isfile(os.path.join(p, "pairs4_results_header.csv")))
    hdr = open(fx).readline().strip().split(",")
    co = float("nan") if nan else PSOLO * (1 + s)
    with open(os.path.join(d, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr, extrasaction="ignore"); w.writeheader()
        for b, ph, ms in ((0, "solo", PSOLO), (1, "co", co), (2, "co", co)):
            w.writerow({"cell": cell, "block": b, "phase": ph, "n_launch": 10, "t_hp_start_ns": 0,
                        "t_hp_stop_ns": int(ms * 1e6 * 10) if fin(ms) else 0, "be_gbps": gbps if ph == "co" else "", "be_valid": 1})
        w.writerow({"cell": cell, "block": 3, "phase": "summary", "slowdown": s})
    with open(os.path.join(d, "launches.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["block", "phase", "hp_ms"])
        for b, ph, ms in ((0, "solo", PSOLO), (1, "co", co), (2, "co", co)):
            for _ in range(10): w.writerow([b, ph, ms])


def _batch(tmp, spec, commit="TEST"):
    """spec[cell] = (s_ax2, co be_gbps[, solo be_gbps])."""
    root = tempfile.mkdtemp(dir=tmp); batch = os.path.join(root, "runs", "pilot_x_g0")
    os.makedirs(batch); open(os.path.join(root, "COMMIT"), "w").write(commit)
    rows, rnd = [], random.Random(5)
    for c in CELLS + spec.get("_extra", []):
        s, gbps, *sl = spec.get(c, (0.0, 0.0))
        for i in range(4 if spec.get("_short") == c else 6):
            sub = f"{c}_{i}"; e = rnd.uniform(-1e-4, 1e-4) if c.endswith("_ctl") else rnd.uniform(-0.003, 0.003)
            _proc(os.path.join(batch, sub), c, s + e if fin(s) else s, gbps, 1000 * i + rnd.randint(0, 999), nan=not fin(s), solo=sl[0] if sl else None)
            rows.append({"cell": c, "label": "CLEAN", "subdir": sub, "cycle": i + 1, "exit_code": "0", "status": "OK", "duration_s": 3.0})
    with open(os.path.join(batch, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "label", "subdir", "cycle", "exit_code", "status", "duration_s"]); w.writeheader(); w.writerows(rows)
    return batch


def _cell(share, total=3.2e12, solo=None):
    """(s_ax2, be_gbps[, solo]) giving that neighbour share and total with B_probe_solo = 2.0e12 B/s."""
    bnb = share * total; bpp = total - bnb
    return (2.0e12 / bpp - 1, bnb / 1e9) + ((solo,) if solo is not None else ())


def _spec(k_s, k_solo, y_yield, y_solo=1500.0):
    """T0/G saturated; arm K: s_mem and solo GB/s per (u, c); arm Y: yield per (u, c), co-run total 3.2 TB/s with the probe."""
    sp = {"mech_t0_cc": _cell(0.50), "mech_g_gu": _cell(0.62)}
    for u, c in GRID:
        sp[cn("k", u, c)] = (k_s(u, c), 0.9 * k_solo(u, c), k_solo(u, c))
        ys = y_solo(u, c) if callable(y_solo) else y_solo
        sp[cn("y", u, c)] = _cell(y_yield(u, c) * ys * 1e9 / 3.2e12, solo=ys)
    return sp


def selftest():
    global SCORER_COMMIT
    SCORER_COMMIT = "TEST"
    tmp = tempfile.mkdtemp()
    L2 = math.log2
    flat_solo = lambda u, c: 1500.0
    falls = lambda u, c: 0.90 - 0.02 * L2(c * u)                      # yield strictly falls with depth
    notrend = lambda u, c: 0.80 + 0.01 * ((u * 7 + c // 64 * 3) % 5)   # depth-unrelated
    rise = _spec(lambda u, c: 0.02 * L2(c * u), flat_solo, falls)
    bsolo = lambda u, c: 1500.0 if c == 256 or (u, c) in ((8, 128), (4, 128)) else 900.0 + 50 * u   # 5 plateau cells
    bonly = _spec(lambda u, c: 0.05 * bsolo(u, c) / 1500.0, bsolo, notrend)                         # s_mem tracks solo B only
    two = _spec(lambda u, c: 0.02 * L2(c * u), lambda u, c: 1500.0 if (u, c) in ((8, 256), (8, 128)) else 1000.0, notrend)
    apart = lambda u, c: 600.0 * 1.12 ** GRID.index((u, c))   # arm Y solos >10% apart: 0 pairs
    cases = [
        ("(a) s_mem rises with depth at fixed B -> H1_SUPPORTED", rise, {"T0": "PASS", "H1_PLATEAU": "SUPPORTED", "H1_YIELD": "SUPPORTED", "H1": "H1_SUPPORTED"}),
        ("(b) s_mem depends on B only -> H1_REJECTED", bonly, {"T0": "PASS", "H1_PLATEAU": "REJECTED", "H1_YIELD": "REJECTED", "H1": "H1_REJECTED"}),
        ("(c) only 2 plateau cells -> INCONCLUSIVE", two, {"T0": "PASS", "H1_PLATEAU": "INCONCLUSIVE", "H1_YIELD": "REJECTED", "H1": "INCONCLUSIVE"}),
        ("plateau SUPPORTED + yield REJECTED -> H1_MIXED", _spec(lambda u, c: 0.02 * L2(c * u), flat_solo, notrend),
         {"T0": "PASS", "H1_PLATEAU": "SUPPORTED", "H1_YIELD": "REJECTED", "H1": "H1_MIXED"}),
        ("plateau REJECTED + yield INCONCLUSIVE (0 pairs) -> INCONCLUSIVE", _spec(lambda u, c: 0.05 * bsolo(u, c) / 1500.0, bsolo, notrend, y_solo=apart),
         {"T0": "PASS", "H1_PLATEAU": "REJECTED", "H1_YIELD": "INCONCLUSIVE", "H1": "INCONCLUSIVE"}),
        ("plateau INCONCLUSIVE + yield SUPPORTED -> H1_SUPPORTED_YIELD_ONLY", _spec(lambda u, c: 0.02 * L2(c * u), lambda u, c: 1500.0 if (u, c) in ((8, 256), (8, 128)) else 1000.0, falls),
         {"T0": "PASS", "H1_PLATEAU": "INCONCLUSIVE", "H1_YIELD": "SUPPORTED", "H1": "H1_SUPPORTED_YIELD_ONLY"}),
        ("(a) opposite direction on both tests -> REJECTED (opposite direction), H1_REJECTED",
         _spec(lambda u, c: 0.20 - 0.01 * L2(c * u), flat_solo, lambda u, c: 0.70 + 0.02 * L2(c * u)),
         {"T0": "PASS", "H1_PLATEAU": OPP, "H1_YIELD": OPP, "H1": "H1_REJECTED"}),
        ("4 plateau cells but 2 distinct depths -> plateau INCONCLUSIVE",
         _spec(lambda u, c: 0.02 * L2(c * u), lambda u, c: 1500.0 if (u, c) in ((8, 128), (4, 256), (8, 64), (4, 128)) else 1000.0, notrend),
         {"T0": "PASS", "H1_PLATEAU": "INCONCLUSIVE", "H1": "INCONCLUSIVE"}),
        ("T0 fail (share 0.70) -> every other verdict INCONCLUSIVE", dict(rise, mech_t0_cc=_cell(0.70)), {"T0": "FAIL", "H1": "INCONCLUSIVE", "G": "INCONCLUSIVE"}),
        ("voided arm-K cell (4 procs) -> plateau INCONCLUSIVE", dict(two, _short=cn("k", 4, 128)), {"T0": "PASS", "H1_PLATEAU": "INCONCLUSIVE", "H1": "INCONCLUSIVE"}),
    ]
    ok = True
    for name, spec, want in cases:
        lines = []
        rc, v = score(_batch(tmp, spec), out=lines.append, nboot=300)
        good = rc == 0 and all(v.get(k) == w for k, w in want.items()); ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: " + (str({k: v[k] for k in ("T0", "H1_PLATEAU", "H1_YIELD", "H1")}) if v else f"rc={rc}"))
        if not good: print("\n".join(lines))
    # (d) arm Y never computes k, even when its solo rate would put rho >= 1
    lines = []; rc, v = score(_batch(tmp, _spec(lambda u, c: 0.02, flat_solo, falls, y_solo=3200.0)), out=lines.append, nboot=50)
    ycells = [l for l in lines if l.lstrip().startswith("mech_y_")]
    good = rc == 0 and len(ycells) == len(FAM["y"][1]) and not any("k=" in l or "rho=" in l for l in ycells) \
        and all("k" not in v["cells"][c] for c in FAM["y"][1]) and all("k" in v["cells"][c] for c in FAM["k"][1]); ok &= good
    print(f"{'PASS' if good else 'FAIL'} (d) arm Y never computes k")
    # arm K: rho >= RHO_MAX -> k UNDEFINED
    lines = []; rc, v = score(_batch(tmp, _spec(lambda u, c: 0.02, lambda u, c: 2800.0, falls)), out=lines.append, nboot=20)
    good = rc == 0 and all(v["cells"][c]["k"] == "UNDEFINED" for c in FAM["k"][1]); ok &= good
    print(f"{'PASS' if good else 'FAIL'} arm K rho >= {RHO_MAX} -> k UNDEFINED")
    # (e) unknown cell -> clear provenance error, exit 2 (valid names exit 0 in every case above); commit mismatch -> exit 2
    for name, kw, spec, msg in (("(e) unknown cell -> exit 2, named", {}, dict(rise, _extra=["mech_t1_u2"]), "cells not in mech_cells.md: ['mech_t1_u2']"),
                                ("commit mismatch -> exit 2", {"commit": "OTHER"}, rise, "deploy COMMIT")):
        lines = []; rc, _ = score(_batch(tmp, spec, **kw), out=lines.append, nboot=20)
        good = rc == 2 and any(msg in l for l in lines); ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: rc={rc} {lines[-1] if lines else ''}")
    # --feasibility prints no outcome field
    lines = []; rc = feasibility(_batch(tmp, rise), out=lines.append); txt = "\n".join(lines)
    bad = [w for w in ("s_mem", " k=", "rho", "yield", "share", "Spearman", "H1", "VERDICT", "SUPPORTED", "REJECTED", "MIXED", "B_nb=", "co_B") if w in txt]
    nonctl = [l for l in lines if l.lstrip().startswith("mech_") and "_ctl:" not in l and ("ax1" in l or "ax2" in l)]
    good = rc == 0 and not bad and not nonctl and "plateau cells" in txt and "wall_s=[3.0" in txt; ok &= good
    print(f"{'PASS' if good else 'FAIL'} --feasibility prints no outcome field{'' if good else f': {bad} {nonctl[:1]}'}")
    # Amendment 4: drift gate v2 null simulation (400 trials, n = 6, pure noise sd 1e-3, processes 10 min apart)
    r = random.Random(SEED); nv = nx = 0
    for _ in range(400):
        pts = [(6e11 * i + r.uniform(0, 1e11), r.gauss(0, 1e-3)) for i in range(6)]
        d = P4.drift_gate_v2(pts, 1.0); nv += d["void"]; nx += d["lo"] > 0 or d["hi"] < 0
    good = nv / 400 <= 0.06; ok &= good
    print(f"{'PASS' if good else 'FAIL'} drift v2 null: void rate {nv / 400:.4f} <= 0.06 (CI-excludes-0 rate {nx / 400:.4f})")
    d = P4.drift_gate_v2([(3.6e12 * i / 5, 0.001 * i) for i in range(6)], 1.0)   # real drift 0.005/h over 1 h
    good = d["void"]; ok &= good
    print(f"{'PASS' if good else 'FAIL'} drift v2 real drift 0.005 over 1 h -> VOID")
    n = len(cases) + 7
    print(f"SELFTEST PASS ({n} checks)" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: sys.exit(selftest())
    a = sys.argv[1:]; fz = "--feasibility" in a; a = [x for x in a if x != "--feasibility"]
    if len(a) != 1: print("usage: mech_score.py [--feasibility] <batch> | --selftest"); sys.exit(1)
    cp = os.path.join(_here, "COMMIT")
    SCORER_COMMIT = open(cp).read().strip() if os.path.isfile(cp) else None
    sys.exit(feasibility(a[0]) if fz else score(a[0])[0])
