#!/usr/bin/env python3
# bwmeter_score.py BW_BATCH [G1_BATCH] | --selftest   (stdlib only)
# BWMETER, implements docs/prereg/BWMETER_2026-11-09.md. Copy probes (copy16 L2-fit, copy64 HBM) are calibrated
# against stream256 co-run GB/s; each cuBLASLt candidate's probe slowdown is inverted to an equivalent DRAM rate
# R_k and bytes per GEMM D_k. Reuses analysis/pairs4/pairs4_score.py helpers (mean estimand on both clocks).
import csv, json, math, os, random, statistics, sys

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, "..", "pairs4")):
    if os.path.isfile(os.path.join(_p, "pairs4_score.py")) and _p not in sys.path: sys.path.insert(0, _p)
import pairs4_score as P4

B_BOOT, SEED = 10000, 1
PROBES, HBM = ["copy16", "copy64"], "copy64"
CTAS, NCAND, VICTIMS = [64, 128, 256, 512], 8, ["gemm512", "gateup1"]
M, N, K = 4096, 28672, 4096                    # prefill_gateup
D_MIN_GB, R_MAX = 0.50, 3350.0                 # P0: bytes/GEMM lower bound (GB), DRAM rate cap (GB/s)
RHO_P1, RHO_P2, RHO_KILL = -0.8, 0.8, 0.5
CTL_MAX, AXIS_TOL = 0.002, 0.02
AX = ("s1", "s2")


def fmt(x): return "NA" if x is None else f"{x:.4f}"


def mean(v):
    v = [x for x in v if x is not None]
    return statistics.fmean(v) if v else None


def tiles():
    p = next(os.path.join(d, "lt_tiles.csv") for d in (os.path.join(_here, "fixtures"), _here) if os.path.isfile(os.path.join(d, "lt_tiles.csv")))
    return {int(r["id"]): (int(r["m"]), int(r["n"])) for r in csv.DictReader(l for l in open(p) if not l.startswith("#"))}


def bound_gb(tile, splitk):
    """Naive no-reuse bytes per GEMM: every output tile reloads its A rows and B columns; D written once;
    split-K adds fp32 partial write+read of D per extra split. None if the tile is unknown."""
    if not tile: return None
    tm, tn = tile; nt = math.ceil(M / tm) * math.ceil(N / tn)
    b = nt * (tm + tn) * K * 2 + M * N * 2 + max(0, (splitk or 1) - 1) * M * N * 4 * 2
    return b / 1e9


def spearman(x, y):
    pr = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pr) < 3: return None
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
            for t in range(i, j + 1): r[o[t]] = (i + j) / 2
            i = j + 1
        return r
    a, b = rk([p[0] for p in pr]), rk([p[1] for p in pr]); ma, mb = statistics.fmean(a), statistics.fmean(b)
    sa = math.sqrt(sum((u - ma) ** 2 for u in a)); sb = math.sqrt(sum((u - mb) ** 2 for u in b))
    return sum((u - ma) * (w - mb) for u, w in zip(a, b)) / (sa * sb) if sa and sb else None


def load(batch):
    idx = list(csv.DictReader(open(os.path.join(batch, "index.csv"))))
    kept = sorted({r["label"] for r in idx if r["label"] != "CONTAMINATED"})
    pool = "CLEAN" if "CLEAN" in kept else (kept[0] if kept else "NONE")
    by, unavail = {}, {}
    for r in idx:
        if r["label"] != pool: continue
        d = os.path.join(batch, r["subdir"])
        if r.get("exit_code") == "6" or not os.path.isfile(os.path.join(d, "results.csv")):
            unavail[r["cell"]] = unavail.get(r["cell"], 0) + 1; continue
        p = P4.read_proc(d); m = json.load(open(os.path.join(d, "meta.json")))
        co = [x for x in csv.DictReader(open(os.path.join(d, "results.csv"))) if x.get("phase") == "co"
              and x.get("be_valid", "1") not in ("0", "false", "False")]
        p["gbps"] = mean([P4.fnum(x.get("be_gbps")) for x in co])               # stream co-run GB/s (per block)
        p["rate"] = mean([P4.fnum(x.get("be_gemms_per_s")) for x in co])        # GEMM co-run GEMMs/s
        bs = m.get("be_solo") if isinstance(m.get("be_solo"), dict) else {}
        p["solo"] = P4.fnum(bs.get("gemms_per_s"))
        p["plans"] = m.get("cublaslt_plans") if isinstance(m.get("cublaslt_plans"), dict) else {}
        by.setdefault(r["cell"], []).append(p)
    return pool, kept, by, unavail


def isotonic(pts):
    """pts sorted by x: pool-adjacent-violators on y (non-decreasing); returns [(x, y_fit)]."""
    blocks = [[p[1], 1.0, [p[0]]] for p in pts]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]; w = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / w, w, a[2] + b[2]]; del blocks[i + 1]; i = max(i - 1, 0)
        else: i += 1
    return [(x, bl[0]) for bl in blocks for x in bl[2]]


def invert(curve, s):
    """curve [(G, s)] non-decreasing in s; returns (G, extrapolated?). Flat segments: their midpoint."""
    if s is None or len(curve) < 2: return None, False
    lo, hi = curve[0], curve[-1]
    def lin(p, q):
        return None if q[1] == p[1] else p[0] + (s - p[1]) * (q[0] - p[0]) / (q[1] - p[1])
    if s < lo[1]: return lin(curve[0], next((c for c in curve[1:] if c[1] > lo[1]), curve[1])), True
    if s > hi[1]: return lin(next((c for c in reversed(curve[:-1]) if c[1] < hi[1]), curve[-2]), curve[-1]), True
    for p, q in zip(curve, curve[1:]):
        if p[1] <= s <= q[1]: return ((p[0] + q[0]) / 2 if q[1] == p[1] else lin(p, q)), False
    return None, False


def score(bw, g1=None, out=print):
    rng = random.Random(SEED); T = tiles()
    pool, kept, by, unavail = load(bw)
    out(f"BWMETER score batch={os.path.basename(os.path.normpath(bw))} GPU label={pool} (labels seen {kept}) "
        f"G1 batch={os.path.basename(os.path.normpath(g1)) if g1 else 'NONE'}  B={B_BOOT} seed={SEED}")
    out("unavailable/failed cells: " + (", ".join(f"{c}(x{n})" for c, n in sorted(unavail.items())) or "none"))
    void, R, D, ext = [], {}, {}, {}
    for pr in PROBES:
        # gates: control and per-cell timer agreement, drift
        ctl = by.get(f"bw_{pr}_ctl", [])
        cs = {ax: mean([p[ax] for p in ctl]) for ax in AX}
        pts = [(p["start"], p["s2"]) for p in ctl if p["start"] is not None and p["s2"] is not None]
        lo, hi = P4.ci([P4.slope([rng.choice(pts) for _ in pts]) for _ in range(B_BOOT)] if len(pts) >= 3 else [])
        bad = [c for c, ps in by.items() if c.startswith(f"bw_{pr}_") and
               (lambda a, b: a is None or b is None or abs(a - b) / (1 + b) > AXIS_TOL)(mean([p["s1"] for p in ps]), mean([p["s2"] for p in ps]))]
        g7 = [c for c, ps in by.items() if c.startswith(f"bw_{pr}_") and any(p["g7"] for p in ps)]
        g = {"ctl": None not in cs.values() and all(abs(v) <= CTL_MAX for v in cs.values()), "axis": not bad,
             "drift": lo is not None and lo <= 0 <= hi}
        out(f"GATES {pr}: ctl ax1={fmt(cs['s1'])} ax2={fmt(cs['s2'])}:{int(g['ctl'])} axis:{int(g['axis'])} {bad or ''} "
            f"drift CI [{fmt(lo)},{fmt(hi)}]:{int(g['drift'])}  G7-voided cells: {g7 or 'none'}")
        if not all(g.values()): void.append(f"gates {pr}")
        # calibration: probe s vs stream CO-RUN GB/s, isotonic, per axis (control = 0 GB/s point)
        for ax in AX:
            cal = [(0.0, cs[ax])] if cs[ax] is not None else []
            for n in CTAS:
                ps = by.get(f"bw_{pr}_s256c{n}", [])
                if ps and f"bw_{pr}_s256c{n}" not in g7: cal.append((mean([p["gbps"] for p in ps]), mean([p[ax] for p in ps])))
            cal = isotonic(sorted(c for c in cal if None not in c))
            out(f"CAL {pr} ax{ax[1]}: " + " ".join(f"({x:.0f} GB/s, s={y:.4f})" for x, y in cal))
            for k in range(NCAND):
                c = f"bw_{pr}_lt{k}"; ps = by.get(c, [])
                if not ps or c in g7: continue
                r, e = invert(cal, mean([p[ax] for p in ps])); rate = mean([p["rate"] for p in ps])
                R[(pr, ax, k)] = r; ext[(pr, ax, k)] = e
                D[(pr, ax, k)] = r * 1e9 / rate / 1e9 if r is not None and rate else None   # GB per GEMM
    out("cand | tile | splitK | bound GB | " + " | ".join(f"R {pr} ax{ax[1]} (GB/s) | D {pr} ax{ax[1]} (GB)" for pr in PROBES for ax in AX))
    p0 = True; cfg = {}
    for k in range(NCAND):
        plan = next((p["plans"].get(f"prefill_gateup#lt{k}") for pr in PROBES for p in by.get(f"bw_{pr}_lt{k}", []) if p["plans"].get(f"prefill_gateup#lt{k}")), None) or {}
        tl, sk = T.get(int(plan.get("tile", 0) or 0)), int(plan.get("splitk_num", 1) or 1)
        cfg[k] = bound_gb(tl, sk)
        cols = []
        for pr in PROBES:
            for ax in AX:
                r, d, e = R.get((pr, ax, k)), D.get((pr, ax, k)), ext.get((pr, ax, k))
                cols.append(f"{fmt(r)}{' EXTRAPOLATED' if e else ''} | {fmt(d)}")
                if pr == HBM and (pr, ax, k) in R:
                    ok = d is not None and r is not None and D_MIN_GB <= d and (cfg[k] is None or d <= cfg[k]) and r <= R_MAX
                    p0 &= ok
        out(f"lt{k} | {tl} | {sk} | {fmt(cfg[k])} | " + " | ".join(cols))
    out(f"P0 sanity ({HBM}, both axes: {D_MIN_GB} <= D_k <= no-reuse bound, R_k <= {R_MAX:.0f}): {'PASS' if p0 else 'VOID'}")
    if not p0: void.append("P0")
    # L2 line (exploratory)
    rho_l2 = spearman([R.get(("copy16", "s2", k)) for k in range(NCAND)], [R.get(("copy64", "s2", k)) for k in range(NCAND)])
    out(f"L2 (exploratory): Spearman R_k copy16 vs copy64 (axis 2) = {fmt(rho_l2)}")
    res = {"void": void, "P1": None, "P2": {}}
    if not g1:
        out("P1/P2: NA (no G1 batch given)"); out("BWMETER: " + ("VOID " + str(void) if void else "NA (P1/P2 need the G1 batch)")); return res
    _, _, gby, _ = load(g1)
    ret = {k: mean([mean([p["rate"] / p["solo"] if p["rate"] and p["solo"] else None for p in gby.get(f"g1_{v}_lt{k}", [])]) for v in VICTIMS]) for k in range(NCAND)}
    def verdict(rhos, want):
        if any(r is None for r in rhos): return "NA"
        if any(abs(r) < RHO_KILL for r in rhos): return "KILL"
        return "PASS" if all((r <= want) if want < 0 else (r >= want) for r in rhos) else "INCONCLUSIVE"
    r1 = [spearman([D.get((HBM, ax, k)) for k in range(NCAND)], [ret[k] for k in range(NCAND)]) for ax in AX]
    res["P1"] = verdict(r1, RHO_P1)
    out(f"P1 Spearman(D_k, retention) {HBM}: ax1={fmt(r1[0])} ax2={fmt(r1[1])} (<= {RHO_P1}; kill |rho|<{RHO_KILL}): {res['P1']}")
    for v in VICTIMS:
        harm = {ax: [mean([p[ax] for p in gby.get(f"g1_{v}_lt{k}", [])]) for k in range(NCAND)] for ax in AX}
        r2 = [spearman([R.get((HBM, ax, k)) for k in range(NCAND)], harm[ax]) for ax in AX]
        res["P2"][v] = verdict(r2, RHO_P2)
        out(f"P2 {v} Spearman(R_k, harm): ax1={fmt(r2[0])} ax2={fmt(r2[1])} (>= {RHO_P2}): {res['P2'][v]}")
    out("BWMETER: " + ("VOID " + str(void) if void else f"P1={res['P1']} P2=" + ",".join(f"{v}:{x}" for v, x in res["P2"].items())))
    return res


def selftest():
    """Synthetic BW + G1 batches on the REAL schema (analysis/pairs4/fixtures headers)."""
    import tempfile
    fx = next(os.path.join(p, "fixtures") for p in (_here, os.path.join(_here, "..", "pairs4"))
              if os.path.isfile(os.path.join(p, "fixtures", "pairs4_results_header.csv")))
    hdr = lambda n: open(os.path.join(fx, n)).readline().strip().split(",")
    rh, ih, lh = hdr("pairs4_results_header.csv"), hdr("pairs4_index_header.csv"), hdr("pairs4_launches_header.csv")
    cal = lambda G, pr: G / 3000.0 * (0.6 if pr == "copy64" else 0.3)          # probe s vs DRAM GB/s

    def write(tmp, spec):
        rng = random.Random(5); idx = []; i = 0
        for cy in range(1, 7):
            for c, (s, gbps, rate, solo, plans) in spec.items():
                i += 1; sub = f"{i:04d}_{c}_c{cy}_a1"; d = os.path.join(tmp, sub); os.makedirs(d)
                idx.append({**{x: "" for x in ih}, "cell": c, "cycle": cy, "subdir": sub, "label": "CLEAN", "exit_code": "0", "status": "OK"})
                json.dump({"cell": c, "start_wall_ns": 1794120905909076135 + i * 2 * 10 ** 9, "be_solo": {"gbps": gbps, "gemms_per_s": solo},
                           "cublaslt_plans": plans}, open(os.path.join(d, "meta.json"), "w"))
                open(os.path.join(d, "asserts.txt"), "w").write("PASS G7_CLOCK_DRIFT drift=0\n")
                with open(os.path.join(d, "launches.csv"), "w", newline="") as lf, open(os.path.join(d, "results.csv"), "w", newline="") as fh:
                    lw = csv.DictWriter(lf, fieldnames=lh); lw.writeheader(); w = csv.DictWriter(fh, fieldnames=rh); w.writeheader(); t = 0
                    for b in range(16):
                        co = b % 2 == 1; dur = 1e6 * (1 + (s + rng.gauss(0, 0.0002) if co else 0))
                        for kk in range(20): lw.writerow({**{x: "" for x in lh}, "block": b, "phase": "co" if co else "solo", "launch": kk, "hp_ms": f"{dur / 2e7:.7f}"})
                        w.writerow({**{x: "" for x in rh}, "cell": c, "block": b, "phase": "co" if co else "solo", "n_launch": 20, "t_hp_start_ns": t,
                                    "t_hp_stop_ns": int(t + dur), "be_valid": 1, "be_gbps": f"{gbps:.3f}" if co and gbps else "",
                                    "be_gemms_per_s": f"{rate:.3f}" if co and rate else ""})
                        t += int(dur) + 1000
                    w.writerow({**{x: "" for x in rh}, "cell": c, "phase": "summary", "slowdown": f"{s:.6f}", "be_valid": 1})
        with open(os.path.join(tmp, "index.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=ih); wr.writeheader(); wr.writerows(idx)

    def build(Dk, tag):
        bw, g1 = tempfile.mkdtemp(prefix="bwst_" + tag), tempfile.mkdtemp(prefix="bwg1_" + tag); spec, gspec = {}, {}
        for pr in PROBES:
            spec[f"bw_{pr}_ctl"] = (0.0, None, None, None, {})
            for n in CTAS: G = n * 5.5; spec[f"bw_{pr}_s256c{n}"] = (cal(G, pr), G, None, None, {})
            for k in range(NCAND):
                Rk = 1000 + 150 * k; plan = {f"prefill_gateup#lt{k}": {"tile": 24, "splitk_num": 1}}   # 256x128
                spec[f"bw_{pr}_lt{k}"] = (cal(Rk, pr), None, Rk / Dk[k], Rk / Dk[k] * 1.2, plan)
        for v in VICTIMS:
            gspec[f"g1_{v}_ctl"] = (0.0, None, None, None, {})
            for k in range(NCAND): gspec[f"g1_{v}_lt{k}"] = (0.3 + 0.05 * k, None, 900 - 30 * k, 1000.0, {})   # harm up with R, retention down with D
        write(bw, spec); write(g1, gspec); return score(bw, g1, out=lambda *_: None)

    r = build([0.6 + 0.05 * k for k in range(NCAND)], "ok")
    checks = [("P0 pass, P1 PASS", not r["void"] and r["P1"] == "PASS"), ("P2 PASS both victims", all(x == "PASS" for x in r["P2"].values()))]
    r = build([0.3] + [0.6 + 0.05 * k for k in range(1, NCAND)], "void")
    checks.append(("D_k < 0.50 GB -> VOID", "P0" in r["void"]))
    curve = isotonic([(0, 0.0), (100, 0.2), (200, 0.1), (300, 0.4)])
    checks.append(("isotonic + extrapolation flag", invert(curve, 0.5)[1] and not invert(curve, 0.15)[1]))
    checks.append(("spearman", abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12))
    for n, ok in checks: print(("PASS " if ok else "FAIL ") + "selftest " + n)
    allok = all(ok for _, ok in checks); print("SELFTEST " + ("PASS" if allok else "FAIL") + f" ({len(checks)} checks)")
    return 0 if allok else 1


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest": sys.exit(selftest())
    if len(sys.argv) not in (2, 3): sys.exit("usage: bwmeter_score.py BW_BATCH [G1_BATCH] | --selftest")
    score(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
