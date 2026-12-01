# PAIRS2 pilot scorer (EXPLORATORY PILOT; card docs/prereg/PAIRS2_pilot.md). stdlib only.
# usage: pilot_score.py BATCH_DIR            score every process dir (results.csv + meta.json) under BATCH_DIR
#        pilot_score.py --selftest           synthetic batch built from fixtures/ (real PAIRS1 schema + PAIRS2 columns)
import csv, json, math, os, random, shutil, sys, tempfile

B_BOOT, SEED = 10000, 1
HERE = os.path.dirname(os.path.abspath(__file__))

def f(x):
    try:
        v = float(x); return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def median(v):
    v = sorted(v); n = len(v)
    return None if not n else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))

def mean(v): return sum(v) / len(v) if v else None

def boot(v, stat=mean):
    if len(v) < 2: return (None, None)
    rng = random.Random(SEED); bs = sorted(stat([rng.choice(v) for _ in v]) for _ in range(B_BOOT))
    return bs[int(0.025 * B_BOOT)], bs[min(B_BOOT - 1, int(0.975 * B_BOOT))]

def boot2(a, b, fn):   # independent resample of two process groups
    if len(a) < 2 or len(b) < 2: return (None, None)
    rng = random.Random(SEED); bs = []
    for _ in range(B_BOOT):
        x = fn(mean([rng.choice(a) for _ in a]), mean([rng.choice(b) for _ in b]))
        if x is not None: bs.append(x)
    bs.sort()
    return (bs[int(0.025 * len(bs))], bs[min(len(bs) - 1, int(0.975 * len(bs)))]) if bs else (None, None)

def load(batch):
    procs = []
    for d in sorted(os.listdir(batch)):
        p = os.path.join(batch, d); rp = os.path.join(p, "results.csv")
        if not os.path.isfile(rp): continue
        rows = list(csv.DictReader(open(rp)))
        try: meta = json.load(open(os.path.join(p, "meta.json")))
        except (OSError, ValueError): meta = {}
        if not rows: continue
        cell = rows[0].get("cell") or meta.get("cell") or d
        summ = [r for r in rows if r.get("phase") == "summary"]
        s = summ[0] if summ else {}
        pr = {"dir": d, "cell": cell, "mode": rows[0].get("mode"), "meta": meta}
        if pr["mode"] == "t0":
            ti = [f(r["be_call_ms"]) for r in rows if r.get("phase") == "idle" and f(r.get("be_call_ms"))]
            th = [f(r["be_call_ms"]) for r in rows if r.get("phase") == "held" and f(r.get("be_call_ms"))]
            pr["t0"] = median(ti) / median(th) if ti and th else None
        else:
            sd, k = f(s.get("slowdown")), f(s.get("clock_ratio_A"))
            pr["s"] = sd; pr["kappa"] = k
            pr["s_clk"] = 1 / k - 1 if k else None
            pr["s_mem"] = sd + 1 - 1 / k if (sd is not None and k) else None
            pr["busy"] = f(s.get("be_busy_frac"))
            pr["co_ms"] = f(s.get("hp_ms_median"))   # summary row: median of co block medians
            gb = [f(r.get("be_gbps")) for r in rows if r.get("phase") == "co" and f(r.get("be_gbps")) is not None]
            pr["be_gbps"] = mean(gb)
            solo = [f(r.get("hp_ms_median")) for r in rows if r.get("phase") == "solo"]
            pr["solo_ms"] = median([x for x in solo if x is not None])
            pb = meta.get("persist_buf") or {}
            pr["readback_ok"] = pb.get("readback_ok", True) if isinstance(pb, dict) else True
            w = meta.get("warmup") or {}
            pr["warm_cap"] = isinstance(w, dict) and w.get("settled") is False
            pr["warmup_s"] = w.get("warmup_s") if isinstance(w, dict) else None
        procs.append(pr)
    return procs

def fmt(x, n=4): return "NA" if x is None else f"{x:.{n}f}"

def score(batch, out=print):
    P = load(batch); cells = {}
    for p in P: cells.setdefault(p["cell"], []).append(p)
    V = lambda c, k: [p[k] for p in cells.get(c, []) if p.get(k) is not None]
    res = {"void": []}
    out(f"PAIRS2 pilot score: {batch}  processes={len(P)}  CI = process bootstrap B={B_BOOT} seed={SEED}, single-placement")
    out("cell | n | s mean [CI] | s_mem mean [CI] | s_clk | busy | solo_ms | co_ms | be GB/s | t0 ratio [CI]")
    for c in sorted(cells):
        sm, s, t0 = V(c, "s_mem"), V(c, "s"), V(c, "t0")
        lo, hi = boot(sm); slo, shi = boot(s); tlo, thi = boot(t0)
        res[c] = {"s": mean(s), "s_mem": mean(sm), "t0": mean(t0)}
        out(f"{c} | {len(cells[c])} | {fmt(mean(s))} [{fmt(slo)},{fmt(shi)}] | {fmt(mean(sm))} [{fmt(lo)},{fmt(hi)}] | "
            f"{fmt(mean(V(c, 's_clk')))} | {fmt(mean(V(c, 'busy')))} | {fmt(median(V(c, 'solo_ms')), 5)} | {fmt(mean(V(c, 'co_ms')), 5)} | {fmt(mean(V(c, 'be_gbps')), 1)} | {fmt(mean(t0))} [{fmt(tlo)},{fmt(thi)}]")
    R = lambda pl, w: (pl - w) / pl if pl else None
    ra = boot2(V("d3_placebo_off", "s_mem"), V("d3_A_off", "s_mem"), R)
    rs = boot2(V("d3_none_off", "s_mem"), V("d3_none_str", "s_mem"), R)
    g = lambda c: mean(V(c, "s_mem"))
    RA = R(g("d3_placebo_off"), g("d3_A_off")) if None not in (g("d3_placebo_off"), g("d3_A_off")) else None
    RS = R(g("d3_none_off"), g("d3_none_str")) if None not in (g("d3_none_off"), g("d3_none_str")) else None
    inter = None
    if None not in (g("d3_A_str"), g("d3_placebo_str"), g("d3_A_off"), g("d3_placebo_off")):
        inter = (g("d3_A_str") - g("d3_placebo_str")) - (g("d3_A_off") - g("d3_placebo_off"))
    res.update(RA=RA, RA_ci=ra, RS=RS, RS_ci=rs, inter=inter)
    out(f"R'_A (s_mem) = {fmt(RA)} [{fmt(ra[0])},{fmt(ra[1])}]   R'_streaming = {fmt(RS)} [{fmt(rs[0])},{fmt(rs[1])}]   interaction = {fmt(inter)}")
    # void rules (card §5)
    for c in ("ctl_none", "ctl_A"):
        m = mean(V(c, "s"))
        if m is not None and abs(m) > 0.05: res["void"].append(f"control {c} |s|={m:.4f} > 0.05")
    pos = mean(V("t0_prefill_ALL", "t0"))
    if pos is not None and pos >= 0.90: res["void"].append(f"T0 POSITIVE ratio {pos:.4f} >= 0.90")
    so = median(V("ctl_none", "solo_ms"))
    if so is not None and abs(so / 0.087 - 1) > 0.05: res["void"].append(f"rotated-B solo {so:.5f} ms not within 5% of 0.087")
    for c in [c for c in cells if c.startswith("d3_")]:
        b = mean(V(c, "busy"))
        if b is None or b < 0.85: res["void"].append(f"{c} busy {fmt(b)} < 0.85")
    bad = [p["dir"] for p in P if p.get("readback_ok") is False]
    if bad: res["void"].append(f"window readback mismatch in {len(bad)} processes")
    if None not in (g("d3_placebo_off"), g("d3_none_off")) and g("d3_placebo_off") - g("d3_none_off") > 0.2:
        res["void"].append("placebo cost > 0.2")
    ab = [p for p in P if p.get("mode") != "t0"]
    capf = sum(1 for p in ab if p.get("warm_cap")) / len(ab) if ab else 0
    if capf > 0.2: res["void"].append(f"warm-up cap hit in {capf:.0%} of processes")
    ws = [p["warmup_s"] for p in ab if p.get("warmup_s") is not None]
    out(f"warmup_s median {fmt(median(ws), 2)} max {fmt(max(ws) if ws else None, 2)}; cap hit {capf:.0%}; power/temp: deferred (H3)")
    for c in ("t0_prefill_B", "t0_gateup1_B"):
        t = mean(V(c, "t0"))
        if t is not None: out(f"T0 {c}: ratio {t:.4f} -> {'confined (~1.00)' if abs(t - 1) <= 0.05 else 'leaking (pred ~0.70)' if t < 0.85 else 'between'}")
    if res["void"]:
        verdict = "VOID: " + "; ".join(res["void"])
    elif ra[0] is not None and RA >= 0.5 and ra[0] > 0.3:
        verdict = "H_E favoured over H_QL (R'_A >= 0.5, CI lower > 0.3) [provisional]"
    elif ra[1] is not None and ra[1] < 0.25:
        verdict = "H_E refuted (R'_A CI upper < 0.25); consistent with H_QL [provisional]"
    else:
        verdict = "inconclusive [provisional]"
    res["verdict"] = verdict
    out("VERDICT " + verdict)
    return res

def selftest():
    fx = os.path.join(HERE, "fixtures", "results_real_gemm512_gateup1_off.csv")
    rows = list(csv.DictReader(open(fx))); hdr = list(rows[0].keys())
    tmp = tempfile.mkdtemp(prefix="pilot_selftest_")
    def proc(i, cell, mode, s, k, busy=0.95, rb=True, settled=True, t0=None):
        d = os.path.join(tmp, f"{i:03d}_{cell}"); os.makedirs(d)
        w = csv.DictWriter(open(os.path.join(d, "results.csv"), "w", newline=""), fieldnames=hdr); w.writeheader()
        if t0 is None:
            for r in rows:
                r = dict(r, cell=cell, mode=mode)
                if r["phase"] == "solo": r["hp_ms_median"] = "0.0870"
                if r["phase"] == "summary": r.update(slowdown=str(s), clock_ratio_A=str(k), be_busy_frac=str(busy))
                w.writerow(r)
        else:
            for b, (ph, ms) in enumerate([("held", 1.0), ("idle", t0), ("held", 1.0), ("idle", t0)]):
                w.writerow({**{c: "" for c in hdr}, "cell": cell, "mode": "t0", "block": b, "phase": ph, "a_state": ph, "be_call_ms": ms})
        json.dump({"cell": cell, "persist_buf": {"readback_ok": rb}, "warmup": {"settled": settled, "warmup_s": 1.0}},
                  open(os.path.join(d, "meta.json"), "w"))
    i = 0
    def cell(name, mode, s, k, n=4, **kw):
        nonlocal i
        for j in range(n): i += 1; proc(i, name, mode, s + 0.001 * j, k, **kw)
    k = 0.96   # s_mem = s + 1 - 1/k
    cell("d3_none_off", "pilot", 0.94, k); cell("d3_placebo_off", "pilot", 0.94, k); cell("d3_A_off", "pilot", 0.20, k)
    cell("d3_none_str", "pilot", 0.94, k); cell("d3_placebo_str", "pilot", 0.94, k); cell("d3_A_str", "pilot", 0.20, k)
    cell("ctl_none", "pilot", 0.01, 1.0); cell("ctl_A", "pilot", 0.0, 1.0); cell("legacy", "real", 0.94, k)
    for c, t in (("t0_prefill_B", 1.0), ("t0_gateup1_B", 1.0), ("t0_prefill_ALL", 0.70)):
        for j in range(3): i += 1; proc(i, c, "t0", 0, 1, t0=t)
    lines = []
    r = score(tmp, out=lines.append)
    sm = lambda s: s + 1 - 1 / k
    exp_RA = (sm(0.9415) - sm(0.2015)) / sm(0.9415)
    checks = [("R'_A", abs(r["RA"] - exp_RA) < 1e-9), ("verdict H_E", r["verdict"].startswith("H_E favoured")),
              ("no void", not r["void"]), ("T0 POS", abs(r["t0_prefill_ALL"]["t0"] - 0.70) < 1e-9),
              ("interaction 0", abs(r["inter"]) < 1e-9)]
    # void path: readback mismatch + busy low
    proc(999, "d3_A_off", "pilot", 0.2, k, busy=0.5, rb=False)
    r2 = score(tmp, out=lambda x: None)
    checks.append(("void readback", any("readback" in v for v in r2["void"])))
    checks.append(("verdict void", r2["verdict"].startswith("VOID")))
    shutil.rmtree(tmp)
    for n, ok in checks: print(("PASS " if ok else "FAIL ") + n)
    print("SELFTEST " + ("PASS" if all(ok for _, ok in checks) else "FAIL") + f" ({len(checks)} checks)")
    return 0 if all(ok for _, ok in checks) else 1

if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest": sys.exit(selftest())
    if len(sys.argv) != 2: sys.exit("usage: pilot_score.py BATCH_DIR | --selftest")
    score(sys.argv[1])
