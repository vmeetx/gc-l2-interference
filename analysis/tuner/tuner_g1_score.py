#!/usr/bin/env python3
# tuner_g1_score.py BATCH_DIR | --selftest   (stdlib only)
# Tuner gate G1, implements docs/prereg/TUNER_G1_2026-11-09.md. Reuses analysis/pairs4/pairs4_score.py helpers
# (per-process mean estimand on both clocks, G7 flag, slope, CI); only G1, split-sample, Pareto and selftest are new.
import csv, json, math, os, random, statistics, sys

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, "..", "pairs4")):   # flat deploy dir, or repo layout
    if os.path.isfile(os.path.join(_p, "pairs4_score.py")) and _p not in sys.path: sys.path.insert(0, _p)
import pairs4_score as P4

B_BOOT, SEED = 10000, 1
VICTIMS = ["gemm512", "gateup1"]
NCAND = 8
ELIG = 0.95          # eligible: solo speed >= 0.95 x solo(F)
RATIO_MIN = 1.3      # s_F / s_k >= 1.3
DIFF_MIN = 0.05      # s_F - s_k >= 0.05
CTL_MAX, AXIS_TOL = 0.002, 0.02


def fmt(x): return "NA" if x is None else ("inf" if x == math.inf else f"{x:.4f}")


def mean(v):
    v = [x for x in v if x is not None]
    return statistics.fmean(v) if v else None


def ratio(sF, sk):
    if sF is None or sk is None: return None
    return math.inf if sk <= 0 < sF else (sF / sk if sk > 0 else None)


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
        p = P4.read_proc(d)   # s1/s2 mean-based (axis 1 events, axis 2 spans), sbe, start, g7
        m = json.load(open(os.path.join(d, "meta.json")))
        rows = list(csv.DictReader(open(os.path.join(d, "results.csv"))))
        co = [x for x in rows if x.get("phase") == "co" and x.get("be_valid", "1") not in ("0", "false", "False")]
        p["solo"] = P4.fnum((m.get("be_solo") or {}).get("gemms_per_s")) if isinstance(m.get("be_solo"), dict) else None
        p["co_rate"] = P4.med([P4.fnum(x.get("be_gemms_per_s")) for x in co])
        p["cycle"] = int(r["cycle"]); by.setdefault(r["cell"], []).append(p)
    return pool, kept, by, unavail


def score(batch, out=print):
    rng = random.Random(SEED)
    pool, kept, by, unavail = load(batch)
    C = max((p["cycle"] for ps in by.values() for p in ps), default=0); half = C // 2
    out(f"TUNER G1 score batch={os.path.basename(os.path.normpath(batch))} GPU label={pool} (labels seen {kept}) cycles={C} "
        f"selection=1..{half} held-out={half + 1}..{C}  B={B_BOOT} seed={SEED}")
    gates, verdicts = {}, {}
    for v in VICTIMS:
        cells = {k: f"g1_{v}_lt{k}" for k in range(NCAND)}
        ctl = by.get(f"g1_{v}_ctl", [])
        live = {k: c for k, c in cells.items() if by.get(c) and not any(p["g7"] for p in by[c])}
        out(f"-- victim {v}: unavailable/failed candidates: " + (", ".join(f"{c}(x{n})" for c, n in sorted(unavail.items()) if c.startswith(f"g1_{v}_")) or "none")
            + "; G7-voided: " + (", ".join(c for c in cells.values() if any(p["g7"] for p in by.get(c, []))) or "none"))
        out("cand | n | solo GEMM/s | co GEMM/s | s ax1 | s ax2 | |ax1-ax2|/(1+ax2)")
        axis_ok, stat = True, {}
        for k, c in live.items():
            ps = by[c]; s1, s2 = mean([p["s1"] for p in ps]), mean([p["s2"] for p in ps])
            dd = abs(s1 - s2) / (1 + s2) if s1 is not None and s2 is not None else None
            axis_ok &= dd is not None and dd <= AXIS_TOL
            stat[k] = {"solo": mean([p["solo"] for p in ps]), "s1": s1, "s2": s2}
            out(f"lt{k} | {len(ps)} | {fmt(stat[k]['solo'])} | {fmt(mean([p['co_rate'] for p in ps]))} | {fmt(s1)} | {fmt(s2)} | {fmt(dd)}")
        c1, c2 = mean([p["s1"] for p in ctl]), mean([p["s2"] for p in ctl])
        pts = [(p["start"], p["s2"]) for p in ctl if p["start"] is not None and p["s2"] is not None]
        sl_b = [P4.slope([rng.choice(pts) for _ in pts]) for _ in range(B_BOOT)] if len(pts) >= 3 else []
        lo, hi = P4.ci(sl_b)
        g = {"ctl": c1 is not None and c2 is not None and abs(c1) <= CTL_MAX and abs(c2) <= CTL_MAX,
             "axis": axis_ok, "drift": lo is not None and lo <= 0 <= hi}
        gates[v] = g
        out(f"GATES {v}: ctl s ax1={fmt(c1)} ax2={fmt(c2)} |s|<={CTL_MAX}:{int(g['ctl'])}  axis:{int(g['axis'])}  "
            f"drift slope CI [{fmt(lo)},{fmt(hi)}]:{int(g['drift'])}")
        withsolo = {k: x for k, x in stat.items() if x["solo"]}
        if not withsolo: verdicts[v] = "NA"; out(f"G1 {v}: NA (no candidate with solo speed)"); continue
        F = max(withsolo, key=lambda k: withsolo[k]["solo"])
        E = [k for k in withsolo if k != F and withsolo[k]["solo"] >= ELIG * withsolo[F]["solo"]]
        out(f"F=lt{F} solo={fmt(withsolo[F]['solo'])}  eligible (solo >= {ELIG} x F, excl. F): {['lt%d' % k for k in E] or 'none'}")
        half_s = lambda c, lo_, hi_, ax: mean([p[ax] for p in by[c] if lo_ <= p["cycle"] <= hi_])
        sel = {}
        for k in E:   # selection half: maximise the smaller of the two axes' ratio s_F/s_k
            r = [ratio(half_s(cells[F], 1, half, ax), half_s(cells[k], 1, half, ax)) for ax in ("s1", "s2")]
            if None not in r: sel[k] = min(r)
        if not sel: verdicts[v] = "FAIL"; out(f"G1 {v}: FAIL (no eligible candidate)"); continue
        k = max(sel, key=sel.get)
        ok, parts = True, []
        for ax in ("s1", "s2"):   # held-out half
            sF, sk = half_s(cells[F], half + 1, C, ax), half_s(cells[k], half + 1, C, ax)
            r = ratio(sF, sk); d = None if sF is None or sk is None else sF - sk
            hF = [p for p in by[cells[F]] if p["cycle"] > half]; hk = [p for p in by[cells[k]] if p["cycle"] > half]
            bs = [ratio(mean([rng.choice(hF)[ax] for _ in hF]), mean([rng.choice(hk)[ax] for _ in hk])) for _ in range(B_BOOT)] if hF and hk else []
            rl, rh = P4.ci([x for x in bs if x is not None])
            ok &= r is not None and d is not None and r >= RATIO_MIN and d >= DIFF_MIN
            parts.append(f"ax{ax[1]}: s_F={fmt(sF)} s_k={fmt(sk)} s_F/s_k={fmt(r)} CI [{fmt(rl)},{fmt(rh)}] s_F-s_k={fmt(d)}")
        out(f"chosen k=lt{k} (selection-half min ratio {fmt(sel[k])}); held-out: " + " | ".join(parts))
        sFa, ska = stat[F]["s2"], stat[k]["s2"]
        out(f"PARETO {v}: k=lt{k} victim speedup vs F={fmt((1 + sFa) / (1 + ska) - 1 if sFa is not None and ska is not None else None)} "
            f"(axis 2, all cycles)  BE solo-speed loss vs F={fmt(1 - stat[k]['solo'] / stat[F]['solo'])}")
        verdicts[v] = "VOID" if not all(g.values()) else ("PASS" if ok else "FAIL")
        out(f"G1 {v}: {verdicts[v]}")
    passed = [v for v in VICTIMS if verdicts.get(v) == "PASS"]
    void = [v for v in VICTIMS if verdicts.get(v) == "VOID"]
    line = f"G1: PASS (victims: {', '.join(passed)})" if passed else ("G1: VOID" if void else "G1: FAIL")
    out(line)
    return {"verdicts": verdicts, "line": line, "gates": gates}


def selftest():
    """Synthetic data on the REAL schema (analysis/pairs4/fixtures headers, from pilot_83e7f82 / job 45972)."""
    import tempfile
    fx = next(os.path.join(p, "fixtures") for p in (_here, os.path.join(_here, "..", "pairs4"))
              if os.path.isfile(os.path.join(p, "fixtures", "pairs4_results_header.csv")))
    hdr = lambda n: open(os.path.join(fx, n)).readline().strip().split(",")
    rh, ih, lh = hdr("pairs4_results_header.csv"), hdr("pairs4_index_header.csv"), hdr("pairs4_launches_header.csv")

    def build(spec, tag):
        """spec: cell -> (solo GEMM/s, fn(cycle)->victim s) or 'UNAVAIL'"""
        rng = random.Random(3); tmp = tempfile.mkdtemp(prefix="g1st_" + tag); idx = []; i = 0
        for cy in range(1, 7):
            for c, sp in spec.items():
                i += 1; sub = f"{i:04d}_{c}_c{cy}_a1"; d = os.path.join(tmp, sub); os.makedirs(d)
                if sp == "UNAVAIL":
                    idx.append({**{k: "" for k in ih}, "cell": c, "cycle": cy, "subdir": sub, "label": "CLEAN", "exit_code": "6", "status": "FAIL"}); continue
                solo, sf = sp; s = sf(cy)
                idx.append({**{k: "" for k in ih}, "cell": c, "cycle": cy, "subdir": sub, "label": "CLEAN", "exit_code": "0", "status": "OK"})
                json.dump({"cell": c, "start_wall_ns": 1794120905909076135 + i * 2 * 10 ** 9, "be_solo": {"gbps": 1.0, "gemms_per_s": solo}},
                          open(os.path.join(d, "meta.json"), "w"))
                open(os.path.join(d, "asserts.txt"), "w").write("PASS G7_CLOCK_DRIFT drift=0\n")
                with open(os.path.join(d, "launches.csv"), "w", newline="") as lf, open(os.path.join(d, "results.csv"), "w", newline="") as fh:
                    lw = csv.DictWriter(lf, fieldnames=lh); lw.writeheader(); w = csv.DictWriter(fh, fieldnames=rh); w.writeheader(); t = 0
                    for b in range(16):
                        co = b % 2 == 1; dur = 1e6 * (1 + (s + rng.gauss(0, 0.0003) if co else 0))
                        for k in range(20): lw.writerow({**{x: "" for x in lh}, "block": b, "phase": "co" if co else "solo", "launch": k, "hp_ms": f"{dur / 2e7:.7f}"})
                        w.writerow({**{x: "" for x in rh}, "cell": c, "block": b, "phase": "co" if co else "solo", "n_launch": 20,
                                    "t_hp_start_ns": t, "t_hp_stop_ns": int(t + dur), "be_valid": 1,
                                    "be_gemms_per_s": f"{solo * 0.8:.3f}" if co and solo else ""})
                        t += int(dur) + 1000
                    w.writerow({**{x: "" for x in rh}, "cell": c, "phase": "summary", "slowdown": f"{s:.6f}", "be_valid": 1})
        with open(os.path.join(tmp, "index.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ih); w.writeheader(); w.writerows(idx)
        return score(tmp, out=lambda *_: None)

    const = lambda x: (lambda cy: x)
    spec = {}
    # gemm512: F=lt0 (solo 1000, s 0.60); lt3 eligible (solo 970) with s 0.30 on both halves -> PASS; lt5 harmless but too slow (900)
    for k in range(8): spec[f"g1_gemm512_lt{k}"] = (1000.0 if k == 0 else 970.0 if k == 3 else 900.0 if k == 5 else 960.0,
                                                    const(0.60 if k in (0, 1, 2, 4, 6) else 0.30 if k == 3 else 0.10 if k == 5 else 0.58))
    spec["g1_gemm512_lt7"] = "UNAVAIL"
    # gateup1: F=lt0 (s 0.95); lt2 looks good on the selection half only (0.50 on cycles 1-3, 0.95 on 4-6) -> FAIL
    for k in range(8): spec[f"g1_gateup1_lt{k}"] = (1000.0 if k == 0 else 980.0, (lambda cy: 0.50 if cy <= 3 else 0.95) if k == 2 else const(0.95))
    spec["g1_gemm512_ctl"] = (None, const(0.0)); spec["g1_gateup1_ctl"] = (None, const(0.0))
    r = build(spec, "a")
    checks = [("gemm512 PASS (lt3 eligible, lt5 excluded by 0.95 rule)", r["verdicts"].get("gemm512") == "PASS"),
              ("gateup1 FAIL (selection-half winner fails held-out)", r["verdicts"].get("gateup1") == "FAIL"),
              ("overall line", r["line"] == "G1: PASS (victims: gemm512)")]
    spec2 = dict(spec); spec2["g1_gemm512_ctl"] = (None, const(0.01))   # ctl gate breach -> VOID for gemm512
    r = build(spec2, "b")
    checks.append(("ctl |s|>0.002 voids victim", r["verdicts"].get("gemm512") == "VOID"))
    for n, ok in checks: print(("PASS " if ok else "FAIL ") + "selftest " + n)
    allok = all(ok for _, ok in checks); print("SELFTEST " + ("PASS" if allok else "FAIL") + f" ({len(checks)} checks)")
    return 0 if allok else 1


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest": sys.exit(selftest())
    if len(sys.argv) != 2: sys.exit("usage: tuner_g1_score.py BATCH_DIR | --selftest")
    score(sys.argv[1])
