#!/usr/bin/env python3
"""sst_score.py -- SST pilot scorer (prereg docs/prereg/SST_2026-11-06.md). Stdlib only.

  python3 sst_score.py BATCH            PILOT line, one line per test (id | statistic | CI | controls OK? | verdict), cells table
  python3 sst_score.py --sanity BATCH   sanity rows R1-R9, IN/OUT each; exit 0 iff gate rows R2,R3,R4,R5,R7,R9 are IN (R1->T3,T4; R6->T5,T6; R8->T1 voided only)
  python3 sst_score.py --selftest [BATCH]  fake batch (with BATCH's results.csv header if given); exit 0 iff verdicts as expected

Per process: hp statistic = mean over co rows of slowdown_clockcorr (slowdown if empty); sampler statistic = mean
inwin_miss_share over co rows (solo rows for be none). Cell mean over its OK processes, 95% CI = mean +- t(n-1) * sd / sqrt(n).
"""
import csv, json, math, os, shutil, sys, tempfile, random

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
        12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}
MISS_CYC = 540
GATES = ("gate_cublas", "gate_isolation", "gate_primary", "footprint_sweep")


def tq(df):
    if df <= 0: return float("nan")
    for k in sorted(T975):
        if df <= k: return T975[k]
    return 1.96


def ci(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    n = len(xs)
    if n == 0: return float("nan"), float("nan"), float("nan"), 0
    m = sum(xs) / n
    if n == 1: return m, float("nan"), float("nan"), 1
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = tq(n - 1) * sd / math.sqrt(n)
    return m, m - h, m + h, n


def diff_ci(a, b):  # mean(a) - mean(b), Welch-style half-widths combined
    ma, la, ha, na = ci(a); mb, lb, hb, nb = ci(b)
    d = ma - mb
    if na < 2 or nb < 2: return d, float("nan"), float("nan")
    h = math.sqrt(((ha - ma)) ** 2 + ((hb - mb)) ** 2)
    return d, d - h, d + h


def fnum(s):
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def load(batch):
    """-> cells: name -> list of process dicts; expected cycles; batch bytes"""
    idx = list(csv.DictReader(open(os.path.join(batch, "index.csv"))))
    cells, seen, maxcyc = {}, {}, 0
    for r in idx:
        try: maxcyc = max(maxcyc, int(r["cycle"]))
        except ValueError: pass
        seen.setdefault(r["cell"], set())
        if r["status"] != "OK": continue
        sub = os.path.join(batch, r["subdir"])
        try: rows = list(csv.DictReader(open(os.path.join(sub, "results.csv"))))
        except OSError: continue
        try: meta = json.load(open(os.path.join(sub, "meta.json")))
        except (OSError, ValueError): meta = {}
        seen[r["cell"]].add(r["cycle"])
        cells.setdefault(r["cell"], []).append({"rows": rows, "meta": meta, "dir": sub})
    size = 0
    for dp, _, fs in os.walk(batch):
        for f in fs:
            try: size += os.path.getsize(os.path.join(dp, f))
            except OSError: pass
    return cells, seen, maxcyc, size


def co(p): return [r for r in p["rows"] if r.get("phase") == "co"] or [r for r in p["rows"] if r.get("phase") not in ("solo", "solo_W")]


def p_slow(p):  # pairs.cu writes slowdown / slowdown_clockcorr on the phase=summary row; co rows leave them empty
    rows = [r for r in p["rows"] if r.get("phase") == "summary"] or co(p)
    v = [fnum(r.get("slowdown_clockcorr")) if fnum(r.get("slowdown_clockcorr")) is not None else fnum(r.get("slowdown")) for r in rows]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def p_miss(p):
    rows = co(p) if p["meta"].get("be", {}).get("name", "none") != "none" else [r for r in p["rows"] if r.get("phase") == "solo"]
    v = [fnum(r.get("inwin_miss_share")) for r in rows]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def p_hitmed(p, phase):
    v = [fnum(r.get("hit_med_cyc")) for r in p["rows"] if r.get("phase") == phase]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def p_be_slow(p):  # be's own slowdown: co rate / solo rate (descriptive)
    s = p["meta"].get("be_solo") or {}
    if isinstance(s, dict) and fnum(s.get("gbps")):
        c = [fnum(r.get("be_gbps")) for r in co(p)]
    else:
        return None
    c = [x for x in c if x is not None]
    return (sum(c) / len(c)) / fnum(s["gbps"]) if c and fnum(s["gbps"]) else None


def p_twin_ratio(p):
    t = p["meta"].get("twin_solo")
    return fnum(t.get("rate_ratio_large_over_small")) if isinstance(t, dict) else None


TWIN_TOL_PROC = 0.05   # card §13 2026-11-07: exclusion withdrawn; count of procs off > 5% is descriptive only


def exclude_twins(cells):
    """count twin processes whose solo rate ratio is off by > 5% (descriptive; nothing is dropped)"""
    return sum(1 for c in TWIN_CELLS for p in cells.get(c, [])
               if p_twin_ratio(p) is not None and abs(p_twin_ratio(p) - 1) > TWIN_TOL_PROC)


# card §13 2026-11-07: a failed sanity row voids only the tests it protects
GATE_ROWS = ("R2", "R3", "R4", "R5", "R7", "R9")
PROTECTS = {"R1": (("T3", "T4"), "UNVALIDATED"), "R6": (("T5", "T6"), "VOID"), "R8": (("T1",), "UNVALIDATED")}
R1_GAP = (176 - 15, 179 + 15)   # rev16 partition probe 2026-10-17: gap 176-179 cyc


def apply_gate(out, san):
    """rewrite verdicts of tests whose protecting sanity row is OUT"""
    sub = {}
    for r in san:
        if r[0] in PROTECTS and r[2] != "IN":
            for t in PROTECTS[r[0]][0]: sub[t] = f"{PROTECTS[r[0]][1]} ({r[0]} OUT)"
    res = []
    for l in out:
        f = l.split(" | ")
        if f[0] in sub: f[-1] = sub[f[0]]
        res.append(" | ".join(f))
    return res


def p_overhead(p):
    o = p["meta"].get("sampler_overhead")
    return fnum(o.get("cyc_median")) if isinstance(o, dict) else None


def gemm_n(hp):
    try: return int(hp[4:]) if hp.startswith("gemm") else 0
    except ValueError: return 0


def cell_stat(cells, name, f=p_slow):
    return ci([f(p) for p in cells.get(name, [])])


def hist_modes(cells, names):
    """solo hit-region histogram summed over sampler cells -> (near mode, far mode) bin_lo in cyc"""
    h = {}
    for n in names:
        for p in cells.get(n, []):
            try:
                for r in csv.DictReader(open(os.path.join(p["dir"], "hist.csv"))):
                    if r["phase"] == "solo" and r["region"] == "hit":
                        b = int(r["bin_lo_cyc"]); h[b] = h.get(b, 0) + int(r["count"])
            except OSError:
                pass
    near = max((b for b in h if 250 <= b < 400), key=lambda b: h[b], default=None)
    far = max((b for b in h if 400 <= b < MISS_CYC), key=lambda b: h[b], default=None)
    return near, far


def miss_mass(cells, name, phase):
    tot = miss = 0
    for p in cells.get(name, []):
        try:
            for r in csv.DictReader(open(os.path.join(p["dir"], "hist.csv"))):
                if r["phase"] == phase:
                    tot += int(r["count"]); miss += int(r["count"]) if r["region"] == "miss" else 0
        except OSError:
            pass
    return miss / tot if tot else float("nan")


def hop0(cells, names):
    v = []
    for n in names:
        for p in cells.get(n, []):
            try:
                for r in csv.DictReader(open(os.path.join(p["dir"], "samples.csv"))):
                    if r["hop"] == "0": v.append(float(r["lat_cyc"]))
            except OSError:
                pass
    return sum(v) / len(v) if v else float("nan")


def col_mean(cells, names, col):
    v = [fnum(r.get(col)) for n in names for p in cells.get(n, []) for r in p["rows"]]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def f3(x): return "nan" if x is None or not math.isfinite(x) else f"{x:.4f}"


SAMPLERS = ["sampler_none", "sampler_stream2", "sampler_chase100_device_off", "sampler_stream100_pre", "sampler_gateup1"]
TWIN_CELLS = [c for c in ["matched_copy12_%s_t%s" % (s, t) for t in ("16_40", "16_16", "16_96") for s in ("small", "large")]] + \
             ["matched_copy8_%s_t16_40_%s" % (s, p) for p in ("real", "placebo") for s in ("small", "large")] + \
             ["matched_copy16_small_t16_40", "matched_copy16_large_t16_40"]


def sanity(cells, n_excl=0):
    rows = []
    def row(i, what, ok, val): rows.append((i, what, "IN" if ok else "OUT", val))
    near, far = hist_modes(cells, SAMPLERS)
    ohs = [p_overhead(p) for n in SAMPLERS for p in cells.get(n, [])]
    oh = sum(x for x in ohs if x is not None) / len(ohs) if ohs and all(x is not None for x in ohs) else None   # every sampler process must log it
    okr1 = near is not None and far is not None and R1_GAP[0] <= far - near <= R1_GAP[1]
    row("R1", "sampler solo hit: two modes, far-near gap 176-179 +-15 cyc (OVERHEAD descriptive)", okr1,
        f"near={near} far={far} gap={'nan' if near is None or far is None else far - near} overhead={f3(oh)}")
    h0 = hop0(cells, SAMPLERS)
    row("R2", "sampler hop 0 > 250 cyc", math.isfinite(h0) and h0 > 250, f3(h0))
    nones = [c for c in cells if c.startswith("sens_") and "_none" in c]
    nv = [cell_stat(cells, c)[0] for c in nones]
    row("R3", "none cells |slowdown| < 0.01", bool(nv) and all(math.isfinite(x) and abs(x) < 0.01 for x in nv), " ".join(f"{c}={f3(x)}" for c, x in zip(nones, nv)))
    occ = ["sens_copy16_occupy"]   # card §13: R4 applies to copy16 only (T9 POS expects gemm512 vs occupy host > 0.03)
    ov = [cell_stat(cells, c)[0] for c in occ]
    row("R4", "copy16 vs occupy slowdown < 0.02", bool(ov) and all(math.isfinite(x) and x < 0.02 for x in ov), " ".join(f"{c}={f3(x)}" for c, x in zip(occ, ov)))
    a = cell_stat(cells, "sampler_none", p_miss)[0]; b = cell_stat(cells, "sampler_stream2", p_miss)[0]; c = cell_stat(cells, "sampler_chase100_device_off", p_miss)[0]
    row("R5", "ladder none < 0.05; chase100 >= 0.8 (stream2 diagnostic only)", all(math.isfinite(x) for x in (a, c)) and a < 0.05 and c >= 0.8, f"none={f3(a)} chase100={f3(c)} stream2(diag)={f3(b)}")
    thr, rat = [], []
    for n in TWIN_CELLS:
        for p in cells.get(n, []):
            t = p["meta"].get("twin_solo") or {}
            thr.append(fnum(t.get("throttle_cyc"))); rat.append(p_twin_ratio(p))
    meds = []
    for n in TWIN_CELLS:
        v = sorted(r for r in (p_twin_ratio(p) for p in cells.get(n, [])) if r is not None)
        if v: meds.append(v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)
    okt = bool(rat) and all(x == 0 for x in thr) and all(r is not None and abs(r - 1) <= 0.01 for r in rat)   # T5 line 15: every process
    row("R6", "twins throttle 0; solo ratio within 1% in every process", okt,
        f"n={len(rat)} off_gt5pct={n_excl} worst_proc={f3(max((abs(r - 1) for r in rat if r is not None), default=float('nan')))} "
        f"worst_cell_median={f3(max((abs(m - 1) for m in meds), default=float('nan')))}")
    x = cell_stat(cells, "sens_copy16_chase100_hot_host")[0]
    row("R7", "original chase POS > 10", math.isfinite(x) and x > 10, f3(x))
    x = cell_stat(cells, "real_fma_gateup1_allctx")[0]
    row("R8", "T1 POS (be on ALL-SM ctx) > 0.30", math.isfinite(x) and x > 0.30, f3(x))
    idle = col_mean(cells, nones, "sm_cyc_per_ns")
    hv = [fnum(r.get("sm_cyc_per_ns_B")) for ps in cells.values() for p in ps for r in p["rows"] if gemm_n(r.get("hp", "")) >= 4096]
    hv = [x for x in hv if x is not None]
    heavy = sum(hv) / len(hv) if hv else float("nan")   # only GEMM >= 4096 cells (gate_cublas gemm8192)
    sst = col_mean(cells, [c for c in cells if c.startswith("real_") and "gateup1" in c], "sm_cyc_per_ns_B")
    okr9 = math.isfinite(idle) and abs(idle / 1.98 - 1) <= 0.05 and (not hv or abs(heavy / 1.65 - 1) <= 0.05) and (not math.isfinite(sst) or abs(sst / 1.98 - 1) <= 0.05)
    row("R9", "SM clock 1.98 GHz +-5% (idle, SST GEMMs); 1.65 only for GEMM >= 4096", okr9, f"idle={f3(idle)} sst_gemm_B={f3(sst)} heavy_ge4096={f3(heavy)}")
    return rows


def score(cells, seen, maxcyc, size):
    S = lambda n: cell_stat(cells, n)
    M = lambda n: cell_stat(cells, n, p_miss)
    lines, ctrl_fail = [], []
    def chk(tag, ok):
        if not ok: ctrl_fail.append(tag)
        return ok
    fin = lambda x: x is not None and math.isfinite(x)
    sens_hp = {h: S(c)[0] for h, c in [("fma", "sens_fma_stream96"), ("gemm512", "sens_gemm512_stream96"), ("copy12", "sens_copy12_stream96"),
                                      ("copy8", "sens_copy8_stream96"), ("copy4", "sens_copy4_stream96_off"), ("copy16", "sens_copy16_stream96")]}
    eff_be = {b: S(c)[0] for b, c in [("gateup1", "real_copy16_gateup1"), ("down16", "real_copy16_down16"), ("stream2", "sens_copy16_stream2"),
                                     ("stream48", "sens_copy16_stream48"), ("stream96", "sens_copy16_stream96"), ("stream100", "sens_copy16_stream100"),
                                     ("occupy", "sens_copy16_occupy"), ("twin_small", "matched_copy16_small_t16_40"), ("twin_large", "matched_copy16_large_t16_40"),
                                     ("chase100", "sens_copy16_chase100_device_n8448")]}
    bad_hp = {h for h, x in sens_hp.items() if not (fin(x) and x > 0.05)}
    bad_be = {b for b, x in eff_be.items() if not (fin(x) and x > 0.05)}
    def void_null(v, null, hps, bes):
        return "VOID" if v == null and (set(hps) & bad_hp or set(bes) & bad_be) else v
    # T1
    be1 = ["real_fma_gateup1", "real_fma_down16", "sens_fma_stream48"]
    st = [S(c) for c in be1]
    neg = chk("T1 NEG", fin(S("sens_fma_none")[0]) and abs(S("sens_fma_none")[0]) < 0.01)
    pos = chk("T1 POS", fin(S("real_fma_gateup1_allctx")[0]) and S("real_fma_gateup1_allctx")[0] > 0.30)
    v = "PASS" if st and all(fin(m) and m < 0.02 for m, *_ in st) else "NOT-CONFINED"
    v = v if neg and pos else "VOID"
    v = void_null(v, "PASS", ["fma"], ["gateup1", "down16", "stream48"])
    lines.append(f"T1 | max be slowdown={f3(max((m for m, *_ in st if fin(m)), default=float('nan')))} | " +
                 " ".join(f"[{f3(l)},{f3(h)}]" for _, l, h, _ in st) + f" | {'OK' if neg and pos else 'FAIL'} | {v}")
    # T2
    dev = [S(f"sens_{h}_chase100_device_n{n}") for h in ("copy16", "gemm512") for n in (1, 8448)]
    host1 = S("sens_gemm512_chase100_host_n1")
    lat = [fnum(r.get("stop_lat_ns")) for h in ("copy16", "gemm512") for n in (1, 8448) for p in cells.get(f"sens_{h}_chase100_device_n{n}", []) for r in co(p)]
    lat = [x for x in lat if x is not None]
    neg = chk("T2 NEG", all(fin(S(c)[0]) and abs(S(c)[0]) < 0.01 for c in ("sens_copy16_none", "sens_gemm512_none")))
    pos = chk("T2 POS", fin(S("sens_copy16_chase100_hot_host")[0]) and S("sens_copy16_chase100_hot_host")[0] > 10)
    live = chk("T2 liveness", bool(lat) and max(lat) < 1e6)
    v = "HOST-POLLING" if all(fin(m) and m < 0.02 for m, *_ in dev) and fin(host1[0]) and host1[0] > 0.05 else "NOT-POLLING"
    v = v if neg and pos and live else "VOID"
    v = void_null(v, "NOT-POLLING", ["copy16", "gemm512"], ["chase100"])
    lines.append(f"T2 | max device={f3(max((m for m, *_ in dev if fin(m)), default=float('nan')))} host_n1_gemm512={f3(host1[0])} | [{f3(host1[1])},{f3(host1[2])}] | {'OK' if neg and pos and live else 'FAIL'} | {v}")
    t2b = [(c, S(c)) for c in ("sens_fma_chase100_host_n1", "sens_fma_chase100_device_n1", "sens_gemm512_chase100_host_n1_bo10us")]
    lines.append("T2add | " + " ".join(f"{c}={f3(x[0])}[{f3(x[1])},{f3(x[2])}]" for c, x in t2b) + " | - | - | DESCRIPTIVE")
    # T3
    a, b, c = M("sampler_none"), M("sampler_stream2"), M("sampler_chase100_device_off")
    pe = M("sampler_stream100_pre")
    dq = ci([(p_hitmed(p, "co") or float("nan")) - (p_hitmed(p, "solo") or float("nan")) for p in cells.get("sampler_stream2", [])])
    neg = chk("T3 NEG", fin(a[0]) and a[0] < 0.05)
    # card §13: gate on none < 0.05 and chase100 >= 0.8 only; stream2 (contention-slowed hits) and pre-evict are diagnostics
    v = "INSTRUMENT-OK" if fin(a[0]) and fin(c[0]) and abs(a[0]) < 0.05 and c[0] >= 0.8 else "INSTRUMENT-FAIL"
    v = v if neg else "VOID"
    lines.append(f"T3 | miss none={f3(a[0])} chase100={f3(c[0])} | [{f3(c[1])},{f3(c[2])}] | {'OK' if neg else 'FAIL'} | {v}")
    lines.append(f"T3diag | stream2 miss={f3(b[0])} hit-median shift={f3(dq[0])} cyc pre_evict miss={f3(pe[0])} | [{f3(dq[1])},{f3(dq[2])}] | - | DIAGNOSTIC")
    # T4 descriptive
    g = miss_mass(cells, "sampler_gateup1", "co") - miss_mass(cells, "sampler_gateup1", "solo")
    sh = ci([(p_hitmed(p, "co") or float("nan")) - (p_hitmed(p, "solo") or float("nan")) for p in cells.get("sampler_gateup1", [])])
    lines.append(f"T4 | miss-mass growth={f3(g)} hit-median shift={f3(sh[0])} cyc | [{f3(sh[1])},{f3(sh[2])}] | - | DESCRIPTIVE")
    # T5
    ga = [p_slow(p) for p in cells.get("matched_copy12_large_t16_40", [])]; gb = [p_slow(p) for p in cells.get("matched_copy12_small_t16_40", [])]
    d, lo, hi = diff_ci(ga, gb)
    rat = [p_twin_ratio(p) for n in ("matched_copy12_small_t16_40", "matched_copy12_large_t16_40") for p in cells.get(n, [])]
    nd = diff_ci([p_slow(p) for p in cells.get("matched_copy12_large_t16_16", [])], [p_slow(p) for p in cells.get("matched_copy12_small_t16_16", [])])[0]
    pd = diff_ci([p_slow(p) for p in cells.get("matched_copy12_large_t16_96", [])], [p_slow(p) for p in cells.get("matched_copy12_small_t16_96", [])])[0]
    neg = chk("T5 NEG", fin(nd) and abs(nd) < 0.03); pos = chk("T5 POS", fin(pd) and pd > 0.5)
    v = "C2-CLEAN" if fin(d) and d > 0.10 and fin(lo) and lo > 0 and rat and all(r is not None and abs(r - 1) <= 0.01 for r in rat) else "NOT-CLEAN"
    v = v if neg and pos else "VOID"
    v = void_null(v, "NOT-CLEAN", ["copy12"], [])
    lines.append(f"T5 | gap={f3(d)} null={f3(nd)} pos={f3(pd)} | [{f3(lo)},{f3(hi)}] | {'OK' if neg and pos else 'FAIL'} | {v}")
    # T6
    sg = {}
    for s in ("small", "large"):
        sg[s] = diff_ci([p_slow(p) for p in cells.get(f"matched_copy8_{s}_t16_40_real", [])], [p_slow(p) for p in cells.get(f"matched_copy8_{s}_t16_40_placebo", [])])
    tax = diff_ci([p_slow(p) for p in cells.get("sens_copy8_none_placebo", [])], [p_slow(p) for p in cells.get("sens_copy8_none_off", [])])[0]
    pp = diff_ci([p_slow(p) for p in cells.get("sens_copy4_stream96_placebo", [])], [p_slow(p) for p in cells.get("sens_copy4_stream96_real", [])])[0]
    pos = chk("T6 POS", fin(pp) and pp > 0.2)
    v = "LEVER" if all(fin(sg[s][0]) and sg[s][0] < 0 for s in sg) else "NOT-LEVER"
    v = v if pos else "VOID"
    v = void_null(v, "NOT-LEVER", ["copy8", "copy4"], ["twin_small", "twin_large"])
    lines.append(f"T6 | real-placebo small={f3(sg['small'][0])} large={f3(sg['large'][0])} tax={f3(tax)} pos={f3(pp)} | "
                 f"[{f3(sg['small'][1])},{f3(sg['small'][2])}] [{f3(sg['large'][1])},{f3(sg['large'][2])}] | {'OK' if pos else 'FAIL'} | {v}")
    # T9
    d9, l9, h9 = diff_ci([p_slow(p) for p in cells.get("sens_gemm512_occupy_host", [])], [p_slow(p) for p in cells.get("sens_gemm512_occupy_device", [])])
    neg = chk("T9 NEG", fin(S("sens_gemm512_none")[0]) and abs(S("sens_gemm512_none")[0]) < 0.01)
    pos = chk("T9 POS", fin(S("sens_gemm512_occupy_host")[0]) and S("sens_gemm512_occupy_host")[0] > 0.03)
    v = "POLL-COUPLING" if fin(d9) and d9 > 0.03 else "NO-COUPLING"
    v = v if neg and pos else "VOID"
    v = void_null(v, "NO-COUPLING", ["gemm512"], ["occupy"])
    lines.append(f"T9 | host-device={f3(d9)} | [{f3(l9)},{f3(h9)}] | {'OK' if neg and pos else 'FAIL'} | {v}")
    lines.append("EFF | " + " ".join(f"{b}={f3(x)}" for b, x in eff_be.items()) + f" | - | {'OK' if not bad_be else 'FAIL ' + ','.join(sorted(bad_be))} | -")
    lines.append("SENS | " + " ".join(f"{h}={f3(x)}" for h, x in sens_hp.items()) + f" | - | {'OK' if not bad_hp else 'FAIL ' + ','.join(sorted(bad_hp))} | -")
    # PILOT
    pf = []
    for c, cy in seen.items():
        if c in GATES: continue
        n_ok = len(cells.get(c, []))
        if maxcyc and n_ok < 0.9 * maxcyc: pf.append(f"lost>10%:{c}({n_ok}/{maxcyc})")
    rat = [p_twin_ratio(p) for n in TWIN_CELLS for p in cells.get(n, [])]
    if not rat or not all(r is not None and abs(r - 1) <= 0.01 for r in rat): pf.append("twin solo ratio >1%")
    pf += [f"control:{t}" for t in ctrl_fail if t != "T6 NEG"]
    if size > 1 << 30: pf.append(f"output {size / 2**30:.2f} GB > 1 GB")
    head = "PILOT | PASS" if not pf else "PILOT | FAIL | " + "; ".join(pf)
    cl = ["CELL | n | hp slowdown [CI] | be slowdown (co/solo)"]
    for c in sorted(cells):
        if c in GATES: continue
        m, l, h, n = S(c)
        bs = ci([p_be_slow(p) for p in cells[c]])[0]
        cl.append(f"{c} | {n} | {f3(m)} [{f3(l)},{f3(h)}] | {f3(bs)}")
    return [head] + lines + cl, not pf


# ---------------------------------------------------------------- selftest
COLS_DEFAULT = ["cell", "mode", "block", "phase", "hp", "be", "slowdown", "be_gbps", "miss_frac", "hit_med_cyc", "inwin_miss_share",
                "sm_cyc_per_ns", "sm_cyc_per_ns_B", "slowdown_clockcorr", "note", "stop_lat_ns"]


def fixture_check():
    """real-schema fixture (fixtures/summary_rows.csv, pairs.cu kCols; co + summary rows per cell): p_slow must
    return the summary row's slowdown_clockcorr (else slowdown) -> list of failures"""
    here = os.path.dirname(os.path.abspath(__file__))
    fx = os.path.join(here, "fixtures", "summary_rows.csv")
    try: rows = list(csv.DictReader(open(fx)))
    except OSError: return ["fixture missing: " + fx]
    bad = []
    for cell in sorted({r["cell"] for r in rows}):
        rs = [r for r in rows if r["cell"] == cell]
        summ = [r for r in rs if r["phase"] == "summary"]
        if not summ: bad.append(f"fixture {cell}: no summary row"); continue
        want = fnum(summ[0]["slowdown_clockcorr"]) if fnum(summ[0]["slowdown_clockcorr"]) is not None else fnum(summ[0]["slowdown"])
        got = p_slow({"rows": rs, "meta": {}})
        if want is None or got is None or abs(got - want) > 1e-12: bad.append(f"fixture {cell}: p_slow={got} want {want}")
    kinds = {r["cell"].split("_")[0] for r in rows}
    if not {"sens", "real", "matched"} <= kinds: bad.append(f"fixture lacks a sens/real/matched cell (has {sorted(kinds)})")
    return bad


def selftest(ref=None):
    cols = COLS_DEFAULT
    if ref:
        try:
            for r in csv.DictReader(open(os.path.join(ref, "index.csv"))):
                if r["status"] == "OK":
                    cols = next(csv.reader(open(os.path.join(ref, r["subdir"], "results.csv")))); break
        except (OSError, StopIteration):
            print("SELFTEST FAIL: cannot read schema from " + ref); return 1
        miss = [c for c in COLS_DEFAULT if c not in cols]
        if miss: print("SELFTEST FAIL: schema lacks " + ",".join(miss)); return 1
    rnd = random.Random(7)
    here = os.path.dirname(os.path.abspath(__file__))
    cf = next((p for p in (os.path.join(here, "sst_cells.md"), os.path.join(here, "..", "..", "src", "pairs", "sst_cells.md")) if os.path.exists(p)), None)
    if not cf: print("SELFTEST FAIL: sst_cells.md not found"); return 1
    cellnames = [l.split()[1] for l in open(cf)
                 if l.startswith("CELL ")]
    want_slow = {"real_fma_gateup1_allctx": 0.5, "sens_copy16_chase100_hot_host": 15, "sens_copy16_chase100_hot_device": 12,
                 "sens_gemm512_chase100_host_n1": 0.08, "sens_gemm512_chase100_host_n8448": 0.3, "sens_copy16_chase100_host_n1": 0.1,
                 "sens_copy16_chase100_host_n8448": 5, "sens_gemm512_occupy_host": 0.06, "sens_gemm512_occupy_device": 0.005,
                 "matched_copy12_large_t16_40": 0.4, "matched_copy12_small_t16_40": 0.2, "matched_copy12_large_t16_96": 1.2,
                 "matched_copy12_small_t16_96": 0.2, "matched_copy12_large_t16_16": 0.2, "matched_copy12_small_t16_16": 0.2,
                 "matched_copy8_small_t16_40_real": 0.1, "matched_copy8_small_t16_40_placebo": 0.3,
                 "matched_copy8_large_t16_40_real": 0.2, "matched_copy8_large_t16_40_placebo": 0.5,
                 "sens_copy4_stream96_real": 0.1, "sens_fma_chase100_host_n1": 0.01, "sens_fma_chase100_device_n1": 0.005, "sens_gemm512_chase100_host_n1_bo10us": 0.02, "sens_copy4_stream96_placebo": 0.6, "sens_copy8_none_placebo": 0.0}
    miss_of = {"sampler_none": 0.0, "sampler_stream2": 0.01, "sampler_chase100_device_off": 0.9, "sampler_stream100_pre": 0.95, "sampler_gateup1": 0.2}
    root = tempfile.mkdtemp(prefix="sst_selftest_")
    try:
        idx = [["cell", "cycle", "subdir", "exit_code", "label", "duration_s", "gpu_uuid", "status", "attempt", "flags", "pid", "proc_starttime", "gpu_index"]]
        k = 0
        for cy in range(1, 17):
            for c in cellnames:
                if c in GATES and cy > 1: continue
                k += 1; sub = f"{k:04d}_{c}_c{cy}_a1"; d = os.path.join(root, sub); os.makedirs(d)
                idx.append([c, cy, sub, 0, "TENANT_IDLE", 1, "GPU-x", "OK", 1, "", 1, 1, 0])
                meta, rows = {"be": {"name": "none" if c.endswith("_none") or "_none_" in c else "x"}}, []
                if "twin" in c or "_t16_" in c:
                    meta["twin_solo"] = {"throttle_cyc": 0, "rate_ratio_large_over_small": 1 + rnd.uniform(-0.005, 0.005)}
                meta["be_solo"] = {"gbps": 100.0}
                if c.startswith("sampler"): meta["sampler_overhead"] = {"cyc_median": 20, "reps": 1000}
                base = want_slow.get(c, 0.0 if "_none" in c or "occupy" in c else 0.01 if c.startswith(("real_fma", "sens_fma_stream48")) else 0.3)
                if c.startswith("sens_") and c.endswith("_device_n1") or c.endswith("_device_n8448"): base = 0.005
                for b in range(6):
                    r = {x: "" for x in cols}
                    if c.startswith("sampler"):
                        m = miss_of[c]
                        r.update(phase="solo", inwin_miss_share=0.0, hit_med_cyc=300); rows.append(r)
                        r = dict(r); r.update(phase="co", inwin_miss_share=m + rnd.uniform(-0.005, 0.005), hit_med_cyc=380 if c == "sampler_stream2" else 300)
                    else:
                        r.update(phase="co", slowdown_clockcorr=base + rnd.uniform(-0.002, 0.002), be_gbps=80, sm_cyc_per_ns=1.98, sm_cyc_per_ns_B=1.98, stop_lat_ns=100000)
                    rows.append(r)
                with open(os.path.join(d, "results.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow({x: rr.get(x, "") for x in cols}) for rr in rows]
                json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
                if c.startswith("sampler"):
                    with open(os.path.join(d, "hist.csv"), "w") as f:
                        f.write("block,phase,bin_lo_cyc,region,count\n0,solo,320,hit,500\n0,solo,500,hit,300\n0,co,300,hit,400\n0,co,600,miss,100\n")
                    with open(os.path.join(d, "samples.csv"), "w") as f:
                        f.write("rep,hop,smid,lat_cyc,t_ns,line_offset_bytes,class\n0,0,0,600,0,0,miss\n")
        with open(os.path.join(root, "index.csv"), "w", newline="") as f: csv.writer(f).writerows(idx)
        cells, seen, mc, size = load(root)
        out, ok = score(cells, seen, mc, size)
        san = sanity(cells, exclude_twins(cells))
        want = {"T1": "PASS", "T2": "HOST-POLLING", "T3": "INSTRUMENT-OK", "T4": "DESCRIPTIVE", "T5": "C2-CLEAN", "T6": "LEVER", "T9": "POLL-COUPLING"}
        got = {l.split(" | ")[0]: l.split(" | ")[-1] for l in out[1:] if l.split(" | ")[0] in want}
        bad = [f"{t}: got {got.get(t)} want {v}" for t, v in want.items() if got.get(t) != v]
        if not ok: bad.append("PILOT not PASS: " + out[0])
        bad += [f"sanity {r[0]} OUT ({r[3]})" for r in san if r[2] != "IN"]
        # one flip: break T5 POS -> T5 must become VOID
        for p in cells["matched_copy12_large_t16_96"]:
            for r in p["rows"]: r["slowdown_clockcorr"] = "0.2"
        out2, _ = score(cells, seen, mc, size)
        if not any(l.startswith("T5 |") and l.endswith("| VOID") for l in out2): bad.append("T5 not VOID when its POS fails")
        # gate map: R6/R8/R1 OUT void only their tests; gate rows stay IN
        flip = [(r[0], r[1], "OUT" if r[0] in PROTECTS else r[2], r[3]) for r in san]
        g = {l.split(" | ")[0]: l.split(" | ")[-1] for l in apply_gate(out, flip)}
        for rr, (ts, tag) in PROTECTS.items():
            bad += [f"gate: {t} got {g.get(t)} want {tag} on {rr} OUT" for t in ts if not str(g.get(t)).startswith(tag)]
        bad += [f"gate: T2 changed to {g.get('T2')}" for _ in [0] if g.get("T2") != got.get("T2")]
        if not all(r[2] == "IN" for r in flip if r[0] in GATE_ROWS): bad.append("gate rows not IN after protect-row flip")
        tw = cells["matched_copy12_small_t16_40"][0]["meta"]["twin_solo"]; old = tw["rate_ratio_large_over_small"]
        tw["rate_ratio_large_over_small"] = 1.02
        if dict((r[0], r[2]) for r in sanity(cells))["R6"] != "OUT": bad.append("R6 IN with one process at 2%")
        tw["rate_ratio_large_over_small"] = old
        bad += fixture_check()
        if bad:
            print("SELFTEST FAIL"); [print("  " + b) for b in bad]; return 1
        print(f"SELFTEST PASS ({len(want)} verdicts, {len(san)} sanity rows, VOID rule, real-schema fixture, schema={'batch' if ref else 'default'})")
        return 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main(a):
    if a[:1] == ["--selftest"]: return selftest(a[1] if len(a) > 1 else None)
    if a[:1] == ["--sanity"] and len(a) == 2:
        cells, *_ = load(a[1])
        rows = sanity(cells, exclude_twins(cells))
        for r in rows: print(" | ".join(r))
        allin = all(r[2] == "IN" for r in rows)
        gate = all(r[2] == "IN" for r in rows if r[0] in GATE_ROWS)
        print("SANITY " + ("ALL_IN" if allin else "OUT: " + ",".join(r[0] for r in rows if r[2] != "IN")))
        for r in rows:
            if r[0] in PROTECTS and r[2] != "IN": print(f"  {r[0]} OUT -> {','.join(PROTECTS[r[0]][0])} {PROTECTS[r[0]][1]}")
        print("MAIN " + ("RUN" if gate else "STOP: gate rows OUT " + ",".join(r[0] for r in rows if r[0] in GATE_ROWS and r[2] != "IN")))
        return 0 if gate else 1
    if len(a) == 1:
        cells, seen, mc, size = load(a[0]); nx = exclude_twins(cells)
        out, ok = score(cells, seen, mc, size)
        out = apply_gate(out, sanity(cells, nx))
        out.insert(1, f"R6 twin processes off > 5% (descriptive, not excluded): {nx}")
        print("\n".join(out)); return 0
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
