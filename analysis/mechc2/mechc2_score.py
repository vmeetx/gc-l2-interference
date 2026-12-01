#!/usr/bin/env python3
"""MECHC2 scorer (docs/prereg/MECHC2_2026-11-30.md): C1 rerun. Usage: mechc2_score.py BATCH_gpu01 BATCH_gpu02 | --selftest

Unchanged from MECHC (analysis/mechc/mechc_score.py): C1 rule and CI (t2_score smem, boot), band, controls, process count / G7,
per-cell rows from mechx_explore.analyse. New: the validity sum uses the WINDOW-MATCHED twin rate (window_bw.blocks:
be_gemms_per_s x bytes per GEMM, pairs.cu:1836) in the probe-group counterpart, plus that cell's probe delivered BW Bp/(1+s2);
a probe-group twin cell whose median worst-case edge error (2 / GEMMs per block) exceeds 0.02 VOIDs C1 on that node.
Per node: C1 HOLDS / FAILS / VOID. Over nodes: HOLDS iff both HOLD; FAILS if either FAILS; else VOID; one node -> INCOMPLETE.
DESCRIPTIVE (not claimed): the lever's cost (window-matched twin co-run rate next to P1 at 3 and 9 MB, over its solo rate) and
window-matched probe-group shares at 3 MB, 9 MB and for D1.
"""
import csv, json, os, random, statistics as st, sys, tempfile

_here = os.path.dirname(os.path.abspath(__file__))
# _here first: deploy.sh flat-copies window_bw, e1_score, mechx_explore, rw_score, t2_score and pairs4_score next to this file
for _p in (_here, os.path.join(_here, "..", "window"), os.path.join(_here, "..", "e1"), os.path.join(_here, "..", "mechx"),
           os.path.join(_here, "..", "rw"), os.path.join(_here, "..", "t2"), os.path.join(_here, "..", "pairs4")):
    if _p not in sys.path: sys.path.insert(0, _p)
import rw_score as RW        # noqa: E402
import t2_score as T2        # noqa: E402
import mechx_explore as ME   # noqa: E402
import window_bw as W        # noqa: E402

NODES = ("gpu01", "gpu02")
B_PEAK_GBPS = RW.B_PEAK / 1e9          # 3350 GB/s
RATIO_MIN, CTL_MAX, BAND, EDGE_MAX = 1.5, 0.005, (2214.0, 2447.0), 0.02
G3, G9, GD1 = "MECHC2_g_tw_v16_u4_c2", "MECHC2_g_tw_v16_u8_c3", "MECHC2_g_d1"
P3, P9, PD1 = "MECHC2_p_tw_v16_u4_c2", "MECHC2_p_tw_v16_u8_c3", "MECHC2_p_d1"
PEER = {G3: P3, G9: P9}
CTLS = ("MECHC2_g_ctl", "MECHC2_p_ctl")
CELLS = ["MECHC2_g_ctl", G3, G9, GD1, "MECHC2_p_ctl", P3, P9, PD1]


class Bad(Exception): pass


def node_of(batch):
    for n in NODES:
        if n in os.path.basename(os.path.normpath(batch)): return n
    raise Bad(f"no node name (gpu01/gpu02) in batch dir {batch}")


def commit_of(batch):
    cp = os.path.join(os.path.normpath(os.path.join(batch, "..", "..")), "COMMIT")
    if not os.path.isfile(cp): raise Bad(f"no COMMIT file at {cp}")
    return open(cp).read().strip()


def m_of(v, k): return RW.mean([p[k] for p in v if RW.fin(p.get(k))])


def usable(ps):   # rw_score's process-count and clock-drift conditions (as mechc_score.usable)
    if len(ps) < RW.MIN_PROCS: return f"{len(ps)} valid processes < {RW.MIN_PROCS}"
    if any(p.get("g7") for p in ps): return "G7_CLOCK_DRIFT"
    return ""


def ratio(a9, a3):
    d = T2.smem(a3); n = T2.smem(a9)
    return n / d if RW.fin(n) and RW.fin(d) and d > 0 else None


def window(batch):
    """per cell (non-control): process list [{'s2', 'nb_win', 'eb': [...], 'void': [...]}] from window_bw.blocks; same filter as ME.load"""
    out = {}
    for r in csv.DictReader(open(os.path.join(batch, "index.csv"))):
        c = r.get("cell")
        if c not in CELLS or c.endswith("_ctl") or r.get("label") not in ME.POOL or r.get("status", "OK") != "OK": continue
        d = os.path.join(batch, r["subdir"])
        if not os.path.isfile(os.path.join(d, "results.csv")): continue
        bl = W.blocks(d); good = [b for b in bl if not b[2]]
        out.setdefault(c, []).append({"s2": T2.proc(d).get("s2"), "nb_win": RW.mean([b[0] for b in good]) if good else None,
                                      "eb": [b[1] for b in good], "void": [b[2] for b in bl if b[2]]})
    return out


def edge_med(ps):
    e = [x for p in ps for x in p["eb"]]
    return st.median(e) if e else None


def node_eval(batch, out, tag):
    by, _ = ME.load(batch)
    rows = {r["cell"]: r for r in ME.analyse(batch)[0]}
    win = window(batch)
    g = lambda c, k: (rows.get(c) or {}).get(k)
    nbw = lambda c: m_of(win.get(c, []), "nb_win")
    out(f"[{tag}] n=" + ",".join(f"{c}:{len(by.get(c, []))}" for c in CELLS))
    why = []
    for c in CTLS:
        ps = by.get(c, []); u = usable(ps); a1, a2 = m_of(ps, "s1"), m_of(ps, "s2")
        out(f"[{tag}]   control {c}: s1={RW.fmt(a1)} s2={RW.fmt(a2)} (bound |s| <= {CTL_MAX}) {u}")
        if u or not (RW.fin(a1) and RW.fin(a2)) or abs(a1) > CTL_MAX or abs(a2) > CTL_MAX: why.append(f"control {c} failed")
    for c in (G3, G9):
        pc = PEER[c]; u = usable(by.get(c, [])); solo = g(c, "solo_gbps")
        tw, hco = nbw(pc), g(pc, "hp_co_gbps"); vsum = tw + hco if None not in (tw, hco) else None
        em = edge_med(win.get(pc, [])); nv = sum(len(p["void"]) for p in win.get(pc, []))
        out(f"[{tag}]   {c}: solo={RW.fmt(solo)} GB/s (band {BAND[0]:.0f}-{BAND[1]:.0f}) s={RW.fmt(g(c, 's_hp'))} s_mem={RW.fmt(g(c, 'smem_hp'))} {u}")
        out(f"[{tag}]   {c}: validity_sum({pc}) = twin_win {RW.fmt(tw)} + probe_delivered {RW.fmt(hco)} = {RW.fmt(None if vsum is None else vsum / 1e3)} TB/s "
            f"(limit {B_PEAK_GBPS / 1e3:.2f}; scored-rate sum {RW.fmt(None if g(pc, 'over_peak_sum_gbps') is None else g(pc, 'over_peak_sum_gbps') / 1e3)}, not used) "
            f"edge_error_median={RW.fmt(em)} (limit {EDGE_MAX}) void_blocks={nv}")
        if u: why.append(f"{c}: {u}")
        if solo is None or not (BAND[0] <= solo <= BAND[1]): why.append(f"{c}: band (solo {RW.fmt(solo)})")
        if vsum is None or vsum > B_PEAK_GBPS: why.append(f"{c}: validity sum ({RW.fmt(None if vsum is None else vsum / 1e3)} TB/s via {pc})")
        if em is None or em > EDGE_MAX: why.append(f"{c}: edge error ({pc} median {RW.fmt(em)} > {EDGE_MAX})")
    # DESCRIPTIVE (not claimed)
    for c in (G3, G9):
        solo, cw = g(c, "solo_gbps"), nbw(c)
        out(f"[{tag}]   DESCRIPTIVE lever cost (not claimed) {c}: twin window-matched co-run {RW.fmt(cw)} GB/s next to P1 / solo {RW.fmt(solo)} = "
            f"{RW.fmt(None if None in (cw, solo) or not solo else cw / solo)} (edge_error_median={RW.fmt(edge_med(win.get(c, [])))})")
    pctl = by.get("MECHC2_p_ctl", [])
    shw = {}
    for c in (P3, P9, PD1):
        v = [{"s2": p["s2"], "gbps": p["nb_win"]} for p in win.get(c, []) if RW.fin(p.get("s2")) and RW.fin(p.get("nb_win"))]
        shw[c] = T2.share(pctl, v) if pctl and v else None
    out(f"[{tag}]   DESCRIPTIVE probe group (not claimed): window-matched share 3MB={RW.fmt(shw[P3])} 9MB={RW.fmt(shw[P9])} D1={RW.fmt(shw[PD1])}; "
        f"as-scored share 3MB={RW.fmt(g(P3, 'share'))} 9MB={RW.fmt(g(P9, 'share'))} D1={RW.fmt(g(PD1, 'share'))}")
    out(f"[{tag}]   DESCRIPTIVE P1 D1 reference: s={RW.fmt(g(GD1, 's_hp'))} s_mem={RW.fmt(g(GD1, 'smem_hp'))}")
    if why: return "VOID", "; ".join(why)
    r = ratio(by[G9], by[G3]); lo, hi = T2.boot(ratio, [by[G9], by[G3]])
    ok = RW.fin(lo) and lo >= RATIO_MIN
    return ("HOLDS" if ok else "FAILS"), f"s_mem(9MB)/s_mem(3MB) = {RW.fmt(r)} CI95 [{RW.fmt(lo)},{RW.fmt(hi)}], lower bound >= {RATIO_MIN}: {ok}"


def score(batches, out=print):
    try:
        nodes = {}
        for b in batches: nodes[node_of(b)] = b
        commits = {n: commit_of(b) for n, b in nodes.items()}
    except Bad as e:
        out(f"PROVENANCE FAIL: {e}"); return 2, None
    if len(set(commits.values())) > 1: out(f"PROVENANCE FAIL: commits differ {commits}"); return 2, None
    per = {}
    for n, b in sorted(nodes.items()):
        out(f"[{n}] batch {b} commit={commits[n]}")
        v, w = node_eval(b, out, n); out(f"[{n}] C1 {v}: {w}"); per[n] = v
    if set(per) != set(NODES): verdict = "INCOMPLETE"
    else:
        vs = [per[n] for n in NODES]
        verdict = "HOLDS" if all(x == "HOLDS" for x in vs) else "FAILS" if "FAILS" in vs else "VOID"
    out(f"VERDICT C1 {verdict}")
    return 0, verdict


# ---- selftest: synthetic batches (rw_score._proc real schema), co rows given window columns; meta be M/N/K set per process so
#      that GEMMs per block hit a chosen count without touching t_hp_* (s2 is computed from them) ----
BASE = {"MECHC2_g_ctl": (0.0, 0.0, None), G3: (0.33, 2000.0, 2330.0), G9: (0.75, 2000.0, 2300.0), GD1: (0.90, 2000.0, 2460.0),
        "MECHC2_p_ctl": (0.0, 0.0, None), P3: (0.25, 1800.0, 2330.0), P9: (0.50, 2000.0, 2300.0), PD1: (0.60, 2342.0, 2460.0)}
# window-matched rate (GB/s) and GEMMs per block: P3 1700 + 1000/1.25 = 2.50 TB/s; P9 1800 + 1000/1.5 = 2.47 TB/s
WIN = {G3: (1500.0, 30.0), G9: (1400.0, 40.0), GD1: (1600.0, 40.0), P3: (1700.0, 120.0), P9: (1800.0, 200.0), PD1: (2000.0, 240.0)}


def _batch(tmp, node, spec, win=None, commit="TEST"):
    win = dict(WIN, **(win or {}))
    root = tempfile.mkdtemp(dir=tmp); batch = os.path.join(root, "runs", f"gated_{node}_g0_20261130_0000")
    os.makedirs(batch); open(os.path.join(root, "COMMIT"), "w").write(commit)
    rows, rnd = [], random.Random(17)
    for c in CELLS:
        s, gbps, solo = spec.get(c, BASE[c]); probe = "_p_" in c
        for i in range(8):
            sub = f"{c}_{i}"; e = rnd.uniform(-1e-4, 1e-4) if c.endswith("_ctl") else rnd.uniform(-0.002, 0.002)
            d = os.path.join(batch, sub)
            RW._proc(d, "rw_p_x" if probe else "rw_g_x", s + e, 1.0, gbps, 1000 * i + rnd.randint(0, 999), solo_ms=RW.PSOLO if probe else 1.0)
            mp = os.path.join(d, "meta.json"); m = json.load(open(mp)); m["be_solo"] = {"gbps": solo}
            if c in win:
                rate, neq = win[c]; rp = os.path.join(d, "results.csv")
                rr = list(csv.DictReader(open(rp))); fn = list(rr[0].keys()) + [k for k in ("be_gemms_per_s", "be_count") if k not in rr[0]]
                co = [x for x in rr if x.get("phase") == "co"]
                dt = st.median([(float(x["t_hp_stop_ns"]) - float(x["t_hp_start_ns"])) * 1e-9 for x in co])
                N = max(1, int(rate * 1e9 * dt / neq / (2 * 4096)))          # bytes per GEMM ~ rate x dt / neq
                gb = W.al(2 * 4096 * 8) + W.al(2 * 4096 * N) + W.al(2 * 8 * N)
                for x in co: x["be_gemms_per_s"], x["be_count"] = repr(rate * 1e9 / gb), "500"
                with open(rp, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fn); w.writeheader(); w.writerows(rr)
                m["be"] = {"name": c, "M": 8, "N": N, "K": 4096}
            json.dump(m, open(mp, "w"))
            rows.append({"cell": c, "label": "CLEAN", "subdir": sub, "cycle": i + 1, "exit_code": "0", "status": "OK"})
    with open(os.path.join(batch, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "label", "subdir", "cycle", "exit_code", "status"]); w.writeheader(); w.writerows(rows)
    return batch


def selftest():
    tmp = tempfile.mkdtemp()
    cases = [   # name, P1/probe spec, window spec, want, nodes, must-appear text
        ("ratio 2.27 on both nodes -> HOLDS", {}, {}, "HOLDS", 2, "validity_sum(MECHC2_p_tw_v16_u4_c2) = twin_win 1700"),
        ("ratio 1.36 -> FAILS", {G9: (0.45, 2000.0, 2300.0)}, {}, "FAILS", 2, None),
        ("9 MB twin solo 2100 outside band -> VOID", {G9: (0.75, 2000.0, 2100.0)}, {}, "VOID", 2, "band"),
        ("P1 control |s| 0.006 -> VOID", {"MECHC2_g_ctl": (0.006, 0.0, None)}, {}, "VOID", 2, "control MECHC2_g_ctl failed"),
        ("probe control |s2| 0.006 -> VOID", {"MECHC2_p_ctl": (0.006, 0.0, None)}, {}, "VOID", 2, "control MECHC2_p_ctl failed"),
        ("window-matched validity sum 9 MB 2700 + 667 > 3350 -> VOID", {}, {P9: (2700.0, 200.0)}, "VOID", 2, "validity sum"),
        ("scored rate over peak (2800 + 800) but window-matched 1700 + 800 -> still HOLDS", {P3: (0.25, 2800.0, 2330.0)}, {}, "HOLDS", 2, None),
        ("edge error: 3 MB probe twin 50 GEMMs per block (0.04) -> VOID", {}, {P3: (1700.0, 50.0)}, "VOID", 2, "edge error"),
        ("one node only -> INCOMPLETE", {}, {}, "INCOMPLETE", 1, None),
    ]
    ok = True
    for name, spec, win, want, nn, must in cases:
        lines = []
        bs = [_batch(tmp, "gpu01", spec, win)] + ([_batch(tmp, "gpu02", spec, win)] if nn == 2 else [])
        rc, v = score(bs, out=lines.append)
        good = rc == 0 and v == want and (must is None or any(must in l for l in lines)); ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: rc={rc} {v}")
        if not good: print("\n".join(lines))
    lines = []
    rc, v = score([_batch(tmp, "gpu01", {}, commit="A"), _batch(tmp, "gpu02", {}, commit="B")], out=lines.append)
    good = rc == 2; ok &= good; print(f"{'PASS' if good else 'FAIL'} commit differs between nodes -> exit 2: rc={rc}")
    lines = []
    rc, v = score([_batch(tmp, "gpu01", {}), _batch(tmp, "gpu02", {})], out=lines.append)
    good = (sum("DESCRIPTIVE lever cost (not claimed)" in l for l in lines) == 4 and any("window-matched share 3MB=" in l and "D1=" in l for l in lines)
            and any("edge_error_median=0.0167" in l or "edge_error_median=0.016" in l for l in lines))
    ok &= good; print(f"{'PASS' if good else 'FAIL'} descriptive lines (lever cost x2 per node, window-matched shares) and edge median 2/120")
    if not good: print("\n".join(lines))
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: sys.exit(selftest())
    if len(sys.argv) < 2: print(__doc__); sys.exit(2)
    rc, _ = score(sys.argv[1:])
    sys.exit(rc)
