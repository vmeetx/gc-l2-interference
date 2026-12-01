#!/usr/bin/env python3
"""MECHC scorer (docs/prereg/MECHC_2026-11-29.md): confirms C1 only. Usage: mechc_score.py BATCH_gpu01 BATCH_gpu02 | --selftest

Per-cell rows (solo BW, share, over-peak sum, s / s_mem with each group's own control) from mechx_explore.analyse; processes
from mechx_explore.load (t2_score.proc); s_mem and the bootstrap from t2_score (smem, boot); process-count / clock flags as
rw_score. New here: the C1 ratio rule, the band / control / peak VOID rules, the verdicts.
Per node: C1 HOLDS / FAILS / VOID. Over nodes: HOLDS iff both HOLD; FAILS if either FAILS; else VOID; one node -> INCOMPLETE.
Probe group: DESCRIPTIVE only (shares, 9-3 and 9-6 differences), no verdict.
"""
import csv, json, os, random, sys, tempfile

_here = os.path.dirname(os.path.abspath(__file__))
# _here first: deploy.sh flat-copies mechx_explore, rw_score, t2_score and pairs4_score next to this file
for _p in (_here, os.path.join(_here, "..", "mechx"), os.path.join(_here, "..", "rw"), os.path.join(_here, "..", "t2"), os.path.join(_here, "..", "pairs4")):
    if _p not in sys.path: sys.path.insert(0, _p)
import rw_score as RW        # noqa: E402
import t2_score as T2        # noqa: E402
import mechx_explore as ME   # noqa: E402

NODES = ("gpu01", "gpu02")
B_PEAK = RW.B_PEAK
RATIO_MIN, CTL_MAX, BAND = 1.5, 0.005, (2214.0, 2447.0)
G3, G9 = "MECHC_g_tw_v16_u4_c2", "MECHC_g_tw_v16_u8_c3"
PEER = {G3: "MECHC_p_tw_v16_u4_c2", G9: "MECHC_p_tw_v16_u8_c3"}   # same twin config next to the probe: peak sum stand-in
CTLS = ("MECHC_g_ctl", "MECHC_p_ctl")
P3, P6, P9, PD1 = "MECHC_p_tw_v16_u4_c2", "MECHC_p_tw_v16_u8_c2", "MECHC_p_tw_v16_u8_c3", "MECHC_p_d1"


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


def usable(ps):   # rw_score's process-count and clock-drift conditions (rw_score.gates l.71-73)
    if len(ps) < RW.MIN_PROCS: return f"{len(ps)} valid processes < {RW.MIN_PROCS}"
    if any(p.get("g7") for p in ps): return "G7_CLOCK_DRIFT"
    return ""


def ratio(a9, a3):
    d = T2.smem(a3); n = T2.smem(a9)
    return n / d if RW.fin(n) and RW.fin(d) and d > 0 else None


def node_eval(batch, out, tag):
    by, _ = ME.load(batch)
    rows = {r["cell"]: r for r in ME.analyse(batch)[0]}
    g = lambda c, k: (rows.get(c) or {}).get(k)
    out(f"[{tag}] n=" + ",".join(f"{c}:{len(v)}" for c, v in sorted(by.items())))
    why = []
    for c in CTLS:
        ps = by.get(c, []); u = usable(ps); a1, a2 = m_of(ps, "s1"), m_of(ps, "s2")
        out(f"[{tag}]   control {c}: s1={RW.fmt(a1)} s2={RW.fmt(a2)} (bound |s| <= {CTL_MAX}) {u}")
        if u or not (RW.fin(a1) and RW.fin(a2)) or abs(a1) > CTL_MAX or abs(a2) > CTL_MAX: why.append(f"control {c} failed")
    for c in (G3, G9):
        u = usable(by.get(c, [])); solo = g(c, "solo_gbps"); ps = g(PEER[c], "over_peak_sum_gbps")
        out(f"[{tag}]   {c}: solo={RW.fmt(solo)} GB/s (band {BAND[0]:.0f}-{BAND[1]:.0f}) s={RW.fmt(g(c, 's_hp'))} s_mem={RW.fmt(g(c, 'smem_hp'))} "
            f"peak_sum({PEER[c]})={RW.fmt(None if ps is None else ps / 1e3)} TB/s {u}")
        if u: why.append(f"{c}: {u}")
        if solo is None or not (BAND[0] <= solo <= BAND[1]): why.append(f"{c}: band (solo {RW.fmt(solo)})")
        if ps is None or ps * 1e9 > B_PEAK: why.append(f"{c}: HBM peak ({RW.fmt(None if ps is None else ps / 1e3)} TB/s via {PEER[c]})")
    out(f"[{tag}]   DESCRIPTIVE P1 D1 reference: s={RW.fmt(g('MECHC_g_d1', 's_hp'))} s_mem={RW.fmt(g('MECHC_g_d1', 'smem_hp'))}")
    sh = {c: g(c, "share") for c in (P3, P6, P9, PD1)}
    d = lambda a, b: None if sh[a] is None or sh[b] is None else sh[a] - sh[b]
    out(f"[{tag}]   DESCRIPTIVE probe group (not claimed): share 3MB={RW.fmt(sh[P3])} 6MB={RW.fmt(sh[P6])} 9MB={RW.fmt(sh[P9])} "
        f"D1={RW.fmt(sh[PD1])}; 9-3={RW.fmt(d(P9, P3))} 9-6={RW.fmt(d(P9, P6))}; peak sums "
        + " ".join(f"{c[8:]}={RW.fmt(None if g(c, 'over_peak_sum_gbps') is None else g(c, 'over_peak_sum_gbps') / 1e3)}" for c in (P3, P6, P9, PD1)))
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


# ---- selftest: synthetic batches (rw_score._proc writes the real results/launches schema) ----
CELLS = ["MECHC_g_ctl", G3, G9, "MECHC_g_d1", "MECHC_p_ctl", P3, P6, P9, PD1]


def _batch(tmp, node, spec, commit="TEST"):
    root = tempfile.mkdtemp(dir=tmp); batch = os.path.join(root, "runs", f"gated_{node}_g0_20261129_0000")
    os.makedirs(batch); open(os.path.join(root, "COMMIT"), "w").write(commit)
    rows, rnd = [], random.Random(13)
    base = {"MECHC_g_ctl": (0.0, 0.0, None), G3: (0.33, 2000.0, 2330.0), G9: (0.75, 2000.0, 2300.0), "MECHC_g_d1": (0.90, 2000.0, 2460.0),
            "MECHC_p_ctl": (0.0, 0.0, None), P3: (0.25, 1800.0, 2330.0), P6: (0.40, 1900.0, 2340.0), P9: (0.50, 2000.0, 2300.0), PD1: (0.60, 2342.0, 2460.0)}
    for c in CELLS:
        s, gbps, solo = spec.get(c, base[c]); probe = "_p_" in c
        for i in range(8):
            sub = f"{c}_{i}"; e = rnd.uniform(-1e-4, 1e-4) if c.endswith("_ctl") else rnd.uniform(-0.002, 0.002)
            RW._proc(os.path.join(batch, sub), "rw_p_x" if probe else "rw_g_x", s + e, 1.0, gbps, 1000 * i + rnd.randint(0, 999),
                     solo_ms=RW.PSOLO if probe else 1.0)
            mp = os.path.join(batch, sub, "meta.json"); m = json.load(open(mp)); m["be_solo"] = {"gbps": solo}; json.dump(m, open(mp, "w"))
            rows.append({"cell": c, "label": "CLEAN", "subdir": sub, "cycle": i + 1, "exit_code": "0", "status": "OK"})
    with open(os.path.join(batch, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "label", "subdir", "cycle", "exit_code", "status"]); w.writeheader(); w.writerows(rows)
    return batch


def selftest():
    tmp = tempfile.mkdtemp()
    # P1 s_mem 0.75 / 0.33 = 2.27 (kappa 1) -> HOLDS; 9 MB at 0.45 -> 1.36 -> FAILS. Probe peers: 2000 + 1000/1.5 = 2.667 TB/s.
    cases = [
        ("ratio 2.27 on both nodes -> HOLDS", {}, "HOLDS", 2, None),
        ("ratio 1.36 -> FAILS", {G9: (0.45, 2000.0, 2300.0)}, "FAILS", 2, None),
        ("9 MB twin solo 2100 outside band -> VOID", {G9: (0.75, 2000.0, 2100.0)}, "VOID", 2, "band"),
        ("P1 control |s| 0.006 -> VOID", {"MECHC_g_ctl": (0.006, 0.0, None)}, "VOID", 2, "control MECHC_g_ctl failed"),
        ("probe peer of 3 MB over 3.35 TB/s -> VOID", {P3: (0.25, 2800.0, 2330.0)}, "VOID", 2, "HBM peak"),
        ("one node only -> INCOMPLETE", {}, "INCOMPLETE", 1, None),
    ]
    ok = True
    for name, spec, want, nn, must in cases:
        lines = []
        bs = [_batch(tmp, "gpu01", spec)] + ([_batch(tmp, "gpu02", spec)] if nn == 2 else [])
        rc, v = score(bs, out=lines.append)
        good = rc == 0 and v == want and (must is None or any(must in l for l in lines)); ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: rc={rc} {v}")
        if not good: print("\n".join(lines))
    lines = []
    rc, v = score([_batch(tmp, "gpu01", {}, "A"), _batch(tmp, "gpu02", {}, "B")], out=lines.append)
    good = rc == 2; ok &= good; print(f"{'PASS' if good else 'FAIL'} commit differs between nodes -> exit 2: rc={rc}")
    lines = []
    rc, v = score([_batch(tmp, "gpu01", {}), _batch(tmp, "gpu02", {})], out=lines.append)
    good = any("DESCRIPTIVE probe group (not claimed)" in l and "9-3=" in l and "9-6=" in l for l in lines) and not any(l.startswith("VERDICT") and "C2" in l for l in lines)
    ok &= good; print(f"{'PASS' if good else 'FAIL'} probe group printed as DESCRIPTIVE (shares, 9-3, 9-6), no C2 verdict")
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: sys.exit(selftest())
    if len(sys.argv) < 2: print(__doc__); sys.exit(2)
    rc, _ = score(sys.argv[1:])
    sys.exit(rc)
