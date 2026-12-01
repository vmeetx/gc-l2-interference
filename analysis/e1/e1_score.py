#!/usr/bin/env python3
"""E1 scorer (docs/prereg/E1_2026-11-29.md). Usage: e1_score.py BATCH_gpu01 BATCH_gpu02 | --selftest

Every statistic comes from the frozen scorers: per-process fields from t2_score.proc, share from t2_score.share, s_mem from
t2_score.smem, CIs from t2_score.boot (analysis/t2/t2_score.py); process-count / clock flags as rw_score (MIN_PROCS, g7).
New here: the E1 cell names, the solo-rate proportional prediction, the HBM-peak sums, the E1 control bound and the verdicts.
Per node: HEADLINE (P1 s_mem CI lower bound) and SHARE_ANOMALY (D1 share CI lower bound vs proportional + 0.10) each HOLDS / FAILS / VOID. Over nodes: HOLDS iff both nodes HOLD; FAILS if any node
FAILS; else VOID; fewer than both nodes -> INCOMPLETE. Both FAIL -> OUTCOME RESTATE_SINGLE_SEQUENCE.
"""
import csv, json, os, random, sys, tempfile

_here = os.path.dirname(os.path.abspath(__file__))
# _here first: deploy.sh flat-copies rw_score, t2_score and pairs4_score next to this file
for _p in (_here, os.path.join(_here, "..", "rw"), os.path.join(_here, "..", "t2"), os.path.join(_here, "..", "pairs4")):
    if _p not in sys.path: sys.path.insert(0, _p)
import rw_score as RW   # noqa: E402
import t2_score as T2   # noqa: E402

NODES = ("gpu01", "gpu02")
POOL = ("CLEAN", "TENANT_IDLE")
B_PEAK = RW.B_PEAK            # 3.35e12 B/s
MS = (1, 8, 16, 64, 256)
SMEM_MIN, SHARE_EXCESS, CTL_MAX = 0.20, 0.10, 0.005   # prereg: kill rule from the organiser critical path step 4b (18 Nov draft); control bound fixed before the data
P_CTL, G_CTL = "E1_p_ctl", "E1_g_ctl"
P_CELLS = [f"E1_p_gu{m}" for m in MS] + ["E1_p_gu8_d50", "E1_p_str"]
G_CELLS = [f"E1_g_gu{m}" for m in MS] + ["E1_g_gu8_d50", "E1_g_str"]


class Bad(Exception): pass


def node_of(batch):
    for n in NODES:
        if n in os.path.basename(os.path.normpath(batch)): return n
    raise Bad(f"no node name (gpu01/gpu02) in batch dir {batch}")


def commit_of(batch):
    cp = os.path.join(os.path.normpath(os.path.join(batch, "..", "..")), "COMMIT")
    if not os.path.isfile(cp): raise Bad(f"no COMMIT file at {cp}")
    return open(cp).read().strip()


def load(batch):
    by = {c: [] for c in [P_CTL, G_CTL] + P_CELLS + G_CELLS}
    for r in csv.DictReader(open(os.path.join(batch, "index.csv"))):
        c = r.get("cell")
        if c not in by or r.get("label") not in POOL or r.get("status", "OK") != "OK": continue
        d = os.path.join(batch, r["subdir"])
        if not os.path.isfile(os.path.join(d, "results.csv")): continue
        p = T2.proc(d)
        try: p["be_solo"] = RW.P4.fnum((json.load(open(os.path.join(d, "meta.json"))).get("be_solo") or {}).get("gbps"))
        except (OSError, ValueError): p["be_solo"] = None
        by[c].append(p)
    return by


def probe_solo(ctl):
    # Bp from the frozen expression: t2_score.share with a unit neighbour (s2 0, 1 GB/s) returns 1e9 / (Bp + 1e9)
    sh = T2.share(ctl, [{"s2": 0.0, "gbps": 1.0}])
    return None if not sh else 1e9 * (1 / sh - 1)


def m_of(v, k): return RW.mean([p[k] for p in v if RW.fin(p.get(k))])


def usable(ps):   # rw_score's process-count and clock-drift conditions (rw_score.gates l.71-73)
    if len(ps) < RW.MIN_PROCS: return f"{len(ps)} valid processes < {RW.MIN_PROCS}"
    if any(p.get("g7") for p in ps): return "G7_CLOCK_DRIFT"
    return ""


def share_row(by, c, bp):
    v = by[c]; sh = T2.share(by[P_CTL], v) if v and by[P_CTL] else None
    s2, nb, solo = m_of(v, "s2"), m_of(v, "gbps"), m_of(v, "be_solo")
    psum = nb * 1e9 + bp / (1 + s2) if None not in (nb, s2, bp) else None
    prop = solo / (solo + bp / 1e9) if None not in (solo, bp) else None
    return {"share": sh, "prop": prop, "sum": psum, "solo": solo, "nb": nb, "n": len(v)}


def node_eval(by, out, tag):
    bp = probe_solo(by[P_CTL]) if by[P_CTL] else None
    out(f"[{tag}] n=" + ",".join(f"{c}:{len(by[c])}" for c in by) + f" probe_solo={RW.fmt(None if bp is None else bp / 1e9)} GB/s (E1_p_ctl)")
    # control bound, both timers
    ctl_bad = []
    for c in (P_CTL, G_CTL):
        u = usable(by[c])
        a1, a2 = m_of(by[c], "s1"), m_of(by[c], "s2")
        out(f"[{tag}]   control {c}: s1={RW.fmt(a1)} s2={RW.fmt(a2)} (bound |s| <= {CTL_MAX}) {u}")
        if u or not (RW.fin(a1) and RW.fin(a2)) or abs(a1) > CTL_MAX or abs(a2) > CTL_MAX: ctl_bad.append(c)
    # descriptive curves
    for c in P_CELLS:
        r = share_row(by, c, bp)
        out(f"[{tag}]   DESCRIPTIVE {c}: share={RW.fmt(r['share'])} proportional={RW.fmt(r['prop'])} solo={RW.fmt(r['solo'])} "
            f"nominal={RW.fmt(r['nb'])} peak_sum={RW.fmt(None if r['sum'] is None else r['sum'] / 1e12)} TB/s"
            f"{' VOID_PEAK' if r['sum'] is not None and r['sum'] > B_PEAK else ''}")
    for c in G_CELLS:
        out(f"[{tag}]   DESCRIPTIVE {c}: s={RW.fmt(m_of(by[c], 's1'))} s_mem={RW.fmt(T2.smem(by[c]))} n={len(by[c])}")
    v, why = {}, {}
    if ctl_bad:
        for k in ("HEADLINE", "SHARE_ANOMALY"): v[k], why[k] = "VOID", f"control bound failed: {ctl_bad}"
        return v, why
    g = by["E1_g_gu8"]; u = usable(g)
    if u: v["HEADLINE"], why["HEADLINE"] = "VOID", f"E1_g_gu8: {u}"
    else:
        sm = T2.smem(g); lo, hi = T2.boot(T2.smem, [g])
        ok = RW.fin(lo) and lo >= SMEM_MIN
        v["HEADLINE"] = "HOLDS" if ok else "FAILS"
        why["HEADLINE"] = f"P1 s_mem at M=8 = {RW.fmt(sm)} CI95 [{RW.fmt(lo)},{RW.fmt(hi)}], lower bound >= {SMEM_MIN}: {ok}"
    r = share_row(by, "E1_p_gu8", bp); u = usable(by["E1_p_gu8"])
    if u: v["SHARE_ANOMALY"], why["SHARE_ANOMALY"] = "VOID", f"E1_p_gu8: {u}"
    elif r["sum"] is None or r["share"] is None or r["prop"] is None:
        v["SHARE_ANOMALY"], why["SHARE_ANOMALY"] = "VOID", "share, proportional or peak sum undefined"
    elif r["sum"] > B_PEAK:
        v["SHARE_ANOMALY"], why["SHARE_ANOMALY"] = "VOID", f"HBM peak: D1 nominal + probe delivered {r['sum'] / 1e12:.3f} TB/s > 3.35"
    else:   # lower CI bound of the share (t2_score.boot over the probe control and the cell), as the headline rule
        lo, hi = T2.boot(T2.share, [by[P_CTL], by["E1_p_gu8"]])
        ok = RW.fin(lo) and lo >= r["prop"] + SHARE_EXCESS
        v["SHARE_ANOMALY"] = "HOLDS" if ok else "FAILS"
        why["SHARE_ANOMALY"] = (f"D1 share at M=8 {r['share']:.4f} CI95 [{RW.fmt(lo)},{RW.fmt(hi)}], lower bound vs proportional "
                                f"{r['prop']:.4f} + {SHARE_EXCESS}: {ok}")
    return v, why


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
        v, why = node_eval(load(b), out, n)
        for k in ("HEADLINE", "SHARE_ANOMALY"): out(f"[{n}] {k} {v[k]}: {why[k]}")
        per[n] = v
    verdict = {}
    for k in ("HEADLINE", "SHARE_ANOMALY"):
        if set(per) != set(NODES): verdict[k] = "INCOMPLETE"
        else:
            vs = [per[n][k] for n in NODES]
            verdict[k] = "HOLDS" if all(x == "HOLDS" for x in vs) else "FAILS" if "FAILS" in vs else "VOID"
        out(f"VERDICT {k} {verdict[k]}")
    if verdict["HEADLINE"] == "FAILS" and verdict["SHARE_ANOMALY"] == "FAILS": out("OUTCOME RESTATE_SINGLE_SEQUENCE (both claims fail on both nodes' rule)")
    return 0, verdict


# ---- selftest: synthetic batches (rw_score._proc writes the real results/launches schema) ----
def _batch(tmp, node, spec, commit="TEST"):
    root = tempfile.mkdtemp(dir=tmp); batch = os.path.join(root, "runs", f"gated_{node}_g0_20261129_0000")
    os.makedirs(batch); open(os.path.join(root, "COMMIT"), "w").write(commit)
    rows, rnd = [], random.Random(11)
    for c in [P_CTL, G_CTL] + P_CELLS + G_CELLS:
        t = spec.get(c, (0.0, 0.0, None) if c.endswith("_ctl") else (0.30, 2000.0, 2200.0))
        s, gbps, solo = t[:3]; noise = t[3] if len(t) > 3 else (1e-4 if c.endswith("_ctl") else 0.002)
        probe = c.startswith("E1_p_")
        for i in range(6):
            sub = f"{c}_{i}"; e = rnd.uniform(-noise, noise)
            RW._proc(os.path.join(batch, sub), "rw_p_x" if probe else "rw_g_x", s + e, 1.0, gbps, 1000 * i + rnd.randint(0, 999),
                     solo_ms=RW.PSOLO if probe else 1.0)
            mp = os.path.join(batch, sub, "meta.json"); m = json.load(open(mp)); m["be_solo"] = {"gbps": solo}; json.dump(m, open(mp, "w"))
            rows.append({"cell": c, "label": "CLEAN", "subdir": sub, "cycle": i + 1, "exit_code": "0", "status": "OK"})
    with open(os.path.join(batch, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "label", "subdir", "cycle", "exit_code", "status"]); w.writeheader(); w.writerows(rows)
    return batch


def selftest():
    tmp = tempfile.mkdtemp()
    # Probe solo 1.0e12 B/s (rw_score PSOLO). E1_p_gu8: s2 0.6, nominal 2342 -> share 2.342/(2.342+0.625) = 0.789, peak sum 2.967 TB/s.
    # HOLDS: D1 solo 1800 -> proportional 1800/2800 = 0.643, +0.10 = 0.743 <= 0.789. FAILS: solo 2460 -> 0.711 + 0.10 = 0.811 > 0.789.
    # P1: E1_g_gu8 s 0.40 (kappa 1 -> s_mem 0.40, CI lower bound > 0.20) HOLDS; s 0.15 FAILS.
    hold = {"E1_p_gu8": (0.60, 2342.0, 1800.0), "E1_g_gu8": (0.40, 2000.0, 2200.0)}
    fail = {"E1_p_gu8": (0.60, 2342.0, 2460.0), "E1_g_gu8": (0.15, 2000.0, 2200.0)}
    cases = [
        ("both claims hold on both nodes -> HOLDS", hold, {"HEADLINE": "HOLDS", "SHARE_ANOMALY": "HOLDS"}, 2, None),
        ("both fail -> FAILS + RESTATE outcome", fail, {"HEADLINE": "FAILS", "SHARE_ANOMALY": "FAILS"}, 2, "OUTCOME RESTATE_SINGLE_SEQUENCE"),
        ("s_mem 0.199 (just below 0.20) -> HEADLINE FAILS", dict(hold, E1_g_gu8=(0.199, 2000.0, 2200.0)), {"HEADLINE": "FAILS"}, 2, None),
        # solo 2020 -> proportional 0.669, threshold 0.769; s2 noise +-0.4 -> share point 0.779 (above) but CI lower ~0.761 (below)
        ("share point above proportional + 0.10, CI lower bound below -> SHARE_ANOMALY FAILS", dict(hold, E1_p_gu8=(0.60, 2342.0, 2020.0, 0.4)), {"SHARE_ANOMALY": "FAILS", "HEADLINE": "HOLDS"}, 2, "D1 share at M=8 0.7787 CI95 [0.7609"),
        ("D1 + probe above 3.35 TB/s -> SHARE_ANOMALY VOID", dict(hold, E1_p_gu8=(0.60, 2800.0, 1800.0)), {"SHARE_ANOMALY": "VOID", "HEADLINE": "HOLDS"}, 2, "VOID_PEAK"),
        ("P1 control |s| 0.006 > 0.005 -> both VOID", dict(hold, E1_g_ctl=(0.006, 0.0, None)), {"HEADLINE": "VOID", "SHARE_ANOMALY": "VOID"}, 2, None),
        ("one node only -> INCOMPLETE", hold, {"HEADLINE": "INCOMPLETE", "SHARE_ANOMALY": "INCOMPLETE"}, 1, None),
    ]
    ok = True
    for name, spec, want, nn, must in cases:
        lines = []
        bs = [_batch(tmp, "gpu01", spec)] + ([_batch(tmp, "gpu02", spec)] if nn == 2 else [])
        rc, v = score(bs, out=lines.append)
        good = rc == 0 and v is not None and all(v[c] == w for c, w in want.items()) and (must is None or any(must in l for l in lines))
        ok &= good; print(f"{'PASS' if good else 'FAIL'} {name}: rc={rc} {v}")
        if not good: print("\n".join(lines))
    lines = []
    rc, v = score([_batch(tmp, "gpu01", hold, "A"), _batch(tmp, "gpu02", hold, "B")], out=lines.append)
    good = rc == 2; ok &= good; print(f"{'PASS' if good else 'FAIL'} commit differs between nodes -> exit 2: rc={rc}")
    lines = []
    rc, v = score([_batch(tmp, "gpu01", hold), _batch(tmp, "gpu02", hold)], out=lines.append)
    good = any("DESCRIPTIVE E1_p_gu256" in l for l in lines) and any("DESCRIPTIVE E1_g_str" in l for l in lines); ok &= good
    print(f"{'PASS' if good else 'FAIL'} descriptive curves printed for every M and the stream references")
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: sys.exit(selftest())
    if len(sys.argv) < 2: print(__doc__); sys.exit(2)
    rc, _ = score(sys.argv[1:])
    sys.exit(rc)
