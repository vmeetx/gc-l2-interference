#!/usr/bin/env python3
"""REPRO_RW scorer (docs/prereg/REPRO_RW_2026-11-29.md). Usage: repro_score.py BATCH_gpu01 BATCH_gpu02 | --selftest

Every statistic comes from the frozen scorers: per-process fields from t2_score.proc (analysis/t2/t2_score.py), gates from
rw_score.gates, all quantities from rw_score.decide (analysis/rw/rw_score.py:68-134). New here: the cell-name mapping, the
commit check, the HBM-peak rule and the REPRO_RW tolerances. Statistics use the device-flag stream cells; the host-flag
readings are printed as DESCRIPTIVE (prereg (f)).
Per node, per claim: REPRODUCED / NOT_REPRODUCED / VOID. Per claim over nodes: REPRODUCED iff both nodes REPRODUCED;
NOT_REPRODUCED if any node is; else VOID. Fewer than both nodes -> INCOMPLETE.
"""
import csv, os, random, sys, tempfile

_here = os.path.dirname(os.path.abspath(__file__))
# _here first: deploy.sh flat-copies rw_score, t2_score and pairs4_score next to this file
for _p in (_here, os.path.join(_here, "..", "rw"), os.path.join(_here, "..", "t2"), os.path.join(_here, "..", "pairs4")):
    if _p not in sys.path: sys.path.insert(0, _p)
import rw_score as RW   # noqa: E402
import t2_score as T2   # noqa: E402

B_BOOT, SEED = 2000, 20261129
POOL = ("CLEAN", "TENANT_IDLE")
B_PEAK = RW.B_PEAK   # 3.35e12 B/s
DEV = {"rw_p_ctl": "T2_p_ctl", "rw_p_str": "T2_p_str_dev", "rw_p_gu": "REPRO_p_gu",
       "rw_g_ctl": "T2_g_ctl", "rw_g_str": "T2_g_str_dev", "rw_g_gu": "REPRO_g_gu"}
HOST = dict(DEV, rw_p_str="T2_p_str_host", rw_g_str="T2_g_str_host")
# Reference values: RW 545391b batches, computed 2026-11-29 with rw_score.decide (analysis/rw/scratch/kappa1_545391b.txt).
REF = {"gpu01": {"sh_d1": 0.6713, "sh_str": 0.3758, "G": 13.429, "Gadj": 4.854, "s_gu": 0.9397},
       "gpu02": {"sh_d1": 0.6715, "sh_str": 0.3754, "G": 14.065, "Gadj": 4.732, "s_gu": 1.0050}}
SH_TOL, DEMAND, GAP_MIN, REL_TOL = 0.02, 0.52, 2.0, 0.20
USES = {"CL-01": ("rw_p_ctl", "rw_p_str", "rw_p_gu"), "CL-02": ("rw_g_ctl", "rw_g_str", "rw_g_gu"), "CL-09": ("rw_g_ctl", "rw_g_gu")}


class Bad(Exception): pass


def node_of(batch):
    for n in REF:
        if n in os.path.basename(os.path.normpath(batch)): return n
    raise Bad(f"no node name (gpu01/gpu02) in batch dir {batch}")


def commit_of(batch):
    cp = os.path.join(os.path.normpath(os.path.join(batch, "..", "..")), "COMMIT")
    if not os.path.isfile(cp): raise Bad(f"no COMMIT file at {cp}")
    return open(cp).read().strip()


def load(batch, cmap):
    inv = {v: k for k, v in cmap.items()}
    by = {k: [] for k in cmap}
    for r in csv.DictReader(open(os.path.join(batch, "index.csv"))):
        if r.get("cell") not in inv or r.get("label") not in POOL or r.get("status", "OK") != "OK": continue
        d = os.path.join(batch, r["subdir"])
        if os.path.isfile(os.path.join(d, "results.csv")): by[inv[r["cell"]]].append(T2.proc(d))
    return by


def quantities(by):
    o = RW.decide(by)
    g = lambda c, k: RW.mean([p[k] for p in by[c] if RW.fin(p.get(k))])
    q = {k: o.get(k) for k in ("G", "Gadj", "K")}
    try:
        q["sh_d1"] = o["Bnb_g"] / (o["Bnb_g"] + o["Bp_g"]); q["sum_d1"] = o["Bnb_g"] + o["Bp_g"]
        q["sh_str"] = o["Bnb_s"] / (o["Bnb_s"] + o["Bp_s"]); q["sum_str"] = o["Bnb_s"] + o["Bp_s"]
    except (TypeError, ZeroDivisionError):
        q.update(sh_d1=None, sum_d1=None, sh_str=None, sum_str=None)
    q["s_gu"], q["smem_gu"] = g("rw_g_gu", "s1"), g("rw_g_gu", "smem")
    return q


def boot(by, rng, n):
    keys = ("sh_d1", "sh_str", "G", "Gadj", "s_gu", "smem_gu")
    acc = {k: [] for k in keys}
    for _ in range(n):
        q = quantities({c: [rng.choice(ps) for ps in [v] for _ in v] if v else [] for c, v in by.items()})
        for k in keys:
            if RW.fin(q.get(k)): acc[k].append(q[k])
    ci = {}
    for k, v in acc.items():
        v.sort(); ci[k] = (v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]) if len(v) >= 20 else (None, None)
    return ci


def rel_ok(x, ref): return RW.fin(x) and abs(x / ref - 1) <= REL_TOL


def judge(q, ref, voided):
    v, why = {}, {}
    def put(c, ok, w):
        if any(r.startswith(x + ":") for r in voided for x in USES[c]): v[c], why[c] = "VOID", "rw_score gate"
        else: v[c], why[c] = ("REPRODUCED" if ok else "NOT_REPRODUCED"), w
    if not (RW.fin(q["sum_d1"]) and RW.fin(q["sum_str"])):
        v["CL-01"], why["CL-01"] = "VOID", "share undefined"
    elif q["sum_d1"] > B_PEAK or q["sum_str"] > B_PEAK:
        v["CL-01"], why["CL-01"] = "VOID", f"HBM peak: D1+probe {q['sum_d1'] / 1e12:.3f} / stream+probe {q['sum_str'] / 1e12:.3f} TB/s > 3.35"
    else:
        put("CL-01", abs(q["sh_d1"] - ref["sh_d1"]) <= SH_TOL and q["sh_d1"] > DEMAND and abs(q["sh_str"] - ref["sh_str"]) <= SH_TOL,
            f"D1 {q['sh_d1']:.4f} (ref {ref['sh_d1']}, >{DEMAND}) stream {q['sh_str']:.4f} (ref {ref['sh_str']}) tol {SH_TOL}")
    put("CL-02", RW.fin(q["Gadj"]) and q["Gadj"] > GAP_MIN and rel_ok(q["Gadj"], ref["Gadj"]) and rel_ok(q["G"], ref["G"]),
        f"Gadj {RW.fmt(q['Gadj'])} (>{GAP_MIN}, ref {ref['Gadj']} ±20%) G {RW.fmt(q['G'])} (ref {ref['G']} ±20%)")
    put("CL-09", rel_ok(q["s_gu"], ref["s_gu"]) and RW.fin(q["smem_gu"]) and q["smem_gu"] > q["s_gu"] - q["smem_gu"],
        f"s {RW.fmt(q['s_gu'])} (ref {ref['s_gu']} ±20%) s_mem {RW.fmt(q['smem_gu'])} vs s-s_mem {RW.fmt(None if not RW.fin(q['s_gu']) or not RW.fin(q['smem_gu']) else q['s_gu'] - q['smem_gu'])}")
    return v, why


def score(batches, out=print, nboot=B_BOOT):
    try:
        nodes = {}
        for b in batches: nodes[node_of(b)] = b
        commits = {n: commit_of(b) for n, b in nodes.items()}
    except Bad as e:
        out(f"PROVENANCE FAIL: {e}"); return 2, None
    if len(set(commits.values())) > 1: out(f"PROVENANCE FAIL: commits differ {commits}"); return 2, None
    rng = random.Random(SEED); RW.B_BOOT = nboot
    per = {}
    for n, b in sorted(nodes.items()):
        by = load(b, DEV)
        out(f"[{n}] batch {b} commit={commits[n]} n=" + ",".join(f"{DEV[c]}:{len(by[c])}" for c in DEV))
        voided = RW.gates(by, rng)
        if voided: out(f"[{n}] gate VOID: {voided}")
        q = quantities(by); ci = boot(by, rng, nboot)
        for k in ("sh_d1", "sh_str", "G", "Gadj", "s_gu", "smem_gu"):
            out(f"[{n}]   {k}={RW.fmt(q[k])} CI95 [{RW.fmt(ci[k][0])},{RW.fmt(ci[k][1])}]")
        hq = quantities(load(b, HOST))
        out(f"[{n}]   DESCRIPTIVE host-flag: sh_str={RW.fmt(hq['sh_str'])} G={RW.fmt(hq['G'])} Gadj={RW.fmt(hq['Gadj'])}")
        v, why = judge(q, REF[n], voided)
        for c in USES: out(f"[{n}] {c} {v[c]}: {why[c]}")
        per[n] = v
    verdict = {}
    for c in USES:
        if set(per) != set(REF): verdict[c] = "INCOMPLETE"
        else:
            vs = [per[n][c] for n in REF]
            verdict[c] = "REPRODUCED" if all(x == "REPRODUCED" for x in vs) else "NOT_REPRODUCED" if "NOT_REPRODUCED" in vs else "VOID"
        out(f"VERDICT {c} {verdict[c]}")
    return 0, verdict


# ---- selftest: synthetic batches (rw_score._proc writes the real results/launches schema) ----
def _batch(tmp, node, spec, commit="TEST"):
    root = tempfile.mkdtemp(dir=tmp); batch = os.path.join(root, "runs", f"gated_{node}_g0_20261129_0000")
    os.makedirs(batch); open(os.path.join(root, "COMMIT"), "w").write(commit)
    rows, rnd = [], random.Random(7)
    for rwc, cell in list(DEV.items()) + [("rw_p_str", "T2_p_str_host"), ("rw_g_str", "T2_g_str_host")]:
        s, kappa, gbps = spec.get(rwc, (0.0, 1.0, 0.0))
        for i in range(6):
            sub = f"{cell}_{i}"; e = rnd.uniform(-1e-4, 1e-4) if rwc in RW.CTLS else rnd.uniform(-0.002, 0.002)
            RW._proc(os.path.join(batch, sub), rwc, s + e, kappa, gbps, 1000 * i + rnd.randint(0, 999),
                     solo_ms=RW.PSOLO if rwc.startswith("rw_p_") else 1.0)
            rows.append({"cell": cell, "label": "CLEAN", "subdir": sub, "cycle": i + 1, "exit_code": "0", "status": "OK"})
    with open(os.path.join(batch, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "label", "subdir", "cycle", "exit_code", "status"]); w.writeheader(); w.writerows(rows)
    return batch


def selftest():
    global REF
    tmp = tempfile.mkdtemp()
    # Probe solo 1.0e12 B/s (rw_score PSOLO). D1 next to probe: s 0.6 -> Bp_g 0.625e12, nominal 2.342e12 -> share 0.789,
    # sum 2.967e12. Stream: s 0.5 -> 0.667e12, 2.300e12 -> share 0.775, sum 2.967e12. P1: g_str s 0.10 be 1200, g_gu s 1.40
    # be 2097.6 -> G 14, K 3.0, Gadj 4.67 (rw_score selftest fixture).
    base = {"rw_p_str": (0.50, 1.0, 2300.0), "rw_p_gu": (0.60, 1.0, 2342.0), "rw_g_str": (0.10, 1.0, 1200.0), "rw_g_gu": (1.40, 1.0, 2097.6)}
    q = quantities(load(_batch(tmp, "gpu01", base), DEV))
    REF = {n: {k: round(q[k], 4) for k in ("sh_d1", "sh_str", "G", "Gadj", "s_gu")} for n in ("gpu01", "gpu02")}
    cases = [
        ("inside tolerance -> REPRODUCED", base, {"CL-01": "REPRODUCED", "CL-02": "REPRODUCED", "CL-09": "REPRODUCED"}, 2),
        ("D1 share off by 0.03 -> CL-01 NOT_REPRODUCED", dict(base, rw_p_gu=(0.60, 1.0, 1968.0)), {"CL-01": "NOT_REPRODUCED"}, 2),
        ("gap < 2.0 -> CL-02 NOT_REPRODUCED", dict(base, rw_g_gu=(0.50, 1.0, 2097.6)), {"CL-02": "NOT_REPRODUCED"}, 2),
        ("s_mem <= s - s_mem -> CL-09 NOT_REPRODUCED", dict(base, rw_g_gu=(1.40, 0.55, 2097.6)), {"CL-09": "NOT_REPRODUCED"}, 2),
        ("D1 + probe above 3.35 TB/s -> CL-01 VOID", dict(base, rw_p_gu=(0.60, 1.0, 2800.0)), {"CL-01": "VOID"}, 2),
        ("one node only -> INCOMPLETE", base, {"CL-01": "INCOMPLETE", "CL-02": "INCOMPLETE", "CL-09": "INCOMPLETE"}, 1),
    ]
    ok = True
    for name, spec, want, nn in cases:
        lines = []
        bs = [_batch(tmp, "gpu01", spec)] + ([_batch(tmp, "gpu02", spec)] if nn == 2 else [])
        rc, v = score(bs, out=lines.append, nboot=100)
        good = rc == 0 and v is not None and all(v[c] == w for c, w in want.items()); ok &= good
        print(f"{'PASS' if good else 'FAIL'} {name}: rc={rc} {v}")
        if not good: print("\n".join(lines))
    lines = []
    rc, v = score([_batch(tmp, "gpu01", base, "A"), _batch(tmp, "gpu02", base, "B")], out=lines.append, nboot=50)
    good = rc == 2; ok &= good; print(f"{'PASS' if good else 'FAIL'} commit differs between nodes -> exit 2: rc={rc}")
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]: sys.exit(selftest())
    if len(sys.argv) < 2: print(__doc__); sys.exit(2)
    rc, _ = score(sys.argv[1:])
    sys.exit(rc)
