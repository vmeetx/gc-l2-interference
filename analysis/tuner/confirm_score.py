#!/usr/bin/env python3
# confirm_score.py A1 [B1 [A2 B2]] | --selftest   (stdlib only)
# CONFIRM, implements docs/prereg/CONFIRM_2026-11-09.md incl. Amendment 1. Candidates identified by cuBLASLt config.
# Reuses analysis/pairs4/pairs4_score.py helpers (read_proc: both-clock mean estimand, G7 flag; slope; ci).
import csv, glob, json, math, os, random, re, statistics, sys

_here = os.path.dirname(os.path.abspath(__file__))
for _p in (_here, os.path.join(_here, "..", "pairs4")):
    if os.path.isfile(os.path.join(_p, "pairs4_score.py")) and _p not in sys.path: sys.path.insert(0, _p)
import pairs4_score as P4

B_BOOT, SEED, PERM, ALPHA = 10000, 1, 10000, 0.05
VICTIMS_A = ["gateup1", "down1", "gemm512", "prefill_gateup", "copy64", "fma"]
MEMORY, COMPUTE = ["gateup1", "down1", "copy64"], ["gemm512", "prefill_gateup"]   # fma = power-only
SPLITS_B, VICTIMS_B = [64, 88], ["gateup1", "gemm512"]
LT2 = {"tile": 24, "custom_option": 7, "cluster_shape_id": 5}   # tile 24 = CUBLASLT_MATMUL_TILE_256x128
CFG_KEYS = ("algo_id", "tile", "custom_option", "cluster_shape_id", "splitk_num")
DEDUP = ("tile", "custom_option", "cluster_shape_id")
REG_MAX, R2_MIN, R3_MIN, R4_MEM, R4_COMP = 0.03, 0.03, 0.05, 0.3, 0.6
CTL_MAX, AXIS_TOL, MIN_PROCS, S2_MIN_RETURNED = 0.002, 0.02, 5, 8
A_CELLS = {f"ca_{v}_{s}" for v in VICTIMS_A for s in [f"lt{k}" for k in range(8)] + ["ctl"]}
B_CELLS = ({f"cb_s{a}_{v}_{s}" for a in SPLITS_B for v in VICTIMS_B for s in [f"lt{k}" for k in range(8)] + ["ctl"]}
           | {f"cb_d_{v}_{s}" for v in VICTIMS_B for s in [f"lt{k}" for k in range(16)] + ["ctl"]})
MEMFAIL = {}   # cell -> processes with runner status MEM_FAIL (named in void reasons only)
def mf(c): return f" (MEM_FAIL x{MEMFAIL[c]})" if MEMFAIL.get(c) else ""
MIXED_OK = {"64046c3", "7f2fa3d"}   # Amendment 2: job A / job B commits may differ iff both are in MIXED_OK | {scorer commit} and SASS is identical
SCORER_COMMIT = None   # read from COMMIT next to this file (flat deploy dir); selftest sets it


def fin(x): return x is not None and isinstance(x, (int, float)) and math.isfinite(x)
def fmt(x): return "NA" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))
def mean(v):
    v = [x for x in v if x is not None]
    return statistics.fmean(v) if v else None
def cfg_str(c): return "NA" if c is None else ",".join(f"{k}={v}" for k, v in zip(CFG_KEYS, c))
def dkey(c): return tuple(c[CFG_KEYS.index(k)] for k in DEDUP)
def is_lt2(c): return c is not None and all(c[CFG_KEYS.index(k)] == v for k, v in LT2.items())


class Bad(Exception): pass


def provenance(batch, allowed, other, label):
    root = os.path.normpath(os.path.join(batch, "..", ".."))
    commit = open(os.path.join(root, "COMMIT")).read().strip() if os.path.isfile(os.path.join(root, "COMMIT")) else None
    cells = {r["cell"] for r in csv.DictReader(open(os.path.join(batch, "index.csv")))}
    stray = sorted(c for c in cells if c not in allowed)
    if stray: raise Bad(f"{label} batch {batch}: cells not in its cells file ({'other batch file' if set(stray) <= other else 'neither file'}): {stray[:5]}")
    sass = None
    for lg in sorted(glob.glob(os.path.join(root, "pbs_*.log"))):
        m = re.search(r"sass_sha256 ([0-9a-f]{64})", open(lg, errors="replace").read())
        if m: sass = m.group(1)
    return commit, sass


def load(batch):
    idx = list(csv.DictReader(open(os.path.join(batch, "index.csv"))))
    kept = sorted({r["label"] for r in idx if r["label"] != "CONTAMINATED"})
    pool = "CLEAN" if "CLEAN" in kept else (kept[0] if kept else "NONE")
    by, unavail = {}, {}
    MEMFAIL.clear()
    for r in idx:
        if r.get("status") == "MEM_FAIL": MEMFAIL[r["cell"]] = MEMFAIL.get(r["cell"], 0) + 1
        if r.get("exit_code") == "6" or r.get("status") == "LT_UNAVAILABLE":   # candidate not returned, whatever the label
            unavail[r["cell"]] = unavail.get(r["cell"], 0) + 1; continue
        if r["label"] != pool: continue                      # CONTAMINATED and other labels dropped (as pairs4)
        d = os.path.join(batch, r["subdir"])
        if not os.path.isfile(os.path.join(d, "results.csv")): continue
        p = P4.read_proc(d); m = json.load(open(os.path.join(d, "meta.json")))
        co = [x for x in csv.DictReader(open(os.path.join(d, "results.csv"))) if x.get("phase") == "co"
              and x.get("be_valid", "1") not in ("0", "false", "False")]
        rs = [P4.fnum(x.get("be_gemms_per_s")) for x in co]
        p["rate"] = mean(rs) if any(v is not None for v in rs) else None
        bs = m.get("be_solo") if isinstance(m.get("be_solo"), dict) else {}
        p["solo"] = P4.fnum(bs.get("gemms_per_s"))   # inf passes through (finiteness checked per test)
        pl = m.get("cublaslt_plans") if isinstance(m.get("cublaslt_plans"), dict) else {}
        lt = next((v for k, v in pl.items() if "#lt" in k), None) or {}
        p["cfg"] = tuple(lt.get(k) for k in CFG_KEYS) if lt else None
        p["returned"] = lt.get("returned"); p["cycle"] = int(r["cycle"])
        by.setdefault(r["cell"], []).append(p)
    return pool, kept, by, unavail


def context(by, unavail, prefix, ncand, rng, out):
    """Cell/context validity, dedup, regrets (full and held-out) with bootstrap bounds."""
    reasons, cands, dups, retcfg, notret = [], {}, [], [], []
    ctl = by.get(f"{prefix}_ctl", [])
    if len(ctl) < MIN_PROCS: reasons.append(f"{prefix}_ctl: {len(ctl)} valid processes < {MIN_PROCS}{mf(prefix + '_ctl')}")
    cs = {ax: mean([p[ax] for p in ctl]) for ax in ("s1", "s2")}
    if not all(fin(v) and abs(v) <= CTL_MAX for v in cs.values()): reasons.append(f"{prefix}_ctl: |s| ax1={fmt(cs['s1'])} ax2={fmt(cs['s2'])} > {CTL_MAX} or NA")
    pts = [(p["start"], p["s2"]) for p in ctl if p["start"] is not None and p["s2"] is not None]
    lo, hi = P4.ci([P4.slope([rng.choice(pts) for _ in pts]) for _ in range(B_BOOT)] if len(pts) >= 3 else [])
    if not (lo is not None and lo <= 0 <= hi): reasons.append(f"{prefix}_ctl: drift slope CI [{fmt(lo)},{fmt(hi)}] excludes 0 or NA")
    if any(p["g7"] for p in ctl): reasons.append(f"{prefix}_ctl: G7_CLOCK_DRIFT")
    for k in range(ncand):
        c = f"{prefix}_lt{k}"; ps = by.get(c, [])
        if unavail.get(c): notret.append(c); continue          # LT_UNAVAILABLE: candidate not returned, excluded, printed; never voids
        if len(ps) < MIN_PROCS: reasons.append(f"{c}: {len(ps)} valid processes < {MIN_PROCS}{mf(c)}"); continue
        if any(p["g7"] for p in ps): reasons.append(f"{c}: G7_CLOCK_DRIFT"); continue
        a1, a2 = mean([p["s1"] for p in ps]), mean([p["s2"] for p in ps])
        if not (fin(a1) and fin(a2)) or abs(a1 - a2) / (1 + a2) > AXIS_TOL: reasons.append(f"{c}: axis gate ax1={fmt(a1)} ax2={fmt(a2)}"); continue
        cfg = next((p["cfg"] for p in ps if p["cfg"]), None)
        if cfg is None: reasons.append(f"{c}: no plan config in meta"); continue
        retcfg.append(f"lt{k}=[{cfg_str(cfg)}]")
        if any(dkey(cfg) == dkey(f) for f in cands): dups.append(f"lt{k} duplicates lt{next(x['k'] for f, x in cands.items() if dkey(f) == dkey(cfg))}"); continue
        cands[cfg] = {"k": k, "ps": ps, "T": mean([p["rate"] for p in ps]), "solo": mean([p["solo"] for p in ps]),
                      "returned": next((p["returned"] for p in ps if p["returned"] is not None), None)}
    nonfin = [f"{prefix}_lt{c['k']}.{q}" for c in cands.values() for q in ("T", "solo") if not fin(c[q])]
    ok_T = [c for c in cands.values() if fin(c["T"])]
    best = max((c["T"] for c in ok_T), default=None)
    sel = {cfg: mean([p["rate"] for p in c["ps"] if p["cycle"] <= 3]) for cfg, c in cands.items()}
    bstar = max((f for f in sel if fin(sel[f])), key=lambda f: sel[f], default=None)   # chosen on cycles 1..3
    ho = {cfg: [p for p in c["ps"] if p["cycle"] > 3] for cfg, c in cands.items()}
    Tho = {cfg: mean([p["rate"] for p in v]) for cfg, v in ho.items()}
    bf = {cfg: [] for cfg in cands}; bh = {cfg: [] for cfg in cands}
    for _ in range(B_BOOT if best and bstar else 0):
        Tb = {cfg: mean([rng.choice(c["ps"])["rate"] for _ in c["ps"]]) for cfg, c in cands.items()}
        mb = max((v for v in Tb.values() if fin(v)), default=None)
        Th = {cfg: mean([rng.choice(v)["rate"] for _ in v]) if v else None for cfg, v in ho.items()}
        for cfg in cands:
            bf[cfg].append(1 - Tb[cfg] / mb if fin(Tb[cfg]) and mb else None)
            bh[cfg].append(1 - Th[cfg] / Th[bstar] if fin(Th[cfg]) and fin(Th[bstar]) else None)
    for cfg, c in cands.items():
        c["reg"] = 1 - c["T"] / best if fin(c["T"]) and best else None
        c["reg_ho"] = 1 - Tho[cfg] / Tho[bstar] if bstar and fin(Tho[cfg]) and fin(Tho[bstar]) else None
        c["bf"] = [x for x in bf[cfg] if x is not None]; c["ci"] = P4.ci(c["bf"])
        c["bh"] = [x for x in bh[cfg] if x is not None]; c["ci_ho"] = P4.ci(c["bh"])
        c["half"] = (sel[cfg], Tho[cfg])
    void = bool(reasons)
    out(f"-- context {prefix}: {'VOID' if void else 'valid'}" + (f" reasons: {reasons}" if void else "") +
        (f"  duplicates (dropped): {dups}" if dups else "") + (f"  not returned (LT_UNAVAILABLE, excluded): {notret}" if notret else "") + (f"  non-finite: {nonfin}" if nonfin else ""))
    for cfg, c in sorted(cands.items(), key=lambda t: t[1]["k"]):
        out(f"   lt{c['k']} [{cfg_str(cfg)}]{' LT2' if is_lt2(cfg) else ''} T_co={fmt(c['T'])} solo={fmt(c['solo'])} "
            f"Reg={fmt(c['reg'])} [{fmt(c['ci'][0])},{fmt(c['ci'][1])}] Reg_heldout={fmt(c['reg_ho'])} [{fmt(c['ci_ho'][0])},{fmt(c['ci_ho'][1])}]")
    return {"name": prefix, "cands": cands, "void": void, "reasons": reasons, "dups": dups, "nonfin": nonfin, "retcfg": retcfg}


def rank(vals):
    o = sorted(range(len(vals)), key=lambda i: -vals[i]); r = [0.0] * len(vals); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and vals[o[j + 1]] == vals[o[i]]: j += 1
        for t in range(i, j + 1): r[o[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3: return None
    a, b = rank(x), rank(y); ma, mb = statistics.fmean(a), statistics.fmean(b)
    sa = math.sqrt(sum((u - ma) ** 2 for u in a)); sb = math.sqrt(sum((u - mb) ** 2 for u in b))
    return sum((u - ma) * (w - mb) for u, w in zip(a, b)) / (sa * sb) if sa and sb else None


def kendall_tau(x, y):
    n = len(x); s = sum((x[i] - x[j]) * (y[i] - y[j]) > 0 and 1 or ((x[i] - x[j]) * (y[i] - y[j]) < 0 and -1 or 0) for i in range(n) for j in range(i + 1, n))
    return s / (n * (n - 1) / 2) if n > 1 else None


def kendall_w(rows):   # rows: list (raters) of value lists over the same items
    m, n = len(rows), len(rows[0]) if rows else 0
    if m < 2 or n < 2: return None
    R = [rank(r) for r in rows]; tot = [sum(r[i] for r in R) for i in range(n)]; mt = statistics.fmean(tot)
    return 12 * sum((t - mt) ** 2 for t in tot) / (m * m * (n ** 3 - n))


def common(ctxs):
    if not ctxs: return []
    keys = [{dkey(f): f for f in c["cands"]} for c in ctxs]
    return [tuple(k[d] for k in keys) for d in sorted(set.intersection(*[set(k) for k in keys]), key=str)]


def holm(ps):
    order = sorted((p, k) for k, p in ps.items() if p is not None); adj, run = {}, 0.0
    for i, (p, k) in enumerate(order): run = max(run, min(1.0, (len(order) - i) * p)); adj[k] = run
    return adj


def node(ja, jb, rng, out, tag):
    pool, kept, by, un = load(ja)
    out(f"== node {tag}: GPU label={pool} (labels seen {kept}); LT_ALGO_UNAVAILABLE (A): " + (", ".join(f"{c}(x{n})" for c, n in sorted(un.items())) or "none"))
    A = {v: context(by, un, f"ca_{v}", 8, rng, out) for v in VICTIMS_A}
    Bs, D = {}, {}
    if jb:
        _, _, byb, unb = load(jb)
        out("LT_ALGO_UNAVAILABLE (B): " + (", ".join(f"{c}(x{n})" for c, n in sorted(unb.items())) or "none"))
        Bs = {(a, v): context(byb, unb, f"cb_s{a}_{v}", 8, rng, out) for a in SPLITS_B for v in VICTIMS_B}
        D = {v: context(byb, unb, f"cb_d_{v}", 16, rng, out) for v in VICTIMS_B}
    allc = list(A.values()) + list(Bs.values()) + list(D.values())
    out("VOIDED contexts: " + ("; ".join(f"{c['name']} ({' | '.join(c['reasons'])})" for c in allc if c["void"]) or "none"))
    nvA = sum(c["void"] for c in A.values()); LA = {v: c for v, c in A.items() if not c["void"]}
    st, pv, cond, why = {}, {}, {}, {}
    def inc(t, msg): st[t] = "INCONCLUSIVE"; why[t] = msg
    # R1 (job A only): held-out regret of LT2 (by config); full-data regret printed
    rows, ok, nf = [], True, []
    for v, c in LA.items():
        f = next((f for f in c["cands"] if is_lt2(f)), None)
        if f is None: rows.append(f"{v}: LT2 absent; returned configs {c['retcfg']}"); ok = None; continue
        x = c["cands"][f]
        if not fin(x["reg_ho"]) or x["ci_ho"][1] is None: nf.append(f"{v}.Reg_heldout(LT2)")
        rows.append(f"{v}: Reg={fmt(x['reg'])} upper={fmt(x['ci'][1])} | Reg_heldout={fmt(x['reg_ho'])} upper={fmt(x['ci_ho'][1])}")
        if ok and x["ci_ho"][1] is not None and x["ci_ho"][1] > REG_MAX: ok = False
    out("R1 LT2 " + str(LT2) + ": " + "; ".join(rows))
    if 6 - nvA < 5: inc("R1", f"{6 - nvA} of 6 job-A contexts valid (< 5)")
    elif ok is None: inc("R1", "LT2 config not returned in a valid context")
    elif nf: inc("R1", f"non-finite: {nf}")
    else: st["R1"] = "PASS" if ok else "FAIL"
    gateA = nvA > 1
    # R2: top-1 (lt index 0) lower bound >= 0.03 in >= 5 of 6 job-A victims
    if gateA: inc("R2", f"{nvA} job-A contexts voided")
    else:
        pr, n, nf = [], 0, []
        for v, c in LA.items():
            x = next((x for x in c["cands"].values() if x["k"] == 0), None)
            if not x or not x["bf"] or not fin(x["reg"]): nf.append(f"{v}.Reg(lt0)"); continue
            pr.append(sum(b < R2_MIN for b in x["bf"]) / len(x["bf"])); n += x["ci"][0] >= R2_MIN
        if nf: inc("R2", f"non-finite/missing: {nf}")
        else: pv["R2"] = sorted(pr)[4] if len(pr) >= 5 else None; cond["R2"] = n >= 5
    # solo-argmin (highest solo GEMMs/s), pooled over valid job-A contexts, by dedup key
    pooled = {}
    for c in LA.values():
        for f, x in c["cands"].items(): pooled.setdefault(dkey(f), []).append(x["solo"])
    bad_solo = [k for k, v in pooled.items() if not all(fin(s) for s in v)]
    sa = max((k for k in pooled if k not in bad_solo), key=lambda k: mean(pooled[k]), default=None)
    out(f"solo-argmin (pooled job A, key tile/option/cluster): {sa}" + (f"  non-finite solo: {bad_solo}" if bad_solo else ""))
    getx = lambda c, k: next((x for f, x in c["cands"].items() if dkey(f) == k), None)
    # R3
    if gateA: inc("R3", f"{nvA} job-A contexts voided")
    elif bad_solo or sa is None: inc("R3", f"non-finite solo in {bad_solo}")
    else:
        xs = [getx(LA[v], sa) for v in MEMORY if v in LA]; xs = [x for x in xs if x and x["bf"]]
        if not xs: inc("R3", "solo-argmin absent in memory contexts")
        else:
            pv["R3"] = min(1.0, len(xs) * min(sum(b < R3_MIN for b in x["bf"]) / len(x["bf"]) for x in xs))
            cond["R3"] = any(fin(x["reg"]) and x["reg"] >= R3_MIN for x in xs)
    # R4
    if gateA: inc("R4", f"{nvA} job-A contexts voided")
    else:
        r4, pc, ok4, nf = [], [], True, []
        for v, c in LA.items():
            fs = list(c["cands"]); so = [c["cands"][f]["solo"] for f in fs]; co = [c["cands"][f]["T"] for f in fs]
            if not all(fin(x) for x in so + co): nf.append(f"{v}.solo/T_co"); continue
            rho = spearman(so, co)
            if v not in MEMORY + COMPUTE: r4.append(f"{v}: rho={fmt(rho)} (power-only, not tested)"); continue
            perm = []
            for _ in range(PERM): sh = co[:]; rng.shuffle(sh); perm.append(spearman(so, sh))
            p = sum(x >= rho for x in perm) / PERM
            if v in COMPUTE: pc.append(p); ok4 &= rho >= R4_COMP
            else: ok4 &= rho <= R4_MEM
            r4.append(f"{v}: rho={fmt(rho)} perm p={fmt(p)}")
        out("R4: " + "; ".join(r4))
        if nf: inc("R4", f"non-finite: {nf}")
        else: pv["R4"] = max(pc) if pc else None; cond["R4"] = ok4 and bool(pc)
    # R5: process-level bootstrap of dW = size-weighted within-type W - W(all typed); PASS iff lower bound > 0
    typed = [v for v in MEMORY + COMPUTE if v in LA]
    if gateA: inc("R5", f"{nvA} job-A contexts voided")
    else:
        cf = common([LA[v] for v in typed]); ix = {v: i for i, v in enumerate(typed)}
        def dW(T):   # T[v] = list over cf
            mem = [T[v] for v in typed if v in MEMORY]; comp = [T[v] for v in typed if v in COMPUTE]
            w = [kendall_w(mem), kendall_w(comp), kendall_w([T[v] for v in typed])]
            return None if None in w else (len(mem) * w[0] + len(comp) * w[1]) / len(typed) - w[2]
        obsT = {v: [LA[v]["cands"][f[ix[v]]]["T"] for f in cf] for v in typed}
        if len(cf) < 2 or not all(fin(x) for v in typed for x in obsT[v]): inc("R5", "non-finite or < 2 common candidates in T_co")
        else:
            obs = dW(obsT); bs = []
            for _ in range(B_BOOT):
                Tb = {v: [mean([rng.choice(LA[v]["cands"][f[ix[v]]]["ps"])["rate"] for _ in LA[v]["cands"][f[ix[v]]]["ps"]]) for f in cf] for v in typed}
                bs.append(dW(Tb))
            lo5, hi5 = P4.ci([b for b in bs if b is not None])
            out(f"R5: dW={fmt(obs)} bootstrap 95% [{fmt(lo5)},{fmt(hi5)}] (no p-value; outside Holm)")
            if not fin(obs) or lo5 is None: inc("R5", "non-finite dW")
            else: st["R5"] = "PASS" if lo5 > 0 else "FAIL"
    # R6 (job B split panel): LT2 held-out regret upper <= 0.03 at splits 64 and 88
    if not jb: inc("R6", "no job B")
    else:
        nvB = sum(c["void"] for c in Bs.values()); LB = {k: c for k, c in Bs.items() if not c["void"]}
        if nvB > 1: inc("R6", f"{nvB} split-panel contexts voided")
        else:
            pr, ok6, miss = [], True, []
            for k, c in LB.items():
                f = next((f for f in c["cands"] if is_lt2(f)), None)
                if f is None: miss.append(f"{c['name']}: {c['retcfg']}"); continue
                x = c["cands"][f]
                if not x["bh"]: miss.append(f"{c['name']}: no held-out bootstrap"); continue
                pr.append(sum(b > REG_MAX for b in x["bh"]) / len(x["bh"])); ok6 &= x["ci_ho"][1] <= REG_MAX
                out(f"R6 {c['name']}: Reg={fmt(x['reg'])} upper={fmt(x['ci'][1])} | Reg_heldout={fmt(x['reg_ho'])} upper={fmt(x['ci_ho'][1])}")
            if miss: inc("R6", f"LT2 absent / no data: {miss}")
            else: pv["R6"] = max(pr) if pr else None; cond["R6"] = ok6
            for v in VICTIMS_B:
                cs = [c for c in [LA.get(v)] + [LB.get((a, v)) for a in SPLITS_B] if c]; cf = common(cs)
                out(f"R6 W across splits 40/64/88 {v}: {fmt(kendall_w([[c['cands'][f[i]]['T'] for f in cf] for i, c in enumerate(cs)]) if len(cf) > 1 else None)}")
    adj = holm({k: v for k, v in pv.items() if k not in st})
    for r in ("R2", "R3", "R4", "R6"):
        if r in st: continue
        st[r] = "PASS" if cond.get(r) and adj.get(r) is not None and adj[r] < ALPHA else "FAIL"
    # shape 2 rule: any regret >= 0.03; uses the number actually returned
    if not jb: inc("S2", "no job B")
    else:
        nvD = sum(c["void"] for c in D.values()); LD = [c for c in D.values() if not c["void"]]
        ret = min((x["returned"] for c in LD for x in c["cands"].values() if x["returned"] is not None), default=None)
        out(f"SHAPE2 returned candidates: {ret}; algo_ids: {sorted({f[0] for c in LD for f in c['cands']}, key=str)}")
        if nvD > 1: inc("S2", f"{nvD} shape-2 contexts voided")
        elif ret is None or ret < S2_MIN_RETURNED: inc("S2", f"returned {ret} < {S2_MIN_RETURNED}")
        elif any(c["nonfin"] for c in LD): inc("S2", f"non-finite: {[c['nonfin'] for c in LD]}")
        else:
            for c in LD:
                xs = list(c["cands"].values()); t1 = next((x for x in xs if x["k"] == 0), None); sb = max(xs, key=lambda x: x["solo"])
                out(f"SHAPE2 {c['name']}: Reg(top-1)={fmt(t1['reg'] if t1 else None)} Reg(solo-argmin lt{sb['k']})={fmt(sb['reg'])} max Reg={fmt(max(x['reg'] for x in xs))}")
            cf2 = common(LD)
            if cf2: mm = min(cf2, key=lambda f: max(c["cands"][f[i]]["reg"] for i, c in enumerate(LD))); out(f"SHAPE2 minimax: {cfg_str(mm[0])}")
            st["S2"] = "PASS" if any(x["reg"] >= REG_MAX for c in LD for x in c["cands"].values()) else "FAIL"
    # noise ceiling, W6
    for c in [c for c in allc if not c["void"]]:
        h = [x["half"] for x in c["cands"].values() if fin(x["half"][0]) and fin(x["half"][1])]
        out(f"noise ceiling {c['name']}: split-half Kendall tau={fmt(kendall_tau([a for a, _ in h], [b for _, b in h]) if len(h) > 1 else None)}")
    if sa and "fma" in LA:
        xf = getx(LA["fma"], sa); rm = mean([getx(LA[v], sa)["reg"] for v in MEMORY if v in LA and getx(LA[v], sa)])
        out(f"W6 solo-argmin {sa}: Reg next to fma={fmt(xf['reg'] if xf else None)} vs mean next to memory victims={fmt(rm)}")
    for r in ("R1", "R2", "R3", "R4", "R5", "R6", "S2"):
        out(f"node {tag} {r}: {st[r]}" + (f" ({why[r]})" if r in why else "") +
            (f" raw p={fmt(pv.get(r))} Holm p={fmt(adj.get(r))}" if r in pv else ""))
    return st


def score(args, out=print):
    rng = random.Random(SEED)
    own = SCORER_COMMIT if SCORER_COMMIT is not None else (open(os.path.join(_here, "COMMIT")).read().strip() if os.path.isfile(os.path.join(_here, "COMMIT")) else None)
    pairs = [(args[i], args[i + 1] if i + 1 < len(args) else None) for i in range(0, len(args), 2)]
    prov = []
    for i, (a, b) in enumerate(pairs):
        ca, sa_ = provenance(a, A_CELLS, B_CELLS, "A"); cb, sb_ = provenance(b, B_CELLS, A_CELLS, "B") if b else (None, None)
        allow = MIXED_OK | ({own} if own is not None else set())
        for path, c, sh in ((a, ca, sa_), (b, cb, sb_)):
            if path is None: continue
            out(f"batch {path} commit={c} sass_sha256={sh}")
            if own is not None and c != own and c not in allow: raise Bad(f"batch {path} commit {c} != scorer commit {own} and not in allowlist {sorted(allow)}")
        if b and ca != cb:
            if not (ca in allow and cb in allow): raise Bad(f"node {i + 1}: job A commit {ca} != job B commit {cb} (not both in allowlist {sorted(allow)})")
            if sa_ is None or sa_ != sb_: raise Bad(f"node {i + 1}: mixed commits {ca}/{cb} with SASS {sa_} != {sb_}")
            out(f"node {i + 1}: mixed commits accepted (Amendment 2): A={ca} B={cb}, identical SASS {sa_}")
        elif b and own is not None and ca != own: raise Bad(f"node {i + 1}: batch commit {ca} != scorer commit {own}")
        prov.append(sa_)
    out(f"CONFIRM score: scorer commit={own} B={B_BOOT} seed={SEED} nodes={len(pairs)}")
    sts = [node(a, b, rng, out, str(i + 1)) for i, (a, b) in enumerate(pairs)]
    v = [s["R1"] for s in sts]
    if len(sts) < 2: x = f"single node: R1 {v[0]}"
    elif None in prov or len(set(prov)) > 1: x = f"INCONCLUSIVE (SASS hashes {prov})"
    elif "FAIL" in v: x = "NOT CONFIRMED"
    elif all(s == "PASS" for s in v): x = "CONFIRMED"
    elif "PASS" in v: x = "ONE-NODE"
    else: x = "INCONCLUSIVE"
    out(f"CROSS-NODE (R1): {x}")
    return {"nodes": sts, "cross": x}


def selftest():
    """Synthetic batches on the REAL schema (analysis/pairs4/fixtures headers). Reduced B/PERM for speed."""
    import tempfile, shutil
    global B_BOOT, PERM, SCORER_COMMIT
    B_BOOT, PERM, SCORER_COMMIT = 1000, 1000, "selftest"
    fx = next(os.path.join(p, "fixtures") for p in (_here, os.path.join(_here, "..", "pairs4"))
              if os.path.isfile(os.path.join(p, "fixtures", "pairs4_results_header.csv")))
    hdr = lambda n: open(os.path.join(fx, n)).readline().strip().split(",")
    rh, ih, lh = hdr("pairs4_results_header.csv"), hdr("pairs4_index_header.csv"), hdr("pairs4_launches_header.csv")
    CF = [(100 + i, 24 if i == 2 else 10 + i, 7 if i == 2 else 0, 5 if i == 2 else 1, 1) for i in range(16)]
    COMP = [920, 990, 1012, 985, 980, 975, 970, 965]; MEM = [880, 900, 1000, 940, 990, 950, 980, 960]
    SOLO = [1050, 1100, 1090, 1080, 1070, 1060, 1055, 1052]
    BAD = [1012, 990, 931, 985, 980, 975, 970, 965]; BADSOLO = [1100, 1000, 1050, 1010, 1020, 1030, 1040, 1045]
    root = tempfile.mkdtemp(prefix="cfst_")

    def batch(name, cells, sass="a" * 64, commit="selftest", ctl_s=None, returned=16):
        """cells: cell -> (T, solo, cfg, be) or 'CTL'; ctl_s: ctl cell -> s override."""
        top = os.path.join(root, name); b = os.path.join(top, "runs", "pilot_x_g1_20261109_0000"); os.makedirs(b)
        open(os.path.join(top, "COMMIT"), "w").write(commit + "\n")
        open(os.path.join(top, "pbs_1.log"), "w").write(f"sass_sha256 {sass} host=x\n")
        rng = random.Random(11); idx = []; n = 0
        for cy in range(1, 7):
            for c, sp in cells.items():
                n += 1; sub = f"{n:04d}_{c}_c{cy}_a1"; d = os.path.join(b, sub); os.makedirs(d)
                idx.append({**{x: "" for x in ih}, "cell": c, "cycle": cy, "subdir": sub, "label": "CLEAN", "exit_code": "0", "status": "OK"})
                T, solo, cfg, be = (None, None, None, None) if sp == "CTL" else sp
                s = (ctl_s or {}).get(c, 0.0) if sp == "CTL" else 0.2
                plans = {f"{be}#lt0": dict(zip(CFG_KEYS, cfg), returned=returned)} if cfg else {}
                json.dump({"cell": c, "start_wall_ns": 1794120905909076135 + n * 2 * 10 ** 9, "be_solo": {"gbps": 1.0, "gemms_per_s": solo},
                           "cublaslt_plans": plans}, open(os.path.join(d, "meta.json"), "w"))
                open(os.path.join(d, "asserts.txt"), "w").write("PASS G7_CLOCK_DRIFT drift=0\n")
                with open(os.path.join(d, "launches.csv"), "w", newline="") as lf, open(os.path.join(d, "results.csv"), "w", newline="") as fh:
                    lw = csv.DictWriter(lf, fieldnames=lh); lw.writeheader(); w = csv.DictWriter(fh, fieldnames=rh); w.writeheader(); t = 0
                    for bl in range(8):
                        co = bl % 2 == 1; dur = 1e6 * (1 + (s if co else 0))
                        lw.writerow({**{x: "" for x in lh}, "block": bl, "phase": "co" if co else "solo", "launch": 0, "hp_ms": f"{dur / 2e7:.7f}"})
                        w.writerow({**{x: "" for x in rh}, "cell": c, "block": bl, "phase": "co" if co else "solo", "n_launch": 20, "t_hp_start_ns": t,
                                    "t_hp_stop_ns": int(t + dur), "be_valid": 1,
                                    "be_gemms_per_s": f"{T * (1 + rng.gauss(0, 0.001)):.3f}" if co and T else ""})
                        t += int(dur) + 1000
                    w.writerow({**{x: "" for x in rh}, "cell": c, "phase": "summary", "slowdown": f"{s:.6f}", "be_valid": 1})
        with open(os.path.join(b, "index.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=ih); wr.writeheader(); wr.writerows(idx)
        return b

    def ctxcells(prefix, vals, solo, n=8, be="prefill_gateup", cfgs=CF, dup=False, inf=False):
        rest = list(range(1, n)); random.Random(sum(map(ord, prefix))).shuffle(rest); order = [0] + rest
        cs = {}
        for k, i in enumerate(order):
            cfg = cfgs[i] if not (dup and i == 7) else (cfgs[6][0] + 50,) + cfgs[6][1:]
            cs[f"{prefix}_lt{k}"] = (vals[i % len(vals)] - (i // 8) * 3, float("inf") if inf and i == 3 else solo[i % len(solo)], cfg, be)
        cs[f"{prefix}_ctl"] = "CTL"; return cs

    def jobA(bad=False, cfgs=CF, dup_v=None, inf_v=None, drop=()):
        cs = {}
        for v in VICTIMS_A:
            vals = BAD if bad else (MEM if v in MEMORY else COMP); so = BADSOLO if bad else SOLO
            cs.update(ctxcells(f"ca_{v}", vals, so, cfgs=cfgs, dup=v == dup_v, inf=v == inf_v))
        for c in drop: cs.pop(c, None)
        return cs

    def jobB(bad=False, cfgs=CF):
        cs = {}
        for a in SPLITS_B:
            for v in VICTIMS_B: cs.update(ctxcells(f"cb_s{a}_{v}", BAD if bad else (MEM if v in MEMORY else COMP), SOLO, cfgs=cfgs))
        for v in VICTIMS_B: cs.update(ctxcells(f"cb_d_{v}", (MEM if v in MEMORY else COMP), SOLO, n=16, be="prefill_down", cfgs=cfgs))
        return cs

    q = lambda *a: score(list(a), out=lambda *_: None)
    checks = []
    gA, gB = batch("gA", jobA()), batch("gB", jobB())
    r = q(gA, gB); s = r["nodes"][0]
    checks.append(("good: R1-R6 PASS, S2 PASS", all(s[t] == "PASS" for t in ("R1", "R2", "R3", "R4", "R5", "R6", "S2"))))
    v1 = batch("v1", jobA(), ctl_s={"ca_down1_ctl": 0.01})
    checks.append(("R1 one voided context -> PASS", q(v1)["nodes"][0]["R1"] == "PASS"))
    v2A = batch("v2A", jobA(), ctl_s={"ca_down1_ctl": 0.01, "ca_gemm512_ctl": 0.01})
    v2B = batch("v2B", jobB(), ctl_s={"cb_s64_gateup1_ctl": 0.01, "cb_s88_gemm512_ctl": 0.01})
    s = q(v2A, v2B)["nodes"][0]
    checks.append(("two voided -> R1..R6 INCONCLUSIVE", all(s[t] == "INCONCLUSIVE" for t in ("R1", "R2", "R3", "R4", "R5", "R6"))))
    noLT2 = [c if i != 2 else (c[0], 23, 7, 5, 1) for i, c in enumerate(CF)]
    s = q(batch("mA", jobA(cfgs=noLT2)), batch("mB", jobB(cfgs=noLT2), returned=6))["nodes"][0]
    checks.append(("LT2 missing -> R1 and R6 INCONCLUSIVE; S2 returned 6 -> INCONCLUSIVE", s["R1"] == s["R6"] == s["S2"] == "INCONCLUSIVE"))
    s = q(batch("bA", jobA(bad=True)), batch("bB", jobB(bad=True)))["nodes"][0]
    checks.append(("bad: R1-R6 FAIL", all(s[t] == "FAIL" for t in ("R1", "R2", "R3", "R4", "R5", "R6"))))
    s = q(batch("nA", jobA(inf_v="gemm512")))["nodes"][0]
    checks.append(("inf solo -> R3/R4 INCONCLUSIVE, R1 unaffected", s["R3"] == s["R4"] == "INCONCLUSIVE" and s["R1"] == "PASS"))
    lines = []; score([batch("dA", jobA(dup_v="copy64"))], out=lines.append)
    checks.append(("duplicate config printed and dropped", any("duplicates (dropped)" in l and "ca_copy64" in l for l in lines)))
    try: q(gB, gA); wrong = False
    except Bad: wrong = True
    checks.append(("wrong batch order -> provenance error (exit 2)", wrong))
    try: q(batch("cX", jobA(), commit="other")); wc = False
    except Bad: wc = True
    checks.append(("commit mismatch -> provenance error", wc))
    tr = batch("tA", jobA(drop=[f"ca_fma_lt{k}" for k in range(8)] + ["ca_fma_ctl", "ca_copy64_lt5"]))
    s = q(tr)["nodes"][0]
    checks.append(("truncated job A (fma cells + one copy64 cell missing) -> no abort, 2 voided -> R1 INCONCLUSIVE", s["R1"] == "INCONCLUSIVE"))
    g2A, g2B = batch("g2A", jobA(), sass="b" * 64), batch("g2B", jobB(), sass="b" * 64)
    checks.append(("two nodes, SASS mismatch -> cross INCONCLUSIVE", q(gA, gB, g2A, g2B)["cross"].startswith("INCONCLUSIVE")))
    g3A, g3B = batch("g3A", jobA()), batch("g3B", jobB())
    checks.append(("two nodes PASS, same SASS -> CONFIRMED", q(gA, gB, g3A, g3B)["cross"] == "CONFIRMED"))
    lu = batch("luA", jobA()); ix = os.path.join(lu, "index.csv"); rows = list(csv.DictReader(open(ix)))
    for r_ in rows:
        if r_["cell"] == "ca_down1_lt5": r_["exit_code"], r_["status"] = "6", "LT_UNAVAILABLE"
    with open(ix, "w", newline="") as fh: wr = csv.DictWriter(fh, fieldnames=ih); wr.writeheader(); wr.writerows(rows)
    lines = []; s = score([lu], out=lines.append)["nodes"][0]
    checks.append(("LT_UNAVAILABLE cell excluded, context not voided", s["R1"] == "PASS" and any("-- context ca_down1: valid" in l and "not returned" in l for l in lines)))
    MIXED_OK.add("oldc")
    mA, mB = batch("mxA", jobA(), commit="oldc"), batch("mxB", jobB())
    try: q(mA, mB); mx = True
    except Bad: mx = False
    checks.append(("mixed allowlisted commits, equal SASS -> accepted", mx))
    try: q(mA, batch("mxB2", jobB(), sass="c" * 64)); mx2 = False
    except Bad: mx2 = True
    checks.append(("mixed commits, different SASS -> exit 2", mx2))
    MIXED_OK.discard("oldc")
    shutil.rmtree(root, ignore_errors=True)
    for nme, ok in checks: print(("PASS " if ok else "FAIL ") + "selftest " + nme)
    allok = all(ok for _, ok in checks); print("SELFTEST " + ("PASS" if allok else "FAIL") + f" ({len(checks)} checks)")
    return 0 if allok else 1


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest": sys.exit(selftest())
    if len(sys.argv) not in (2, 3, 5): sys.exit("usage: confirm_score.py A1 [B1 [A2 B2]] | --selftest")
    try: score(sys.argv[1:])
    except Bad as e: print(f"PROVENANCE ERROR: {e}"); sys.exit(2)
