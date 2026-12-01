#!/usr/bin/env python3
"""phaseB.py -- Phase B for wave-1 S1, under docs/prereg/W1_RESULTS_2026-11-04.md (commit b7620a1)
and docs/prereg/prereg_r7_wave1_2026-11-03.md, the latter governing every conflict except strata.

W50 is re-derived here INDEPENDENTLY from the pre-registered definition. This script does not import,
read or consult analysis/report_2026-11-03/report_data.py; that comparison is R1, done separately by
phaseB_r1.py so that this file stays an independent derivation.

Pre-registered definition used (11-03 Analysis lock, 11-04 section 2):
  eviction = lat_cyc_raw > 540; hops h > 0; latencies > 5000 cyc dropped;
  W50 = linear first upward 0.5 crossing over the 13 coarse levels, floor excluded.
Unit of replication = the process (11-03), so every bootstrap resamples processes, not hops (C5).

Run:  python -I analysis/w1_phaseB/phaseB.py [DATA_ROOT]
Writes: phaseB_w50.csv, phaseB_curves.csv, phaseB_hist.csv, phaseB_report_data.json
Console: summaries only.
"""
import csv, json, os, re, sys
import numpy as np
from collections import defaultdict
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"<HOME>\Downloads\w1_gpu02_final"
OUT = os.path.dirname(os.path.abspath(__file__))
PHA = os.path.join(os.path.dirname(OUT), "w1_phaseA", "phaseA_runs.csv")
THR, STALL = 540, 5000
COARSE = [2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0, 25.0, 37.5, 50.0, 75.0, 100.0]
LO_CUT, HI_CUT = 383.0, 398.0          # Phase A: largest empty warm_delta gap
rng = np.random.default_rng(20261104)

# ── loading ───────────────────────────────────────────────────────────────────────────────
def load_run(d):
    """{label: float array of 4095 lat_cyc_raw in hop order (h=1..4095)}. Stalls kept as NaN."""
    out = {}
    with open(os.path.join(d, "out", "evict_curve.csv"), newline="") as f:
        rd = csv.reader(l for l in f if not l.startswith("#"))
        hdr = next(rd)
        iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw")
        buf = defaultdict(lambda: np.full(4095, np.nan))
        for r in rd:
            h = int(r[iH])
            if h > 0:
                buf[r[iL]][h - 1] = float(r[iC])
    for k, v in buf.items():
        v[v > STALL] = np.nan          # stalls dropped
        out[k] = v
    return out

def clock_of(d):
    cl = []
    with open(os.path.join(d, "stdout.log"), errors="replace") as f:
        for line in f:
            g = re.search(r"\[sweep\] SM clock ([\d.]+) MHz", line)
            if g:
                cl.append(float(g.group(1)))
    return cl

# ── W50 ───────────────────────────────────────────────────────────────────────────────────
def frac(a, thr=THR, lo=1, hi=4095):
    s = a[lo - 1:hi]
    s = s[~np.isnan(s)]
    return float((s > thr).mean()) if s.size else np.nan

def w50_linear(x, y):
    """First upward crossing of 0.5, linearly interpolated. None if never crossed.
    Returns ('early', x0) if already >= 0.5 at the first level."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if y[0] >= 0.5:
        return None, "early"
    for i in range(len(x) - 1):
        if y[i] < 0.5 <= y[i + 1]:
            return float(x[i] + (0.5 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])), "ok"
    return None, "never"

def pava(y, w=None):
    """Pool-adjacent-violators: least-squares monotone non-decreasing fit."""
    y = np.asarray(y, float).copy()
    n = y.size
    w = np.ones(n) if w is None else np.asarray(w, float).copy()
    lvl, wt, idx = [], [], []
    for i in range(n):
        lvl.append(y[i]); wt.append(w[i]); idx.append(1)
        while len(lvl) > 1 and lvl[-2] > lvl[-1]:
            v2, w2, n2 = lvl.pop(), wt.pop(), idx.pop()
            v1, w1, n1 = lvl.pop(), wt.pop(), idx.pop()
            lvl.append((v1 * w1 + v2 * w2) / (w1 + w2)); wt.append(w1 + w2); idx.append(n1 + n2)
    out = np.empty(n); p = 0
    for v, k in zip(lvl, idx):
        out[p:p + k] = v; p += k
    return out

# ── collect per run ───────────────────────────────────────────────────────────────────────
pha = {r["run"]: r for r in csv.DictReader(open(PHA))}
recs = []
curves_rows = []
hist_rows = []
BINS = np.arange(250, 1001, 10)

for name, pr in sorted(pha.items(), key=lambda kv: (int(kv[1]["idx"]), int(kv[1]["retry"]))):
    d = pr["local_dir"]
    lat = load_run(d)
    lab = {v: "coarse_%.2f" % v for v in COARSE}
    y = [frac(lat[lab[v]]) for v in COARSE]
    f0 = frac(lat["floor"])
    w50, st = w50_linear(COARSE, y)
    regime = "A" if y[-1] >= 0.5 else "B"

    # R2 thresholds
    w50_t = {}
    for t in (540, 570, 600):
        yt = [frac(lat[lab[v]], thr=t) for v in COARSE]
        w, s = w50_linear(COARSE, yt)
        w50_t[t] = w
        w50_t["regime_%d" % t] = "A" if yt[-1] >= 0.5 else "B"
    # R3 hop ranges
    w50_q1, _ = w50_linear(COARSE, [frac(lat[lab[v]], hi=1023) for v in COARSE])
    w50_pl, _ = w50_linear(COARSE, [frac(lat[lab[v]], lo=2048) for v in COARSE])
    # R4 normalised
    y100 = y[-1]
    yn = [(v - f0) / (y100 - f0) if (y100 - f0) else np.nan for v in y]
    w50_n, _ = w50_linear(COARSE, yn)
    # R5 isotonic
    w50_iso, _ = w50_linear(COARSE, pava(y))

    cl = clock_of(d)
    rec = dict(run=name, idx=int(pr["idx"]), arm=pr["arm"], retry=int(pr["retry"]),
               status=pr["status"], warm_delta=float(pr["warm_delta"]) if pr["warm_delta"] else np.nan,
               f_far=float(pr["f_far"]) if pr["f_far"] else np.nan,
               floor_frac=f0, evict100=y[-1], regime=regime, w50=w50, w50_state=st,
               w50_570=w50_t[570], w50_600=w50_t[600],
               regime_570=w50_t["regime_570"], regime_600=w50_t["regime_600"],
               w50_q1=w50_q1, w50_plateau=w50_pl, w50_norm=w50_n, w50_iso=w50_iso,
               clk_min=min(cl) if cl else np.nan, clk_max=max(cl) if cl else np.nan,
               clk_mean=float(np.mean(cl)) if cl else np.nan)
    rec["state"] = "lo" if rec["warm_delta"] <= LO_CUT else ("hi" if rec["warm_delta"] >= HI_CUT else "?")
    recs.append(rec)

    for v, fv in zip(COARSE, y):
        curves_rows.append(dict(run=name, arm=pr["arm"], status=pr["status"], level=v, evict_frac=fv))
    curves_rows.append(dict(run=name, arm=pr["arm"], status=pr["status"], level=1.0, evict_frac=f0))

    # T1/T2/T3 histograms at floor, 20 MiB, 100 MiB
    for key, a in (("floor", lat["floor"]), ("20.00", lat["coarse_20.00"]), ("100.00", lat["coarse_100.00"])):
        s = a[~np.isnan(a)]
        h, _ = np.histogram(s, bins=np.append(BINS, 10 ** 9))
        valley = float(((s > 520) & (s < 560)).mean())
        for b, c in zip(BINS, h[:-1]):
            hist_rows.append(dict(run=name, arm=pr["arm"], status=pr["status"], level=key,
                                  bin_lo=int(b), count=int(c)))
        rec["valley_%s" % key] = valley

V = [r for r in recs if r["status"] == "VERIFIED"]
byarm = defaultdict(list)
for r in V:
    byarm[r["arm"]].append(r)

def w50s(rs):
    return np.array([r["w50"] for r in rs if r["w50"] is not None], float)

# ── write full outputs ────────────────────────────────────────────────────────────────────
cols = list(recs[0].keys())
with open(os.path.join(OUT, "phaseB_w50.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
    for r in recs: w.writerow(r)
with open(os.path.join(OUT, "phaseB_curves.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run", "arm", "status", "level", "evict_frac"]); w.writeheader()
    for r in curves_rows: w.writerow(r)
with open(os.path.join(OUT, "phaseB_hist.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run", "arm", "status", "level", "bin_lo", "count"]); w.writeheader()
    for r in hist_rows: w.writerow(r)

# ── console: E2, W50 per arm ──────────────────────────────────────────────────────────────
print("runs VERIFIED %d | regime A %d | regime B %d | W50 defined %d | never crossed %d | early %d"
      % (len(V), sum(r["regime"] == "A" for r in V), sum(r["regime"] == "B" for r in V),
         sum(r["w50"] is not None for r in V), sum(r["w50_state"] == "never" for r in V),
         sum(r["w50_state"] == "early" for r in V)))
print("\n-- W50 per arm (MiB), primary definition --")
print("  %-7s %3s %8s %8s %8s %8s" % ("arm", "n", "mean", "sd", "min", "max"))
for a in sorted(byarm):
    v = w50s(byarm[a])
    print("  %-7s %3d %8.3f %8.4f %8.3f %8.3f" % (a, v.size, v.mean(), v.std(ddof=1), v.min(), v.max()))
allv = w50s(V)
print("  %-7s %3d %8.3f %8.4f %8.3f %8.3f" % ("ALL", allv.size, allv.mean(), allv.std(ddof=1), allv.min(), allv.max()))

res = dict(n_verified=len(V), regimeA=sum(r["regime"] == "A" for r in V),
           regimeB=sum(r["regime"] == "B" for r in V))

# ── P5: def mean within 18.237 +- 0.5 ─────────────────────────────────────────────────────
dv = w50s(byarm["def"])
ci = stats.t.interval(0.95, dv.size - 1, loc=dv.mean(), scale=stats.sem(dv))
p5 = abs(dv.mean() - 18.237) <= 0.5
print("\n-- P5: def mean W50 vs 18.237 +- 0.5 --")
print("  def mean %.4f  95%% CI [%.4f, %.4f]  delta %+.4f  -> %s"
      % (dv.mean(), ci[0], ci[1], dv.mean() - 18.237, "HIT" if p5 else "MISS"))
res["P5"] = dict(mean=dv.mean(), ci=list(ci), delta=dv.mean() - 18.237, verdict="HIT" if p5 else "MISS")

# ── contrasts vs def: Welch t + permutation, Holm over 6 ──────────────────────────────────
def perm_p(a, b, n=10000):
    obs = abs(a.mean() - b.mean()); pool = np.concatenate([a, b]); k = a.size; c = 0
    for _ in range(n):
        p = rng.permutation(pool)
        if abs(p[:k].mean() - p[k:].mean()) >= obs - 1e-15: c += 1
    return (c + 1) / (n + 1)

arms6 = ["seed1", "seed2", "seed3", "pe1", "pe1ts", "stamp"]
raw = {}
print("\n-- contrasts vs def (Welch t, permutation 10,000; Holm over 6) --")
print("  %-7s %8s %9s %9s %10s %10s" % ("arm", "delta", "welch_p", "perm_p", "ci_lo", "ci_hi"))
for a in arms6:
    v = w50s(byarm[a])
    t, p = stats.ttest_ind(v, dv, equal_var=False)
    pp = perm_p(v, dv)
    d = v.mean() - dv.mean()
    se = np.sqrt(v.var(ddof=1) / v.size + dv.var(ddof=1) / dv.size)
    df = (v.var(ddof=1) / v.size + dv.var(ddof=1) / dv.size) ** 2 / (
         (v.var(ddof=1) / v.size) ** 2 / (v.size - 1) + (dv.var(ddof=1) / dv.size) ** 2 / (dv.size - 1))
    tc = stats.t.ppf(0.975, df)
    raw[a] = dict(delta=d, welch_p=float(p), perm_p=pp, se=se, df=df,
                  ci=[d - tc * se, d + tc * se])
    print("  %-7s %+8.4f %9.2e %9.4f %+10.4f %+10.4f" % (a, d, p, pp, d - tc * se, d + tc * se))
order = sorted(arms6, key=lambda a: raw[a]["welch_p"])
m = len(order)
prev = 0.0
for i, a in enumerate(order):
    adj = min(1.0, max(prev, (m - i) * raw[a]["welch_p"])); prev = adj
    raw[a]["holm_p"] = adj
    raw[a]["holm_sig"] = adj < 0.05
print("  Holm-adjusted:", {a: round(raw[a]["holm_p"], 5) for a in arms6})
print("  disagreement Welch vs permutation at 0.05:",
      [a for a in arms6 if (raw[a]["welch_p"] < 0.05) != (raw[a]["perm_p"] < 0.05)] or "none")
res["contrasts"] = raw

# ── TOST equivalence, margin from 11-03 (C1: +-0.2 for pe1) ──────────────────────────────
def tost(v, ref, margin):
    d = v.mean() - ref.mean()
    se = np.sqrt(v.var(ddof=1) / v.size + ref.var(ddof=1) / ref.size)
    df = (v.var(ddof=1) / v.size + ref.var(ddof=1) / ref.size) ** 2 / (
         (v.var(ddof=1) / v.size) ** 2 / (v.size - 1) + (ref.var(ddof=1) / ref.size) ** 2 / (ref.size - 1))
    tc = stats.t.ppf(0.95, df)                     # 90% CI = TOST at alpha 0.05
    lo, hi = d - tc * se, d + tc * se
    half = tc * se
    if half > margin:
        return d, lo, hi, "INCONCLUSIVE"
    return d, lo, hi, ("EQUIVALENT" if (lo > -margin and hi < margin) else "NOT EQUIVALENT")
print("\n-- P3 equivalence vs def, margin +-0.2 MiB (11-03:41 governs, C1) --")
res["P3"] = {}
for a in ("pe1", "pe1ts"):
    d, lo, hi, verd = tost(w50s(byarm[a]), dv, 0.2)
    print("  %-6s delta %+.4f  90%% CI [%+.4f, %+.4f]  half-width %.4f  -> %s"
          % (a, d, lo, hi, (hi - lo) / 2, verd))
    res["P3"][a] = dict(delta=d, ci=[lo, hi], verdict=verd)

# ── P4: stamp vs def, one-sided ΔW50 >= 0 ────────────────────────────────────────────────
sv = w50s(byarm["stamp"])
t4, p4two = stats.ttest_ind(sv, dv, equal_var=False)
p4 = p4two / 2 if sv.mean() > dv.mean() else 1 - p4two / 2
print("\n-- P4: stamp vs def, one-sided delta >= 0 --")
print("  delta %+.4f  one-sided p %.4g  -> %s"
      % (sv.mean() - dv.mean(), p4, "HIT (delta>=0)" if sv.mean() - dv.mean() >= 0 else "MISS (delta<0)"))
res["P4"] = dict(delta=sv.mean() - dv.mean(), p_one_sided=float(p4))

# ── C3: 11-03 seed rule, spread of per-chain mean W50 ────────────────────────────────────
chains = {"def": dv, "seed1": w50s(byarm["seed1"]), "seed2": w50s(byarm["seed2"]),
          "seed3": w50s(byarm["seed3"])}
means = {k: v.mean() for k, v in chains.items()}
spread = max(means.values()) - min(means.values())
rule = ("chain-robust" if spread <= 0.2 else
        "report per chain" if spread <= 0.4 else "chain-dependent, report as distribution")
print("\n-- C3 / 11-03 seed rule: spread of per-chain mean W50 --")
print("  means:", {k: round(v, 4) for k, v in means.items()})
print("  spread %.4f MiB -> %s" % (spread, rule))
res["seed_rule"] = dict(means=means, spread=spread, verdict=rule)

# ── P1 (exploratory per Phase A), P2 (exploratory per D3) ─────────────────────────────────
ff = np.array([r["f_far"] for r in V if r["w50"] is not None])
ww = np.array([r["w50"] for r in V if r["w50"] is not None])
rho, prho = stats.spearmanr(ff, ww)
print("\n-- P1 (INCONCLUSIVE, leverage %.4f < 0.10): Spearman rho %.4f p %.4g"
      % (ff.max() - ff.min(), rho, prho))
res["P1"] = dict(rho=float(rho), p=float(prho), leverage=float(ff.max() - ff.min()),
                 verdict="INCONCLUSIVE")
sl = stats.linregress(ff, ww)
print("-- P2 (exploratory, D3): OLS slope dW50/df_far = %.3f (prereg guessed 2.5), r2 %.3f"
      % (sl.slope, sl.rvalue ** 2))
res["P2"] = dict(slope=float(sl.slope), r2=float(sl.rvalue ** 2), verdict="EXPLORATORY")

# ── R2, R3, R4, R5, R6, R7 ───────────────────────────────────────────────────────────────
print("\n-- R2 threshold 540/570/600 (shift < 0.3 MiB; no regime change) --")
for t in (570, 600):
    dd = np.array([r["w50_%d" % t] - r["w50"] for r in V
                   if r["w50"] is not None and r["w50_%d" % t] is not None], float)
    rc = sum(1 for r in V if r["regime"] != r["regime_%d" % t])
    print("  thr %d: n %d  mean shift %+.4f  max |shift| %.4f  regime changes %d  -> %s"
          % (t, dd.size, dd.mean(), np.abs(dd).max(), rc,
             "PASS" if np.abs(dd).max() < 0.3 and rc == 0 else "FAIL"))
    res["R2_%d" % t] = dict(mean=float(dd.mean()), maxabs=float(np.abs(dd).max()), regime_changes=rc)

print("-- R3 hop ranges (plateau within 0.3 MiB of all hops) --")
for k, lbl in (("w50_q1", "Q1 1-1023"), ("w50_plateau", "plateau 2048-4095")):
    dd = np.array([r[k] - r["w50"] for r in V if r["w50"] is not None and r[k] is not None], float)
    print("  %-18s n %d  mean %+.4f  max |d| %.4f  -> %s"
          % (lbl, dd.size, dd.mean(), np.abs(dd).max(),
             "PASS" if np.abs(dd).max() < 0.3 else "FAIL"))
    res["R3_" + k] = dict(mean=float(dd.mean()), maxabs=float(np.abs(dd).max()))

dd = np.array([r["w50_norm"] - r["w50"] for r in V if r["w50"] is not None and r["w50_norm"] is not None], float)
print("-- R4 raw vs normalised: n %d  mean %+.4f  max |d| %.4f  -> %s"
      % (dd.size, dd.mean(), np.abs(dd).max(), "PASS" if np.abs(dd).max() < 0.3 else "FAIL"))
res["R4"] = dict(mean=float(dd.mean()), maxabs=float(np.abs(dd).max()))

print("-- R5 linear vs isotonic, bootstrap over PROCESSES (C5), 2000 resamples --")
res["R5"] = {}
for a in sorted(byarm):
    lin = np.array([r["w50"] for r in byarm[a] if r["w50"] is not None])
    iso = np.array([r["w50_iso"] for r in byarm[a] if r["w50_iso"] is not None])
    bs = np.array([iso[rng.integers(0, iso.size, iso.size)].mean() for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    ok = lo <= lin.mean() <= hi
    print("  %-7s linear mean %.4f  isotonic 95%% CI [%.4f, %.4f]  -> %s"
          % (a, lin.mean(), lo, hi, "PASS" if ok else "FAIL"))
    res["R5"][a] = dict(linear=lin.mean(), ci=[lo, hi], pass_=bool(ok))

print("-- R6 time drift: W50 on run index (|slope| x 56 < 0.3 MiB) --")
xi = np.array([r["idx"] for r in V if r["w50"] is not None], float)
yi = np.array([r["w50"] for r in V if r["w50"] is not None], float)
lr = stats.linregress(xi, yi)
print("  slope %+.6f MiB/run  x56 = %+.4f  p %.4g  -> %s"
      % (lr.slope, lr.slope * 56, lr.pvalue, "PASS" if abs(lr.slope * 56) < 0.3 else "FAIL"))
res["R6"] = dict(slope=float(lr.slope), total=float(lr.slope * 56), p=float(lr.pvalue))

print("-- R7 process state (hi/lo on the 383/398 cut) --")
for s in ("lo", "hi"):
    v = w50s([r for r in V if r["state"] == s])
    wd = [r["warm_delta"] for r in V if r["state"] == s]
    print("  %-3s n %2d  warm_delta %s  W50 mean %.4f sd %.4f"
          % (s, v.size, sorted(set(wd)), v.mean(), v.std(ddof=1)))
lo_v, hi_v = w50s([r for r in V if r["state"] == "lo"]), w50s([r for r in V if r["state"] == "hi"])
t7, p7 = stats.ttest_ind(hi_v, lo_v, equal_var=False)
print("  hi - lo = %+.4f MiB  Welch p %.4g  (report only, no claim)" % (hi_v.mean() - lo_v.mean(), p7))
res["R7"] = dict(lo_mean=lo_v.mean(), hi_mean=hi_v.mean(), delta=hi_v.mean() - lo_v.mean(), p=float(p7))

# ── T2, T3, T4 ───────────────────────────────────────────────────────────────────────────
print("\n-- T2 valley occupancy 520-560 cyc (prediction < 1%% at every level) --")
for key in ("floor", "20.00", "100.00"):
    v = np.array([r["valley_%s" % key] for r in V])
    print("  %-8s mean %.4f%%  max %.4f%%  runs >=1%%: %d  -> %s"
          % (key, 100 * v.mean(), 100 * v.max(), int((v >= 0.01).sum()),
             "PASS" if v.max() < 0.01 else "FAIL"))
    res["T2_" + key] = dict(mean=float(v.mean()), max=float(v.max()), n_fail=int((v >= 0.01).sum()))

print("-- T3 empirical minimum between the ~500 and ~580 modes (pooled per level) --")
pool = defaultdict(lambda: np.zeros(BINS.size, float))
for h in hist_rows:
    if h["status"] == "VERIFIED":
        pool[h["level"]][(h["bin_lo"] - 250) // 10] += h["count"]
for key in ("floor", "20.00", "100.00"):
    c = pool[key]
    tot = c.sum()
    # mode of the lower (~500) band and of the upper (~580) band, then the minimum strictly between
    low = (BINS >= 460) & (BINS <= 540)
    upp = (BINS > 540) & (BINS <= 660)
    if c[low].sum() == 0 or c[upp].sum() == 0:
        print("  %-8s one of the two bands is empty (lower %d, upper %d of %d) -> no interior minimum"
              % (key, int(c[low].sum()) if False else int(c[low].sum()), int(c[upp].sum()), int(tot)))
        res["T3_" + key] = dict(note="a band is empty", lower=int(c[low].sum()), upper=int(c[upp].sum()))
        continue
    m1 = int(BINS[low][int(np.argmax(c[low]))])
    m2 = int(BINS[upp][int(np.argmax(c[upp]))])
    mid = (BINS > m1) & (BINS < m2)
    if mid.sum() == 0:
        print("  %-8s modes adjacent at %d and %d cyc -> no interior bin" % (key, m1, m2))
        res["T3_" + key] = dict(mode_lo=m1, mode_hi=m2, note="adjacent modes")
        continue
    j = int(np.argmin(c[mid]))
    mb, mc = int(BINS[mid][j]), int(c[mid][j])
    print("  %-8s modes %d / %d cyc (counts %d / %d); interior minimum at %d cyc, count %d = %.3f%% of level"
          % (key, m1, m2, int(c[low].max()), int(c[upp].max()), mb, mc, 100.0 * mc / tot))
    res["T3_" + key] = dict(mode_lo=m1, mode_hi=m2, min_bin=mb, min_count=mc,
                            min_frac=float(mc / tot))

cmin = min(r["clk_min"] for r in V); cmax = max(r["clk_max"] for r in V)
print("-- T4 SM clock across all VERIFIED runs: %.1f-%.1f MHz, spread %.3f%% -> %s"
      % (cmin, cmax, 100 * (cmax - cmin) / cmin, "stable" if (cmax - cmin) / cmin < 0.05 else "CONFOUND"))
res["T4"] = dict(min=cmin, max=cmax, spread_pct=100 * (cmax - cmin) / cmin)

# ── P7, power (section 9) ────────────────────────────────────────────────────────────────
sd = dv.std(ddof=1)
mde = 2.0 * np.sqrt(2.0 / 8) * sd * 1.0
mde = (stats.t.ppf(0.975, 14) + stats.t.ppf(0.8, 14)) * sd * np.sqrt(2.0 / 8)
print("\n-- section 9 power: def sd %.4f MiB; MDE at n=8/arm, alpha .05, power .8 = %.4f MiB" % (sd, mde))
print("-- P7: needs S2, not collected -> NOT TESTABLE")
res["power"] = dict(def_sd=sd, mde=mde)
res["P7"] = "NOT TESTABLE (S2 not collected)"

# ── appendix: the CONTAMINATED attempt ───────────────────────────────────────────────────
for r in recs:
    if r["status"] == "CONTAMINATED":
        print("\n-- E1 appendix, CONTAMINATED attempt --")
        print("  %s  W50 %s  regime %s  evict@100 %.4f  f_far %.4f"
              % (r["run"], "%.4f" % r["w50"] if r["w50"] else r["w50_state"], r["regime"],
                 r["evict100"], r["f_far"]))
        res["contaminated"] = dict(run=r["run"], w50=r["w50"], regime=r["regime"],
                                   evict100=r["evict100"], f_far=r["f_far"])

json.dump(res, open(os.path.join(OUT, "phaseB_report_data.json"), "w"), indent=1, default=float)
print("\nwrote phaseB_w50.csv, phaseB_curves.csv, phaseB_hist.csv, phaseB_report_data.json in", OUT)
