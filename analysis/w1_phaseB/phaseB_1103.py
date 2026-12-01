#!/usr/bin/env python3
"""phaseB_1103.py -- the 11-03 governing criteria for C1, C2 and C4.

11-03 governs these contrasts (deviation log D2), so its own criteria are the scored ones:
  C1  pe1 vs def : stressor rate within +-5% AND W50 within +-0.2 MiB (11-03:41)
  C2  pe1ts vs pe1 : slow (>=900 cyc) fraction at 2.5 MiB < 0.002, AND s-arm stressor rate >= 2x (11-03:46)
  C4  stamp : hi-state processes log fewer stressor rounds in the first quarter of the victim
      window than lo-state processes on the same GPU (11-03:52)

Run: python -I analysis/w1_phaseB/phaseB_1103.py. Writes phaseB_1103.csv. Console: summary only.
"""
import csv, os, sys
import numpy as np
from collections import defaultdict
from scipy import stats

OUT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(OUT))
pha = {r["run"]: r for r in csv.DictReader(open(os.path.join(REPO, "analysis", "w1_phaseA", "phaseA_runs.csv")))}
pb = {r["run"]: r for r in csv.DictReader(open(os.path.join(OUT, "phaseB_w50.csv")))}
STALL = 5000

rows = []
for name, pr in pha.items():
    if pr["status"] != "VERIFIED":
        continue
    d = pr["local_dir"]
    # points.tsv labels levels "floor"/"coarse"; the size is in stressor_mb. Key on (label, mb).
    pts = {}
    for p in csv.DictReader(open(os.path.join(d, "out", "points.tsv")), delimiter="\t"):
        pts["floor" if p["label"] == "floor" else "%.2f" % float(p["stressor_mb"])] = p
    # stressor rate = rounds per second of victim window, at 2.5 MiB and pooled over coarse levels
    def rate(lab):
        p = pts[lab]
        win = (int(p["victim_gt_last"]) - int(p["victim_gt_first"])) / 1e9
        return float(p["stressor_rounds_total"]) / win if win > 0 else np.nan
    coarse = [k for k in pts if k != "floor"]
    r25 = rate("2.50")
    rmed = float(np.median([rate(k) for k in coarse]))
    # slow fraction (900..5000 cyc) at 2.5 MiB, hops h>0, stalls dropped
    slow = tot = 0
    with open(os.path.join(d, "out", "evict_curve.csv"), newline="") as f:
        rd = csv.reader(l for l in f if not l.startswith("#"))
        hdr = next(rd)
        iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw")
        for r in rd:
            if r[iL] == "coarse_2.50" and int(r[iH]) > 0:
                c = int(r[iC])
                if c <= STALL:
                    tot += 1
                    if c >= 900:
                        slow += 1
    rows.append(dict(run=name, arm=pr["arm"], state=pb[name]["state"],
                     w50=float(pb[name]["w50"]) if pb[name]["w50"] else np.nan,
                     rate_2p5=r25, rate_median=rmed,
                     slow_frac_2p5=slow / tot if tot else np.nan,
                     rounds_total_2p5=float(pts["2.50"]["stressor_rounds_total"]),
                     q1_evict=pts["2.50"]["q1_evict_frac"]))

with open(os.path.join(OUT, "phaseB_1103.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
    for r in rows: w.writerow(r)

by = defaultdict(list)
for r in rows:
    by[r["arm"]].append(r)
g = lambda a, k: np.array([x[k] for x in by[a]], float)

print("-- stressor rate (rounds/s of victim window), median over coarse levels --")
for a in sorted(by):
    v = g(a, "rate_median")
    print("  %-7s n %d  mean %.4g  sd %.3g" % (a, v.size, v.mean(), v.std(ddof=1)))

print("\n-- C1 (11-03:41 governs) pe1 vs def: rate within +-5%% AND W50 within +-0.2 MiB --")
rd_, rp = g("def", "rate_median").mean(), g("pe1", "rate_median").mean()
rel = (rp - rd_) / rd_
w_d = abs(g("pe1", "w50").mean() - g("def", "w50").mean())
print("  rate def %.4g  pe1 %.4g  relative %+.3f%%  -> %s"
      % (rd_, rp, 100 * rel, "within +-5%" if abs(rel) <= 0.05 else "OUTSIDE +-5%"))
print("  |dW50| %.4f MiB  -> %s" % (w_d, "within +-0.2" if w_d <= 0.2 else "OUTSIDE +-0.2"))
c1 = abs(rel) <= 0.05 and w_d <= 0.2
print("  C1 -> %s%s" % ("PASS" if c1 else "FAIL",
      "" if c1 else "  => 11-03:41 consequence: report every variant result relative to pe1 only"))

print("\n-- C2 (11-03:46 governs) pe1ts vs pe1 --")
sl = g("pe1ts", "slow_frac_2p5")
print("  pe1ts slow (>=900 cyc) fraction at 2.5 MiB: mean %.6f max %.6f  -> %s (band < 0.002)"
      % (sl.mean(), sl.max(), "PASS" if sl.max() < 0.002 else "FAIL"))
rts, rp1 = g("pe1ts", "rate_median").mean(), g("pe1", "rate_median").mean()
print("  s-arm stressor rate pe1ts/pe1 = %.4f  -> %s (band >= 2x)"
      % (rts / rp1, "PASS" if rts / rp1 >= 2.0 else "FAIL"))
print("  reading per 11-03:46: %s" % (
      "rate did not rise => the stressor is not atomic-bound" if rts / rp1 < 2.0 else "rate rose as predicted"))
if sl.max() >= 0.002:
    print("                       slow fraction stayed => atomics are not the slow population's cause")
for a in sorted(by):
    v = g(a, "slow_frac_2p5")
    print("    slow_frac@2.5 %-7s mean %.6f" % (a, v.mean()))

print("\n-- C4 (11-03:52 governs) stamp: stressor rounds in Q1 of the victim window, hi vs lo --")
print("  NOT COMPUTABLE from these files: points.tsv records stressor_rounds_total and")
print("  rounds_block_min/median/max, but no per-quarter round counts, and the q1..q4 columns are")
print("  eviction fractions, not rounds. Columns available:")
print("    stressor_rounds_total, rounds_block_min, rounds_block_median, rounds_block_max,")
print("    stressor_ts_min, stressor_ts_max, q1..q4_evict_frac")
st = [r for r in rows if r["arm"] == "stamp"]
for s in ("lo", "hi"):
    v = np.array([r["rounds_total_2p5"] for r in st if r["state"] == s], float)
    if v.size:
        print("  descriptive only, stamp arm total rounds at 2.5 MiB: %s n=%d mean %.4g" % (s, v.size, v.mean()))
lo = np.array([r["rounds_total_2p5"] for r in rows if r["state"] == "lo"], float)
hi = np.array([r["rounds_total_2p5"] for r in rows if r["state"] == "hi"], float)
t, p = stats.ttest_ind(hi, lo, equal_var=False)
print("  all arms, total rounds at 2.5 MiB: lo %.4g (n%d), hi %.4g (n%d), hi-lo %+.4g, Welch p %.4g"
      % (lo.mean(), lo.size, hi.mean(), hi.size, hi.mean() - lo.mean(), p))
print("\nwrote phaseB_1103.csv")
