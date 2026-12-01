#!/usr/bin/env python3
# make_warm_delta_tsv.py -- per-run table: warm_delta (from rev17 logs), floors, W50 (linear raw + logistic).
# Run from anywhere:  python make_warm_delta_tsv.py
# Writes results/h100_verify/cluster_pull_20261018/warm_delta_by_run.tsv.  Reads only; uses
# analyze_curve.py (same directory as this script, after the 2026-10-27 repo restructure moved
# both into tools/h100_verify/ together).
import glob, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import analyze_curve as ac

# 2026-11-03: repo-relative (tools/ is now analysis/), so a fresh clone runs from any path.
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BASE = os.path.join(REPO, "results", "h100_verify", "cluster_pull_20261018")
RESULTS_H100_VERIFY = os.path.join(REPO, "results", "h100_verify")
thr = {}
for ln in open(os.path.join(RESULTS_H100_VERIFY, "verify_w50_output.txt"), encoding="utf-8", errors="replace"):
    m = re.match(r"B\. MODEL DEPENDENCE\s+\[(.+?)\]\s+thr_far=([\d.]+)", ln)
    if m:
        thr[m.group(1)] = float(m.group(2))

def interp_w50(x, r):
    for i in range(len(x) - 1):
        if r[i] < 0.5 <= r[i + 1]:
            return x[i] + (0.5 - r[i]) * (x[i + 1] - x[i]) / (r[i + 1] - r[i])
    return None

header = ["curve", "log", "warm_delta_cyc", "group(<=405 low)", "thr_far_cyc", "floor_at_thr_mid",
          "floor_at_thr_far", "W50_linear_raw_MB", "W50_logistic_normalized_MB", "note"]
rows = []
for c in sorted(glob.glob(os.path.join(BASE, "curve_gpu*_s*.csv"))):
    name = os.path.basename(c)
    log = os.path.join(BASE, "rev17_" + name[len("curve_"):-4] + ".log")
    wd = int(re.search(r"warm_delta = (-?\d+)", open(log, encoding="utf-8", errors="replace").read()).group(1))
    grp = "low" if wd <= 405 else "high"
    if os.path.getsize(c) == 0:
        rows.append([name, os.path.basename(log), wd, grp, "", "", "", "", "", "EMPTY FILE"])
        continue
    meta, pts, _ = ac.load(c)
    floor = [v for k, v in pts.items() if k[0] == "floor"][0]
    sizes = sorted(mb for (l, mb) in pts if l == "coarse")
    coarse = {mb: pts[("coarse", mb)] for mb in sizes}
    x = np.array(sizes, float)
    t_mid = (meta["l2_lat"] + meta["hbm_lat"]) / 2.0
    t_far = thr[name]
    fl_mid = float(np.mean(floor > t_mid))
    fl_far = float(np.mean(floor > t_far))
    rawfar = np.array([np.mean(coarse[mb] > t_far) for mb in sizes])
    w_lin = interp_w50(x, rawfar)
    norm, _fl, _plat, _raw = ac.normalised(sizes, coarse, floor, t_far)
    w_log = ac.fit_one(x, norm, ac.GD_FINAL)[0]
    note = "no raw crossing of 0.5" if w_lin is None else "-"
    rows.append([name, os.path.basename(log), wd, grp, t_far, round(fl_mid, 3), round(fl_far, 3),
                 round(w_lin, 2) if w_lin is not None else "NA", round(float(w_log), 2), note])

out = os.path.join(BASE, "warm_delta_by_run.tsv")
with open(out, "w", encoding="utf-8") as f:
    f.write("\t".join(header) + "\n")
    for r in rows:
        f.write("\t".join(str(v) for v in r) + "\n")
print("wrote", out, len(rows), "rows")
