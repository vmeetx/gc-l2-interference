#!/usr/bin/env python3
"""step_b_analysis.py -- rev17w task STEP B: offline F18 diagnosis on the 25 existing curve CSVs.

Read-only, no GPU. Imports analyze_curve.py only for ac.load() (file parsing) and
ac.resolve_thresholds()/valley_thr_far() (to report how thr_far is chosen, per B2's own
instruction) -- the fixed-threshold eviction/W50 computations in B1/B2/B3 are done directly
here, independent of analyze_curve's adaptive thr_far, since B1/B2 are explicitly about FIXED
thresholds (540/600/650), not the adaptive one.

Run: python step_b_analysis.py
"""
import glob
import os
import re
import sys

import numpy as np

# FIX (2026-10-27 repo restructure): analyze_curve.py now lives in tools/h100_verify/ (it's a
# tool, not harness source); the old-runs cluster pull now lives under results/ (it's research
# output, not raw/private data). Previously both were under interference/formal/h100_verify.
# 2026-11-03: repo-relative (tools/ is now analysis/), so a fresh clone runs from any path.
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TOOLS_H100_VERIFY = os.path.join(REPO, "analysis", "h100_verify")
DATA_DIR = os.path.join(REPO, "results", "h100_verify", "cluster_pull_20261018")
sys.path.insert(0, TOOLS_H100_VERIFY)
import analyze_curve as ac  # noqa: E402

FIXED_THRS = (540.0, 600.0, 650.0)
GROUP_THRESHOLD_CYC = 405


def load_run(csv_path):
    name = os.path.basename(csv_path)
    if os.path.getsize(csv_path) == 0:
        return {"name": name, "empty": True}
    meta, pts, _ = ac.load(csv_path)
    floor_arrs = [v for k, v in pts.items() if k[0] == "floor"]
    floor_lat = floor_arrs[0]
    sizes = sorted(mb for (lab, mb) in pts if lab == "coarse")
    coarse = {mb: pts[("coarse", mb)] for mb in sizes}
    x = np.asarray(sizes, dtype=float)

    thr_adaptive, cents, thr_src = ac.resolve_thresholds(meta, floor_lat, None)

    row = {"name": name, "empty": False, "x": x, "coarse": coarse, "floor": floor_lat,
           "thr_far_adaptive": thr_adaptive["thr_far"], "thr_far_src": thr_src}

    log_path = os.path.join(DATA_DIR, "rev17_" + name[len("curve_"):-4] + ".log")
    wd = None
    if os.path.exists(log_path):
        m = re.search(r"warm_delta = (-?\d+)", open(log_path, encoding="utf-8", errors="replace").read())
        wd = int(m.group(1)) if m else None
    row["warm_delta"] = wd
    row["group"] = "low" if (wd or 0) <= GROUP_THRESHOLD_CYC else "high"

    # B1: fraction of hops > t at each fixed threshold, per point; W50 via linear interp of 0.5.
    for t in FIXED_THRS:
        raw = np.array([np.mean(coarse[mb] > t) for mb in sizes])
        row[f"raw_{int(t)}"] = raw
        w = None
        for i in range(len(x) - 1):
            if raw[i] < 0.5 <= raw[i + 1]:
                w = x[i] + (0.5 - raw[i]) * (x[i + 1] - x[i]) / (raw[i + 1] - raw[i])
                break
        row[f"w50_{int(t)}"] = w
        row[f"max_rate_{int(t)}"] = float(raw.max())

    # B3: far-hit fraction among hits at the FLOOR point: count(440<lat<=540)/count(lat<=540)
    hits = floor_lat[floor_lat <= 540.0]
    far_hits = floor_lat[(floor_lat > 440.0) & (floor_lat <= 540.0)]
    row["floor_far_hit_frac"] = (far_hits.size / hits.size) if hits.size > 0 else float("nan")
    row["floor_n_hits"] = int(hits.size)
    row["floor_n_total"] = int(floor_lat.size)
    return row


def main():
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "curve_gpu*_s*.csv")))
    runs = [load_run(p) for p in paths]
    empty = [r for r in runs if r["empty"]]
    runs = [r for r in runs if not r["empty"]]
    print(f"loaded {len(runs)} usable runs, {len(empty)} empty: {[r['name'] for r in empty]}")
    print()

    print("=== B2: how thr_far is chosen ===")
    print("valley_thr_far: analyze_curve.py:101-117 (valley of the floor-probe hop histogram,")
    print("  450-650 cyc search window, 20-cyc bins; falls back if no clear valley)")
    print("resolve_thresholds: analyze_curve.py:129-151 (applies valley, else centroid fallback")
    print("  from centroid_fallback at :120-126)")
    print()

    print("=== B1 + B4: per-run table, fixed thresholds 540/600/650 ===")
    cols = ["name", "group", "warm_delta", "thr_far_adaptive",
            "w50_540", "w50_600", "w50_650",
            "max_rate_540", "max_rate_600", "max_rate_650",
            "floor_far_hit_frac", "floor_n_hits", "floor_n_total"]
    print("  ".join(f"{c:>16}" for c in cols))
    for r in runs:
        vals = []
        for c in cols:
            v = r.get(c)
            if v is None:
                vals.append(f"{'NA':>16}")
            elif isinstance(v, float):
                vals.append(f"{v:16.3f}" if np.isfinite(v) else f"{'NA':>16}")
            else:
                vals.append(f"{str(v):>16}")
        print("  ".join(vals))
    print()

    low = [r for r in runs if r["group"] == "low"]
    high = [r for r in runs if r["group"] == "high"]
    print(f"group sizes: low={len(low)} high={len(high)}")
    print()

    print("=== B2: H_thr threshold-artifact test (fixed thr=540) ===")
    print("H_thr: low runs show max_rate_540 >= 0.8 (full eviction once the fixed, lower")
    print("threshold is used) even though the adaptive-thr_far analysis capped their max_rate at")
    print("0.16-0.26-ish values -> F18 would be an analysis artifact of thr_far being set too high")
    print("in the low runs specifically.")
    print("Dead if: low runs' max_rate_540 also stays below ~0.3.")
    lo_max540 = [r["max_rate_540"] for r in low]
    hi_max540 = [r["max_rate_540"] for r in high]
    print(f"  low  max_rate_540: min/median/max = {min(lo_max540):.3f}/{np.median(lo_max540):.3f}/{max(lo_max540):.3f}  (n={len(lo_max540)})")
    print(f"  high max_rate_540: min/median/max = {min(hi_max540):.3f}/{np.median(hi_max540):.3f}/{max(hi_max540):.3f}  (n={len(hi_max540)})")
    alive = min(lo_max540) >= 0.3  # conservative: ALL low runs must clear 0.3, else mixed/dead
    any_above_08 = sum(1 for v in lo_max540 if v >= 0.8)
    print(f"  low runs with max_rate_540 >= 0.8: {any_above_08} / {len(lo_max540)}")
    print(f"  low runs with max_rate_540 < 0.3:  {sum(1 for v in lo_max540 if v < 0.3)} / {len(lo_max540)}")
    verdict = "ALIVE (at least some low runs clear 0.8)" if any_above_08 > 0 else \
              ("DEAD (all low runs stay below 0.3)" if alive is False and max(lo_max540) < 0.3 else "MIXED")
    print(f"  H_thr verdict: {verdict}")
    print()
    print("  per-run low-group detail (max_rate_540, thr_far_adaptive used previously):")
    for r in low:
        print(f"    {r['name']:35}  max_rate_540={r['max_rate_540']:.3f}  "
              f"thr_far_adaptive={r['thr_far_adaptive']:.1f}  w50_540={r['w50_540']}")
    print()

    print("=== B3: far-hit fraction among hits at the floor, high vs low ===")
    print("Prediction (DGNA replication + k_warm geometry): ~0.25 in every run, high and low alike.")
    lo_far = [r["floor_far_hit_frac"] for r in low]
    hi_far = [r["floor_far_hit_frac"] for r in high]
    print(f"  low:  min/median/max = {np.nanmin(lo_far):.3f}/{np.nanmedian(lo_far):.3f}/{np.nanmax(lo_far):.3f}")
    print(f"  high: min/median/max = {np.nanmin(hi_far):.3f}/{np.nanmedian(hi_far):.3f}/{np.nanmax(hi_far):.3f}")
    all_near_25 = all(abs(v - 0.25) < 0.08 for v in (lo_far + hi_far) if np.isfinite(v))
    print(f"  all runs within 0.25+/-0.08: {all_near_25}")
    if not all_near_25:
        print("  NOT holding uniformly -- reporting plainly per instruction, not forcing the prediction.")


if __name__ == "__main__":
    sys.exit(main())
