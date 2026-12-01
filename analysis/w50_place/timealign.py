#!/usr/bin/env python3
"""timealign.py -- round 8 A1. Read-only, numpy only.

F106's method, applied to the 25 real old-W50 curve CSVs (not F18/F18b -- <DRIVE>\\kernel\\data\\
does not exist on this machine; flagged, not worked around). Per run, per coarse level:
  t_wall = cumsum(lat_cyc_raw / clock_raw) * 1e6 (us), hop 0 EXCLUDED entirely (from both the
    cumsum and the binning -- it's the probe's own first-touch hop, see the D9 note in the
    earlier round's report);
  stall = lat_cyc_raw > 5000;
  eviction = (lat_cyc_raw > 540) & ~stall, binned on t_wall into the 8 fixed windows below;
  a bin only counts if it has >= 30 hops in it.
Also reported per run/level: stall count, and the window length (t_wall at the last hop).

Regime grouping: the pre-existing warm_delta_by_run.tsv "group(<=405 low)" column (NOT the
fitter's CLEAN/UNRELIABLE/DISCARD verdict -- that file's provenance was never resolved in this
project; warm_delta grouping is the one label with a known, auditable derivation). Stated here
so the choice is explicit, per the task's own instruction.

Pre-registered (decided before this script was run against real numbers): at the 50.00 and
100.00 MiB levels, the low-regime bin mean lies within 0.10 of the high-regime bin mean, in
every bin BOTH groups populate (>=30 hops on both sides). Report PASS/FAIL per such bin.

Run:  python timealign.py                      -- the 25-old-CSV analysis above
      python timealign.py --g01 <g01_root>      -- round 8b item 7: gpu01 run dirs
          (expects <g01_root>/{base_1,d1,d2,d3,d4,s1,s2,s3,s4}, each holding evict_curve.csv
          either directly (base writes to CWD, confirmed h100_verify_rev17_w50build.cu:1699)
          or under out/ (rev17w writes via outpath(), confirmed :2092-2095) -- this mode checks
          both locations per directory, since base_1 and d*/s* use different layouts).
Reads: results/h100_verify/cluster_pull_20261018/curve_gpu*_s*.csv and warm_delta_by_run.tsv
in the same directory, OR (with --g01) the given root's named run directories. Writes nothing;
prints every table.
"""
import glob
import os
import sys

import numpy as np

# FIX (2026-10-27 repo restructure): the old-runs cluster pull lives under results/ now
# (it's the actual research output, not raw/private data) -- updated from the pre-restructure
# "interference/formal/h100_verify/old runs/cluster_pull_20261018" path.
# 2026-11-03: repo-relative, so a fresh clone runs from any path.
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.path.join(REPO, "results", "h100_verify", "cluster_pull_20261018")
F18_DIR = os.path.join(REPO, "data")

BINS_US = [(0, 200), (200, 400), (400, 600), (600, 800), (800, 1000),
           (1000, 1500), (1500, 3000), (3000, 7000)]
STALL_THR = 5000.0
EVICT_THR = 540.0
MIN_HOPS_PER_BIN = 30
LEVELS_TO_REPORT = (50.00, 100.00)
AGREEMENT_TOL = 0.10


def load_curve_rows(path):
    """Return dict (label, stressor_mb) -> structured rows [(hop, lat_raw, clock_raw), ...],
    plus meta dict. label is 'floor' or 'coarse'."""
    meta = {}
    rows = {}
    header = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                k, _, v = line[1:].partition("=")
                meta[k.strip()] = float(v)
                continue
            if header is None:
                header = line.split(",")
                continue
            lab, mb, hop, raw, clk, _adj = line.split(",")
            key = ("floor" if lab == "floor" else "coarse", round(float(mb), 2))
            rows.setdefault(key, []).append((int(hop), float(raw), float(clk)))
    return meta, rows


def time_align_one_level(hops, meta, used_header_clock_fallback):
    """hops: list of (hop_idx, lat_raw, clock_raw), NOT necessarily sorted. Returns
    (bin_means[8 or nan], bin_counts[8], stall_count, window_us)."""
    hops = sorted(hops, key=lambda h: h[0])
    if len(hops) <= 1:
        return [float("nan")] * 8, [0] * 8, 0, float("nan")
    hops = hops[1:]  # skip hop 0
    raw = np.array([h[1] for h in hops])
    clk = np.array([h[2] for h in hops])
    if np.any(clk <= 0):
        clk = np.full_like(raw, meta.get("cal_sm_clock", np.nan))
        used_header_clock_fallback[0] = True
    t_sec = raw / clk
    t_wall_us = np.cumsum(t_sec) * 1e6

    stall = raw > STALL_THR
    evict = (raw > EVICT_THR) & (~stall)

    bin_means = []
    bin_counts = []
    for lo, hi in BINS_US:
        sel = (t_wall_us >= lo) & (t_wall_us < hi) & (~stall)
        n = int(sel.sum())
        bin_counts.append(n)
        bin_means.append(float(evict[sel].mean()) if n >= MIN_HOPS_PER_BIN else float("nan"))
    return bin_means, bin_counts, int(stall.sum()), float(t_wall_us[-1])


def load_regime_groups():
    """From warm_delta_by_run.tsv's group(<=405 low) column -- the only label with a known
    derivation, per this script's own docstring."""
    path = os.path.join(DATA_DIR, "warm_delta_by_run.tsv")
    groups = {}
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        gi = header.index("group(<=405 low)")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= gi:
                continue
            groups[parts[0]] = parts[gi]
    return groups


def find_evict_curve(run_dir):
    """base_1-style (CWD write) or d*/s*-style (--outdir/out/ write) -- check both, since
    batch_round7.sh/batch_round8.sh produce both layouts in the same batch root."""
    for cand in (os.path.join(run_dir, "evict_curve.csv"),
                 os.path.join(run_dir, "out", "evict_curve.csv")):
        if os.path.exists(cand):
            return cand
    return None


def g01_mode(g01_root):
    """Round 8b item 7: regime, stall count per level, window length per level, and the same
    8-bin eviction-vs-elapsed-time table as the old-CSV analysis above, for each of
    base_1, d1..d4, s1..s4 under g01_root."""
    run_names = ["base_1", "d1", "d2", "d3", "d4", "s1", "s2", "s3", "s4"]
    used_fallback = [False]

    for name in run_names:
        run_dir = os.path.join(g01_root, name)
        path = find_evict_curve(run_dir)
        if path is None:
            print(f"{name}: NOT FOUND (checked {run_dir}/evict_curve.csv and "
                  f"{run_dir}/out/evict_curve.csv) -- skipped")
            continue
        if os.path.getsize(path) == 0:
            print(f"{name}: EMPTY ({path}) -- skipped")
            continue

        meta, rows = load_curve_rows(path)
        print(f"\n=== {name} ({path}) ===")
        regime_level = None
        for (lab, mb), hops in sorted(rows.items()):
            if lab != "coarse":
                continue
            bm, bc, stalls, window = time_align_one_level(hops, meta, used_fallback)
            fixed_hop_frac = None
            hops_sorted = sorted(hops, key=lambda h: h[0])[1:]
            if hops_sorted:
                raw = np.array([h[1] for h in hops_sorted])
                fixed_hop_frac = float(np.mean(raw > EVICT_THR))
            if abs(mb - 100.00) < 0.01:
                regime_level = fixed_hop_frac
            print(f"  level={mb:7.2f} MiB  stalls={stalls:4d}  window_us={window:9.1f}  "
                  f"fixed_hop_evict={fixed_hop_frac if fixed_hop_frac is not None else float('nan'):.3f}  "
                  f"bins(us {BINS_US[0][0]}-{BINS_US[-1][1]})={[f'{v:.2f}' if not np.isnan(v) else 'NA' for v in bm]}")
        if regime_level is not None:
            print(f"  --> regime (evict@100 >= 0.5 = A): {'A' if regime_level >= 0.5 else 'B'} "
                  f"(evict@100={regime_level:.3f})")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--g01":
        return g01_mode(sys.argv[2])

    groups = load_regime_groups()
    paths = sorted(glob.glob(os.path.join(DATA_DIR, "curve_gpu*_s*.csv")))

    print(f"=== A1: {len(paths)} old curve CSVs found; <DRIVE>\\kernel\\data\\ (F18/F18b) "
          f"{'FOUND' if os.path.isdir(F18_DIR) else 'NOT FOUND -- skipped, old CSVs only'} ===")
    print()

    used_fallback = [False]
    per_run_level = {}  # (name, level) -> (bin_means, bin_counts, stall_count, window_us, group)

    for p in paths:
        name = os.path.basename(p)
        if os.path.getsize(p) == 0:
            print(f"{name}: EMPTY, skipped")
            continue
        meta, rows = load_curve_rows(p)
        grp = groups.get(name, "?")
        for (lab, mb), hops in rows.items():
            if lab != "coarse":
                continue
            bm, bc, stalls, window = time_align_one_level(hops, meta, used_fallback)
            per_run_level[(name, mb)] = (bm, bc, stalls, window, grp)

    print(f"clock_raw column usable in all files (header cal_sm_clock fallback used: "
          f"{used_fallback[0]})")
    print()

    # --- stall counts + window length table ---
    print("=== stall counts and window length (us), levels 50.00 and 100.00 ===")
    print(f"{'run':35} {'group':6} {'level':8} {'stalls':8} {'window_us':12}")
    for (name, mb), (bm, bc, stalls, window, grp) in sorted(per_run_level.items()):
        if mb not in LEVELS_TO_REPORT:
            continue
        print(f"{name:35} {grp:6} {mb:8.2f} {stalls:8d} {window:12.1f}")
    print()

    # --- PASS/FAIL per bin, levels 50.00 and 100.00, low vs high mean ---
    print("=== pre-registered agreement test: |low_mean - high_mean| <= 0.10 per populated bin ===")
    for mb in LEVELS_TO_REPORT:
        print(f"-- level {mb:.2f} MiB --")
        for bi, (lo, hi) in enumerate(BINS_US):
            low_vals = [bm[bi] for (name, m2), (bm, bc, st, w, grp) in per_run_level.items()
                        if m2 == mb and grp == "low" and not np.isnan(bm[bi])]
            high_vals = [bm[bi] for (name, m2), (bm, bc, st, w, grp) in per_run_level.items()
                         if m2 == mb and grp == "high" and not np.isnan(bm[bi])]
            if not low_vals or not high_vals:
                print(f"  [{lo:5d},{hi:5d}) us: UNPOPULATED on one side "
                      f"(low n={len(low_vals)}, high n={len(high_vals)}) -- not counted")
                continue
            lm, hm = float(np.mean(low_vals)), float(np.mean(high_vals))
            diff = abs(lm - hm)
            verdict = "PASS" if diff <= AGREEMENT_TOL else "FAIL"
            print(f"  [{lo:5d},{hi:5d}) us: low_mean={lm:.3f} (n={len(low_vals)})  "
                  f"high_mean={hm:.3f} (n={len(high_vals)})  diff={diff:.3f}  {verdict}")
    print()
    print("NOTE: 'low'/'high' here is warm_delta_by_run.tsv's own split, not F18/F18b's A/B "
          "(that regime label comes from the real cluster data this machine doesn't have).")


if __name__ == "__main__":
    sys.exit(main())
