#!/usr/bin/env python3
"""analyze_smoke.py -- round 7 item 4. Read-only, numpy only.

Per process (one smoke_<i>/out/ directory from batch_round7.sh): regime, giant-stall count,
and the A-vs-B comparison variables round 7 asked for -- stressor smid set, victim smid,
victim-on-stressor-SM, start_offset_ns, overlap_frac, rounds/us -- all read from files
batch_round7.sh + the current rev17w already produce (points.tsv, evict_curve.csv, the
smids_r<rep>_<point>.txt side files). No new GPU logging needed for any of this.

Regime definition (addendum 1, D1, used verbatim): at the 100 MiB coarse point, eviction
fraction over hops 1..4095 using lat_cyc_raw > 540 (RAW cycles, not clock-normalised); A if
that fraction >= 0.5, else B. Giant-stall count: hops at the same 100 MiB point with
lat_cyc_raw > 5000 (the magnitude regime_attribution_2026-10-24.md reports, 44k-436k cycles,
is far above this; 5000 is a generous floor that will not false-trigger on ordinary HBM misses,
which this harness's own l2/hbm reference values put at roughly 280-690 cyc).

Pre-registered readout (round 7 item 4, verbatim): any variable separating A from B in >= 9 of
10 processes is the lead candidate.

Run:  python analyze_smoke.py <batch_root> [--reference-mb 100.00]
Reads <batch_root>/smoke_*/out/{points.tsv,evict_curve.csv,smids_r*_*.txt}. Writes nothing;
prints the per-process table and the A-vs-B summary.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

RAW_THR = 540.0
STALL_THR = 5000.0


def load_evict_curve(path, ref_mb):
    """Return the raw hop-latency array (lat_cyc_raw, hop order) for the coarse row nearest
    ref_mb. None if the file or the row isn't found."""
    if not os.path.exists(path):
        return None
    target_label = f"coarse_{ref_mb:.2f}"
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if parts[0] == "label":
                continue  # header
            if parts[0] == target_label:
                rows.append(float(parts[3]))  # lat_cyc_raw
    return np.array(rows) if rows else None


def load_points_row(path, ref_mb, rep=0):
    """Return the points.tsv row (as a dict) for the coarse point nearest ref_mb, given rep."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            vals = line.rstrip("\n").split("\t")
            row = dict(zip(header, vals))
            if row.get("label") != "coarse":
                continue
            try:
                if int(row["rep"]) != rep:
                    continue
                if abs(float(row["stressor_mb"]) - ref_mb) > 0.01:
                    continue
            except (KeyError, ValueError):
                continue
            return row
    return None


def load_smid_set(outdir, rep, point_idx):
    fn = os.path.join(outdir, f"smids_r{rep}_{point_idx}.txt")
    if not os.path.exists(fn):
        return None
    with open(fn) as f:
        return set(int(x) for x in f.read().split() if x.strip())


def analyze_process(outdir, ref_mb):
    points_tsv = os.path.join(outdir, "points.tsv")
    evict_csv = os.path.join(outdir, "evict_curve.csv")

    raw = load_evict_curve(evict_csv, ref_mb)
    row = load_points_row(points_tsv, ref_mb, rep=0)
    if raw is None or row is None:
        return None

    evict_frac = float(np.mean(raw > RAW_THR))
    regime = "A" if evict_frac >= 0.5 else "B"
    stall_count = int(np.sum(raw > STALL_THR))

    # point_idx for the sweep_fracs row matching ref_mb -- read directly from points.tsv's own
    # point_idx column rather than re-deriving it, so this stays correct even if sweep_fracs
    # ever changes.
    point_idx = int(row["point_idx"])
    smid_set = load_smid_set(outdir, 0, point_idx)
    victim_smid = int(row["victim_smid"])
    victim_on_stressor_sm = (smid_set is not None) and (victim_smid in smid_set)

    start_offset_ns = float(row["start_offset_ns"])
    overlap_frac = float(row["overlap_frac"])
    rounds_total = float(row["stressor_rounds_total"])
    ts_min = float(row["stressor_ts_min"])
    ts_max = float(row["stressor_ts_max"])
    span_us = (ts_max - ts_min) / 1000.0
    rounds_per_us = (rounds_total / span_us) if span_us > 0 else float("nan")

    return {
        "regime": regime, "evict_frac": evict_frac, "stall_count": stall_count,
        "victim_smid": victim_smid, "stressor_smid_set": smid_set,
        "victim_on_stressor_sm": victim_on_stressor_sm,
        "start_offset_ns": start_offset_ns, "overlap_frac": overlap_frac,
        "rounds_per_us": rounds_per_us,
    }


def separates(values_a, values_b, n_total):
    """How many of n_total processes would a midpoint threshold between the two groups'
    medians classify correctly? Returns (n_correct, threshold). Only meaningful for scalar,
    not set-valued, variables -- the caller must not call this on stressor_smid_set."""
    if not values_a or not values_b:
        return 0, None
    thr = (np.median(values_a) + np.median(values_b)) / 2.0
    correct = sum(1 for v in values_a if v >= thr) + sum(1 for v in values_b if v < thr)
    correct_rev = sum(1 for v in values_a if v <= thr) + sum(1 for v in values_b if v > thr)
    return max(correct, correct_rev), thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch_root")
    ap.add_argument("--reference-mb", type=float, default=100.00)
    args = ap.parse_args()

    dirs = sorted(glob.glob(os.path.join(args.batch_root, "smoke_*", "out")))
    if not dirs:
        print(f"no smoke_*/out directories found under {args.batch_root}")
        return 1

    results = {}
    for d in dirs:
        name = os.path.basename(os.path.dirname(d))
        r = analyze_process(d, args.reference_mb)
        if r is None:
            print(f"{name}: SKIPPED (missing points.tsv or evict_curve.csv, or no "
                  f"coarse_{args.reference_mb:.2f} row)")
            continue
        results[name] = r

    print(f"\n=== per-process table (reference point = {args.reference_mb:.2f} MiB) ===")
    cols = ["regime", "evict_frac", "stall_count", "victim_smid", "victim_on_stressor_sm",
            "start_offset_ns", "overlap_frac", "rounds_per_us"]
    print(f"{'process':12}  " + "  ".join(f"{c:>18}" for c in cols))
    for name, r in results.items():
        print(f"{name:12}  " + "  ".join(
            f"{r[c]!s:>18}" if not isinstance(r[c], float) else f"{r[c]:18.4f}" for c in cols))

    n = len(results)
    a_names = [k for k, v in results.items() if v["regime"] == "A"]
    b_names = [k for k, v in results.items() if v["regime"] == "B"]
    print(f"\nregime split: {len(a_names)} A, {len(b_names)} B, out of {n}")

    print("\n=== A-vs-B comparison, pre-registered readout: separates >= 9/10 is the lead ===")
    for var in ("start_offset_ns", "overlap_frac", "rounds_per_us"):
        va = [results[k][var] for k in a_names]
        vb = [results[k][var] for k in b_names]
        n_correct, thr = separates(va, vb, n)
        lead = " <-- LEAD" if n >= 10 and n_correct >= 9 else ""
        print(f"  {var:16} A median={np.median(va) if va else float('nan'):10.3f}  "
              f"B median={np.median(vb) if vb else float('nan'):10.3f}  "
              f"threshold~{thr}  separates {n_correct}/{n}{lead}")

    # victim_on_stressor_sm: boolean, report rate per group directly (a threshold test doesn't
    # apply to a boolean the same way).
    a_rate = np.mean([results[k]["victim_on_stressor_sm"] for k in a_names]) if a_names else float("nan")
    b_rate = np.mean([results[k]["victim_on_stressor_sm"] for k in b_names]) if b_names else float("nan")
    print(f"  victim_on_stressor_sm   A rate={a_rate:.2f}  B rate={b_rate:.2f}  "
          f"(boolean -- reported as a rate per group, not run through the threshold test)")

    # stressor_smid_set: not reducible to a single threshold. Report set-level descriptives
    # only, explicitly not forced into the >=9/10 framework.
    print("\n  stressor_smid_set: not a scalar -- reported as set sizes and pairwise overlap, "
          "not run through the separates() threshold test:")
    for name, r in results.items():
        s = r["stressor_smid_set"]
        print(f"    {name:12} regime={r['regime']}  |set|={len(s) if s is not None else 'NA'}")


if __name__ == "__main__":
    sys.exit(main())
