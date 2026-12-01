#!/usr/bin/env python3
"""analyze_round8.py -- round 8 section 4 pre-registered readouts (B2, B3, head-start check).
Written before any batch_round8.sh data exists, per the task's own instruction. Read-only,
numpy only.

Reads <batch_root>/{d1..d4,h1..h4,s1..s4}/out/{points.tsv,evict_curve.csv}, as produced by
batch_round8.sh. Each process's own regime is determined at analysis time using the fixed-hop
rule (evict@100 MiB, lat_cyc_raw > 540, A if >= 0.5), same as analyze_smoke.py and timealign.py
-- there is no external regime label for these runs, so this script derives it itself.

B2 (h arm, --victim-hops 16384): using the t_wall re-binning method (same as timealign.py),
  check whether B-regime h-processes reach A-regime-like eviction within 0.10, at the longest
  t_wall bin both groups populate.
B3 (s arm, --stop-flag-device): PASS if all 4 s-processes show 0 giant stalls (lat_cyc_raw >
  5000) AND fixed-hop evict@100 MiB < 0.5 in all 4. If stalls appear in any s-process, PCIe
  contention through the stop flag (one of F18's candidate causes) is dead -- stated plainly
  either way.
Head-start check: per S11.4b coarse point, flag launches where start_offset_ns > 50000 (ns) --
stressor started more than 50 us before the victim -- and report eviction in the hop range
whose cumulative t_wall falls under 200 us, against the rest of that same point's hops.

Run:  python analyze_round8.py <batch_root>
"""
import glob
import os
import sys

import numpy as np

EVICT_THR = 540.0
STALL_THR = 5000.0
HEADSTART_NS = 50_000.0
EARLY_WINDOW_US = 200.0


def load_evict_curve(path):
    """Return dict (label, mb) -> np.array of (hop, lat_raw, clock_raw) rows, sorted by hop."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if parts[0] == "label":
                continue
            lab, mb, hop, raw, clk, _adj = parts
            key = ("floor" if lab == "floor" else "coarse", round(float(mb), 2))
            out.setdefault(key, []).append((int(hop), float(raw), float(clk)))
    for k in out:
        out[k] = sorted(out[k], key=lambda r: r[0])
    return out


def load_points_tsv(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            vals = line.rstrip("\n").split("\t")
            rows.append(dict(zip(header, vals)))
    return rows


def regime_of(curve, ref_mb=100.00):
    key = ("coarse", ref_mb)
    if key not in curve or len(curve[key]) <= 1:
        return None, None
    rows = curve[key][1:]  # skip hop 0
    raw = np.array([r[1] for r in rows])
    frac = float(np.mean(raw > EVICT_THR))
    return ("A" if frac >= 0.5 else "B"), frac


def t_wall_bin_eviction(rows, bins_us):
    raw = np.array([r[1] for r in rows])
    clk = np.array([r[2] for r in rows])
    t_us = np.cumsum(raw / clk) * 1e6
    stall = raw > STALL_THR
    evict = (raw > EVICT_THR) & (~stall)
    out = []
    for lo, hi in bins_us:
        sel = (t_us >= lo) & (t_us < hi) & (~stall)
        n = int(sel.sum())
        out.append((float(evict[sel].mean()) if n >= 30 else float("nan"), n))
    return out


def b2_h_arm(batch_root):
    print("=== B2 (h arm, --victim-hops 16384): eviction vs t_wall, B reaches A within 0.10? ===")
    bins = [(0, 200), (200, 400), (400, 600), (600, 800), (800, 1000),
            (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
    groups = {"A": [], "B": []}
    for i in range(1, 5):
        d = os.path.join(batch_root, f"h{i}", "out")
        curve = load_evict_curve(os.path.join(d, "evict_curve.csv"))
        regime, frac = regime_of(curve)
        if regime is None:
            print(f"  h{i}: no data (coarse_100.00 missing) -- skipped")
            continue
        rows = curve[("coarse", 100.00)][1:]
        binned = t_wall_bin_eviction(rows, bins)
        groups[regime].append(binned)
        print(f"  h{i}: regime={regime} (fixed-hop evict@100={frac:.3f})")

    if not groups["A"] or not groups["B"]:
        print("  Cannot run the B2 comparison: need at least one A and one B h-process. "
              f"Got A={len(groups['A'])} B={len(groups['B'])}.")
        return

    for bi, (lo, hi) in enumerate(bins):
        a_vals = [g[bi][0] for g in groups["A"] if not np.isnan(g[bi][0])]
        b_vals = [g[bi][0] for g in groups["B"] if not np.isnan(g[bi][0])]
        if not a_vals or not b_vals:
            print(f"  [{lo},{hi}) us: unpopulated on one side, not counted")
            continue
        diff = abs(np.mean(a_vals) - np.mean(b_vals))
        verdict = "PASS (B reaches A within 0.10)" if diff <= 0.10 else "FAIL"
        print(f"  [{lo:5d},{hi:5d}) us: A={np.mean(a_vals):.3f}  B={np.mean(b_vals):.3f}  "
              f"diff={diff:.3f}  {verdict}")


def b3_s_arm(batch_root):
    print("\n=== B3 (s arm, --stop-flag-device): PCIe-contention-via-stop-flag test ===")
    any_stalls = False
    for i in range(1, 5):
        d = os.path.join(batch_root, f"s{i}", "out")
        curve = load_evict_curve(os.path.join(d, "evict_curve.csv"))
        regime, frac = regime_of(curve)
        if regime is None:
            print(f"  s{i}: no data -- skipped")
            continue
        rows = curve[("coarse", 100.00)][1:]
        raw = np.array([r[1] for r in rows])
        stalls = int(np.sum(raw > STALL_THR))
        any_stalls = any_stalls or stalls > 0
        print(f"  s{i}: stalls={stalls}  evict@100={frac:.3f}  "
              f"{'PASS' if stalls == 0 and frac < 0.5 else 'FAIL'}")
    if any_stalls:
        print("  >= 1 s-process showed stalls: PCIe contention through the stop flag is DEAD "
              "as an explanation (per the task's own pre-registered reading).")
    else:
        print("  0 stalls in all s-processes: consistent with the stop-flag poll path, but "
              "does not by itself prove it IS the cause -- only that this arm didn't show the "
              "stall signature.")


def headstart_check(batch_root):
    print("\n=== Head-start check: start_offset_ns > 50000 ns, eviction in first 200us vs rest ===")
    for prefix in ("d", "h", "s"):
        for i in range(1, 5):
            d = os.path.join(batch_root, f"{prefix}{i}", "out")
            points = load_points_tsv(os.path.join(d, "points.tsv"))
            curve = load_evict_curve(os.path.join(d, "evict_curve.csv"))
            for row in points:
                if row.get("label") != "coarse":
                    continue
                try:
                    offset_ns = float(row["start_offset_ns"])
                except (KeyError, ValueError):
                    continue
                if offset_ns <= HEADSTART_NS:
                    continue
                mb = round(float(row["stressor_mb"]), 2)
                key = ("coarse", mb)
                if key not in curve or len(curve[key]) <= 1:
                    continue
                rows = curve[key][1:]
                raw = np.array([r[1] for r in rows])
                clk = np.array([r[2] for r in rows])
                t_us = np.cumsum(raw / clk) * 1e6
                stall = raw > STALL_THR
                evict = (raw > EVICT_THR) & (~stall)
                early = t_us < EARLY_WINDOW_US
                early_frac = float(evict[early & ~stall].mean()) if (early & ~stall).sum() >= 30 else float("nan")
                rest_frac = float(evict[~early & ~stall].mean()) if (~early & ~stall).sum() >= 30 else float("nan")
                print(f"  {prefix}{i} @ {mb:.2f} MiB: start_offset_ns={offset_ns:.0f} "
                      f"(> {HEADSTART_NS:.0f})  early(<200us) evict={early_frac:.3f}  "
                      f"rest evict={rest_frac:.3f}")


def main():
    if len(sys.argv) < 2:
        print("usage: analyze_round8.py <batch_root>")
        return 1
    batch_root = sys.argv[1]
    if not os.path.isdir(batch_root):
        print(f"BLOCKED: {batch_root} does not exist -- this script has not been run against "
              f"real data (batch_round8.sh has not executed on the cluster).")
        return 0
    b2_h_arm(batch_root)
    b3_s_arm(batch_root)
    headstart_check(batch_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
