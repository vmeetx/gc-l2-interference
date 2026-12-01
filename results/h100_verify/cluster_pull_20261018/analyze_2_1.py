#!/usr/bin/env python3
"""analyze_2_1.py — [2.1] three-victim W_interference analysis. Pre-registered in prereg_2_1.md.

Usage: python3 analyze_2_1.py victim4.0mb.json victim14.1mb.json victim16.0mb.json
Writes analysis_2_1.json next to the first input.
Standard library only.
"""
import json
import math
import sys

T95_DF1 = 12.706  # two-sided 95% t critical value, df = 1


def load(path):
    d = json.load(open(path))
    if not d.get("complete"):
        sys.exit(f"{path}: complete != true; run did not finish")
    need = ["victim_mb_override", "w_interference_low_mb", "w_interference_high_mb", "l2_bytes"]
    missing = [k for k in need if k not in d]
    if missing:
        sys.exit(f"{path}: missing {missing}; S11.4b did not produce W. Exclude this run and report.")
    return d


def regress(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    resid = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    ssr = sum(r * r for r in resid)
    sst = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ssr / sst if sst > 0 else float("nan")
    se_slope = math.sqrt(ssr / (n - 2)) / math.sqrt(sxx) if n > 2 else float("nan")
    return slope, intercept, r2, se_slope


def main(paths):
    if len(paths) != 3:
        sys.exit("expected exactly 3 JSON files (V = 4.0, 14.1, 16.0)")

    pts = []
    for p in paths:
        d = load(p)
        V = d["victim_mb_override"]
        lo = d["w_interference_low_mb"]
        hi = d["w_interference_high_mb"]
        L2 = d["l2_bytes"] / 1048576.0
        mid = (lo + hi) / 2.0
        pts.append({
            "file": p, "V_MiB": V, "L2_MiB": L2,
            "W_low": lo, "W_high": hi, "W_mid": mid,
            "range": hi - lo, "margin": L2 - V - mid,
        })
    pts.sort(key=lambda r: r["V_MiB"])

    print(f"{'V':>6} {'W_low':>8} {'W_high':>8} {'W_mid':>8} {'range':>7} {'margin':>8}  file")
    for r in pts:
        print(f"{r['V_MiB']:6.2f} {r['W_low']:8.2f} {r['W_high']:8.2f} {r['W_mid']:8.2f} "
              f"{r['range']:7.2f} {r['margin']:8.2f}  {r['file']}")

    # H1: slope of W_mid on V
    xs = [r["V_MiB"] for r in pts]
    ys = [r["W_mid"] for r in pts]
    slope, intercept, r2, se = regress(xs, ys)
    ci = (slope - T95_DF1 * se, slope + T95_DF1 * se) if not math.isnan(se) else (float("nan"),) * 2
    h1_confirmed = abs(slope + 1.0) <= 0.05
    print(f"\nH1 slope = {slope:.4f}  intercept = {intercept:.3f} MiB  R^2 = {r2:.4f}")
    print(f"   SE(slope) = {se:.4f}   95% t-CI (df=1) = [{ci[0]:.3f}, {ci[1]:.3f}]")
    print(f"   pre-registered band |slope+1| <= 0.05 -> "
          f"{'CONFIRMED' if h1_confirmed else 'NOT CONFIRMED'}")
    print("   note: 3 points, 1 residual df. This test cannot falsify H1 strongly.")

    # H2: margin constant within the binary-search uncertainty band
    margins = [r["margin"] for r in pts]
    spread = max(margins) - min(margins)
    band = max(r["range"] for r in pts)
    h2_confirmed = spread <= band
    print(f"\nH2 margin spread = {spread:.2f} MiB   binary-search band (max range) = {band:.2f} MiB")
    print(f"   pre-registered rule spread <= band -> "
          f"{'CONFIRMED (margin constant within PLRU band)' if h2_confirmed else 'NOT CONFIRMED'}")
    if not h2_confirmed:
        print("   margin(V) shape reported in the table above. Mechanism hypotheses are untested:")
        print("   partition non-uniformity, access-pattern interaction, PLRU way-count effect.")

    # Step 5: uncertainty band vs V (descriptive)
    print("\nStep 5: binary-search band vs V (descriptive, no pre-registered threshold)")
    for r in pts:
        print(f"   V = {r['V_MiB']:6.2f} MiB  range = {r['range']:.2f} MiB")

    out = {
        "points": pts,
        "H1": {"slope": slope, "intercept": intercept, "r2": r2,
               "se_slope": se, "ci95_df1": list(ci), "confirmed": h1_confirmed},
        "H2": {"margin_spread": spread, "band": band, "confirmed": h2_confirmed},
    }
    out_path = "analysis_2_1.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
