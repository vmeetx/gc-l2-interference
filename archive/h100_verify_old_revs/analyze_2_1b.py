#!/usr/bin/env python3
"""analyze_2_1b.py — section 11.4c pressure-sweep analysis.  Pre-registered in prereg_2_1b.md (FROZEN).

Usage:  python3 analyze_2_1b.py <cal_v4mb.json> <cal_v20mb.json>
Reads the per-level records the harness writes (press_<i>_* keys).  Fails loudly on any missing key:
a missing value is never defaulted.  Writes analysis_2_1b.json next to the working directory.
Standard library only.
"""
import json
import sys

# Registered values (prereg_2_1b.md).  Literals here are the frozen values, not tunables.
SLOPE_LO, SLOPE_HI = -1.0, -0.5     # slope band
R2_MIN = 0.85
N_MIN = 3
SECONDARY_TOL = 0.15                # |s4 - s20| / mean(|s4|, |s20|)


def die(msg):
    sys.exit("ABORT: " + msg)


def load(path):
    d = json.load(open(path))
    if d.get("complete") is not True:
        die(f"{path}: complete != true (run did not finish)")
    for k in ("victim_mb_override", "l2_bytes", "press_n", "press_V_mb", "press_L2_mb", "press_floor_mb"):
        if k not in d:
            die(f"{path}: missing key '{k}' (section 11.4c did not run; was --pressure-sweep set?)")
    return d


def levels(d, path):
    rows = []
    for i in range(int(d["press_n"])):
        for k in (f"press_{i}_mb", f"press_{i}_status", f"press_{i}_floor"):
            if k not in d:
                die(f"{path}: missing key '{k}'")
        row = {"i": i, "P": d[f"press_{i}_mb"], "status": d[f"press_{i}_status"],
               "floor": d[f"press_{i}_floor"], "null": d.get(f"press_{i}_null"),
               "W_mid": d.get(f"press_{i}_W_mid")}
        if row["status"] == "VALID" and row["W_mid"] is None:
            die(f"{path}: level {i} is VALID but has no press_{i}_W_mid")
        rows.append(row)
    return rows


def ols(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx > 0 else float("nan")
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return slope, intercept, r2


def regress(rows):
    valid = [r for r in rows if r["status"] == "VALID"]
    if len(valid) < N_MIN:
        return {"n": len(valid), "evaluable": False}
    xs = [r["P"] for r in valid]
    ys = [r["W_mid"] for r in valid]
    slope, intercept, r2 = ols(xs, ys)
    slope_ok = SLOPE_LO <= slope <= SLOPE_HI
    r2_ok = r2 > R2_MIN
    return {"n": len(valid), "evaluable": True, "slope": slope, "intercept": intercept, "r2": r2,
            "slope_ok": slope_ok, "r2_ok": r2_ok, "pass": slope_ok and r2_ok,
            "P_used": xs, "W_used": ys}


def onset(d, rows):
    """Censoring-onset test (prereg_2_1b).  Bracket = (last uncensored P below the first censored P,
    first censored P).  Must contain L2 - V - floor.  No censored level -> not evaluable, not a pass."""
    L2, V, fl = d["press_L2_mb"], d["press_V_mb"], d["press_floor_mb"]
    pred = L2 - V - fl
    cens = [r["P"] for r in rows if r["status"] == "CENSORED"]
    if not cens:
        return {"pred_mib": pred, "observed": "no onset observed", "pass": False}
    first_c = min(cens)
    unc_below = [r["P"] for r in rows if r["status"] != "CENSORED" and r["P"] < first_c]
    if not unc_below:
        return {"pred_mib": pred, "observed": f"first censored at {first_c} with no uncensored level below",
                "pass": False}
    last_u = max(unc_below)
    ok = last_u <= pred <= first_c
    return {"pred_mib": pred, "bracket_mib": [last_u, first_c], "pass": ok}


def main(paths):
    if len(paths) != 2:
        die("usage: analyze_2_1b.py <cal_v4mb.json> <cal_v20mb.json>")
    runs = []
    for p in paths:
        d = load(p)
        rows = levels(d, p)
        runs.append({"file": p, "V": d["victim_mb_override"], "d": d, "rows": rows})
    runs.sort(key=lambda r: r["V"])
    if [r["V"] for r in runs] != [4.0, 20.0]:
        die(f"victim sizes are {[r['V'] for r in runs]}; prereg_2_1b requires exactly 4 and 20 MiB")

    out = {"runs": []}
    for r in runs:
        d, rows = r["d"], r["rows"]
        print(f"\n=== V = {r['V']:.1f} MiB   ({r['file']})")
        print(f"    L2 = {d['press_L2_mb']:.2f} MiB   floor = {d['press_floor_mb']:.2f} MiB   "
              f"predicted censoring onset = {d['press_L2_mb'] - r['V'] - d['press_floor_mb']:.2f} MiB")
        print(f"    {'P_MiB':>6} {'status':>10} {'null':>7} {'W_mid':>8}  note")
        for row in rows:
            null = f"{row['null']:.3f}" if row["null"] is not None else "-"
            wmid = f"{row['W_mid']:.2f}" if row["W_mid"] is not None else "-"
            note = ""
            if row["status"] == "CENSORED":
                note = f"upper bound: W <= floor {row['floor']:.2f} (excluded from regression)"
            elif row["status"] == "S11.3_FAIL":
                note = "victim not warm-resident; excluded"
            elif row["status"] == "ABORTED":
                note = "null > 0.05 or bracket failed; excluded"
            print(f"    {row['P']:6.1f} {row['status']:>10} {null:>7} {wmid:>8}  {note}")
        reg = regress(rows)
        on = onset(d, rows)
        r["reg"], r["onset"] = reg, on
        if reg["evaluable"]:
            print(f"    regression (VALID only, n={reg['n']}): slope={reg['slope']:.3f} "
                  f"intercept={reg['intercept']:.2f} R2={reg['r2']:.3f}")
            print(f"      slope in [{SLOPE_LO},{SLOPE_HI}]: {'PASS' if reg['slope_ok'] else 'FAIL'}   "
                  f"R2 > {R2_MIN}: {'PASS' if reg['r2_ok'] else 'FAIL'}")
        else:
            print(f"    regression: NOT EVALUABLE (n={reg['n']} < {N_MIN})")
        if on.get("bracket_mib"):
            print(f"    censoring onset: bracket {on['bracket_mib']} contains predicted {on['pred_mib']:.2f}: "
                  f"{'PASS' if on['pass'] else 'FAIL'}")
        else:
            print(f"    censoring onset: {on['observed']} (predicted {on['pred_mib']:.2f}): NOT PASSED")
        out["runs"].append({"V_mib": r["V"], "regression": {k: v for k, v in reg.items() if k not in ("P_used", "W_used")},
                            "onset": on})

    s4 = runs[0]["reg"]
    s20 = runs[1]["reg"]
    secondary = None
    if s4["evaluable"] and s20["evaluable"]:
        mean_abs = (abs(s4["slope"]) + abs(s20["slope"])) / 2.0
        diff = abs(s4["slope"] - s20["slope"]) / mean_abs if mean_abs > 0 else float("inf")
        secondary = {"rel_diff": diff, "pass": diff < SECONDARY_TOL}
        print(f"\nSecondary (slope independence): |s4 - s20| / mean = {diff:.3f}   "
              f"{'PASS' if secondary['pass'] else 'FAIL'} (< {SECONDARY_TOL})")
    else:
        print("\nSecondary (slope independence): NOT EVALUABLE")

    overall = bool(s4["evaluable"] and s20["evaluable"] and s4["pass"] and s20["pass"]
                   and secondary is not None and secondary["pass"])
    print("\nPrereg pass criterion (both V pass slope+R2, and secondary passes): "
          + ("CONFIRMED" if overall else "NOT CONFIRMED"))
    print("Censoring-onset test is reported per V above; V=4 with no censored level is 'not passed' by rule.")
    out["secondary"] = secondary
    out["pass_criterion"] = overall
    with open("analysis_2_1b.json", "w") as f:
        json.dump(out, f, indent=2)
    print("wrote analysis_2_1b.json")


if __name__ == "__main__":
    main(sys.argv[1:])
