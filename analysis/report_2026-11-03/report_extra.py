#!/usr/bin/env python3
"""report_extra.py -- 3 Nov 2026 follow-ups to report_data.py (CPU only, read-only, stdlib only).
Imports report_data.py's loader and definitions unchanged, then prints:
  X1 latency distribution of the 2.5 MiB slow set (900-5000) per GPU/arm, and of all hops >= 900 there;
  X2 warm_delta per run and its cross-tab with giant-stall labels (d/h) per GPU; s-arm warm_delta clusters;
  X3 B/0 W50 and miss@20 with the two gate_w runs removed from the d arm;
  X4 slow-excluded W50 with the slow set defined as lat >= 900 with no upper bound (an_w50.py's slowset);
  X5 adjacent-V slopes of the median W50 (A/1).
Usage: python report_extra.py <archive> [...]
"""
import statistics as S, sys
from collections import Counter, defaultdict
import report_data as R

def main():
    runs, hashes = R.load(sys.argv[1:])
    gid = lambda r: ("B" if r["src"].startswith("g02") else "A") + "/%s" % r["gpu"]
    use = [r for r in runs if "CONTAM" not in r["label"] and r["rc"] == 0 and r["arm"] != "base"]
    print("X1 2.5 MiB slow set (900-5000): latency quantiles p10/p50/p90 pooled over runs; count >=3000")
    for g in sorted({(gid(r), r["arm"]) for r in use if r["V"] == 20.0}):
        rs = [r for r in use if (gid(r), r["arm"]) == g and r["V"] == 20.0]
        lat = []
        for r in rs:
            lv = r["_lv"]["2.50"]
            lat += [lv[h] for h in r["slow25"]]
        if lat:
            print("  %-5s %-3s n_runs=%d n_hops=%d p10 %.0f p50 %.0f p90 %.0f  frac>=3000 %.3f" % (g[0], g[1], len(rs), len(lat), R.pct(lat, .1), R.pct(lat, .5), R.pct(lat, .9), sum(c >= 3000 for c in lat) / len(lat)))
        else:
            print("  %-5s %-3s n_runs=%d no slow hops at 2.5 MiB" % (g[0], g[1], len(rs)))
    print("\nX2 warm_delta per run (cyc), by GPU/arm, V=20")
    for g in sorted({(gid(r), r["arm"]) for r in use if r["V"] == 20.0}):
        rs = [r for r in use if (gid(r), r["arm"]) == g and r["V"] == 20.0]
        print("  %-5s %-3s %s" % (g[0], g[1], dict(sorted(Counter(int(r["wd"]) for r in rs if r["wd"] is not None).items()))))
    for gpu in ("A/5", "B/0"):
        rs = [r for r in use if gid(r) == gpu and r["arm"][0] in "dh" and r["wd"] is not None]
        cut = 395 if gpu == "B/0" else 406
        tab = Counter((r["arm"][1], "hi" if r["wd"] >= cut else "lo") for r in rs)
        a, b, c, d = tab[("G", "hi")], tab[("G", "lo")], tab[("n", "hi")], tab[("n", "lo")]
        print("  %s d+h arms, state cut %d: G&hi %d G&lo %d n&hi %d n&lo %d  Fisher p=%.3g" % (gpu, cut, a, b, c, d, R.fisher(a, b, c, d)))
    print("\nX3 B/0 d arm without gate_w runs")
    for arm in ("dn", "dG"):
        rs = [r for r in use if gid(r) == "B/0" and r["arm"] == arm]
        no_gate = [r for r in rs if not r["name"].startswith("gate_w")]
        print("  %s: all n=%d miss@20 med %.3f | without gate_w n=%d miss@20 med %.3f, W50 %s | gate_w names %s" % (
            arm, len(rs), S.median([r["m20"] for r in rs]), len(no_gate), S.median([r["m20"] for r in no_gate]),
            R.summ([r["w50"][540] for r in no_gate]), [r["name"] for r in rs if r["name"].startswith("gate_w")]))
    print("\nX4 slow-excluded W50, slow set = lat >= 900 at 2.5 MiB (no upper bound), V=20, s arm")
    for gpu in ("A/1", "A/5", "B/0"):
        rs = [r for r in use if gid(r) == gpu and r["arm"] == "s" and r["V"] == 20.0]
        v = []
        for r in rs:
            lv = r["_lv"]; sl = {h for h, c in lv.get("2.50", {}).items() if h and c >= 900}
            v.append(R.w50(lv, R.HIT, lambda h, sl=sl: h not in sl))
        print("  %s %s" % (gpu, R.summ(v)))
    print("\nX5 adjacent-V slopes of the median raw W50 (A/1, s)")
    by = defaultdict(list)
    for r in use:
        if r["src"].startswith("g01v"): by[r["V"]].append(r["w50"][540])
    vs = sorted(by)
    for a, b in zip(vs, vs[1:]):
        print("  V %g->%g: %.3f" % (a, b, (S.median(by[b]) - S.median(by[a])) / (b - a)))

if __name__ == "__main__":
    # report_data.run_record discards the per-hop levels; keep them for these follow-ups.
    _orig = R.run_record
    def keep(src, rdir, files):
        r = _orig(src, rdir, files)
        ec = files.get("out/evict_curve.csv") or files.get("evict_curve.csv")
        r["_lv"] = R.parse_curve(ec) if ec else {}
        return r
    R.run_record = keep
    main()
