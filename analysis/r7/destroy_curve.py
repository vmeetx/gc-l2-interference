#!/usr/bin/env python3
"""destroy_curve.py -- how fast a real aggressor evicts the resident victim (r7.3 real path). CPU only, stdlib only.

Usage: python destroy_curve.py RUNDIR [RUNDIR ...] [--bin-us 25] [--none-dir NONE_RUNDIR]
Each RUNDIR holds out/evict_curve.csv, out/points.tsv, out/stressor_launches.tsv and out/dose.tsv (r7.3).

Per run and point:
  hop time (ns since victim_gt_first) = cumulative lat_cyc / f_sm + hop_index x overhead,
    f_sm = sweep_hz of that point (points.tsv: the SM clock read at the point);
    overhead = per-hop time outside the clk_dep pair, (window - sum(lat) / f_sm) / hops, taken from
      a --stressor-kind none run (--none-dir; median over its points: no aggressor at all) when given,
      otherwise from each run's own floor point (1 MiB aggressor, the least-stressed point of a sweep).
      The source used is printed. dose.tsv's eff_clock_MHz (sum lat / window) is printed as a check,
      not used: as a clock it would absorb the overhead.
  time since the first aggressor launch start = victim_gt_first + hop time - min(gt_begin_ns) of that point.
  evicted fraction per time bin: miss = lat > 540, hops > 0, stalls (> 5000) dropped; overall and by home
    (N 540-680 / F 680-900 cyc at 100 MiB in the same run, as in report_data.py).
  t50: linear interpolation of the first upward 0.5 crossing over bin centres (none if never crossed).
Runs are excluded if any point has residency_ok != 1 or the run's minimum coverage is < 0.9 (dose.tsv).
"""
import hashlib, os, re, statistics as S, sys
from collections import defaultdict

HIT, STALL = 540, 5000
home = lambda c: "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)

def rows(path, sep="\t"):
    with open(path) as f:
        lines = [l.rstrip("\n").split(sep) for l in f if l.strip() and not l.startswith("#")]
    return [dict(zip(lines[0], r)) for r in lines[1:]]

def curve(d):
    lv = defaultdict(dict)   # mb (4 dp string) -> {hop: lat}
    for r in rows(os.path.join(d, "out", "evict_curve.csv"), ","):
        lv["%.4f" % float(r["stressor_mb"])][int(r["hop"])] = int(r["lat_cyc_raw"])
    return lv

def t50(centres, fracs):
    """First upward 0.5 crossing; a negative value -x means already >= 0.5 in the first bin (centre x)."""
    pts = [(x, y) for x, y in zip(centres, fracs) if y is not None]
    if pts and pts[0][1] >= .5: return -pts[0][0]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
    return None

def overhead(d, floor_only):
    """Per-hop overhead (ns): (window - sum(lat)/f) / hops, median over the run's points (floor_only: floor point)."""
    lv = curve(d); v = []
    for p in rows(os.path.join(d, "out", "points.tsv")):
        if floor_only and p["label"] != "floor": continue
        hops = lv.get("%.4f" % float(p["stressor_mb"]), {}); f = float(p["sweep_hz"])
        if hops and f > 0:
            win = int(p["victim_gt_last"]) - int(p["victim_gt_first"])
            v.append(max(0.0, (win - sum(hops.values()) / f * 1e9) / len(hops)))
    return (S.median(v), len(v)) if v else (0.0, 0)

def run(d, bin_ns, ov_given=None):
    lv = curve(d)
    pts = {("%.4f" % float(r["stressor_mb"])): r for r in rows(os.path.join(d, "out", "points.tsv"))}
    launches = defaultdict(list)
    for r in rows(os.path.join(d, "out", "stressor_launches.tsv")):
        if int(r["gt_begin_ns"]): launches["%.4f" % float(r["stressor_mb"])].append(int(r["gt_begin_ns"]))
    dose = {("%.4f" % float(r["level"])): r for r in rows(os.path.join(d, "out", "dose.tsv"))}
    resid_bad = [k for k, r in dose.items() if r.get("residency_ok") != "1"]
    covs = [float(r["coverage"]) for r in dose.values() if float(r.get("coverage", -1)) >= 0]
    cov_min = min(covs) if covs else -1.0
    kind = next(iter(dose.values()))["kind"] if dose else "?"
    hm = {h: home(c) for h, c in lv.get("100.0000", {}).items() if h and home(c)}
    ov = ov_given if ov_given is not None else overhead(d, floor_only=True)[0]
    out = []
    for k, p in sorted(pts.items(), key=lambda kv: float(kv[0])):
        hops = lv.get(k); f = float(p["sweep_hz"])
        if not hops or f <= 0 or not launches.get(k): continue
        t0 = min(launches[k]); vf = int(p["victim_gt_first"])
        bins = defaultdict(lambda: {"all": [0, 0], "N": [0, 0], "F": [0, 0]})
        cum = 0.0
        for h in sorted(hops):
            t = vf + cum / f * 1e9 + h * ov - t0   # start of hop h, ns since the first aggressor launch
            c = hops[h]; cum += c
            if h == 0 or c > STALL: continue
            b = bins[int(t // bin_ns)]
            for key in ("all", hm.get(h)):
                if key: b[key][0] += c > HIT; b[key][1] += 1
        ks = sorted(bins); centres = [(b + .5) * bin_ns / 1000.0 for b in ks]
        fr = {g: [bins[b][g][0] / bins[b][g][1] if bins[b][g][1] else None for b in ks] for g in ("all", "N", "F")}
        out.append(dict(level=float(k), label=p["label"], lead_us=(vf - t0) / 1000.0, centres=centres, fr=fr,
                        t50={g: t50(centres, fr[g]) for g in fr}, eff=dose.get(k, {}).get("eff_clock_MHz", "-"),
                        f_mhz=f / 1e6))
    return dict(dir=d, kind=kind, cov_min=cov_min, resid_bad=resid_bad, ov_ns=ov, pts=out)

def main():
    me = os.path.abspath(__file__)
    print("destroy_curve.py sha256[:16] = %s" % hashlib.sha256(open(me, "rb").read()).hexdigest()[:16])
    args = sys.argv[1:]; bin_us = 25.0
    if "--bin-us" in args:
        i = args.index("--bin-us"); bin_us = float(args[i + 1]); del args[i:i + 2]
    none_dir = None
    if "--none-dir" in args:
        i = args.index("--none-dir"); none_dir = args[i + 1]; del args[i:i + 2]
    if not args: sys.exit(__doc__)
    if none_dir:
        ov_given, n = overhead(none_dir, floor_only=False)
        print("per-hop overhead source: --stressor-kind none run %s (median over %d points) = %.1f ns" % (none_dir, n, ov_given))
    else:
        ov_given = None
        print("per-hop overhead source: each run's own floor point (no --none-dir given; floor has a 1 MiB aggressor)")
    res = [run(d, bin_us * 1000.0, ov_given) for d in args]
    keep = [r for r in res if not r["resid_bad"] and r["cov_min"] >= 0.9]
    print("runs %d | excluded: residency FAIL %d, coverage_min < 0.9 %d | kept %d | bin %.0f us" % (
        len(res), sum(1 for r in res if r["resid_bad"]), sum(1 for r in res if not r["resid_bad"] and r["cov_min"] < 0.9),
        len(keep), bin_us))
    fmt = lambda v: "-" if v is None else ("<=%.1f" % -v if v < 0 else "%.1f" % v)
    agg = defaultdict(list)
    for r in res:
        tag = "KEEP" if r in keep else "EXCLUDED"
        print("\n%s %s kind=%s coverage_min=%.4f residency_fail_points=%d per-hop overhead=%.1f ns (%s)" % (
            tag, os.path.basename(r["dir"].rstrip("/")), r["kind"], r["cov_min"], len(r["resid_bad"]), r["ov_ns"],
            "none run" if none_dir else "floor"))
        print("  %-8s %-7s %8s %8s %8s %8s %9s %9s  curve (us:evicted, all)" % ("level", "label", "lead_us", "t50_all", "t50_N", "t50_F", "f_MHz", "eff_MHz"))
        for p in r["pts"]:
            cv = " ".join("%.0f:%.2f" % (c, y) for c, y in zip(p["centres"], p["fr"]["all"]) if y is not None)
            print("  %-8.2f %-7s %8.1f %8s %8s %8s %9.1f %9s  %s" % (p["level"], p["label"], p["lead_us"], fmt(p["t50"]["all"]),
                  fmt(p["t50"]["N"]), fmt(p["t50"]["F"]), p["f_mhz"], p["eff"], cv))
            if r in keep: agg[(r["kind"], p["level"])].append(p["t50"]["all"])
    print("\nmedian t50 (us since first aggressor launch) over kept runs, per kind and level"
          " (median over runs that crossed inside the window; 'early' = already >= 50%% in the first bin):")
    for (kind, lvl), v in sorted(agg.items()):
        vv = [x for x in v if x is not None and x >= 0]
        print("  %-11s %8.2f MiB  n=%d  crossed=%d  early=%d  never=%d  median %s" % (kind, lvl, len(v), len(vv),
              sum(1 for x in v if x is not None and x < 0), sum(1 for x in v if x is None), "%.1f" % S.median(vv) if vv else "-"))

if __name__ == "__main__":
    main()
