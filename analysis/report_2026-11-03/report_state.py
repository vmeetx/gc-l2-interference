#!/usr/bin/env python3
"""report_state.py -- 3 Nov 2026: per-process state with per-node cuts (CPU only, read-only, stdlib only).
Uses report_data.py's loader and definitions unchanged. The warm_delta cut is placed in the empty gap
observed in report_extra.py X2: node A 391-395 | 408-414 -> cut 401; node B 383 | 398-400 -> cut 391.
Prints, per GPU (V = 20 only): state x near_frac(>=0.95) 2x2 + Fisher; s-arm W50 / wall / solo / coex /
near_frac by state; s-arm W50 by near_frac state.
Usage: python report_state.py <archive> [...]
"""
import statistics as S, sys
import report_data as R

def main():
    runs, _ = R.load(sys.argv[1:])
    gid = lambda r: ("B" if r["src"].startswith("g02") else "A") + "/%s" % r["gpu"]
    use = [r for r in runs if "CONTAM" not in r["label"] and r["rc"] == 0 and r["arm"] != "base" and r["V"] == 20.0]
    cut = {"A": 401, "B": 391}
    med = lambda xs: "%.3f" % S.median(xs) if xs else "-"
    for gpu in ("A/1", "A/5", "B/0"):
        rs = [r for r in use if gid(r) == gpu and r["wd"] is not None and r["nf"] is not None]
        c = cut[gpu[0]]; hi = lambda r: r["wd"] >= c; uni = lambda r: r["nf"] >= 0.95
        a = sum(uni(r) and hi(r) for r in rs); b = sum(uni(r) and not hi(r) for r in rs)
        cc = sum(not uni(r) and hi(r) for r in rs); d = sum(not uni(r) and not hi(r) for r in rs)
        print("%s cut %d, all arms n=%d: [nf>=.95: hi %d lo %d] [nf<.95: hi %d lo %d] Fisher p=%.3g" % (gpu, c, len(rs), a, b, cc, d, R.fisher(a, b, cc, d)))
        s = [r for r in rs if r["arm"] == "s"]
        for nm, sel in (("hi", hi), ("lo", lambda r: not hi(r))):
            g = [r for r in s if sel(r)]
            print("   s %s n=%d W50 %s wall %s solo %s coex %s wd %s near_frac %s" % (nm, len(g), med([r["w50"][540] for r in g if r["w50"][540] is not None]),
                  med([r["wall"] for r in g]), med([r["solo"] for r in g]), med([r["coex"] for r in g]), med([r["wd"] for r in g]), med([r["nf"] for r in g])))
        for nm, sel in (("nf>=.95", uni), ("nf<.95", lambda r: not uni(r))):
            g = [r for r in s if sel(r)]
            print("   s %s n=%d W50 %s" % (nm, len(g), med([r["w50"][540] for r in g if r["w50"][540] is not None])))
        hs = [r["w50"][540] for r in s if hi(r) and r["w50"][540] is not None]; ls = [r["w50"][540] for r in s if not hi(r) and r["w50"][540] is not None]
        if len(hs) > 1 and len(ls) > 1:
            print("   s W50 hi-lo median difference %.3f MiB (hi range %.3f-%.3f, lo range %.3f-%.3f)" % (S.median(hs) - S.median(ls), min(hs), max(hs), min(ls), max(ls)))

if __name__ == "__main__":
    main()
