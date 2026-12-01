#!/usr/bin/env python3
"""phaseB_r1.py -- R1: independent re-derivation vs the locked scorer.

Pass band (section 6, R1): abs delta <= 0.02 MiB on every run. A failure halts analysis.

phaseB.py derives W50 from the pre-registered definition without consulting report_data.py.
This script imports report_data.py (locked hash 5dc20e5a7c4554e4), feeds its own w50() the same
per-run data, and compares. Kept separate so phaseB.py stays an independent derivation.

Run: python -I analysis/w1_phaseB/phaseB_r1.py [DATA_ROOT]
Writes phaseB_r1.csv. Console: summary only.
"""
import csv, importlib.util, os, sys
from collections import defaultdict

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"<HOME>\Downloads\w1_gpu02_final"
OUT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(OUT))
RD = os.path.join(REPO, "analysis", "report_2026-11-03", "report_data.py")

import hashlib
h = hashlib.sha256(open(RD, "rb").read()).hexdigest()[:16]
assert h == "5dc20e5a7c4554e4", "report_data.py hash %s != locked 5dc20e5a7c4554e4" % h

spec = importlib.util.spec_from_file_location("report_data", RD)
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)          # safe: all top-level work is under __main__

def lv_of(d):
    """{level_key: {hop: lat}} in report_data.py's convention: level = last number in the label,
    floor kept under its own key."""
    lv = defaultdict(dict)
    with open(os.path.join(d, "out", "evict_curve.csv"), newline="") as f:
        rdr = csv.reader(l for l in f if not l.startswith("#"))
        hdr = next(rdr)
        iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw")
        for r in rdr:
            lab = r[iL]
            key = "floor" if lab == "floor" else lab.rsplit("_", 1)[-1]
            lv[key][int(r[iH])] = int(r[iC])
    return lv

mine = {r["run"]: r for r in csv.DictReader(open(os.path.join(OUT, "phaseB_w50.csv")))}
pha = {r["run"]: r for r in csv.DictReader(open(os.path.join(REPO, "analysis", "w1_phaseA", "phaseA_runs.csv")))}

rows, worst, nfail = [], 0.0, 0
for name, m in mine.items():
    lv = lv_of(pha[name]["local_dir"])
    theirs = rd.w50(lv)
    ours = float(m["w50"]) if m["w50"] else None
    if ours is None or theirs is None:
        d = None
        ok = (ours is None) == (theirs is None)
    else:
        d = ours - theirs
        ok = abs(d) <= 0.02
        worst = max(worst, abs(d))
    if not ok:
        nfail += 1
    rows.append(dict(run=name, status=m["status"], mine=ours, report_data=theirs,
                     delta=d, within_0p02=int(ok)))

with open(os.path.join(OUT, "phaseB_r1.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run", "status", "mine", "report_data", "delta", "within_0p02"])
    w.writeheader()
    for r in sorted(rows, key=lambda x: x["run"]):
        w.writerow(r)

print("R1 independent re-derivation vs report_data.py (%s)" % h)
print("  runs compared: %d | both defined: %d | max |delta|: %.6g MiB | pass band 0.02"
      % (len(rows), sum(1 for r in rows if r["delta"] is not None), worst))
print("  runs outside the band: %d" % nfail)
if nfail:
    for r in rows:
        if not r["within_0p02"]:
            print("   ! %s mine=%s report_data=%s delta=%s" % (r["run"], r["mine"], r["report_data"], r["delta"]))
print("  R1 ->", "PASS" if nfail == 0 else "FAIL (analysis halts per section 6)")
print("wrote phaseB_r1.csv")
