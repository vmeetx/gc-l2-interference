#!/usr/bin/env python3
"""placement.py -- Phase A placement integrity (logged as a section 13 deviation; reason: integrity).

(a) victim_smid per level per run; flag any run whose coarse levels are not all SM 116.
(b) the floor's victim_smid vs the coarse levels'.
(c) L2 side of the SMs involved, from sm_side.tsv if the repo has one.
(d) stressor SMs from smids_r0_*.txt: 66 distinct at every level, never the victim's SM.

Computes no W50 and no eviction fraction. Run: python -I analysis/w1_phaseA/placement.py [DATA_ROOT]
Writes placement_runs.csv, placement_levels.csv. Console: summaries only.
"""
import csv, os, sys
from collections import Counter, defaultdict

ROOT = sys.argv[1] if len(sys.argv) > 1 else r"<HOME>\Downloads\w1_gpu02_final"
OUT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(OUT))
pha = {r["run"]: r for r in csv.DictReader(open(os.path.join(OUT, "phaseA_runs.csv")))}

# (c) sm_side.tsv
side = {}
for dp, _, fn in os.walk(REPO):
    if ".git" in dp:
        continue
    for f in fn:
        if f.startswith("sm_side"):
            side["path"] = os.path.join(dp, f)
if side:
    with open(side["path"]) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            side[int(r.get("smid", r.get("sm", -1)))] = r

runs, levels = [], []
for name, pr in sorted(pha.items(), key=lambda kv: (int(kv[1]["idx"]), int(kv[1]["retry"]))):
    d = pr["local_dir"]
    pts = list(csv.DictReader(open(os.path.join(d, "out", "points.tsv")), delimiter="\t"))
    floor_sm, coarse_sm, bad_d = None, [], []
    for p in pts:
        lab = p["label"]
        vs = int(p["victim_smid"])
        n_dist = int(p["n_distinct_stressor_sms"])
        sf = os.path.join(d, "out", p["stressor_smids_file"])
        smids = []
        if os.path.isfile(sf):
            txt = open(sf).read().replace(",", " ").split()
            smids = [int(x) for x in txt if x.lstrip("-").isdigit()]
        uniq = sorted(set(smids))
        levels.append(dict(run=name, arm=pr["arm"], status=pr["status"], label=lab,
                           stressor_mb=p["stressor_mb"], victim_smid=vs,
                           n_distinct_stressor_sms=n_dist, smids_distinct=len(uniq),
                           victim_in_stressor=int(vs in uniq)))
        if lab == "floor":
            floor_sm = vs
        else:
            coarse_sm.append(vs)
        if len(uniq) != 66:
            bad_d.append("%s:%d_distinct" % (lab, len(uniq)))
        if vs in uniq:
            bad_d.append("%s:victim_SM%d_in_stressor" % (lab, vs))
    cs = sorted(set(coarse_sm))
    runs.append(dict(run=name, arm=pr["arm"], status=pr["status"],
                     floor_smid=floor_sm, coarse_smids="|".join(map(str, cs)),
                     coarse_all_116=int(cs == [116]), floor_eq_coarse=int(floor_sm in cs),
                     stressor_issues="; ".join(bad_d)))

for fn, rows, cols in (("placement_runs.csv", runs,
                        ["run", "arm", "status", "floor_smid", "coarse_smids", "coarse_all_116",
                         "floor_eq_coarse", "stressor_issues"]),
                       ("placement_levels.csv", levels,
                        ["run", "arm", "status", "label", "stressor_mb", "victim_smid",
                         "n_distinct_stressor_sms", "smids_distinct", "victim_in_stressor"])):
    with open(os.path.join(OUT, fn), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow(r)

V = [r for r in runs if r["status"] == "VERIFIED"]
print("(a) coarse-level victim_smid")
print("    distinct coarse SM sets across VERIFIED runs:", dict(Counter(r["coarse_smids"] for r in V)))
bad = [r["run"] for r in V if not r["coarse_all_116"]]
print("    runs whose coarse levels are NOT all SM 116: %d %s" % (len(bad), bad[:10]))

print("(b) floor victim_smid vs coarse")
print("    distinct floor SMs across VERIFIED runs:", dict(Counter(r["floor_smid"] for r in V)))
print("    runs where floor SM == a coarse SM: %d of %d" % (sum(r["floor_eq_coarse"] for r in V), len(V)))

print("(c) sm_side.tsv:", side.get("path", "NOT IN REPO -> L2 side of SM 116 / 124 is NOT IN DATA"))

print("(d) stressor SMs")
nd = Counter(l["smids_distinct"] for l in levels if l["status"] == "VERIFIED")
print("    distinct-SM counts per level (VERIFIED):", dict(nd))
print("    levels where the victim's SM appears in the stressor set:",
      sum(l["victim_in_stressor"] for l in levels if l["status"] == "VERIFIED"))
iss = [r["run"] for r in V if r["stressor_issues"]]
print("    runs with any stressor-set issue: %d %s" % (len(iss), iss[:5]))
print("    n_distinct_stressor_sms column agrees with the files:",
      all(l["n_distinct_stressor_sms"] == l["smids_distinct"] for l in levels))
print("\nwrote placement_runs.csv, placement_levels.csv in", OUT)
