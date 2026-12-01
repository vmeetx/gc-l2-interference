#!/usr/bin/env python3
# EXPLORATORY (2026-11-29): device-side gap between consecutive hp reps inside a block.
# gap_per_rep_us = ((t_hp_stop_ns - t_hp_start_ns)/1e3 - sum(per-launch event us)) / n_launch, per block, from
# results.csv (t_hp_*_ns: %globaltimer k_stamp before the first and after the last launch) and launches.csv
# (per-launch cudaEvent ms). Also the gap between blocks (next block's t_hp_start - this block's t_hp_stop).
# Usage: rep_gap.py BATCH_DIR [cell_substring]
import csv, os, sys, statistics as st, collections
b = sys.argv[1]; sub = sys.argv[2] if len(sys.argv) > 2 else ""
per = collections.defaultdict(list); between = collections.defaultdict(list); rep = collections.defaultdict(list)
for d in sorted(os.listdir(b)):
    p = os.path.join(b, d)
    if not os.path.isdir(p) or sub not in d or not os.path.isfile(os.path.join(p, "results.csv")):
        continue
    cell = d.split("_", 1)[1].rsplit("_c", 1)[0]
    L = collections.defaultdict(float)
    if os.path.isfile(os.path.join(p, "launches.csv")):
        for r in csv.DictReader(open(os.path.join(p, "launches.csv"))):
            try: L[(r["block"], r["phase"])] += float(r.get("ms") or r.get("hp_ms") or list(r.values())[3])
            except Exception: pass
    prev = None
    for r in csv.DictReader(open(os.path.join(p, "results.csv"))):
        try:
            t0, t1, n = int(r["t_hp_start_ns"]), int(r["t_hp_stop_ns"]), int(r["n_launch"])
        except Exception:
            continue
        s = L.get((r["block"], r["phase"]))
        if s:
            per[(cell, r["phase"])].append(((t1 - t0) / 1e3 - s * 1e3) / n)
            rep[(cell, r["phase"])].append(s * 1e3 / n)
        if prev is not None:
            between[cell].append((t0 - prev) / 1e3)
        prev = t1
for k in sorted(per):
    v = per[k]
    print(f"{k[0]:<14} {k[1]:<4} blocks={len(v):<4} rep_us_med={st.median(rep[k]):8.1f} gap_per_rep_us med={st.median(v):6.2f} "
          f"p10={sorted(v)[len(v)//10]:6.2f} p90={sorted(v)[(9*len(v))//10]:6.2f}")
for c in sorted(between):
    v = between[c]
    print(f"{c:<14} between-block gap_us med={st.median(v):9.1f} p90={sorted(v)[(9*len(v))//10]:9.1f} n={len(v)}")
