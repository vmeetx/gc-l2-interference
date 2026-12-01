mkdir -p ~/w50/an
cat > ~/w50/an/an_w50.py <<'EOF_AN'
#!/usr/bin/env python3
# an_w50.py: see the block header below. Usage: python3 -I an_w50.py ROOT [ROOT...] [--match REGEX] [--all] (default root ~/w50).
# Definitions shared by every an_*.py (hit <= 540 < miss, stall > 5000 dropped, giant > 20000, home N 540-680 / F 680-900, remote hit 440-540). Read-only: no script writes any file.
import glob, os, re, sys, math, random, statistics as S, collections as C
HIT, STALL, GIANT = 540, 5000, 20000          # cycles: hit <= 540 < miss; stall > 5000 dropped; giant > 20000
def args():
    roots, opt = [], {}
    a = sys.argv[1:]; i = 0
    while i < len(a):
        if a[i].startswith("--"):
            k = a[i][2:]
            if i + 1 < len(a) and not a[i + 1].startswith("--"): opt[k] = a[i + 1]; i += 2
            else: opt[k] = True; i += 1
        else: roots.append(a[i]); i += 1
    return roots, opt
def key(l):
    """stressor level from a label: the LAST number in it (g02deep convention: label.rsplit("_")[-1]); 'floor' -> None"""
    m = re.findall(r"\d+(?:\.\d+)?", l); return None if not m else "%.2f" % float(m[-1])
def name_info(name):
    m = re.match(r"g01v_V([\d.]+)_r(\d+)", name)
    if m: return "s", float(m.group(1)), int(m.group(2))
    m = re.match(r"g01_([sdh])_r(\d+)", name)
    if m: return m.group(1), 20.0, int(m.group(2))
    if name.startswith("gate_w"): a = "d"                       # gate_w = host-flag d runs
    elif re.match(r"[sdh]\d", name): a = name[0]
    else: return None, None, None                               # gate_b / b / anything else: not analysed
    n = re.search(r"(\d+)", name)
    return a, 20.0, int(n.group(1)) if n else 0
def load(f):
    hdr = None; lv = {}
    for line in open(f):
        if line[0] == "#": continue
        p = line.rstrip("\n").split(",")
        if hdr is None: hdr = p; iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw"); continue
        k = key(p[iL])
        if k: lv.setdefault(k, {})[int(p[iH])] = int(p[iC])
    return lv
def read(path):
    try: return open(path).read()
    except OSError: return ""
EXCLUDED, SKIPPED, ODDLV = [], [], set()
LEVELS = {"%.2f" % x for x in (2.49, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 37.5, 50, 75, 100)}
def report(rows):
    print("runs used:", len(rows), dict(sorted(C.Counter((r["arm"], r["V"]) for r in rows).items())))
    if EXCLUDED: print("excluded (CONTAMINATED/UNWATCHED):", " ".join(sorted(EXCLUDED)))
    if SKIPPED: print("skipped (not an s/d/h run):", " ".join(sorted(SKIPPED)))
    if ODDLV: print("WARNING unexpected level labels parsed:", sorted(ODDLV))
def runs(roots, opt):
    """Yield one dict per run dir containing out/evict_curve.csv. Excludes runs whose RUN line says CONTAMINATED or UNWATCHED unless --all."""
    pat = re.compile(opt.get("match", ".*"))
    seen = set()
    for root in roots or ["~/w50"]:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(root), "**", "out", "evict_curve.csv"), recursive=True)):
            d = os.path.dirname(os.path.dirname(f)); name = os.path.basename(d)
            if not pat.search(name) or os.path.realpath(d) in seen: continue
            seen.add(os.path.realpath(d))
            run = read(os.path.join(d, "RUN")); out = read(os.path.join(d, "stdout.log"))
            arm, V, rep = name_info(name)
            if arm is None: SKIPPED.append(name); continue
            if not opt.get("all") and ("CONTAMINATED" in run or "UNWATCHED" in run): EXCLUDED.append(name); continue
            lv = load(f); ODDLV.update(k for k in lv if k not in LEVELS)
            if len(lv) < 13: ODDLV.add("%s has only %d levels" % (name, len(lv)))
            if arm in "dh": arm += "G" if any(c > GIANT for h, c in lv.get("20.00", {}).items() if h) else "n"
            num = lambda rx, s: (lambda m: float(m.group(1)) if m else None)(re.search(rx, s))
            yield dict(name=name, dir=d, arm=arm, V=V, rep=rep, lv=lv,
                       wd=num(r"warm_delta = (\d+)", out), solo=num(r"warm_solo p50 = (\d+)", out),
                       coex=num(r"warm_coex p50 = (\d+)", out), l2=num(r"l2_lat\s*=\s*(\d+)", out),
                       hbm=num(r"hbm_lat\s*=\s*(\d+)", out), wall=num(r"wall=(\d+)s", run),
                       label=(re.search(r"(CLEAN|TENANT_IDLE|CONTAMINATED)(\+UNWATCHED)?", run) or [None])[0])
def ev(hops, keep=lambda h: True):
    """miss fraction among hops > 0 with latency <= STALL; miss = latency > HIT"""
    cs = [c for h, c in hops.items() if h and keep(h) and c <= STALL]
    return sum(c > HIT for c in cs) / len(cs) if cs else None
def w50(pts):
    """linear interpolation of the first upward 0.5 crossing of (level MiB, eviction)"""
    pts = [(x, y) for x, y in pts if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
def levels(lv): return sorted(lv, key=float)
def slowset(lv): return {h for h, c in lv.get("2.50", {}).items() if h and c >= 900}
def home(c): return "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)
def med(v):
    v = [x for x in v if x is not None]
    return (S.median(v), min(v), max(v), len(v)) if v else None
def fm(m, d=2): return "-" if m is None else ("%.{0}f [%.{0}f-%.{0}f] n%d".format(d)) % m
def J(a, b): return len(a & b) / max(1, len(a | b))
# ---- an_w50: R2 (eviction vs arm/dose), R3 (W50) ------------------------------------
R, opt = args()
rows = list(runs(R, opt))
report(rows)
print("\nper run: name arm V wd miss@20 ev@37.5 W50raw W50exc nslow stall%")
for r in sorted(rows, key=lambda r: (r["arm"], r["V"], r["rep"])):
    lv = r["lv"]; L = levels(lv); sl = slowset(lv)
    r["m20"] = ev(lv["20.00"]) if "20.00" in lv else None
    r["e37"] = ev(lv["37.50"]) if "37.50" in lv else None
    r["raw"] = w50([(float(k), ev(lv[k])) for k in L])
    r["exc"] = w50([(float(k), ev(lv[k], lambda h: h not in sl)) for k in L])
    allh = [c for k in L for h, c in lv[k].items() if h]
    r["stall"] = sum(c > STALL for c in allh) / max(1, len(allh)); r["nslow"] = len(sl)
    f = lambda v, d=3: "-" if v is None else ("%.{}f".format(d)) % v
    if not opt.get("quiet"):
        print("%-14s %-3s %-4g %-4s %s %s %s %s %4d %s" % (r["name"], r["arm"], r["V"], f(r["wd"], 0), f(r["m20"]), f(r["e37"]),
              f(r["raw"], 2), f(r["exc"], 2), r["nslow"], f(100 * r["stall"], 2)))
print("\nsummary by arm and V (median [min-max] n)")
for g in sorted({(r["arm"], r["V"]) for r in rows}):
    rs = [r for r in rows if (r["arm"], r["V"]) == g]
    print("%-3s V=%-4g n=%-3d miss@20 %s | ev@37.5 %s | W50raw %s | W50exc %s | nslow %s" % (g[0], g[1], len(rs),
          fm(med([r["m20"] for r in rs]), 3), fm(med([r["e37"] for r in rs]), 3), fm(med([r["raw"] for r in rs])),
          fm(med([r["exc"] for r in rs])), fm(med([r["nslow"] for r in rs]), 0)))
hi = [r for r in rows if r["wd"] is not None]
if hi:
    print("\nby warm_delta state (hi >= 406), per arm and V")
    for g in sorted({(r["arm"], r["V"]) for r in hi}):
        for st, sel in (("hi", lambda r: r["wd"] >= 406), ("lo", lambda r: r["wd"] < 406)):
            rs = [r for r in hi if (r["arm"], r["V"]) == g and sel(r)]
            if rs: print("%-3s V=%-4g %s n=%-3d W50raw %s | W50exc %s | miss@20 %s" % (g[0], g[1], st, len(rs),
                         fm(med([r["raw"] for r in rs])), fm(med([r["exc"] for r in rs])), fm(med([r["m20"] for r in rs]), 3)))
EOF_AN
cat > ~/w50/an/an_hist.py <<'EOF_AN'
#!/usr/bin/env python3
# an_hist.py: see the block header below. Usage: python3 -I an_hist.py ROOT [ROOT...] [--match REGEX] [--all] (default root ~/w50).
# Definitions shared by every an_*.py (hit <= 540 < miss, stall > 5000 dropped, giant > 20000, home N 540-680 / F 680-900, remote hit 440-540). Read-only: no script writes any file.
import glob, os, re, sys, math, random, statistics as S, collections as C
HIT, STALL, GIANT = 540, 5000, 20000          # cycles: hit <= 540 < miss; stall > 5000 dropped; giant > 20000
def args():
    roots, opt = [], {}
    a = sys.argv[1:]; i = 0
    while i < len(a):
        if a[i].startswith("--"):
            k = a[i][2:]
            if i + 1 < len(a) and not a[i + 1].startswith("--"): opt[k] = a[i + 1]; i += 2
            else: opt[k] = True; i += 1
        else: roots.append(a[i]); i += 1
    return roots, opt
def key(l):
    """stressor level from a label: the LAST number in it (g02deep convention: label.rsplit("_")[-1]); 'floor' -> None"""
    m = re.findall(r"\d+(?:\.\d+)?", l); return None if not m else "%.2f" % float(m[-1])
def name_info(name):
    m = re.match(r"g01v_V([\d.]+)_r(\d+)", name)
    if m: return "s", float(m.group(1)), int(m.group(2))
    m = re.match(r"g01_([sdh])_r(\d+)", name)
    if m: return m.group(1), 20.0, int(m.group(2))
    if name.startswith("gate_w"): a = "d"                       # gate_w = host-flag d runs
    elif re.match(r"[sdh]\d", name): a = name[0]
    else: return None, None, None                               # gate_b / b / anything else: not analysed
    n = re.search(r"(\d+)", name)
    return a, 20.0, int(n.group(1)) if n else 0
def load(f):
    hdr = None; lv = {}
    for line in open(f):
        if line[0] == "#": continue
        p = line.rstrip("\n").split(",")
        if hdr is None: hdr = p; iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw"); continue
        k = key(p[iL])
        if k: lv.setdefault(k, {})[int(p[iH])] = int(p[iC])
    return lv
def read(path):
    try: return open(path).read()
    except OSError: return ""
EXCLUDED, SKIPPED, ODDLV = [], [], set()
LEVELS = {"%.2f" % x for x in (2.49, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 37.5, 50, 75, 100)}
def report(rows):
    print("runs used:", len(rows), dict(sorted(C.Counter((r["arm"], r["V"]) for r in rows).items())))
    if EXCLUDED: print("excluded (CONTAMINATED/UNWATCHED):", " ".join(sorted(EXCLUDED)))
    if SKIPPED: print("skipped (not an s/d/h run):", " ".join(sorted(SKIPPED)))
    if ODDLV: print("WARNING unexpected level labels parsed:", sorted(ODDLV))
def runs(roots, opt):
    """Yield one dict per run dir containing out/evict_curve.csv. Excludes runs whose RUN line says CONTAMINATED or UNWATCHED unless --all."""
    pat = re.compile(opt.get("match", ".*"))
    seen = set()
    for root in roots or ["~/w50"]:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(root), "**", "out", "evict_curve.csv"), recursive=True)):
            d = os.path.dirname(os.path.dirname(f)); name = os.path.basename(d)
            if not pat.search(name) or os.path.realpath(d) in seen: continue
            seen.add(os.path.realpath(d))
            run = read(os.path.join(d, "RUN")); out = read(os.path.join(d, "stdout.log"))
            arm, V, rep = name_info(name)
            if arm is None: SKIPPED.append(name); continue
            if not opt.get("all") and ("CONTAMINATED" in run or "UNWATCHED" in run): EXCLUDED.append(name); continue
            lv = load(f); ODDLV.update(k for k in lv if k not in LEVELS)
            if len(lv) < 13: ODDLV.add("%s has only %d levels" % (name, len(lv)))
            if arm in "dh": arm += "G" if any(c > GIANT for h, c in lv.get("20.00", {}).items() if h) else "n"
            num = lambda rx, s: (lambda m: float(m.group(1)) if m else None)(re.search(rx, s))
            yield dict(name=name, dir=d, arm=arm, V=V, rep=rep, lv=lv,
                       wd=num(r"warm_delta = (\d+)", out), solo=num(r"warm_solo p50 = (\d+)", out),
                       coex=num(r"warm_coex p50 = (\d+)", out), l2=num(r"l2_lat\s*=\s*(\d+)", out),
                       hbm=num(r"hbm_lat\s*=\s*(\d+)", out), wall=num(r"wall=(\d+)s", run),
                       label=(re.search(r"(CLEAN|TENANT_IDLE|CONTAMINATED)(\+UNWATCHED)?", run) or [None])[0])
def ev(hops, keep=lambda h: True):
    """miss fraction among hops > 0 with latency <= STALL; miss = latency > HIT"""
    cs = [c for h, c in hops.items() if h and keep(h) and c <= STALL]
    return sum(c > HIT for c in cs) / len(cs) if cs else None
def w50(pts):
    """linear interpolation of the first upward 0.5 crossing of (level MiB, eviction)"""
    pts = [(x, y) for x, y in pts if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
def levels(lv): return sorted(lv, key=float)
def slowset(lv): return {h for h, c in lv.get("2.50", {}).items() if h and c >= 900}
def home(c): return "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)
def med(v):
    v = [x for x in v if x is not None]
    return (S.median(v), min(v), max(v), len(v)) if v else None
def fm(m, d=2): return "-" if m is None else ("%.{0}f [%.{0}f-%.{0}f] n%d".format(d)) % m
def J(a, b): return len(a & b) / max(1, len(a | b))
# ---- an_hist: R7 (latency classes) --------------------------------------------------
R, opt = args()
rows = list(runs(R, opt)); LV = (opt.get("levels") or "20.00,100.00").split(",")
CL = [("A local L2", 280, 320), ("B remote L2", 480, 500), ("C near HBM", 580, 620), ("D far HBM", 760, 800)]
report(rows)
print("\nclass shares of hops > 0 (all latencies; tail = 900..5000; stall > 5000), and the 3 most populated 20-cycle bins in 260..900")
for g in sorted({(r["arm"], r["V"]) for r in rows}):
    for k in LV:
        cs = [c for r in rows if (r["arm"], r["V"]) == g for h, c in r["lv"].get(k, {}).items() if h]
        if not cs: continue
        n = len(cs); sh = ["%s %.3f" % (nm, sum(lo <= c < hi for c in cs) / n) for nm, lo, hi in CL]
        bins = C.Counter(260 + 20 * ((c - 260) // 20) for c in cs if 260 <= c < 900)
        top = ", ".join("%d-%d:%.3f" % (b, b + 20, v / n) for b, v in bins.most_common(3))
        print("%-3s V=%-4g lvl %-6s n=%-7d %s | tail %.3f stall %.4f | top bins %s" % (g[0], g[1], k, n, " | ".join(sh),
              sum(900 <= c <= STALL for c in cs) / n, sum(c > STALL for c in cs) / n, top))
EOF_AN
cat > ~/w50/an/an_home.py <<'EOF_AN'
#!/usr/bin/env python3
# an_home.py: see the block header below. Usage: python3 -I an_home.py ROOT [ROOT...] [--match REGEX] [--all] (default root ~/w50).
# Definitions shared by every an_*.py (hit <= 540 < miss, stall > 5000 dropped, giant > 20000, home N 540-680 / F 680-900, remote hit 440-540). Read-only: no script writes any file.
import glob, os, re, sys, math, random, statistics as S, collections as C
HIT, STALL, GIANT = 540, 5000, 20000          # cycles: hit <= 540 < miss; stall > 5000 dropped; giant > 20000
def args():
    roots, opt = [], {}
    a = sys.argv[1:]; i = 0
    while i < len(a):
        if a[i].startswith("--"):
            k = a[i][2:]
            if i + 1 < len(a) and not a[i + 1].startswith("--"): opt[k] = a[i + 1]; i += 2
            else: opt[k] = True; i += 1
        else: roots.append(a[i]); i += 1
    return roots, opt
def key(l):
    """stressor level from a label: the LAST number in it (g02deep convention: label.rsplit("_")[-1]); 'floor' -> None"""
    m = re.findall(r"\d+(?:\.\d+)?", l); return None if not m else "%.2f" % float(m[-1])
def name_info(name):
    m = re.match(r"g01v_V([\d.]+)_r(\d+)", name)
    if m: return "s", float(m.group(1)), int(m.group(2))
    m = re.match(r"g01_([sdh])_r(\d+)", name)
    if m: return m.group(1), 20.0, int(m.group(2))
    if name.startswith("gate_w"): a = "d"                       # gate_w = host-flag d runs
    elif re.match(r"[sdh]\d", name): a = name[0]
    else: return None, None, None                               # gate_b / b / anything else: not analysed
    n = re.search(r"(\d+)", name)
    return a, 20.0, int(n.group(1)) if n else 0
def load(f):
    hdr = None; lv = {}
    for line in open(f):
        if line[0] == "#": continue
        p = line.rstrip("\n").split(",")
        if hdr is None: hdr = p; iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw"); continue
        k = key(p[iL])
        if k: lv.setdefault(k, {})[int(p[iH])] = int(p[iC])
    return lv
def read(path):
    try: return open(path).read()
    except OSError: return ""
EXCLUDED, SKIPPED, ODDLV = [], [], set()
LEVELS = {"%.2f" % x for x in (2.49, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 37.5, 50, 75, 100)}
def report(rows):
    print("runs used:", len(rows), dict(sorted(C.Counter((r["arm"], r["V"]) for r in rows).items())))
    if EXCLUDED: print("excluded (CONTAMINATED/UNWATCHED):", " ".join(sorted(EXCLUDED)))
    if SKIPPED: print("skipped (not an s/d/h run):", " ".join(sorted(SKIPPED)))
    if ODDLV: print("WARNING unexpected level labels parsed:", sorted(ODDLV))
def runs(roots, opt):
    """Yield one dict per run dir containing out/evict_curve.csv. Excludes runs whose RUN line says CONTAMINATED or UNWATCHED unless --all."""
    pat = re.compile(opt.get("match", ".*"))
    seen = set()
    for root in roots or ["~/w50"]:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(root), "**", "out", "evict_curve.csv"), recursive=True)):
            d = os.path.dirname(os.path.dirname(f)); name = os.path.basename(d)
            if not pat.search(name) or os.path.realpath(d) in seen: continue
            seen.add(os.path.realpath(d))
            run = read(os.path.join(d, "RUN")); out = read(os.path.join(d, "stdout.log"))
            arm, V, rep = name_info(name)
            if arm is None: SKIPPED.append(name); continue
            if not opt.get("all") and ("CONTAMINATED" in run or "UNWATCHED" in run): EXCLUDED.append(name); continue
            lv = load(f); ODDLV.update(k for k in lv if k not in LEVELS)
            if len(lv) < 13: ODDLV.add("%s has only %d levels" % (name, len(lv)))
            if arm in "dh": arm += "G" if any(c > GIANT for h, c in lv.get("20.00", {}).items() if h) else "n"
            num = lambda rx, s: (lambda m: float(m.group(1)) if m else None)(re.search(rx, s))
            yield dict(name=name, dir=d, arm=arm, V=V, rep=rep, lv=lv,
                       wd=num(r"warm_delta = (\d+)", out), solo=num(r"warm_solo p50 = (\d+)", out),
                       coex=num(r"warm_coex p50 = (\d+)", out), l2=num(r"l2_lat\s*=\s*(\d+)", out),
                       hbm=num(r"hbm_lat\s*=\s*(\d+)", out), wall=num(r"wall=(\d+)s", run),
                       label=(re.search(r"(CLEAN|TENANT_IDLE|CONTAMINATED)(\+UNWATCHED)?", run) or [None])[0])
def ev(hops, keep=lambda h: True):
    """miss fraction among hops > 0 with latency <= STALL; miss = latency > HIT"""
    cs = [c for h, c in hops.items() if h and keep(h) and c <= STALL]
    return sum(c > HIT for c in cs) / len(cs) if cs else None
def w50(pts):
    """linear interpolation of the first upward 0.5 crossing of (level MiB, eviction)"""
    pts = [(x, y) for x, y in pts if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
def levels(lv): return sorted(lv, key=float)
def slowset(lv): return {h for h, c in lv.get("2.50", {}).items() if h and c >= 900}
def home(c): return "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)
def med(v):
    v = [x for x in v if x is not None]
    return (S.median(v), min(v), max(v), len(v)) if v else None
def fm(m, d=2): return "-" if m is None else ("%.{0}f [%.{0}f-%.{0}f] n%d".format(d)) % m
def J(a, b): return len(a & b) / max(1, len(a | b))
# ---- an_home: R8 (home fixed by address), R9 (near/far W50), R10 (first-level replicas)
R, opt = args()
rows = list(runs(R, opt))
report(rows)
print("\nR8: hops that missed (540..900) at both 20 and 100 MiB: same class (N 540-680 / F 680-900) at both? chance = pN^2 + pF^2")
for g in sorted({(r["arm"], r["V"]) for r in rows}):
    same = tot = nN = nF = 0
    for r in [r for r in rows if (r["arm"], r["V"]) == g]:
        a, b = r["lv"].get("20.00", {}), r["lv"].get("100.00", {})
        for h in a:
            if h and h in b and home(a[h]) and home(b[h]):
                tot += 1; same += home(a[h]) == home(b[h]); nN += home(b[h]) == "N"; nF += home(b[h]) == "F"
    if tot: pN, pF = nN / tot, nF / tot; print("%-3s V=%-4g agreement %.3f (n=%d)  chance %.3f" % (g[0], g[1], same / tot, tot, pN * pN + pF * pF))
print("\nR8 across runs: same hop index at 100 MiB, hops seen in >= 5 runs: fraction whose majority class holds in >= 90% of runs")
for g in sorted({(r["arm"], r["V"]) for r in rows}):
    acc = C.defaultdict(C.Counter)
    for r in [r for r in rows if (r["arm"], r["V"]) == g]:
        for h, c in r["lv"].get("100.00", {}).items():
            if h and home(c): acc[h][home(c)] += 1
    hs = [v for v in acc.values() if sum(v.values()) >= 5]
    if hs: print("%-3s V=%-4g hops %d  pure>=0.9 %.3f" % (g[0], g[1], len(hs), sum(max(v.values()) / sum(v.values()) >= .9 for v in hs) / len(hs)))
print("\nR9/R10: per home (from the 100 MiB class of the same run). ev = miss fraction; B = remote-L2 hits (440..540). Medians over runs.")
for g in sorted({(r["arm"], r["V"]) for r in rows}):
    rs = [r for r in rows if (r["arm"], r["V"]) == g]; per = C.defaultdict(list); wN, wF = [], []
    for r in rs:
        lv = r["lv"]; hm = {h: home(c) for h, c in lv.get("100.00", {}).items() if h and home(c)}; L = levels(lv)
        for x in "NF":
            pts = []
            for k in L:
                cs = [c for h, c in lv[k].items() if hm.get(h) == x and c <= STALL]
                if cs:
                    e, b = sum(c > HIT for c in cs) / len(cs), sum(440 <= c < HIT for c in cs) / len(cs)
                    per[(x, k)].append((e, b)); pts.append((float(k), e))
            (wN if x == "N" else wF).append(w50(pts))
    print("\n%-3s V=%-4g n=%d   W50 near %s | far %s" % (g[0], g[1], len(rs), fm(med(wN)), fm(med(wF))))
    print("   lvl     near_ev near_B   far_ev far_B")
    for k in sorted({k for _, k in per}, key=float):
        n_, f_ = per.get(("N", k)), per.get(("F", k))
        if n_ and f_: print("   %-7s %.3f   %.3f    %.3f  %.3f" % (k, S.median(e for e, _ in n_), S.median(b for _, b in n_), S.median(e for e, _ in f_), S.median(b for _, b in f_)))
EOF_AN
cat > ~/w50/an/an_tail.py <<'EOF_AN'
#!/usr/bin/env python3
# an_tail.py: see the block header below. Usage: python3 -I an_tail.py ROOT [ROOT...] [--match REGEX] [--all] (default root ~/w50).
# Definitions shared by every an_*.py (hit <= 540 < miss, stall > 5000 dropped, giant > 20000, home N 540-680 / F 680-900, remote hit 440-540). Read-only: no script writes any file.
import glob, os, re, sys, math, random, statistics as S, collections as C
HIT, STALL, GIANT = 540, 5000, 20000          # cycles: hit <= 540 < miss; stall > 5000 dropped; giant > 20000
def args():
    roots, opt = [], {}
    a = sys.argv[1:]; i = 0
    while i < len(a):
        if a[i].startswith("--"):
            k = a[i][2:]
            if i + 1 < len(a) and not a[i + 1].startswith("--"): opt[k] = a[i + 1]; i += 2
            else: opt[k] = True; i += 1
        else: roots.append(a[i]); i += 1
    return roots, opt
def key(l):
    """stressor level from a label: the LAST number in it (g02deep convention: label.rsplit("_")[-1]); 'floor' -> None"""
    m = re.findall(r"\d+(?:\.\d+)?", l); return None if not m else "%.2f" % float(m[-1])
def name_info(name):
    m = re.match(r"g01v_V([\d.]+)_r(\d+)", name)
    if m: return "s", float(m.group(1)), int(m.group(2))
    m = re.match(r"g01_([sdh])_r(\d+)", name)
    if m: return m.group(1), 20.0, int(m.group(2))
    if name.startswith("gate_w"): a = "d"                       # gate_w = host-flag d runs
    elif re.match(r"[sdh]\d", name): a = name[0]
    else: return None, None, None                               # gate_b / b / anything else: not analysed
    n = re.search(r"(\d+)", name)
    return a, 20.0, int(n.group(1)) if n else 0
def load(f):
    hdr = None; lv = {}
    for line in open(f):
        if line[0] == "#": continue
        p = line.rstrip("\n").split(",")
        if hdr is None: hdr = p; iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw"); continue
        k = key(p[iL])
        if k: lv.setdefault(k, {})[int(p[iH])] = int(p[iC])
    return lv
def read(path):
    try: return open(path).read()
    except OSError: return ""
EXCLUDED, SKIPPED, ODDLV = [], [], set()
LEVELS = {"%.2f" % x for x in (2.49, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 37.5, 50, 75, 100)}
def report(rows):
    print("runs used:", len(rows), dict(sorted(C.Counter((r["arm"], r["V"]) for r in rows).items())))
    if EXCLUDED: print("excluded (CONTAMINATED/UNWATCHED):", " ".join(sorted(EXCLUDED)))
    if SKIPPED: print("skipped (not an s/d/h run):", " ".join(sorted(SKIPPED)))
    if ODDLV: print("WARNING unexpected level labels parsed:", sorted(ODDLV))
def runs(roots, opt):
    """Yield one dict per run dir containing out/evict_curve.csv. Excludes runs whose RUN line says CONTAMINATED or UNWATCHED unless --all."""
    pat = re.compile(opt.get("match", ".*"))
    seen = set()
    for root in roots or ["~/w50"]:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(root), "**", "out", "evict_curve.csv"), recursive=True)):
            d = os.path.dirname(os.path.dirname(f)); name = os.path.basename(d)
            if not pat.search(name) or os.path.realpath(d) in seen: continue
            seen.add(os.path.realpath(d))
            run = read(os.path.join(d, "RUN")); out = read(os.path.join(d, "stdout.log"))
            arm, V, rep = name_info(name)
            if arm is None: SKIPPED.append(name); continue
            if not opt.get("all") and ("CONTAMINATED" in run or "UNWATCHED" in run): EXCLUDED.append(name); continue
            lv = load(f); ODDLV.update(k for k in lv if k not in LEVELS)
            if len(lv) < 13: ODDLV.add("%s has only %d levels" % (name, len(lv)))
            if arm in "dh": arm += "G" if any(c > GIANT for h, c in lv.get("20.00", {}).items() if h) else "n"
            num = lambda rx, s: (lambda m: float(m.group(1)) if m else None)(re.search(rx, s))
            yield dict(name=name, dir=d, arm=arm, V=V, rep=rep, lv=lv,
                       wd=num(r"warm_delta = (\d+)", out), solo=num(r"warm_solo p50 = (\d+)", out),
                       coex=num(r"warm_coex p50 = (\d+)", out), l2=num(r"l2_lat\s*=\s*(\d+)", out),
                       hbm=num(r"hbm_lat\s*=\s*(\d+)", out), wall=num(r"wall=(\d+)s", run),
                       label=(re.search(r"(CLEAN|TENANT_IDLE|CONTAMINATED)(\+UNWATCHED)?", run) or [None])[0])
def ev(hops, keep=lambda h: True):
    """miss fraction among hops > 0 with latency <= STALL; miss = latency > HIT"""
    cs = [c for h, c in hops.items() if h and keep(h) and c <= STALL]
    return sum(c > HIT for c in cs) / len(cs) if cs else None
def w50(pts):
    """linear interpolation of the first upward 0.5 crossing of (level MiB, eviction)"""
    pts = [(x, y) for x, y in pts if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
def levels(lv): return sorted(lv, key=float)
def slowset(lv): return {h for h, c in lv.get("2.50", {}).items() if h and c >= 900}
def home(c): return "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)
def med(v):
    v = [x for x in v if x is not None]
    return (S.median(v), min(v), max(v), len(v)) if v else None
def fm(m, d=2): return "-" if m is None else ("%.{0}f [%.{0}f-%.{0}f] n%d".format(d)) % m
def J(a, b): return len(a & b) / max(1, len(a | b))
# ---- an_tail: F24 (>=900-cycle tail; the s-arm fixed slow set) ----------------------------
R, opt = args()
rows = list(runs(R, opt))
report(rows)
print("\n(a) per arm/V/level: miss, tail (900..5000) and tail/miss, as fractions of hops <= 5000 (pooled)")
for g in sorted({(r["arm"], r["V"]) for r in rows}):
    rs = [r for r in rows if (r["arm"], r["V"]) == g]
    for k in sorted({k for r in rs for k in r["lv"]}, key=float):
        cs = [c for r in rs for h, c in r["lv"].get(k, {}).items() if h and c <= STALL]
        if not cs: continue
        m, t = sum(c > HIT for c in cs) / len(cs), sum(c >= 900 for c in cs) / len(cs)
        print("%-3s V=%-4g %-6s miss %.3f tail %.4f tail/miss %.3f" % (g[0], g[1], k, m, t, t / m if m else float("nan")))
ref = set()
if opt.get("ref"):
    rr = [r for r in runs(opt["ref"].split(","), {"match": opt.get("refmatch", ".*")}) if r["arm"] == "s"]
    cnt = C.Counter(h for r in rr for h in slowset(r["lv"])); ref = {h for h, n in cnt.items() if n >= len(rr) / 2}
    print("\nreference slow set from %d s runs under %s: %d hops" % (len(rr), opt["ref"], len(ref)))
print("\n(b) slow set per s run (hops >= 900 at 2.5 MiB): size, J(2.5,5), J(2.5,7.5), fraction still >= 900 at 100, J vs reference")
ss = []
for r in [r for r in rows if r["arm"] == "s"]:
    lv = r["lv"]; s = [{h for h, c in lv.get(k, {}).items() if h and c >= 900} for k in ("2.50", "5.00", "7.50")]
    a100 = lv.get("100.00", {}); f100 = sum(a100.get(h, 0) >= 900 for h in s[0]) / max(1, len(s[0])); ss.append(s[0])
    print("%-14s V=%-4g %4d  %.2f %.2f  %.2f  %s" % (r["name"], r["V"], len(s[0]), J(s[0], s[1]), J(s[0], s[2]), f100, "%.2f" % J(s[0], ref) if ref else "-"))
if len(ss) > 1:
    js = [J(a, b) for i, a in enumerate(ss) for b in ss[i + 1:]]
    print("cross-run J among these s runs: median %.2f [%.2f-%.2f] over %d pairs" % (S.median(js), min(js), max(js), len(js)))
r0 = next((r for r in rows if r["arm"] == "s"), None); vp = os.path.join(r0["dir"], "out", "victim_path.u32") if r0 else None
if vp and os.path.exists(vp) and ss:
    import array
    v = array.array("I"); v.frombytes(open(vp, "rb").read()); u = max(v); sc = 2 ** round(math.log2(r0["V"] * 1048576 / (u + 1)))
    s0 = ss[0]; off = lambda h: v[h] * sc
    print("\n(c) address layout of the first s run's slow set (bytes/unit inferred %d):" % sc)
    for nm, sh in (("4KB", 12), ("64KB", 16), ("2MB", 21)):
        print("   distinct %-4s: slow %d of %d | all hops %d" % (nm, len({off(h) >> sh for h in s0 if h < len(v)}), len(s0), len({off(h) >> sh for h in range(1, len(v))})))
    print("   bit-12 parity:", dict(C.Counter((off(h) >> 12) & 1 for h in s0 if h < len(v))))
EOF_AN
cat > ~/w50/an/an_r6.py <<'EOF_AN'
#!/usr/bin/env python3
# an_r6.py: see the block header below. Usage: python3 -I an_r6.py ROOT [ROOT...] [--match REGEX] [--all] (default root ~/w50).
# Definitions shared by every an_*.py (hit <= 540 < miss, stall > 5000 dropped, giant > 20000, home N 540-680 / F 680-900, remote hit 440-540). Read-only: no script writes any file.
import glob, os, re, sys, math, random, statistics as S, collections as C
HIT, STALL, GIANT = 540, 5000, 20000          # cycles: hit <= 540 < miss; stall > 5000 dropped; giant > 20000
def args():
    roots, opt = [], {}
    a = sys.argv[1:]; i = 0
    while i < len(a):
        if a[i].startswith("--"):
            k = a[i][2:]
            if i + 1 < len(a) and not a[i + 1].startswith("--"): opt[k] = a[i + 1]; i += 2
            else: opt[k] = True; i += 1
        else: roots.append(a[i]); i += 1
    return roots, opt
def key(l):
    """stressor level from a label: the LAST number in it (g02deep convention: label.rsplit("_")[-1]); 'floor' -> None"""
    m = re.findall(r"\d+(?:\.\d+)?", l); return None if not m else "%.2f" % float(m[-1])
def name_info(name):
    m = re.match(r"g01v_V([\d.]+)_r(\d+)", name)
    if m: return "s", float(m.group(1)), int(m.group(2))
    m = re.match(r"g01_([sdh])_r(\d+)", name)
    if m: return m.group(1), 20.0, int(m.group(2))
    if name.startswith("gate_w"): a = "d"                       # gate_w = host-flag d runs
    elif re.match(r"[sdh]\d", name): a = name[0]
    else: return None, None, None                               # gate_b / b / anything else: not analysed
    n = re.search(r"(\d+)", name)
    return a, 20.0, int(n.group(1)) if n else 0
def load(f):
    hdr = None; lv = {}
    for line in open(f):
        if line[0] == "#": continue
        p = line.rstrip("\n").split(",")
        if hdr is None: hdr = p; iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw"); continue
        k = key(p[iL])
        if k: lv.setdefault(k, {})[int(p[iH])] = int(p[iC])
    return lv
def read(path):
    try: return open(path).read()
    except OSError: return ""
EXCLUDED, SKIPPED, ODDLV = [], [], set()
LEVELS = {"%.2f" % x for x in (2.49, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 37.5, 50, 75, 100)}
def report(rows):
    print("runs used:", len(rows), dict(sorted(C.Counter((r["arm"], r["V"]) for r in rows).items())))
    if EXCLUDED: print("excluded (CONTAMINATED/UNWATCHED):", " ".join(sorted(EXCLUDED)))
    if SKIPPED: print("skipped (not an s/d/h run):", " ".join(sorted(SKIPPED)))
    if ODDLV: print("WARNING unexpected level labels parsed:", sorted(ODDLV))
def runs(roots, opt):
    """Yield one dict per run dir containing out/evict_curve.csv. Excludes runs whose RUN line says CONTAMINATED or UNWATCHED unless --all."""
    pat = re.compile(opt.get("match", ".*"))
    seen = set()
    for root in roots or ["~/w50"]:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(root), "**", "out", "evict_curve.csv"), recursive=True)):
            d = os.path.dirname(os.path.dirname(f)); name = os.path.basename(d)
            if not pat.search(name) or os.path.realpath(d) in seen: continue
            seen.add(os.path.realpath(d))
            run = read(os.path.join(d, "RUN")); out = read(os.path.join(d, "stdout.log"))
            arm, V, rep = name_info(name)
            if arm is None: SKIPPED.append(name); continue
            if not opt.get("all") and ("CONTAMINATED" in run or "UNWATCHED" in run): EXCLUDED.append(name); continue
            lv = load(f); ODDLV.update(k for k in lv if k not in LEVELS)
            if len(lv) < 13: ODDLV.add("%s has only %d levels" % (name, len(lv)))
            if arm in "dh": arm += "G" if any(c > GIANT for h, c in lv.get("20.00", {}).items() if h) else "n"
            num = lambda rx, s: (lambda m: float(m.group(1)) if m else None)(re.search(rx, s))
            yield dict(name=name, dir=d, arm=arm, V=V, rep=rep, lv=lv,
                       wd=num(r"warm_delta = (\d+)", out), solo=num(r"warm_solo p50 = (\d+)", out),
                       coex=num(r"warm_coex p50 = (\d+)", out), l2=num(r"l2_lat\s*=\s*(\d+)", out),
                       hbm=num(r"hbm_lat\s*=\s*(\d+)", out), wall=num(r"wall=(\d+)s", run),
                       label=(re.search(r"(CLEAN|TENANT_IDLE|CONTAMINATED)(\+UNWATCHED)?", run) or [None])[0])
def ev(hops, keep=lambda h: True):
    """miss fraction among hops > 0 with latency <= STALL; miss = latency > HIT"""
    cs = [c for h, c in hops.items() if h and keep(h) and c <= STALL]
    return sum(c > HIT for c in cs) / len(cs) if cs else None
def w50(pts):
    """linear interpolation of the first upward 0.5 crossing of (level MiB, eviction)"""
    pts = [(x, y) for x, y in pts if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
def levels(lv): return sorted(lv, key=float)
def slowset(lv): return {h for h, c in lv.get("2.50", {}).items() if h and c >= 900}
def home(c): return "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)
def med(v):
    v = [x for x in v if x is not None]
    return (S.median(v), min(v), max(v), len(v)) if v else None
def fm(m, d=2): return "-" if m is None else ("%.{0}f [%.{0}f-%.{0}f] n%d".format(d)) % m
def J(a, b): return len(a & b) / max(1, len(a | b))
# ---- an_r6: rate effect at matched eviction (s vs h-G), same lines, slow set excluded, eviction re-weighted
R, opt = args()
rows = list(runs(R, opt)); report(rows); s_ = [r for r in rows if r["arm"] == "s" and r["V"] == 20.0]; hg = [r for r in rows if r["arm"] == "hG"]
cnt = C.Counter(h for r in s_ for h in slowset(r["lv"])); G = {h for h, n in cnt.items() if n >= max(1, len(s_)) / 2}
print("s runs %d, h-G runs %d, global slow set %d hops; hops 1..4095 only (same lines in both arms)" % (len(s_), len(hg), len(G)))
def stats(rs, k, ex):
    per = []
    for r in rs:
        cs = [c for h, c in r["lv"].get(k, {}).items() if 0 < h < 4096 and h not in ex and c <= STALL]
        if not cs: continue
        ms = [c for c in cs if c > HIT]; hs = [c for c in cs if c <= HIT]
        per.append((S.mean(cs), len(ms) / len(cs), S.mean(ms) if ms else 0, S.mean(hs) if hs else 0))
    return [S.median(x[i] for x in per) for i in range(4)] if per else None
for k in ("20.00", "100.00"):
    for nm, ex in (("all", set()), ("excl", G)):
        a, b = stats(s_, k, ex), stats(hg, k, ex)
        if not a or not b: print(k, nm, "insufficient runs"); continue
        pred = a[1] * b[2] + (1 - a[1]) * b[3]          # h-G hit/miss means re-weighted to s's miss fraction
        print("%6s %-4s cyc/hop s %.1f hG %.1f (%+.1f%%) | miss s %.3f hG %.3f | mean miss s %.1f hG %.1f | eviction-matched gap %+.1f%%"
              % (k, nm, a[0], b[0], 100 * (a[0] - b[0]) / b[0], a[1], b[1], a[2], b[2], 100 * (a[0] - pred) / pred))
EOF_AN
cat > ~/w50/an/an_vsweep.py <<'EOF_AN'
#!/usr/bin/env python3
# an_vsweep.py: see the block header below. Usage: python3 -I an_vsweep.py ROOT [ROOT...] [--match REGEX] [--all] (default root ~/w50).
# Definitions shared by every an_*.py (hit <= 540 < miss, stall > 5000 dropped, giant > 20000, home N 540-680 / F 680-900, remote hit 440-540). Read-only: no script writes any file.
import glob, os, re, sys, math, random, statistics as S, collections as C
HIT, STALL, GIANT = 540, 5000, 20000          # cycles: hit <= 540 < miss; stall > 5000 dropped; giant > 20000
def args():
    roots, opt = [], {}
    a = sys.argv[1:]; i = 0
    while i < len(a):
        if a[i].startswith("--"):
            k = a[i][2:]
            if i + 1 < len(a) and not a[i + 1].startswith("--"): opt[k] = a[i + 1]; i += 2
            else: opt[k] = True; i += 1
        else: roots.append(a[i]); i += 1
    return roots, opt
def key(l):
    """stressor level from a label: the LAST number in it (g02deep convention: label.rsplit("_")[-1]); 'floor' -> None"""
    m = re.findall(r"\d+(?:\.\d+)?", l); return None if not m else "%.2f" % float(m[-1])
def name_info(name):
    m = re.match(r"g01v_V([\d.]+)_r(\d+)", name)
    if m: return "s", float(m.group(1)), int(m.group(2))
    m = re.match(r"g01_([sdh])_r(\d+)", name)
    if m: return m.group(1), 20.0, int(m.group(2))
    if name.startswith("gate_w"): a = "d"                       # gate_w = host-flag d runs
    elif re.match(r"[sdh]\d", name): a = name[0]
    else: return None, None, None                               # gate_b / b / anything else: not analysed
    n = re.search(r"(\d+)", name)
    return a, 20.0, int(n.group(1)) if n else 0
def load(f):
    hdr = None; lv = {}
    for line in open(f):
        if line[0] == "#": continue
        p = line.rstrip("\n").split(",")
        if hdr is None: hdr = p; iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw"); continue
        k = key(p[iL])
        if k: lv.setdefault(k, {})[int(p[iH])] = int(p[iC])
    return lv
def read(path):
    try: return open(path).read()
    except OSError: return ""
EXCLUDED, SKIPPED, ODDLV = [], [], set()
LEVELS = {"%.2f" % x for x in (2.49, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 37.5, 50, 75, 100)}
def report(rows):
    print("runs used:", len(rows), dict(sorted(C.Counter((r["arm"], r["V"]) for r in rows).items())))
    if EXCLUDED: print("excluded (CONTAMINATED/UNWATCHED):", " ".join(sorted(EXCLUDED)))
    if SKIPPED: print("skipped (not an s/d/h run):", " ".join(sorted(SKIPPED)))
    if ODDLV: print("WARNING unexpected level labels parsed:", sorted(ODDLV))
def runs(roots, opt):
    """Yield one dict per run dir containing out/evict_curve.csv. Excludes runs whose RUN line says CONTAMINATED or UNWATCHED unless --all."""
    pat = re.compile(opt.get("match", ".*"))
    seen = set()
    for root in roots or ["~/w50"]:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(root), "**", "out", "evict_curve.csv"), recursive=True)):
            d = os.path.dirname(os.path.dirname(f)); name = os.path.basename(d)
            if not pat.search(name) or os.path.realpath(d) in seen: continue
            seen.add(os.path.realpath(d))
            run = read(os.path.join(d, "RUN")); out = read(os.path.join(d, "stdout.log"))
            arm, V, rep = name_info(name)
            if arm is None: SKIPPED.append(name); continue
            if not opt.get("all") and ("CONTAMINATED" in run or "UNWATCHED" in run): EXCLUDED.append(name); continue
            lv = load(f); ODDLV.update(k for k in lv if k not in LEVELS)
            if len(lv) < 13: ODDLV.add("%s has only %d levels" % (name, len(lv)))
            if arm in "dh": arm += "G" if any(c > GIANT for h, c in lv.get("20.00", {}).items() if h) else "n"
            num = lambda rx, s: (lambda m: float(m.group(1)) if m else None)(re.search(rx, s))
            yield dict(name=name, dir=d, arm=arm, V=V, rep=rep, lv=lv,
                       wd=num(r"warm_delta = (\d+)", out), solo=num(r"warm_solo p50 = (\d+)", out),
                       coex=num(r"warm_coex p50 = (\d+)", out), l2=num(r"l2_lat\s*=\s*(\d+)", out),
                       hbm=num(r"hbm_lat\s*=\s*(\d+)", out), wall=num(r"wall=(\d+)s", run),
                       label=(re.search(r"(CLEAN|TENANT_IDLE|CONTAMINATED)(\+UNWATCHED)?", run) or [None])[0])
def ev(hops, keep=lambda h: True):
    """miss fraction among hops > 0 with latency <= STALL; miss = latency > HIT"""
    cs = [c for h, c in hops.items() if h and keep(h) and c <= STALL]
    return sum(c > HIT for c in cs) / len(cs) if cs else None
def w50(pts):
    """linear interpolation of the first upward 0.5 crossing of (level MiB, eviction)"""
    pts = [(x, y) for x, y in pts if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
def levels(lv): return sorted(lv, key=float)
def slowset(lv): return {h for h, c in lv.get("2.50", {}).items() if h and c >= 900}
def home(c): return "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)
def med(v):
    v = [x for x in v if x is not None]
    return (S.median(v), min(v), max(v), len(v)) if v else None
def fm(m, d=2): return "-" if m is None else ("%.{0}f [%.{0}f-%.{0}f] n%d".format(d)) % m
def J(a, b): return len(a & b) / max(1, len(a | b))
# ---- an_vsweep: F22 (W50 vs victim size V); law table pre-registered 30 Oct 01:10 ----------
R, opt = args()
rows = [r for r in runs(R, opt) if r["arm"] == "s"]; report(rows)
for r in rows:
    lv = r["lv"]; L = levels(lv); sl = slowset(lv)
    r["raw"] = w50([(float(k), ev(lv[k])) for k in L]); r["exc"] = w50([(float(k), ev(lv[k], lambda h: h not in sl)) for k in L])
print("s runs:", len(rows), dict(sorted(C.Counter(r["V"] for r in rows).items())))
print("\nV    W50raw                W50exc                C=W50exc+V/2  warm_delta")
for V in sorted({r["V"] for r in rows}):
    rs = [r for r in rows if r["V"] == V]; ex = med([r["exc"] for r in rs])
    print("%-4g %-21s %-21s %-13s %s" % (V, fm(med([r["raw"] for r in rs])), fm(ex), "%.2f" % (ex[0] + V / 2) if ex else "-", fm(med([r["wd"] for r in rs]), 0)))
def slope(p):
    mx = sum(x for x, _ in p) / len(p); my = sum(y for _, y in p) / len(p); sxx = sum((x - mx) ** 2 for x, _ in p)
    b = sum((x - mx) * (y - my) for x, y in p) / sxx; return b, my - b * mx
for k in ("raw", "exc"):
    p = [(r["V"], r[k]) for r in rows if r[k] is not None]
    if len({x for x, _ in p}) < 2: print("slope %s: fewer than 2 V levels cross 0.5" % k); continue
    b, a = slope(p); by = C.defaultdict(list)
    for x, y in p: by[x].append(y)
    random.seed(1); bs = sorted(slope([(x, random.choice(ys)) for x, ys in by.items() for _ in ys])[0] for _ in range(2000))
    print("slope %s: dW50/dV = %.3f (95%% bootstrap %.3f..%.3f), intercept %.2f" % (k, b, bs[50], bs[1949], a))
print("laws: -1 (cliff - V) | -0.5 (LRU-like, C = intercept) | 0 (constant) | +0.91 (W ~ V)")
print("note: levels jump 25 -> 37.5 MiB; crossings inside that gap (small V) are interpolated coarsely")
EOF_AN
cat > ~/w50/an/an_state.py <<'EOF_AN'
#!/usr/bin/env python3
# an_state.py: see the block header below. Usage: python3 -I an_state.py ROOT [ROOT...] [--match REGEX] [--all] (default root ~/w50).
# Definitions shared by every an_*.py (hit <= 540 < miss, stall > 5000 dropped, giant > 20000, home N 540-680 / F 680-900, remote hit 440-540). Read-only: no script writes any file.
import glob, os, re, sys, math, random, statistics as S, collections as C
HIT, STALL, GIANT = 540, 5000, 20000          # cycles: hit <= 540 < miss; stall > 5000 dropped; giant > 20000
def args():
    roots, opt = [], {}
    a = sys.argv[1:]; i = 0
    while i < len(a):
        if a[i].startswith("--"):
            k = a[i][2:]
            if i + 1 < len(a) and not a[i + 1].startswith("--"): opt[k] = a[i + 1]; i += 2
            else: opt[k] = True; i += 1
        else: roots.append(a[i]); i += 1
    return roots, opt
def key(l):
    """stressor level from a label: the LAST number in it (g02deep convention: label.rsplit("_")[-1]); 'floor' -> None"""
    m = re.findall(r"\d+(?:\.\d+)?", l); return None if not m else "%.2f" % float(m[-1])
def name_info(name):
    m = re.match(r"g01v_V([\d.]+)_r(\d+)", name)
    if m: return "s", float(m.group(1)), int(m.group(2))
    m = re.match(r"g01_([sdh])_r(\d+)", name)
    if m: return m.group(1), 20.0, int(m.group(2))
    if name.startswith("gate_w"): a = "d"                       # gate_w = host-flag d runs
    elif re.match(r"[sdh]\d", name): a = name[0]
    else: return None, None, None                               # gate_b / b / anything else: not analysed
    n = re.search(r"(\d+)", name)
    return a, 20.0, int(n.group(1)) if n else 0
def load(f):
    hdr = None; lv = {}
    for line in open(f):
        if line[0] == "#": continue
        p = line.rstrip("\n").split(",")
        if hdr is None: hdr = p; iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw"); continue
        k = key(p[iL])
        if k: lv.setdefault(k, {})[int(p[iH])] = int(p[iC])
    return lv
def read(path):
    try: return open(path).read()
    except OSError: return ""
EXCLUDED, SKIPPED, ODDLV = [], [], set()
LEVELS = {"%.2f" % x for x in (2.49, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 37.5, 50, 75, 100)}
def report(rows):
    print("runs used:", len(rows), dict(sorted(C.Counter((r["arm"], r["V"]) for r in rows).items())))
    if EXCLUDED: print("excluded (CONTAMINATED/UNWATCHED):", " ".join(sorted(EXCLUDED)))
    if SKIPPED: print("skipped (not an s/d/h run):", " ".join(sorted(SKIPPED)))
    if ODDLV: print("WARNING unexpected level labels parsed:", sorted(ODDLV))
def runs(roots, opt):
    """Yield one dict per run dir containing out/evict_curve.csv. Excludes runs whose RUN line says CONTAMINATED or UNWATCHED unless --all."""
    pat = re.compile(opt.get("match", ".*"))
    seen = set()
    for root in roots or ["~/w50"]:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(root), "**", "out", "evict_curve.csv"), recursive=True)):
            d = os.path.dirname(os.path.dirname(f)); name = os.path.basename(d)
            if not pat.search(name) or os.path.realpath(d) in seen: continue
            seen.add(os.path.realpath(d))
            run = read(os.path.join(d, "RUN")); out = read(os.path.join(d, "stdout.log"))
            arm, V, rep = name_info(name)
            if arm is None: SKIPPED.append(name); continue
            if not opt.get("all") and ("CONTAMINATED" in run or "UNWATCHED" in run): EXCLUDED.append(name); continue
            lv = load(f); ODDLV.update(k for k in lv if k not in LEVELS)
            if len(lv) < 13: ODDLV.add("%s has only %d levels" % (name, len(lv)))
            if arm in "dh": arm += "G" if any(c > GIANT for h, c in lv.get("20.00", {}).items() if h) else "n"
            num = lambda rx, s: (lambda m: float(m.group(1)) if m else None)(re.search(rx, s))
            yield dict(name=name, dir=d, arm=arm, V=V, rep=rep, lv=lv,
                       wd=num(r"warm_delta = (\d+)", out), solo=num(r"warm_solo p50 = (\d+)", out),
                       coex=num(r"warm_coex p50 = (\d+)", out), l2=num(r"l2_lat\s*=\s*(\d+)", out),
                       hbm=num(r"hbm_lat\s*=\s*(\d+)", out), wall=num(r"wall=(\d+)s", run),
                       label=(re.search(r"(CLEAN|TENANT_IDLE|CONTAMINATED)(\+UNWATCHED)?", run) or [None])[0])
def ev(hops, keep=lambda h: True):
    """miss fraction among hops > 0 with latency <= STALL; miss = latency > HIT"""
    cs = [c for h, c in hops.items() if h and keep(h) and c <= STALL]
    return sum(c > HIT for c in cs) / len(cs) if cs else None
def w50(pts):
    """linear interpolation of the first upward 0.5 crossing of (level MiB, eviction)"""
    pts = [(x, y) for x, y in pts if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
def levels(lv): return sorted(lv, key=float)
def slowset(lv): return {h for h, c in lv.get("2.50", {}).items() if h and c >= 900}
def home(c): return "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)
def med(v):
    v = [x for x in v if x is not None]
    return (S.median(v), min(v), max(v), len(v)) if v else None
def fm(m, d=2): return "-" if m is None else ("%.{0}f [%.{0}f-%.{0}f] n%d".format(d)) % m
def J(a, b): return len(a & b) / max(1, len(a | b))
# ---- an_state: the per-process hi/lo warm_delta state (F18-class) -------------------------------
R, opt = args()
rows = [r for r in runs(R, opt) if r["wd"] is not None]; report(rows)
for r in rows:
    lv = r["lv"]; r["raw"] = w50([(float(k), ev(lv[k])) for k in levels(lv)]); r["hi"] = r["wd"] >= 406
print("runs with warm_delta:", len(rows))
print("\narm V     state n    warm_delta        warm_solo        warm_coex        l2_lat        hbm_lat       wall_s           W50raw")
for g in sorted({(r["arm"], r["V"]) for r in rows}):
    for st in (True, False):
        rs = [r for r in rows if (r["arm"], r["V"]) == g and r["hi"] == st]
        if rs: print("%-3s %-5g %-5s %-4d %-17s %-16s %-16s %-13s %-13s %-16s %s" % (g[0], g[1], "hi" if st else "lo", len(rs),
                     fm(med([r["wd"] for r in rs]), 0), fm(med([r["solo"] for r in rs]), 0), fm(med([r["coex"] for r in rs]), 0),
                     fm(med([r["l2"] for r in rs]), 0), fm(med([r["hbm"] for r in rs]), 0), fm(med([r["wall"] for r in rs]), 0), fm(med([r["raw"] for r in rs]))))
seq = [r["hi"] for r in sorted(rows, key=lambda r: r["dir"])]          # one_batch_ dirs sort by launch time
if len(seq) > 2 and all("one_batch_" in r["dir"] for r in rows):     # only timestamped dirs give launch order
    n1 = sum(seq); n0 = len(seq) - n1; runs_ = 1 + sum(a != b for a, b in zip(seq, seq[1:]))
    mu = 1 + 2 * n1 * n0 / len(seq); var = 2 * n1 * n0 * (2 * n1 * n0 - len(seq)) / (len(seq) ** 2 * (len(seq) - 1)) if len(seq) > 1 else 0
    print("\ntime order (Wald-Wolfowitz runs test on hi/lo in launch order): hi %d lo %d runs %d expected %.1f z %.2f  (|z|<2: no clustering in time)"
          % (n1, n0, runs_, mu, (runs_ - mu) / math.sqrt(var) if var > 0 else float("nan")))
else:
    print("\ntime-order test skipped: run directories are not launch-timestamped (one_batch_YYYYMMDD_HHMMSS)")
EOF_AN
cd ~/w50/an && sha256sum an_*.py | cut -c1-8,66- && cd ~
