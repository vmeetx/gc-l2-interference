#!/usr/bin/env python3
# g02deep.py - full-data analysis for the g02 overnight batch. Stdlib only, read-only.
# Usage:  python3 g02deep.py ~/w50/g02 ~/w50/g02n > ~/g02deep.txt
# Also writes ~/g02deep_levels.csv (one row per run x level) next to the report if -o given:
#         python3 g02deep.py -o ~/g02deep_levels.csv ~/w50/g02 ~/w50/g02n > ~/g02deep.txt
# Every hop of every evict_curve.csv is read; nothing is sampled.
import glob, os, sys, json, re, statistics as S

STALL = 5000      # cyc, same as stalls.py
GIANT = 20000     # cyc, giant-stall cut (~10 us); A-type giants sit at ~44k-436k
THR = 540         # cyc, eviction threshold, same as master.py
SBINS = [(5000, 10000), (10000, 20000), (20000, 50000), (50000, 10**12)]
TBINS = [0, 200, 400, 600, 800, 1000, 1500, 3000, 7000, 10**9]   # us, A1 bins + open tail
MINB = 30
KEYLV = ("20.00", "100.00")

args = sys.argv[1:]
outcsv = None
if args[:1] == ["-o"]:
    outcsv = args[1]; args = args[2:]
roots = args or [os.path.expanduser("~/w50")]

def arm_of(run):
    m = re.search(r"(?:^|/)(gate_[a-z]+|[a-z]+)\d+_t\d", run)
    return m.group(1) if m else "?"

def lvkey(lab):
    return "floor" if lab == "floor" else lab.rsplit("_", 1)[-1]

def find_up(d, name, base):
    while True:
        p = os.path.join(d, name)
        if os.path.exists(p): return p
        if os.path.abspath(d) == os.path.abspath(base) or d in ("/", ""): return None
        d = os.path.dirname(d)

def jacc(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0

def med(x):
    return S.median(x) if x else None

def f(x, fmt="{:.3f}"):
    return "-" if x is None else (fmt.format(x) if isinstance(x, float) else str(x))

runs = []
for root in roots:
    base = os.path.dirname(os.path.abspath(root))
    for fpath in sorted(glob.glob(os.path.join(root, "**", "evict_curve.csv"), recursive=True)):
        d = os.path.dirname(fpath); run = os.path.relpath(d, base)
        if run.endswith("/out"): run = run[:-4]
        lv = {}; hdr_meta = {}
        with open(fpath) as fh:
            hdr = None
            for line in fh:
                if line[0] == "#":
                    m = re.match(r"#\s*(\w+)=(\S+)", line)
                    if m: hdr_meta[m.group(1)] = m.group(2)
                    continue
                p = line.rstrip("\n").split(",")
                if hdr is None:
                    hdr = p; iL = hdr.index("label"); iH = hdr.index("hop")
                    iC = hdr.index("lat_cyc_raw")
                    iK = hdr.index("clock_raw") if "clock_raw" in hdr else None
                    continue
                k = lvkey(p[iL])
                clk = float(p[iK]) if iK is not None else float(hdr_meta.get("cal_sm_clock", "1.978e9"))
                lv.setdefault(k, []).append((int(p[iH]), int(p[iC]), clk))
        R = {"run": run, "arm": arm_of(run), "dir": d, "lv": {}}
        for k, rows in lv.items():
            rows = rows[1:]                      # skip hop 0 (cold), same as summ
            lat = [c for _, c, _ in rows]
            clk = med([c for _, _, c in rows])
            # window = victim's own elapsed time, cumsum(lat/clock), A1 definition
            t = 0.0; tb = [[0, 0] for _ in TBINS[:-1]]
            for _, c, ck in rows:
                t += c / ck * 1e6
                if c > STALL: continue
                for i in range(len(TBINS) - 1):
                    if TBINS[i] <= t < TBINS[i + 1]:
                        tb[i][0] += 1; tb[i][1] += c > THR; break
            nonst = [c for c in lat if c <= STALL]
            st = [c for c in lat if c > STALL]
            R["lv"][k] = dict(
                n=len(rows), win_us=t, clk=clk,
                sb=[sum(lo < c <= hi for c in st) for lo, hi in SBINS],
                mx=max(lat) if lat else 0,
                st_sum_us=sum(st) / clk * 1e6 if clk else 0,
                ev=sum(c > THR for c in lat) / max(1, len(lat)),
                ev_ns=sum(c > THR for c in nonst) / max(1, len(nonst)),
                p50=med(nonst),
                giant_hops={h for h, c, _ in rows if c > GIANT},
                small_hops={h for h, c, _ in rows if STALL < c <= GIANT},
                tb=tb)
        # metadata
        cal = {}
        cp = find_up(d, "calibration.json", base)
        if cp:
            try: cal = json.loads(open(cp).read().replace("nan", "null"))
            except Exception: pass
        R["cal"] = cal
        rp = find_up(d, "RUN", base); rtxt = open(rp).read() if rp else ""
        m = re.search(r"bin=([0-9a-f]+)", rtxt); R["bin"] = m.group(1)[:16] if m else "-"
        m = re.search(r"\b(TENANT_IDLE|CONTAMINATED|CLEAN|MPS_ON)\b", rtxt); R["tenant"] = m.group(1) if m else "-"
        m = re.search(r"wall=(\d+)", rtxt); R["wall"] = m.group(1) if m else "-"
        m = re.search(r"pid=(\d+)", rtxt); R["pid"] = m.group(1) if m else None
        R["run_txt"] = rtxt.strip()
        # pmon: foreign pids, samples, samples with sm>0
        pm = find_up(d, "pmon.log", base); fo = {}
        if pm:
            for line in open(pm, errors="replace"):
                if line.startswith("#"): continue
                p = line.split()
                if len(p) < 6: continue
                pid, sm, name = p[3], p[5], p[-1]
                if pid == "-" or pid == R["pid"] or name == "base" or "h100_verify" in name: continue
                e = fo.setdefault((pid, name), [0, 0, 0])
                e[0] += 1
                if sm not in ("-", "0"):
                    e[1] += 1
                    try: e[2] = max(e[2], int(sm))
                    except ValueError: pass
        R["pmon"] = fo
        # stdout keyword lines (stop flag / timing / fails)
        so = find_up(d, "stdout.log", base); kl = []
        if so:
            for line in open(so, errors="replace"):
                if re.search(r"stop.?flag|STOP_FLAG|offset|overlap|globaltimer|gt_first|window|rounds|FAIL|SRC_SHA|sha|w50", line, re.I):
                    s = line.strip()
                    if s and s not in kl: kl.append(s[:200])
        R["kw"] = kl
        # every other data file in the run tree: inventory + numeric column summary
        R["extra"] = []
        rdir = os.path.dirname(d) if d.endswith("/out") else d
        for xp in sorted(glob.glob(os.path.join(rdir, "**", "*"), recursive=True)):
            if not os.path.isfile(xp) or os.path.basename(xp) in ("evict_curve.csv",): continue
            info = [os.path.relpath(xp, rdir), os.path.getsize(xp), None]
            if xp.endswith((".tsv", ".csv")):
                try:
                    sep = "\t" if xp.endswith(".tsv") else ","
                    hd = None; cols = {}
                    for line in open(xp, errors="replace"):
                        if line.startswith("#") or not line.strip(): continue
                        p = line.rstrip("\n").split(sep)
                        if hd is None: hd = p; continue
                        for i, v in enumerate(p[:len(hd)]):
                            try: cols.setdefault(hd[i], []).append(float(v))
                            except ValueError: pass
                    info[2] = {c: (len(v), min(v), med(v), max(v)) for c, v in cols.items() if v}
                except Exception as e:
                    info[2] = {"ERR": str(e)}
            R["extra"].append(info)
        runs.append(R)

def regime(R):
    # G = giant-stall label (any hop >GIANT at level 20). ev@100>=0.5 is only defined at 4096 hops,
    # so it is NOT used for grouping (h arm has 16384 hops and B-like runs reach ev@100~0.8).
    l = R["lv"].get("20.00"); return "?" if not l else ("G" if l["giant_hops"] else "n")

def evlab(R):
    l = R["lv"].get("100.00"); return "?" if not l else ("E" if l["ev"] >= 0.5 else "e")

def giant_n(R, k):
    l = R["lv"].get(k); return "-" if not l else len(l["giant_hops"])

def nlv(R): return [k for k in R["lv"] if k != "floor"]

P = print
P("# g02deep report. STALL>%d GIANT>%d THR>%d cyc. window = cumsum(lat/clock) over hops 1..n (victim elapsed, A1 def)." % (STALL, GIANT, THR))
P("# runs read:", len(runs), " rows read:", sum(l["n"] + 1 for R in runs for l in R["lv"].values()))

P("\n## 1. per-run summary")
P("run arm bin16 tenant wall rows warmD giant@20 giant@100 giantSetJ(min over levels vs @20) small@20 small@100 smallSetJ maxLat ev@20 ev@100 evNS@100 win@20us win@100us stallSum@100us p50ns@100")
for R in runs:
    L = R["lv"]; a = L.get("20.00"); b = L.get("100.00")
    gj = sj = None
    if a:
        js = [jacc(a["giant_hops"], L[k]["giant_hops"]) for k in nlv(R) if k != "20.00"]
        gj = min(js) if js and (a["giant_hops"]) else None
        js2 = [jacc(a["small_hops"], L[k]["small_hops"]) for k in nlv(R) if k != "20.00"]
        sj = med(js2) if js2 and a["small_hops"] else None
    P(R["run"], R["arm"], R["bin"], R["tenant"], R["wall"], f(min((l["n"] for l in L.values()), default=0)),
      R["cal"].get("warm_delta_cyc", "-"),
      giant_n(R, "20.00"), giant_n(R, "100.00"), f(gj),
      len(a["small_hops"]) if a else "-", len(b["small_hops"]) if b else "-", f(sj),
      max((l["mx"] for l in L.values()), default="-"),
      f(a["ev"] if a else None), f(b["ev"] if b else None), f(b["ev_ns"] if b else None),
      f(a["win_us"] if a else None, "{:.0f}"), f(b["win_us"] if b else None, "{:.0f}"),
      f(b["st_sum_us"] if b else None, "{:.0f}"), f(b["p50"] if b else None))

P("\n## 2. stall latency histogram per run, summed over all non-floor levels (bins cyc: 5-10k 10-20k 20-50k 50k+) | floor same")
for R in runs:
    tot = [0] * len(SBINS)
    for k in nlv(R):
        for i, v in enumerate(R["lv"][k]["sb"]): tot[i] += v
    fl = R["lv"].get("floor", {"sb": ["-"] * 4})["sb"]
    P(R["run"], R["arm"], *tot, "|", *fl)

P("\n## 3. group table by arm x giant label (G=giants at @20, n=none) x warmD class (hi>=390)")
grp = {}
for R in runs:
    wd = R["cal"].get("warm_delta_cyc"); wc = "hi" if isinstance(wd, (int, float)) and wd >= 390 else ("lo" if wd is not None else "?")
    g = grp.setdefault((R["arm"], regime(R), wc), [])
    g.append(R)
P("arm regime warmD n giant@20(min-max) win@20us(med) win@100us(med) ev@20(med) ev@100(med) small@100(med)")
for (arm, rg, wc), G in sorted(grp.items()):
    def col(fn):
        v = [fn(R) for R in G]; v = [x for x in v if x is not None]; return v
    g20 = col(lambda R: len(R["lv"]["20.00"]["giant_hops"]) if "20.00" in R["lv"] else None)
    P(arm, rg, wc, len(G), "%s-%s" % (min(g20), max(g20)) if g20 else "-",
      f(med(col(lambda R: R["lv"].get("20.00", {}).get("win_us"))), "{:.0f}"),
      f(med(col(lambda R: R["lv"].get("100.00", {}).get("win_us"))), "{:.0f}"),
      f(med(col(lambda R: R["lv"].get("20.00", {}).get("ev")))),
      f(med(col(lambda R: R["lv"].get("100.00", {}).get("ev")))),
      f(med(col(lambda R: len(R["lv"]["100.00"]["small_hops"]) if "100.00" in R["lv"] else None)), "{:.0f}"))

P("\n## 4. eviction (non-stall hops) vs victim elapsed time, levels 20 and 100; bins us:", TBINS[:-1], "(cells with <%d hops = .)" % MINB)
for k in KEYLV:
    P("### level", k)
    for R in runs:
        l = R["lv"].get(k)
        if not l: continue
        cells = [("%.2f" % (e / n)) if n >= MINB else "." for n, e in l["tb"]]
        P(R["run"], R["arm"], regime(R), evlab(R), *cells)

P("\n## 5. giant-stall hop sets across runs (level 20; Jaccard; only runs with >0 giants). pairs with J>=0.5 listed")
gs = [(R["run"], R["lv"]["20.00"]["giant_hops"]) for R in runs if "20.00" in R["lv"] and R["lv"]["20.00"]["giant_hops"]]
P("runs with giants:", len(gs))
pairs = []
for i in range(len(gs)):
    for j in range(i + 1, len(gs)):
        J = jacc(gs[i][1], gs[j][1])
        if J >= 0.5: pairs.append((gs[i][0], gs[j][0], round(J, 3)))
for p in pairs: P(*p)
allJ = [jacc(gs[i][1], gs[j][1]) for i in range(len(gs)) for j in range(i + 1, len(gs))]
if allJ: P("all-pairs J: median %.3f max %.3f n=%d" % (S.median(allJ), max(allJ), len(allJ)))

P("\n## 6. s-arm small events (5k-20k): are the same hops hit across levels / across runs?")
ss = [(R["run"], R) for R in runs if R["arm"] == "s"]
for run, R in ss:
    u = set(); cnt = {}
    for k in nlv(R):
        for h in R["lv"][k]["small_hops"]: cnt[h] = cnt.get(h, 0) + 1
    rep = sorted(cnt.items(), key=lambda x: -x[1])[:8]
    P(run, "distinct_hops", len(cnt), "hops_in>=3_levels", sum(v >= 3 for v in cnt.values()), "top(hop:levels)", " ".join("%d:%d" % x for x in rep))
sm = [set().union(*[R["lv"][k]["small_hops"] for k in nlv(R)]) for _, R in ss]
xJ = [jacc(sm[i], sm[j]) for i in range(len(sm)) for j in range(i + 1, len(sm))]
if xJ: P("cross-run J of small-event hop unions: median %.3f max %.3f" % (S.median(xJ), max(xJ)))
# small-event position in victim time
pos = []
for _, R in ss:
    l = R["lv"].get("100.00")
    if l: pos += sorted(l["small_hops"])
if pos:
    n = max(R["lv"]["100.00"]["n"] for _, R in ss if "100.00" in R["lv"])
    dec = [0] * 10
    for h in pos: dec[min(9, h * 10 // max(1, n))] += 1
    P("s-arm @100 small-event hop-index deciles (0=first 10% of chain):", *dec)

P("\n## 7. pmon foreign processes per run (pid name samples samples_with_sm>0 max_sm%)")
for R in runs:
    s = "; ".join("%s %s %d %d %d" % (k[0], k[1], *v) for k, v in R["pmon"].items()) or "none"
    P(R["run"], s)

P("\n## 8. binaries")
bins = {}
for R in runs: bins.setdefault((R["arm"], R["bin"]), []).append(R["run"])
for (arm, b), rs in sorted(bins.items()): P(arm, b, len(rs))

P("\n## 9. files present per run (union, with count of runs) and numeric summaries for extra tsv/csv (first run of each arm in full)")
inv = {}
for R in runs:
    for name, sz, _ in R["extra"]:
        key = re.sub(r"\d+", "#", name); inv.setdefault((R["arm"], key), []).append(sz)
for (arm, key), v in sorted(inv.items()): P(arm, key, "runs=%d" % len(v), "size med=%d" % S.median(v))
seen = set()
for R in runs:
    if R["arm"] in seen: continue
    seen.add(R["arm"])
    for name, sz, cols in R["extra"]:
        if not cols: continue
        P("### %s :: %s (%d B)" % (R["run"], name, sz))
        for c, (n, lo, md, hi) in list(cols.items())[:60]:
            P("   %-28s n=%d min=%g med=%g max=%g" % (c, n, lo, md, hi))

P("\n## 10. per-run aggregates of extra-tsv columns matching timing/SM names (median per run)")
pat = re.compile(r"offset|overlap|start|end|gt_|round|smid|sm_|dur|_ns|_us|wave|spread", re.I)
for R in runs:
    parts = []
    for name, sz, cols in R["extra"]:
        if not cols: continue
        for c, (n, lo, md, hi) in cols.items():
            if pat.search(c): parts.append("%s:%s=%g[%g..%g]" % (os.path.basename(name), c, md, lo, hi))
    if parts: P(R["run"], " | ".join(parts[:25]))

P("\n## 11. stdout keyword lines, deduplicated per arm (first run of each arm in full; others: lines not seen before in that arm)")
seenl = {}
for R in runs:
    s = seenl.setdefault(R["arm"], set()); new = [l for l in R["kw"] if re.sub(r"[\d.]+", "#", l) not in s]
    for l in R["kw"]: s.add(re.sub(r"[\d.]+", "#", l))
    if new:
        P("### " + R["run"])
        for l in new[:40]: P("   " + l)

P("\n## 12. calibration fields that differ by giant label within arm (median A vs median B; |diff| > 2% shown)")
num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
for arm in sorted({R["arm"] for R in runs}):
    A = [R["cal"] for R in runs if R["arm"] == arm and regime(R) == "G"]
    B = [R["cal"] for R in runs if R["arm"] == arm and regime(R) == "n"]
    if not A or not B: P(arm, "nG=%d nN=%d (skip)" % (len(A), len(B))); continue
    keys = sorted({k for c in A + B for k, v in c.items() if num(v)})
    out = []
    for k in keys:
        a = [c[k] for c in A if num(c.get(k))]; b = [c[k] for c in B if num(c.get(k))]
        if not a or not b: continue
        ma, mb = S.median(a), S.median(b)
        if abs(ma - mb) > 0.02 * max(abs(ma), abs(mb), 1e-9): out.append("%s G=%g n=%g" % (k, ma, mb))
    P(arm, "nG=%d nN=%d :" % (len(A), len(B)), "; ".join(out) or "none")

if outcsv:
    with open(outcsv, "w") as o:
        o.write("run,arm,level,n,win_us,clk,s5_10k,s10_20k,s20_50k,s50k,maxlat,stall_sum_us,ev,ev_nonstall,p50_nonstall,n_giant,n_small\n")
        for R in runs:
            for k, l in R["lv"].items():
                o.write(",".join(map(str, [R["run"], R["arm"], k, l["n"], round(l["win_us"], 1), l["clk"], *l["sb"], l["mx"],
                                           round(l["st_sum_us"], 1), round(l["ev"], 4), round(l["ev_ns"], 4), l["p50"],
                                           len(l["giant_hops"]), len(l["small_hops"])])) + "\n")
    P("\n# per-level CSV written:", outcsv)