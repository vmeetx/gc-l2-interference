#!/usr/bin/env python3
"""report_data.py -- 3 Nov 2026 data report (CPU only, read-only, stdlib only).

Reads per-hop run data straight out of the pulled archives (no extraction to disk) and prints every
table the 3 Nov report uses. One definition everywhere (an_w50.py convention):
  hop h > 0 only; latency = lat_cyc_raw; stall = lat > 5000 (dropped from rates);
  miss = lat > THR (THR = 540 unless stated); level = last number in the evict_curve label (floor kept apart);
  W50 = linear interpolation in S (MiB) of the first upward 0.5 crossing over the coarse levels.
  home: N = 540 < lat <= 680, F = 680 < lat <= 900 (class at 100 MiB); remote hit = 440 <= lat <= 540;
  slow (F24b band) = 900 <= lat <= 5000; giant = lat > 20000; state hi = warm_delta >= 406.
  arm is read from the data: base binary (no [rev17w] line) -> "base"; stop_flag_device=1 -> s;
  else hops > 4096 -> h; else d. d/h get suffix G if any hop > 20000 at 20 MiB, else n.
Usage: python report_data.py <archive> [<archive> ...]
"""
import array, hashlib, io, json, math, random, re, statistics as S, sys, tarfile
from collections import defaultdict, Counter

HIT, STALL, GIANT = 540, 5000, 20000

def sha16_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()[:16]

def key(lbl):
    m = re.findall(r"\d+(?:\.\d+)?", lbl)
    return "floor" if lbl.startswith("floor") else ("%.2f" % float(m[-1]) if m else None)

def parse_curve(data):
    lv = {}; hdr = None
    for line in data.decode("utf-8", "replace").splitlines():
        if not line or line[0] == "#": continue
        p = line.split(",")
        if hdr is None:
            hdr = p; iL, iH, iC = hdr.index("label"), hdr.index("hop"), hdr.index("lat_cyc_raw"); continue
        k = key(p[iL])
        if k is None: continue
        a = lv.setdefault(k, {}); a[int(p[iH])] = int(p[iC])
    return lv

def miss(hops, thr=HIT, keep=None):
    cs = [c for h, c in hops.items() if h and c <= STALL and (keep is None or keep(h))]
    return (sum(c > thr for c in cs) / len(cs)) if cs else None

def w50(lv, thr=HIT, keep=None):
    pts = [(float(k), miss(lv[k], thr, keep)) for k in sorted((k for k in lv if k != "floor"), key=float)]
    pts = [(x, y) for x, y in pts if y is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < .5 <= y1: return x0 + (.5 - y0) * (x1 - x0) / (y1 - y0)
    return None

home = lambda c: "N" if HIT < c <= 680 else ("F" if 680 < c <= 900 else None)
def pct(v, q):
    v = sorted(v);
    if not v: return None
    i = (len(v) - 1) * q; lo = int(math.floor(i)); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)
def J(a, b): return len(a & b) / len(a | b) if (a | b) else float("nan")

def num(rx, s, g=1, f=float):
    m = re.search(rx, s); return f(m.group(g)) if m else None

def run_record(src, rdir, files):
    run = files.get("RUN", b"").decode("utf-8", "replace")
    out = files.get("stdout.log", b"").decode("utf-8", "replace")
    r = dict(src=src, dir=rdir, name=rdir.rstrip("/").split("/")[-1])
    r["bin"] = num(r"bin=([0-9a-f]+)", run, f=str); r["gpu"] = num(r"gpu=(\d+)", run, f=int)
    r["numa"] = num(r"node=(\S+)", run, f=str); r["rc"] = num(r"rc=(\d+)", run, f=int)
    r["wall"] = num(r"wall=(\d+)s", run); r["samples"] = num(r"samples=(\d+/\d+)", run, f=str)
    lab = re.search(r"(CLEAN|TENANT_IDLE|CONTAMINATED)(\+UNWATCHED)?", run)
    r["label"] = lab.group(0) if lab else "UNLABELLED"
    r["wd"] = num(r"warm_delta = (\d+)", out); r["solo"] = num(r"warm_solo p50 = (\d+)", out)
    r["coex"] = num(r"warm_coex p50 = (\d+)", out)
    r["srcsha"] = num(r"SRC_SHA=(\S+)", out, f=str)
    r["sfd"] = num(r"stop_flag_device=(\d)", out, f=int)
    vo = num(r"victim_elems OVERRIDE: ([\d.]+) MB", out); r["V"] = vo
    m = re.search(r"Partition probe \(warm_rig\.victim\): near=(\d+) cyc \((\d+)\)\s+far=(\d+) cyc \((\d+)\)", out)
    if m: r["nf"], r["nc"], r["unimodal"] = int(m.group(2)) / 4096, float(m.group(1)), False
    else:
        m = re.search(r"near-unimodal \(dominant=(\d+) cyc, (\d+)/(\d+) hops\)", out)
        r["nf"], r["nc"], r["unimodal"] = (int(m.group(2)) / int(m.group(3)), float(m.group(1)), True) if m else (None, None, None)
    vp = files.get("out/victim_path.u32") or files.get("victim_path.u32")
    r["path"] = hashlib.sha256(vp).hexdigest()[:8] if vp else None
    r["points"] = files.get("out/points.tsv", b"").decode("utf-8", "replace")
    ec = files.get("out/evict_curve.csv") or files.get("evict_curve.csv")
    lv = parse_curve(ec) if ec else {}
    r["hops"] = max((max(v) for v in lv.values()), default=-1) + 1
    if r["srcsha"] is None: arm = "base"
    elif r["sfd"] == 1: arm = "s"
    elif r["hops"] > 4096: arm = "h"
    else: arm = "d"
    if arm in ("d", "h"): arm += "G" if any(c > GIANT for h, c in lv.get("20.00", {}).items() if h) else "n"
    r["arm"] = arm
    if r["V"] is None: r["V"] = 20.0 if "20.00" in lv else None
    # ---- per-run metrics
    r["levels"] = sorted(k for k in lv if k != "floor")
    r["w50"] = {t: w50(lv, t) for t in (520, 540, 560)}
    sl = {h for h, c in lv.get("2.50", {}).items() if h and 900 <= c <= STALL}
    r["slow25"] = sl
    r["w50x"] = w50(lv, HIT, lambda h: h not in sl)
    r["m20"] = miss(lv["20.00"]) if "20.00" in lv else None
    r["h1"] = {k: miss(lv[k]) for k in ("floor", "2.50", "5.00", "7.50") if k in lv}
    r["hitlat"] = {}
    for k in ("floor", "2.50", "5.00", "7.50", "10.00", "20.00"):
        hs = [c for h, c in lv.get(k, {}).items() if h and c <= HIT]
        if hs: r["hitlat"][k] = (pct(hs, .5), pct(hs, .9))
    r["slowfrac"] = {}; r["slowsets"] = {}
    for k in lv:
        cs = [(h, c) for h, c in lv[k].items() if h and c <= STALL]
        if cs:
            ss = {h for h, c in cs if c >= 900}
            r["slowfrac"][k] = len(ss) / len(cs); r["slowsets"][k] = ss
    slat = [c for k in lv if k != "floor" for h, c in lv[k].items() if h and 900 <= c <= STALL]
    r["slowmode"] = Counter(200 * (c // 200) for c in slat).most_common(1)[0][0] if slat else None
    a, b = lv.get("20.00", {}), lv.get("100.00", {})
    both = [h for h in a if h and h in b and home(a[h]) and home(b[h])]
    r["r8"] = (sum(home(a[h]) == home(b[h]) for h in both), len(both),
               sum(home(b[h]) == "N" for h in both), sum(home(b[h]) == "F" for h in both))
    hm = {h: home(c) for h, c in b.items() if h and home(c)}
    r["hm100"] = hm
    r["w50N"] = w50(lv, HIT, lambda h: hm.get(h) == "N"); r["w50F"] = w50(lv, HIT, lambda h: hm.get(h) == "F")
    def remote(k, keep=None):
        cs = [c for h, c in lv.get(k, {}).items() if h and c <= STALL and (keep is None or keep(h))]
        return sum(440 <= c <= HIT for c in cs) / len(cs) if cs else None
    r["rem"] = {k: (remote(k), remote(k, lambda h: hm.get(h) == "F"), remote(k, lambda h: hm.get(h) == "N"))
                for k in ("2.50", "5.00")}
    # rate / dose at 20 MiB from points.tsv
    r["rate20"] = r["dose20"] = r["ovl20"] = None
    if r["points"]:
        rows = [l.split("\t") for l in r["points"].splitlines()]
        hd = rows[0]; ix = {n: i for i, n in enumerate(hd)}
        for row in rows[1:]:
            if len(row) < len(hd) - 1 or row[ix["label"]] != "coarse": continue
            if abs(float(row[ix["stressor_mb"]]) - 20.0) > 0.01: continue
            tot = float(row[ix["stressor_rounds_total"]]); t0, t1 = float(row[ix["stressor_ts_min"]]), float(row[ix["stressor_ts_max"]])
            v0, v1 = float(row[ix["victim_gt_first"]]), float(row[ix["victim_gt_last"]])
            if t1 > t0:
                r["rate20"] = tot / ((t1 - t0) / 1000.0)
                ov = max(0.0, min(t1, v1) - max(t0, v0)); r["ovl20"] = ov / max(1.0, v1 - v0)
                r["dose20"] = tot * ov / (t1 - t0)          # [assumption] uniform round rate over the stressor window
    return r

def load(paths):
    runs, hashes = [], {}
    for p in paths:
        hashes[p] = sha16_file(p)
        with tarfile.open(p, "r:gz") as t:
            groups = defaultdict(dict)
            for m in t:
                if not m.isfile(): continue
                n = re.sub(r"/+", "/", m.name)
                mm = re.match(r"(.*?/)((?:out/)?(?:RUN|stdout\.log|evict_curve\.csv|victim_path\.u32|points\.tsv|calibration\.json))$", n)
                if not mm: continue
                groups[mm.group(1)][mm.group(2)] = t.extractfile(m).read()
        for d, files in sorted(groups.items()):
            if "RUN" in files and ("out/evict_curve.csv" in files or "evict_curve.csv" in files):
                runs.append(run_record(p.split("/")[-1], d, files))
    return runs, hashes

def fisher(a, b, c, d):
    n1, n2, k, n = a + b, c + d, a + c, a + b + c + d
    def pmf(x): return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    p0 = pmf(a); lo, hi = max(0, k - n2), min(k, n1)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p0 * (1 + 1e-9)))

def summ(v, d=3):
    v = [x for x in v if x is not None]
    if not v: return "n=0"
    f = "%.{}f".format(d)
    return ("n=%d med " + f + " IQR " + f + "-" + f + " min " + f + " max " + f) % (len(v), S.median(v), pct(v, .25), pct(v, .75), min(v), max(v))

def main():
    runs, hashes = load(sys.argv[1:])
    gid = lambda r: ("B" if r["src"].startswith("g02") else "A") + "/%s" % r["gpu"]
    print("ARCHIVES:"); [print("  %s sha256[:16]=%s" % (p, h)) for p, h in hashes.items()]
    print("\n== S0 INVENTORY (per source/batch-dir/arm/V/bin/gpu/label)")
    inv = Counter((r["src"], r["dir"].split("/")[0] if r["src"].startswith("g01") else "g02", gid(r), r["bin"], r["arm"], r["V"], r["label"]) for r in runs)
    agg = Counter((r["src"], gid(r), r["bin"], r["arm"].rstrip("Gn") if r["arm"] != "base" else "base", r["V"], r["label"]) for r in runs)
    for k, n in sorted(agg.items(), key=lambda kv: [str(x) for x in kv[0]]): print("  %-22s %-5s bin=%s arm=%-4s V=%-5s label=%-12s n=%d" % (k[0], k[1], k[2], k[3], k[4], k[5], n))
    print("  rc!=0:", [r["name"] for r in runs if r["rc"] != 0], " CONTAMINATED:", [r["name"] for r in runs if "CONTAM" in r["label"]])
    print("  victim_path prefixes by V/arm:", dict(Counter((r["V"], r["path"]) for r in runs)))
    print("  batch dirs (g01*):", dict(Counter((r["src"], r["dir"].split("/")[0][:19]) for r in runs if r["src"].startswith("g01"))))
    use = [r for r in runs if "CONTAM" not in r["label"] and r["rc"] == 0 and r["arm"] != "base"]
    print("  excluded: contaminated %d, rc!=0 %d, base-binary %d" % (sum("CONTAM" in r["label"] for r in runs), sum(r["rc"] != 0 for r in runs), sum(r["arm"] == "base" for r in runs)))

    grp = defaultdict(list)
    for r in use: grp[(gid(r), r["arm"], r["V"])].append(r)
    print("\n== S2b W50 (thr 540) per GPU/arm/V   [and slow-set-excluded]")
    for g in sorted(grp, key=lambda g: (g[0], g[2], g[1])):
        rs = grp[g]
        print("  %-5s %-3s V=%-5s %s | excl %s | no-crossing %d" % (g[0], g[1], g[2], summ([r["w50"][540] for r in rs]), summ([r["w50x"] for r in rs]), sum(r["w50"][540] is None for r in rs)))
    print("\n== S2c threshold sensitivity at V=20 (median W50 per GPU/arm)")
    for g in sorted(k for k in grp if k[2] == 20.0):
        rs = grp[g]; print("  %-5s %-3s " % g[:2] + "  ".join("thr%d %s" % (t, "%.3f" % S.median([r["w50"][t] for r in rs if r["w50"][t] is not None]) if any(r["w50"][t] is not None for r in rs) else "-") for t in (520, 540, 560)) + "  n=%d" % len(rs))

    print("\n== S3 H1 classifier check at V=20 (median over runs; miss = lat>540, hops>0, stalls dropped)")
    for g in sorted(k for k in grp if k[2] == 20.0):
        rs = grp[g]
        fl = S.median([r["h1"]["floor"] for r in rs if r["h1"].get("floor") is not None])
        row = ["floor %.4f" % fl]
        for k in ("2.50", "5.00", "7.50"):
            v = [r["h1"][k] for r in rs if r["h1"].get(k) is not None]
            ex = [r["h1"][k] - r["h1"]["floor"] for r in rs if r["h1"].get(k) is not None and r["h1"].get("floor") is not None]
            row.append("%s %.4f (excess med %.4f max %.4f)" % (k, S.median(v), S.median(ex), max(ex)))
        print("  %-5s %-3s n=%-3d " % (g[0], g[1], len(rs)) + " | ".join(row))
    print("  hit-latency p50/p90 (hops <=540) by level, median over runs:")
    for g in sorted(k for k in grp if k[2] == 20.0):
        rs = grp[g]
        print("  %-5s %-3s " % g[:2] + "  ".join("%s %.0f/%.0f" % (k, S.median([r["hitlat"][k][0] for r in rs if k in r["hitlat"]]), S.median([r["hitlat"][k][1] for r in rs if k in r["hitlat"]])) for k in ("floor", "2.50", "5.00", "7.50", "10.00", "20.00") if any(k in r["hitlat"] for r in rs)))
    print("  F24b slow band (900-5000): fraction per level (median), mode bin, Jaccard 2.5~5 / 2.5~100 within run, cross-run J at 2.5:")
    for g in sorted(k for k in grp if k[2] == 20.0):
        rs = grp[g]
        fr = "  ".join("%s %.4f" % (k, S.median([r["slowfrac"][k] for r in rs if k in r["slowfrac"]])) for k in ("floor", "2.50", "5.00", "20.00", "100.00"))
        j5 = S.median([J(r["slowsets"].get("2.50", set()), r["slowsets"].get("5.00", set())) for r in rs])
        j100 = S.median([J(r["slowsets"].get("2.50", set()), r["slowsets"].get("100.00", set())) for r in rs])
        sets = [r["slowsets"].get("2.50", set()) for r in rs]
        jx = [J(a, b) for i, a in enumerate(sets) for b in sets[i + 1:]]
        modes = Counter(r["slowmode"] for r in rs).most_common(2)
        print("  %-5s %-3s n=%-3d %s | mode %s | J2.5~5 %.2f J2.5~100 %.2f | cross-run J %s | nslow2.5 med %d" % (g[0], g[1], len(rs), fr, modes, j5, j100, "%.2f [%.2f-%.2f]" % (S.median(jx), min(jx), max(jx)) if jx else "-", S.median([len(s) for s in sets])))
    s_sets = {g: [r["slowsets"].get("2.50", set()) for r in grp[g]] for g in grp if g[2] == 20.0}
    print("  cross-arm J (2.5 MiB slow sets, median over pairs):")
    ks = sorted(s_sets)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            if a[0] != b[0]: continue
            jj = [J(x, y) for x in s_sets[a] for y in s_sets[b]]
            print("    %s %s ~ %s: %.2f" % (a[0], a[1], b[1], S.median(jj)))

    print("\n== S5a within-process home agreement 20 vs 100 MiB (pooled hops; chance = pN^2+pF^2)")
    for g in sorted(grp, key=lambda g: (g[0], g[2], g[1])):
        s_, t_, n_, f_ = (sum(r["r8"][i] for r in grp[g]) for i in range(4))
        if t_: print("  %-5s %-3s V=%-5s agree %.3f chance %.3f n_hops=%d runs=%d per-run %s" % (g[0], g[1], g[2], s_ / t_, (n_ / t_) ** 2 + (f_ / t_) ** 2, t_, len(grp[g]), summ([r["r8"][0] / r["r8"][1] for r in grp[g] if r["r8"][1]])))
    print("\n== S5b near_frac per process vs hi/lo state (hi = warm_delta>=406)")
    for gpu in sorted({gid(r) for r in use}):
        rs = [r for r in use if gid(r) == gpu and r["nf"] is not None and r["wd"] is not None]
        if not rs: continue
        uni = lambda r: r["nf"] >= 0.95
        a = sum(uni(r) and r["wd"] >= 406 for r in rs); b = sum(uni(r) and r["wd"] < 406 for r in rs)
        c = sum(not uni(r) and r["wd"] >= 406 for r in rs); d = sum(not uni(r) and r["wd"] < 406 for r in rs)
        print("  %-5s n=%-3d near_frac values %s | 2x2 [nf>=.95: hi %d lo %d] [nf<.95: hi %d lo %d] Fisher p=%.3g" % (gpu, len(rs), dict(Counter(round(r["nf"], 2) for r in rs).most_common(6)), a, b, c, d, fisher(a, b, c, d)))
    print("\n== S5c per-home W50 (homes from the run's own 100 MiB class), median over runs")
    for g in sorted(grp, key=lambda g: (g[0], g[2], g[1])):
        rs = grp[g]; gap = [r["w50F"] - r["w50N"] for r in rs if r["w50F"] is not None and r["w50N"] is not None]
        print("  %-5s %-3s V=%-5s near %s | far %s | far-near %s" % (g[0], g[1], g[2], summ([r["w50N"] for r in rs], 2), summ([r["w50F"] for r in rs], 2), summ(gap, 2)))
    print("\n== S5d remote-hit fraction (440-540) at 2.5 vs 5 MiB: all hops / far-homed / near-homed (median over runs, V=20)")
    for g in sorted(k for k in grp if k[2] == 20.0):
        rs = grp[g]
        def m(k, i): v = [r["rem"][k][i] for r in rs if r["rem"].get(k) and r["rem"][k][i] is not None]; return S.median(v) if v else float("nan")
        print("  %-5s %-3s 2.5: %.3f / %.3f / %.3f   5.0: %.3f / %.3f / %.3f" % (g[0], g[1], m("2.50", 0), m("2.50", 1), m("2.50", 2), m("5.00", 0), m("5.00", 1), m("5.00", 2)))

    print("\n== S6 hi/lo state observables (median per state), per GPU/arm at V=20 where present")
    for g in sorted(grp, key=lambda g: (g[0], g[2], g[1])):
        rs = [r for r in grp[g] if r["wd"] is not None]
        hi = [r for r in rs if r["wd"] >= 406]; lo = [r for r in rs if r["wd"] < 406]
        f = lambda xs, k: "%.2f" % S.median([x[k] for x in xs if x[k] is not None]) if any(x[k] is not None for x in xs) else "-"
        fw = lambda xs: "%.3f" % S.median([x["w50"][540] for x in xs if x["w50"][540] is not None]) if any(x["w50"][540] is not None for x in xs) else "-"
        print("  %-5s %-3s V=%-5s hi n=%d wd %s solo %s coex %s wall %s W50 %s nf %s | lo n=%d wd %s solo %s coex %s wall %s W50 %s nf %s" % (
            g[0], g[1], g[2], len(hi), f(hi, "wd"), f(hi, "solo"), f(hi, "coex"), f(hi, "wall"), fw(hi), f(hi, "nf"),
            len(lo), f(lo, "wd"), f(lo, "solo"), f(lo, "coex"), f(lo, "wall"), fw(lo), f(lo, "nf")))

    print("\n== S7 V-sweep (A/1, s arm): OLS slope of W50 on V over runs; 95% bootstrap over runs within V (2000, seed 1)")
    vs = [r for r in use if r["src"].startswith("g01v")]
    for kname, getter in (("raw540", lambda r: r["w50"][540]), ("slow-excl", lambda r: r["w50x"])):
        pts = [(r["V"], getter(r)) for r in vs if getter(r) is not None]
        def slope(p):
            mx = S.mean(x for x, _ in p); my = S.mean(y for _, y in p); sxx = sum((x - mx) ** 2 for x, _ in p)
            b = sum((x - mx) * (y - my) for x, y in p) / sxx; return b, my - b * mx
        by = defaultdict(list); [by[x].append(y) for x, y in pts]
        b, a = slope(pts); random.seed(1)
        bs = sorted(slope([(x, random.choice(ys)) for x, ys in by.items() for _ in ys])[0] for _ in range(2000))
        print("  %-9s slope %.3f (95%% %.3f..%.3f) intercept %.2f  n=%d  per-V medians %s" % (kname, b, bs[50], bs[1949], a, len(pts), {x: round(S.median(y), 3) for x, y in sorted(by.items())}))
        print("            W50 + 0.375V per V: %s   W50 + V/2 per V: %s" % ({x: round(S.median(y) + .375 * x, 2) for x, y in sorted(by.items())}, {x: round(S.median(y) + .5 * x, 2) for x, y in sorted(by.items())}))
    print("  chains per V (victim_path prefix):", dict(Counter((r["V"], r["path"]) for r in vs)))

    print("\n== S8 rate and dose at 20 MiB (points.tsv; rate = rounds_total / stressor window; dose assumes uniform rate)")
    for g in sorted(k for k in grp if k[2] == 20.0):
        rs = [r for r in grp[g] if r["rate20"] is not None]
        if not rs: print("  %-5s %-3s no points.tsv (rate/dose NOT IN DATA)" % g[:2]); continue
        print("  %-5s %-3s n=%-3d rate rounds/us %s | dose(rounds in victim window) %s | overlap %s | miss@20 %s" % (g[0], g[1], len(rs), summ([r["rate20"] for r in rs], 1), summ([r["dose20"] for r in rs], 0), summ([r["ovl20"] for r in rs], 3), summ([r["m20"] for r in rs], 3)))
    print("\n== miss@20 MiB by GPU/arm (V=20), all sources")
    for g in sorted(k for k in grp if k[2] == 20.0): print("  %-5s %-3s %s" % (g[0], g[1], summ([r["m20"] for r in grp[g]], 3)))

if __name__ == "__main__":
    main()
