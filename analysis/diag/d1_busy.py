#!/usr/bin/env python3
"""D1 neighbour liveness summary (2026-11-29, organiser entry 29). DIAGNOSTIC: no prereg verdict, no registered effect.

Two uses, same reading of a runner batch dir (index.csv -> subdir -> results.csv be_busy_frac on co rows, asserts.txt FAIL lines):
  d1_busy.py --preflight BATCH : one line for run_gated.pbs's D1 preflight gate:
        "PF procs=P blocks=N min=x median=y fail_liveness=K"  (K = '^FAIL GEMM_LIVENESS block=' lines: the existing per-block
        duty-100 floor, pairs.cu GEMM_LIVENESS / live_valid; nothing is re-thresholded here).
  d1_busy.py BATCH             : DIAG_D1 summary per cell: n procs, blocks, min / p10 / median be_busy_frac, FAIL counts for
        GEMM_LIVENESS, GEMM_LIVENESS_BLOCK, G4_OVERLAP; labels. Prints "DIAGNOSTIC (no verdict)". Never scores anything.
  d1_busy.py --selftest
Every process is read regardless of tenant label (a liveness dropout is the question, not the measurement pool).
"""
import csv, json, os, sys, tempfile

FAILS = ("GEMM_LIVENESS", "GEMM_LIVENESS_BLOCK", "G4_OVERLAP")


def fnum(s):
    try:
        v = float(s)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def quant(xs, q):   # nearest-rank on the sorted list; None when empty
    if not xs: return None
    s = sorted(xs); k = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return s[k]


def procs(batch):   # [(cell, label, subdir path)]
    out, ix = [], os.path.join(batch, "index.csv")
    if os.path.isfile(ix):
        for r in csv.DictReader(open(ix)):
            d = os.path.join(batch, r.get("subdir", ""))
            if r.get("subdir") and os.path.isdir(d): out.append((r.get("cell", "?"), r.get("label", "?"), d))
    return out


def read_proc(d):
    busy, fails = [], {k: 0 for k in FAILS}
    rp = os.path.join(d, "results.csv")
    if os.path.isfile(rp):
        for x in csv.DictReader(open(rp)):
            if x.get("phase") == "co":
                v = fnum(x.get("be_busy_frac"))
                if v is not None: busy.append(v)
    ap = os.path.join(d, "asserts.txt")
    if os.path.isfile(ap):
        for ln in open(ap):
            for k in FAILS:
                if ln.startswith("FAIL " + k + " "): fails[k] += 1
    return busy, fails, os.path.isfile(rp)


def f4(v): return "NA" if v is None else "%.4f" % v


def preflight(batch):
    P = procs(batch); allb, k, n_ok = [], 0, 0
    for _, _, d in P:
        b, f, ok = read_proc(d); allb += b; n_ok += ok
        k += sum(1 for ln in (open(os.path.join(d, "asserts.txt")) if os.path.isfile(os.path.join(d, "asserts.txt")) else [])
                 if ln.startswith("FAIL GEMM_LIVENESS block="))
    return "PF procs=%d blocks=%d min=%s median=%s fail_liveness=%d" % (n_ok, len(allb), f4(min(allb) if allb else None),
                                                                        f4(quant(allb, 0.5)), k)


def summary(batch):
    by = {}
    for c, lab, d in procs(batch):
        e = by.setdefault(c, {"n": 0, "busy": [], "fails": {k: 0 for k in FAILS}, "labels": {}})
        b, f, ok = read_proc(d)
        e["n"] += ok; e["busy"] += b; e["labels"][lab] = e["labels"].get(lab, 0) + 1
        for k in FAILS: e["fails"][k] += f[k]
    lines = ["DIAGNOSTIC (no verdict) D1 liveness batch=%s" % os.path.basename(os.path.normpath(batch)),
             "cell n blocks min p10 median FAIL_GEMM_LIVENESS FAIL_GEMM_LIVENESS_BLOCK FAIL_G4_OVERLAP labels"]
    for c in sorted(by):
        e = by[c]; b = e["busy"]
        lines.append("%s %d %d %s %s %s %d %d %d %s" % (c, e["n"], len(b), f4(min(b) if b else None), f4(quant(b, 0.1)),
                     f4(quant(b, 0.5)), e["fails"]["GEMM_LIVENESS"], e["fails"]["GEMM_LIVENESS_BLOCK"], e["fails"]["G4_OVERLAP"],
                     ",".join("%s:%d" % kv for kv in sorted(e["labels"].items()))))
    return "\n".join(lines)


def mkbatch(root, cells):   # cells: {cell: [(busy list, n FAIL GEMM_LIVENESS block lines)]}
    os.makedirs(root); rows, i = [], 0
    for c, ps in cells.items():
        for busy, nf in ps:
            i += 1; sub = "%04d_%s" % (i, c); d = os.path.join(root, sub); os.makedirs(d)
            with open(os.path.join(d, "results.csv"), "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["block", "phase", "be_busy_frac"])
                w.writerow([0, "solo", ""])
                for j, v in enumerate(busy): w.writerow([j + 1, "co", v])
            with open(os.path.join(d, "asserts.txt"), "w") as fh:
                for j in range(nf): fh.write("FAIL GEMM_LIVENESS block=%d be_busy_frac=0.0000 realised_on_frac=1.0000\n" % (j + 1))
                fh.write("INFO GEMM_LIVENESS_AGGREGATE_BELOW process: x\n")
            rows.append([c, sub, "CLEAN", "OK"])
    with open(os.path.join(root, "index.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["cell", "subdir", "label", "status"]); w.writerows(rows)


def stall_check(batch):   # json.load every <batch>/*/meta.json; d1_stall must be {"set": false}; missing or unparsable = not recorded
    n = unset = sset = norec = 0
    for sub in sorted(os.listdir(batch)) if os.path.isdir(batch) else []:
        p = os.path.join(batch, sub, "meta.json")
        if not os.path.isfile(p): continue
        n += 1
        try: d = json.load(open(p)).get("d1_stall")
        except (ValueError, OSError): d = None
        if isinstance(d, dict) and d.get("set") is False: unset += 1
        elif isinstance(d, dict) and d.get("set") is True: sset += 1
        else: norec += 1
    return "STALL meta=%d unset=%d set=%d not_recorded=%d" % (n, unset, sset, norec)


REAL_META = ('{\n  "args": "--mode pilot --hp copy64 --be gateup1",\n  "cell": "T1S_p_gu1",\n  "mode": "pilot",\n'
             '  "d1_stall": %s,\n  "binhash": "0123456789abcdef",\n  "warmup": {"warmup_s":2.5,"settled":true,"samples":40},\n'
             '  "asserts_fail": 0\n}\n')   # pairs.cu write_meta layout ('  "key": value', one per line); not copied from a cluster batch


def selftest():
    t = tempfile.mkdtemp(); ok = []
    sb = os.path.join(t, "stallmeta"); os.makedirs(sb)
    for i, v in enumerate(['{"set":false}', '{"set":true,"us":2000}', None, "BROKEN"]):
        os.makedirs(os.path.join(sb, "p%d" % i))
        with open(os.path.join(sb, "p%d" % i, "meta.json"), "w") as fh:
            fh.write(REAL_META.replace('  "d1_stall": %s,\n', "") if v is None else ("{not json" if v == "BROKEN" else REAL_META % v))
    r = stall_check(sb)
    ok.append(("stall_check_real_format", r == "STALL meta=4 unset=1 set=1 not_recorded=2", r))
    mkbatch(os.path.join(t, "clean"), {"PF_d1": [([0.92, 0.95, 0.91], 0)]})
    r = preflight(os.path.join(t, "clean"))
    ok.append(("preflight_clean", r == "PF procs=1 blocks=3 min=0.9100 median=0.9200 fail_liveness=0", r))
    mkbatch(os.path.join(t, "stall"), {"PF_d1": [([0.04, 0.0, 0.92], 2)]})
    r = preflight(os.path.join(t, "stall"))
    ok.append(("preflight_stall", r == "PF procs=1 blocks=3 min=0.0000 median=0.0400 fail_liveness=2", r))
    os.makedirs(os.path.join(t, "empty"))
    r = preflight(os.path.join(t, "empty"))
    ok.append(("preflight_no_output", r.startswith("PF procs=0 blocks=0 min=NA"), r))
    mkbatch(os.path.join(t, "diag"), {"DIAG_g_gu1": [([0.9, 0.95], 0), ([0.0, 0.93], 1)], "DIAG_p_gu256": [([0.97] * 10, 0)]})
    s = summary(os.path.join(t, "diag"))
    ok.append(("diag_lines", "DIAG_g_gu1 2 4 0.0000 0.0000 0.9300 1 0 0 CLEAN:2" in s and "DIAG_p_gu256 1 10 0.9700" in s
               and "no verdict" in s and "VERDICT" not in s.upper().replace("NO VERDICT", ""), s))
    for n, g, r in ok: print("SELFTEST %s %s%s" % (n, "PASS" if g else "FAIL", "" if g else " got: " + r.replace("\n", " | ")))
    good = all(g for _, g, _ in ok); print("SELFTEST PASS" if good else "SELFTEST FAIL"); return 0 if good else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--selftest"]: sys.exit(selftest())
    if len(a) == 2 and a[0] == "--preflight": print(preflight(a[1])); sys.exit(0)
    if len(a) == 2 and a[0] == "--stall-check": print(stall_check(a[1])); sys.exit(0)
    if len(a) == 1: print(summary(a[0])); sys.exit(0)
    print("usage: d1_busy.py --preflight BATCH | BATCH | --selftest", file=sys.stderr); sys.exit(2)
