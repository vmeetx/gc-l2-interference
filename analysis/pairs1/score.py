#!/usr/bin/env python3
"""PAIRS1 confirmatory scoring (prereg docs/prereg/PAIRS1_2026-11-05.md, binding c0a49bf, amendments 1-4c).

Written, committed and hashed (SHA256SUMS) before any PAIRS1 batch is scored. Standard library only, plus the
sibling diagnostics.py (hashed in the same SHA256SUMS) whose loading and boot_ci conventions are reused so the
two scripts agree on the same data.

    python3 score.py BATCH_DIR --out OUT_DIR [--seed 1] [--boot 10000]
    python3 score.py --selftest

Read-only on BATCH_DIR. Unit = one process (card l.23). ab modes (sens/matched/real): one value per process from
its summary row (pairs.cu:1236-1244). sampler/persist/onset write no summary row: per process dN = mean co
miss_frac - mean solo miss_frac and dQ = the same for hit_med_cyc (card l.18 readouts; l.23 reps averaged
within a process), co rows with be_after_walk == 1 dropped (l.97, 3g); be_busy_frac there is descriptive (4c).

Registered tests (card line numbers):
  T1      primary twin gap g = dB - dA, copy16, persist off: PASS iff g >= 0.10 and g > 2 x CI half-width (l.27)
  S1..S5  secondary, Holm-corrected together (l.28): twin gap copy8, copy12; mechanism dN(B) - dN(A) >= 0.20;
          cause g_real <= 0.5 g_off and g_placebo >= 0.75 g_off; C1 share (dB - dA)/dB copy16 > 2 x hw
  L1, L2  second lever (l.79, l.92): be-window streaming alone, and with persist real; scored like 'cause'
  TWIN_ID twin identity from every footprint_sweep pair.json (l.29, l.42); twin-cell processes governed by an
          invalid pair.json are excluded (pair_invalid)
  CLK_*   matched-pair clock check (l.119), identical to diagnostics.d_twin_clock: raw if twin clocks agree
          within 1%, else clock-corrected
  C2_*    C2 bound |dB - dA|/2 (l.8): min error of any solo-profile predictor on this pair
Interpretations where the card is silent (listed in summary.txt):
  * Holm needs p-values; the card gives point rules. p = one-sided bootstrap p against the rule's threshold,
    (1 + #replicates on the null side) / (B + 1); a two-part rule takes the larger p. A secondary PASSes iff its
    point rule holds AND its Holm-adjusted p <= 0.05; non-computable members keep p = 1 in the family of 5.
  * copy8 / copy12 twin gaps reuse the primary threshold g >= 0.10.
  * L1/L2 are not in the Holm family (the card does not place them); decided at one-sided p <= 0.05.
  * A test using a cell with < 8 included processes is NOT_CONFIRMATORY (l.23), never PASS.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("pairs1_diagnostics", os.path.join(HERE, "diagnostics.py"))
diag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diag)

BINHASH = "513df089f84ae1c1"
BINDING = "c0a49bf"
PLANNED_HOSTS = {"gpu01", "gpu02"}   # card l.65 (the only nodes the card names)
OK_LABELS = diag.OK_LABELS
AB_MODES = {"sens", "matched", "real"}
SAMPLER_MODES = {"sampler", "persist", "onset"}
CUBLAS_BE = re.compile(r"^(gateup\d+|down\d+|gemm4096|prefill_gateup)$")   # run_pairs.sh:454
STRUCTURAL = {"G4_OVERLAP", "SMIDS_DISJOINT", "SPLIT_A", "SPLIT_B"}         # 14k, run_pairs.sh:881
STATUSES = ["OK", "ASSERT_FAIL", "CUDA_ERROR", "CRASH", "TIMEOUT", "NO_OUTPUT", "USAGE", "SKIPPED"]
GATES = [  # cell, gate, verdict token in gate.txt, meta key, consequence (card)
    ("gate_cublas", "G2a", "G2", "gate_G2", "FAIL -> cuBLAS cells flagged G2_FAIL, still run; included, sensitivity excludes (l.34, l.112)"),
    ("gate_isolation", "G11", "G11", "gate_G11", "FAIL -> slowdown cells flagged G11_FAIL, stop after cycle 1; tests VOID (l.87)"),
    ("gate_primary", "G2b", "G2b", "gate_G2b", "descriptive (l.35)"),
    ("footprint_sweep", "PAIR", "PAIR", "pair_json", "INVALID -> twin cells skipped; voids C2 tests (l.29, l.42)"),
]
ASSERT_GATES = [
    ("G3_ALGO_FIXED", "FAIL excludes (l.36)"), ("G4_OVERLAP", "FAIL excludes (l.37)"),
    ("G7_CLOCK_DRIFT", "FAIL only > 10% drift, excludes (l.118)"), ("CANARY_SMIDS", "FAIL excludes (l.126)"),
    ("GEMM_LIVENESS", "duty 100 per block, FAIL excludes (l.104)"),
    ("GEMM_LIVENESS_BLOCK", "duty < 100 zero-GEMM block excludes (l.130)"),
    ("SMIDS_DISJOINT", "structural (l.105)"), ("SPLIT_A", "structural (l.105)"), ("SPLIT_B", "structural (l.105)")]
ALPHA = 0.05
MIN_N = 8
fnum, mean = diag.fnum, diag.mean


# ---------------------------------------------------------------------------------------------- io
def read_lines(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return [ln.rstrip("\r\n") for ln in f]


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def fmt(x):
    if x is None:
        return ""
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return "%.6g" % x
    return str(x)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(r.get(h)) for h in header])


def parse_args_line(s):
    """meta.json 'args' (pairs.cu:1664-1670, 1728): '--k v' pairs; a flag without a value maps to '1'."""
    toks, out, i = (s or "").split(), {}, 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("--"):
            if i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                out[t[2:]] = toks[i + 1]; i += 2; continue
            out[t[2:]] = "1"
        i += 1
    return out


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- loading
def load(batch):
    idx = diag.read_csv(os.path.join(batch, "index.csv"))
    if not idx:
        sys.exit("score.py: no index.csv in " + batch)
    procs = []
    for i, row in enumerate(idx):
        p = {"i": i, "row": row, "cell": row.get("cell", ""), "subdir": row.get("subdir", ""),
             "status": row.get("status", ""), "label": row.get("label", ""), "cycle": row.get("cycle", ""),
             "flags": set(x for x in (row.get("flags") or "").split(";") if x),
             "meta": None, "results": None, "asserts": None, "gate_line": None, "pair": None}
        sub = p["subdir"]
        if sub and sub != "-":
            d = os.path.join(batch, sub)
            p["meta"] = read_json(os.path.join(d, "meta.json"))
            p["results"] = diag.read_csv(os.path.join(d, "results.csv")) if os.path.exists(os.path.join(d, "results.csv")) else None
            p["asserts"] = read_lines(os.path.join(d, "asserts.txt"))
            gl = read_lines(os.path.join(d, "gate.txt"))
            p["gate_line"] = gl[0] if gl else None
            p["pair"] = read_json(os.path.join(d, "pair.json"))
        procs.append(p)
    return procs, read_json(os.path.join(batch, "pair.json"))


def summary_row(p):
    for r in p["results"] or []:
        if r.get("phase") == "summary":
            return r
    return None


def conditions(p):
    """Conditions from the results columns (never from the cell name)."""
    rs = p["results"] or []
    r = summary_row(p) or (rs[0] if rs else {})
    c = {k: (r.get(k) or "") for k in ("mode", "hp", "be", "persist", "duty_pct", "split_a", "be_window")}
    c["be_window"] = c["be_window"] or "off"
    c["persist"] = c["persist"] or "off"
    c["duty_pct"] = c["duty_pct"] or "100"
    return c


def assert_fails(p):
    return [ln.split()[1] if len(ln.split()) > 1 else "?" for ln in (p["asserts"] or []) if ln.startswith("FAIL")]


def effects(p, c):
    e = {}
    rs = p["results"] or []
    r0 = rs[0] if rs else {}
    for k in ("P_set_MiB", "P_readback_A_MiB", "P_readback_B_MiB"):
        e[k] = fnum(r0.get(k))
    if c["mode"] in AB_MODES:
        s = summary_row(p) or {}
        for k in ("slowdown", "slowdown_clockcorr", "clock_ratio_A", "clock_ratio_B", "be_busy_frac", "duty_on_frac"):
            e[k] = fnum(s.get(k))
        e["be_valid"] = s.get("be_valid", "")
        e["has_summary"] = bool(s)
    elif c["mode"] in SAMPLER_MODES:
        co = [r for r in rs if r.get("phase") == "co" and r.get("be_after_walk") != "1"]
        solo = [r for r in rs if r.get("phase") == "solo"]
        def m(rows, k):
            v = [x for x in (fnum(r.get(k)) for r in rows) if x is not None]
            return mean(v) if v else None
        e["miss_co"], e["miss_solo"] = m(co, "miss_frac"), m(solo, "miss_frac")
        e["dN"] = None if e["miss_co"] is None or e["miss_solo"] is None else e["miss_co"] - e["miss_solo"]
        qc, qs = m(co, "hit_med_cyc"), m(solo, "hit_med_cyc")
        e["dQ"] = None if qc is None or qs is None else qc - qs
        ic, is_ = m(co, "inwin_miss_share"), m(solo, "inwin_miss_share")
        e["d_inwin"] = None if ic is None or is_ is None else ic - is_
        bb = [fnum(r.get("be_busy_frac")) for r in co]
        e["be_busy_frac"] = mean([x for x in bb if x is not None])   # descriptive (4c)
    return e


def mismatches(p, c):
    out = []
    m = p["meta"] or {}
    a = parse_args_line(m.get("args", ""))
    def chk(field, col, arg):
        if str(col) != str(arg):
            out.append((field, col, arg))
    chk("cell(meta vs index)", m.get("cell", ""), p["cell"])
    chk("mode", c["mode"], a.get("mode", m.get("mode", "")))
    if "hp" in a:
        chk("hp", c["hp"], a["hp"])
    if c["mode"] != "persist":
        chk("be", c["be"], a.get("be", "none"))
    chk("duty_pct", c["duty_pct"], a.get("duty", "100"))
    if "tiny" not in a:
        chk("split_a", c["split_a"], a.get("split-a", "40"))
    if c["mode"] in AB_MODES:
        chk("persist", c["persist"], a.get("persist", "off"))
        chk("be_window", c["be_window"], a.get("be-window", "off"))
    return out


def include(p, c, e, excl_flagged=False):
    """First failing inclusion rule, or None. G2_FAIL/G11_FAIL flagged processes are included (card l.34: flagged,
    still run); excl_flagged=True is the sensitivity analysis."""
    if "smoke" in p["flags"] or p["cycle"] == "0":
        return "smoke_run"
    fails = assert_fails(p)
    if p["status"] != "OK":
        return "status_" + (p["status"] or "EMPTY") + ((":" + fails[0]) if fails else "")
    if p["label"] not in OK_LABELS:
        return "label_" + (p["label"] or "EMPTY")
    if p["meta"] is None or p["results"] is None or p["asserts"] is None:
        return "missing_files"
    if fails:
        return "assert_FAIL:" + fails[0]
    for fl in ("G2_FAIL", "G11_FAIL"):   # run_pairs.sh:844-849 cell_flags()
        if excl_flagged and fl in p["flags"]:
            return "flag_" + fl
    if e.get("be_valid", "") not in ("", "1"):   # B2: only where the summary row carries it
        return "be_valid"
    if p["meta"].get("binhash") != BINHASH:
        return "binhash"
    if (p["meta"].get("prereg") or {}).get("binding") != BINDING:
        return "prereg_binding"
    if c["mode"] in AB_MODES and (not e.get("has_summary") or e.get("slowdown") is None):
        return "missing_effect"
    if c["mode"] in ("sampler", "persist") and e.get("dN") is None:
        return "missing_effect"
    if c["mode"] not in AB_MODES | SAMPLER_MODES:
        return "mode_" + (c["mode"] or "EMPTY")
    return None


# ---------------------------------------------------------------------------------------------- bootstrap
def pct(reps, B):
    """diagnostics.py convention: bs[int(a/2*B)], bs[min(B-1, int((1-a/2)*B))]."""
    bs = sorted(reps)
    if not bs:
        return None, None
    n = len(bs)
    return bs[int(ALPHA / 2 * n)], bs[min(n - 1, int((1 - ALPHA / 2) * n))]


def joint_boot(lists, f, B, seed):
    """One rng per statistic, each cell resampled independently per replicate (generalises diagnostics gap_ci)."""
    rng = random.Random(seed)
    reps = []
    for _ in range(B):
        ms = [mean([x[rng.randrange(len(x))] for _ in x]) for x in lists]
        v = f(ms)
        if v is not None:
            reps.append(v)
    return reps


def twin_group(small, large, B, seed):
    """Exactly diagnostics.d_twin_clock (4b 16d) for one group, keeping the replicates."""
    def col(ps, k):
        return [p["e"].get(k) for p in ps]
    ca = [x for x in col(small, "clock_ratio_A") if x]
    cb = [x for x in col(large, "clock_ratio_A") if x]
    agree = (abs(mean(cb) / mean(ca) - 1.0) <= 0.01) if ca and cb else None
    da = [x for x in col(small, "slowdown") if x is not None]
    db = [x for x in col(large, "slowdown") if x is not None]
    ea = [x for x in col(small, "slowdown_clockcorr") if x is not None]
    eb = [x for x in col(large, "slowdown_clockcorr") if x is not None]
    rng = random.Random(seed)
    def gap_ci(xa, xb):
        if not xa or not xb:
            return None
        reps = [mean([xb[rng.randrange(len(xb))] for _ in xb]) - mean([xa[rng.randrange(len(xa))] for _ in xa])
                for _ in range(B)]
        bs = sorted(reps)
        return {"g": mean(xb) - mean(xa), "lo": bs[int(0.025 * B)], "hi": bs[min(B - 1, int(0.975 * B))], "reps": reps}
    raw, cc = gap_ci(da, db), gap_ci(ea, eb)
    return {"agree": agree, "clk_A": mean(ca) if ca else None, "clk_B": mean(cb) if cb else None,
            "slowdown": raw, "slowdown_clockcorr": cc, "column": "slowdown" if agree else "slowdown_clockcorr"}


def p_one_sided(reps, thr, side="ge"):
    if not reps:
        return None
    bad = sum(1 for x in reps if (x < thr if side == "ge" else x > thr))
    return (1 + bad) / (len(reps) + 1)


def holm(ps):
    q = [1.0 if p is None else p for p in ps]
    order = sorted(range(len(q)), key=lambda i: (q[i], i))
    m, adj, run = len(q), [0.0] * len(q), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * q[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------------------------------------- gates
def gate_verdicts(procs):
    rows, eff = [], {}
    for gcell, gname, tok, mkey, cons in GATES:
        last = None
        percyc = {}
        for p in procs:
            if p["cell"] != gcell or "gate" not in p["flags"]:
                continue
            line = p["gate_line"] or ((summary_row(p) or {}).get("note", "") if p["results"] else "")
            t = (line or "").split()
            verdict = t[1] if len(t) > 1 and t[0] == tok else None
            mv = (p["meta"] or {}).get(mkey) if p["meta"] else None
            if gname == "PAIR":
                pj = p["pair"] if p["pair"] is not None else (json.loads(mv) if isinstance(mv, str) else mv)
                mpass, mval = (pj or {}).get("valid"), (pj or {}).get("rate_ratio")
            else:
                mpass = (mv or {}).get("pass") if isinstance(mv, dict) else None
                mval = (mv or {}).get("ratio", (mv or {}).get("slowdown")) if isinstance(mv, dict) else None
            structural = [f for f in assert_fails(p) if f in STRUCTURAL]
            counted = p["label"] in OK_LABELS and not structural and verdict is not None
            note = []
            if structural:
                note.append("structural FAIL " + structural[0] + " (14k)")
            if p["label"] not in OK_LABELS:
                note.append("label " + p["label"] + " (14a)")
            if verdict and mpass is not None and gname != "G2b" and (verdict in ("PASS", "VALID")) != bool(mpass):
                note.append("gate.txt vs meta disagree")
            rows.append({"gate": gname, "cycle": p["cycle"], "subdir": p["subdir"], "verdict": verdict or "NONE",
                         "meta_pass": mpass, "meta_value": fnum(mval), "counted": counted, "consequence": cons,
                         "note": "; ".join(note), "pair": p["pair"] if gname == "PAIR" else None, "i": p["i"]})
            if counted:
                last = verdict
                percyc[p["cycle"]] = verdict
        default = {"G2b": "NONE", "PAIR": "INVALID"}.get(gname, "FAIL")   # 14a: no verdict counts as FAIL
        eff[gname] = {"verdict": last or default, "per_cycle": percyc, "consequence": cons}
    return rows, eff


# ---------------------------------------------------------------------------------------------- scoring
def score(batch, out_dir, seed, B, excl_flagged=False):
    """out_dir None: compute only (used for the flagged-excluded sensitivity pass)."""
    procs, batch_pair = load(batch)
    gate_rows, geff = gate_verdicts(procs)
    sweeps = [g for g in gate_rows if g["gate"] == "PAIR" and g["counted"]]

    def governing_pair(p):
        prior = [g for g in sweeps if g["i"] < p["i"]]
        if prior:
            return prior[-1]
        return None

    data, excl, mism, gates = [], [], [], []
    status_counts = Counter()
    for p in procs:
        c = conditions(p) if p["results"] is not None else {}
        p["c"], p["e"] = c, (effects(p, c) if c else {})
        if "gate" in p["flags"]:
            gates.append(p)
            continue
        st = p["status"] or "EMPTY"
        status_counts[st + (":" + ";".join(sorted(p["flags"])) if st == "SKIPPED" and p["flags"] else "")] += 1
        if c:
            reason = include(p, c, p["e"], excl_flagged)
        elif "smoke" in p["flags"] or p["cycle"] == "0":
            reason = "smoke_run"
        else:
            reason = "status_" + st if st != "OK" else "missing_files"
        if not reason and c.get("be") in ("small", "large"):
            gp = governing_pair(p)
            if gp is None:
                if not (sweeps or (batch_pair or {}).get("valid") is True):
                    reason = "pair_invalid"
            elif gp["verdict"] != "VALID":
                reason = "pair_invalid"
            p["pair_cycle"] = gp["cycle"] if gp else "batch"
        if c and p["meta"] is not None:
            for fld, col, arg in mismatches(p, c):
                mism.append({"subdir": p["subdir"], "cell": p["cell"], "field": fld, "column": col, "args": arg})
        p["reason"] = reason
        if reason:
            excl.append({"subdir": p["subdir"], "cell": p["cell"], "reason": reason})
        else:
            data.append(p)

    cells = {}
    for p in data:   # index order (diagnostics.py convention)
        cells.setdefault(p["cell"], []).append(p)
    ckeys = ("mode", "hp", "be", "persist", "duty_pct", "split_a", "be_window")
    cellcond = {}
    for cell, ps in sorted(cells.items()):
        tuples = sorted({tuple(p["c"][k] for k in ckeys) for p in ps})
        cellcond[cell] = dict(zip(ckeys, tuples[0]))
        if len(tuples) > 1:
            mism.append({"subdir": "*", "cell": cell, "field": "conditions differ within cell",
                         "column": " | ".join("/".join(t) for t in tuples), "args": ""})

    def find(**kw):
        kw.setdefault("duty_pct", "100"); kw.setdefault("split_a", "40"); kw.setdefault("be_window", "off")
        hits = [cl for cl, cc in sorted(cellcond.items()) if all(cc.get(k) == v for k, v in kw.items())]
        if len(hits) == 1:
            return hits[0], None
        return None, ("no cell with " if not hits else "ambiguous cells for ") + \
            ",".join("%s=%s" % kv for kv in sorted(kw.items()) if kv[0] not in ("duty_pct", "split_a")) + \
            (" (" + " ".join(hits) + ")" if hits else "")

    def n(cell):
        return len(cells.get(cell, []))

    def vals(cell, key):
        return [p["e"][key] for p in cells.get(cell, []) if p["e"].get(key) is not None]

    def small_n(*cs):
        lo = [c for c in cs if n(c) < MIN_N]
        return ("n<%d (l.23): " % MIN_N + " ".join("%s=%d" % (c, n(c)) for c in lo)) if lo else ""

    # twin groups (16d) -- identical to diagnostics.d_twin_clock
    groups = {}
    for cell, cc in sorted(cellcond.items()):
        if cc["mode"] == "matched" and cc["be"] in ("small", "large"):
            groups.setdefault((cc["hp"], cc["persist"], cc["be_window"]), {})[cc["be"]] = cell
    twins = {}
    for key, gcells in sorted(groups.items()):
        if "small" in gcells and "large" in gcells:
            twins[key] = dict(twin_group(cells[gcells["small"]], cells[gcells["large"]], B, seed),
                              small=gcells["small"], large=gcells["large"])

    tests = []
    for key, t in sorted(twins.items()):
        r = (t["clk_B"] / t["clk_A"] - 1.0) if t["clk_A"] and t["clk_B"] else None
        tests.append({"test": "CLK_%s_%s_%s" % key, "family": "16d (l.119)", "cells": t["small"] + " " + t["large"],
                      "column": "clock_ratio_A", "statistic": r, "threshold": "|B/A - 1| <= 0.01",
                      "decision": {True: "PASS", False: "FAIL", None: "NOT_COMPUTABLE"}[t["agree"]],
                      "note": "gap scored %s" % ("raw" if t["agree"] else "clock-corrected")})

    def other(col):
        return "slowdown_clockcorr" if col == "slowdown" else "slowdown"

    def gap_test(name, family, hp, thr, primary):
        row = {"test": name, "family": family, "threshold": "g >= %.2f" % thr + (" and g > 2*hw" if primary else "")}
        t = twins.get((hp, "off", "off"))
        if not t:
            row.update(decision="NOT_COMPUTABLE", note="no twin pair for %s persist off" % hp); return row, None
        col = t["column"]
        g, g2 = t[col], t[other(col)]
        if not g:
            row.update(decision="NOT_COMPUTABLE", note="no %s values" % col); return row, None
        hw = (g["hi"] - g["lo"]) / 2
        rule = g["g"] >= thr and (g["g"] > 2 * hw if primary else True)
        note = "%s=%s CI[%s,%s]; hw=%s; nA=%d nB=%d" % (other(col), fmt(g2 and g2["g"]), fmt(g2 and g2["lo"]),
                                                       fmt(g2 and g2["hi"]), fmt(hw), n(t["small"]), n(t["large"]))
        row.update(cells=t["small"] + " " + t["large"], column=col, statistic=g["g"], ci_lo=g["lo"], ci_hi=g["hi"],
                   p=p_one_sided(g["reps"], thr), rule=rule, note=note)
        sn = small_n(t["small"], t["large"])
        if sn:
            row.update(decision="NOT_CONFIRMATORY", note=sn + "; " + note)
        return row, rule

    t1, rule = gap_test("T1_primary_gap_copy16", "primary (l.27)", "copy16", 0.10, True)
    if "decision" not in t1:
        t1["decision"] = "PASS" if rule else "FAIL"
    tests.append(t1)

    fam = [gap_test("S1_gap_copy8", "secondary Holm (l.28)", "copy8", 0.10, False)[0],
           gap_test("S2_gap_copy12", "secondary Holm (l.28)", "copy12", 0.10, False)[0]]
    r = {"test": "S3_mechanism_dN", "family": "secondary Holm (l.28)", "threshold": "dN(B) - dN(A) >= 0.20", "column": "dN"}
    s, e1 = find(mode="sampler", be="small", persist="off")
    l, e2 = find(mode="sampler", be="large", persist="off")
    if e1 or e2:
        r.update(decision="NOT_COMPUTABLE", note=e1 or e2)
    else:
        reps = joint_boot([vals(l, "dN"), vals(s, "dN")], lambda m: m[0] - m[1], B, seed)
        pt = mean(vals(l, "dN")) - mean(vals(s, "dN"))
        lo, hi = pct(reps, B)
        r.update(cells=s + " " + l, statistic=pt, ci_lo=lo, ci_hi=hi, p=p_one_sided(reps, 0.20), rule=pt >= 0.20,
                 note="dN = co - solo miss_frac per process (l.18, l.23); nA=%d nB=%d" % (n(s), n(l)))
        sn = small_n(s, l)
        if sn:
            r.update(decision="NOT_CONFIRMATORY", note=sn)
    fam.append(r)

    def recovery(name, family, hp, lever_persist, lever_bew):
        """g_x <= 0.5 g_off AND g_placebo >= 0.75 g_off (l.28; l.79 'scored like cause')."""
        row = {"test": name, "family": family, "threshold": "g_x <= 0.5 g_off and g_placebo >= 0.75 g_off"}
        ks = [(hp, "off", "off"), (hp, lever_persist, lever_bew), (hp, "placebo", "off")]
        miss = [k for k in ks if k not in twins]
        if miss:
            row.update(decision="NOT_COMPUTABLE", note="no twin pair " + " ".join("/".join(k) for k in miss)); return row
        col = "slowdown" if all(twins[k]["agree"] for k in ks) else "slowdown_clockcorr"
        cl = []
        for k in ks:
            cl += [twins[k]["small"], twins[k]["large"]]
        lists = [vals(c, col) for c in cl]
        if any(not x for x in lists):
            row.update(decision="NOT_COMPUTABLE", note="missing %s values" % col); return row
        def comps(m):
            go, gx, gp = m[1] - m[0], m[3] - m[2], m[5] - m[4]
            return go, gx, gp
        reps = joint_boot(lists, comps, B, seed)
        go, gx, gp = comps([mean(x) for x in lists])
        ra = [0.5 * a - b for a, b, _ in reps]
        rb = [c - 0.75 * a for a, _, c in reps]
        rx = [b / a for a, b, _ in reps if a != 0]
        rp = [c / a for a, _, c in reps if a != 0]
        xl, xh = pct(rx, B)
        pl, ph = pct(rp, B)
        pa, pb = p_one_sided(ra, 0.0), p_one_sided(rb, 0.0)
        row.update(cells=" ".join(cl), column=col, statistic=(gx / go if go else None), ci_lo=xl, ci_hi=xh,
                   p=max(pa, pb), rule=(0.5 * go - gx >= 0 and gp - 0.75 * go >= 0),
                   recovers=(0.5 * go - gx >= 0 and pa <= ALPHA), placebo_not=(gp - 0.75 * go >= 0 and pb <= ALPHA),
                   note="g_x/g_off=%s CI[%s,%s]; g_placebo/g_off=%s CI[%s,%s]; g_off=%s; column %s" % (
                       fmt(gx / go if go else None), fmt(xl), fmt(xh), fmt(gp / go if go else None), fmt(pl), fmt(ph),
                       fmt(go), col))
        sn = small_n(*cl)
        if sn:
            row.update(decision="NOT_CONFIRMATORY", note=sn + "; " + row["note"])
        return row

    fam.append(recovery("S4_cause_copy16", "secondary Holm (l.28)", "copy16", "real", "off"))
    r = {"test": "S5_C1_share_copy16", "family": "secondary Holm (l.28)", "threshold": "(dB-dA)/dB > 2*hw"}
    t = twins.get(("copy16", "off", "off"))
    if not t:
        r.update(decision="NOT_COMPUTABLE", note="no copy16 twin pair")
    else:
        col = t["column"]
        a_, b_ = vals(t["small"], col), vals(t["large"], col)
        reps = joint_boot([b_, a_], lambda m: None if m[0] == 0 else (m[0] - m[1]) / m[0], B, seed)
        pt = (mean(b_) - mean(a_)) / mean(b_) if mean(b_) else None
        lo, hi = pct(reps, B)
        if pt is None or lo is None:
            r.update(decision="NOT_COMPUTABLE", note="dB = 0")
        else:
            hw = (hi - lo) / 2
            r.update(cells=t["small"] + " " + t["large"], column=col, statistic=pt, ci_lo=lo, ci_hi=hi,
                     p=p_one_sided(reps, 0.0), rule=pt > 2 * hw, note="hw=%s" % fmt(hw))
            sn = small_n(t["small"], t["large"])
            if sn:
                r.update(decision="NOT_CONFIRMATORY", note=sn)
    fam.append(r)
    for x, a in zip(fam, holm([x.get("p") if "decision" not in x else None for x in fam])):
        x["p_holm"] = a
        if "decision" not in x:
            x["decision"] = "PASS" if (x.get("rule") and a <= ALPHA) else "FAIL"
    tests.extend(fam)

    levers = {}
    for nm, pers in (("L1_bewin_alone_copy16", "off"), ("L2_bewin_plus_persist_real_copy16", "real")):
        x = recovery(nm, "second lever, uncorrected (l.79, l.92)", "copy16", pers, "streaming")
        if "decision" not in x:
            x["decision"] = "PASS" if (x.get("rule") and x["p"] <= ALPHA) else "FAIL"
        tests.append(x)
        levers[nm] = x

    for hp in ("copy16", "copy8", "copy12"):
        t = twins.get((hp, "off", "off"))
        row = {"test": "C2_bound_%s" % hp, "family": "C2 (l.8), descriptive",
               "threshold": "min error of any solo-profile predictor on this pair"}
        if not t or not t[t["column"]]:
            row.update(decision="NOT_COMPUTABLE"); tests.append(row); continue
        g = t[t["column"]]
        lo, hi = pct([abs(x) / 2 for x in g["reps"]], B)
        row.update(cells=t["small"] + " " + t["large"], column=t["column"], statistic=abs(g["g"]) / 2, ci_lo=lo, ci_hi=hi,
                   decision="REPORTED" if not small_n(t["small"], t["large"]) else "NOT_CONFIRMATORY",
                   note="|dB - dA|/2")
        tests.append(row)

    pv = [g for g in sweeps]
    nvalid = sum(1 for g in pv if g["verdict"] == "VALID")
    rr = [fnum((g["pair"] or {}).get("rate_ratio")) for g in pv]
    kd = [fnum((g["pair"] or {}).get("ks_distance")) for g in pv]
    rr, kd = [x for x in rr if x is not None], [x for x in kd if x is not None]
    kflag = sum(1 for g in pv if (g["pair"] or {}).get("ks_flag") is True)
    tests.append({"test": "TWIN_ID", "family": "precondition (l.29)", "threshold": "pair.json valid (rate +-1%, residency >= 99%)",
                  "decision": "PASS" if nvalid else "FAIL",
                  "note": "valid sweeps %d of %d (cycles %s); rate_ratio %s-%s; ks %s-%s, ks_flag %d (flag > 0.05, not a kill)" % (
                      nvalid, len(pv), ",".join("%s:%s" % (g["cycle"], g["verdict"]) for g in pv),
                      fmt(min(rr) if rr else None), fmt(max(rr) if rr else None),
                      fmt(min(kd) if kd else None), fmt(max(kd) if kd else None), kflag)})
    tests.append({"test": "MDE", "family": "l.23", "decision": "NOT_IMPLEMENTED",
                  "note": "card asks for an MDE per test but gives no power or alpha; not invented"})
    tests.append({"test": "C3_admission", "family": "l.30", "decision": "DEFERRED", "note": "deferred to batch 2 by the card"})
    g11_void = geff["G11"]["verdict"] == "FAIL"
    for x in tests:
        if x["decision"] not in ("PASS", "FAIL"):
            continue
        if not nvalid and x["test"].startswith(("T1_", "S1_", "S2_")):
            x["decision"] = "VOID_TWIN_ID"
        elif g11_void and x.get("column", "").startswith("slowdown"):
            x["decision"] = "VOID_G11"
    T = {x["test"]: x for x in tests}

    # ---- decision block (B7; the card has no decision block, so the pre-agreed wording is used)
    dec = []
    s4, l1 = T["S4_cause_copy16"], levers["L1_bewin_alone_copy16"]
    def ok(x):
        return x["decision"] in ("PASS", "FAIL")
    dec.append(("MITIGATION_HEADLINE", "FIRES" if s4["decision"] == "PASS" else
                ("NOT" if ok(s4) else s4["decision"]), "S4: g_real <= 0.5 g_off and placebo does not (Holm)"))
    if ok(s4) and ok(l1):
        neg = not s4.get("recovers") and not l1.get("recovers")
        dec.append(("NEGATIVE_ACROSS_CONTEXTS", "FIRES" if neg else "NOT",
                    "neither persist real (S4) nor be-window (L1) gives g_x <= 0.5 g_off at p <= 0.05; next: shared-SM"))
    else:
        dec.append(("NEGATIVE_ACROSS_CONTEXTS", s4["decision"] if not ok(s4) else l1["decision"], "S4/L1 not decidable"))
    t1 = T["T1_primary_gap_copy16"]
    if t1.get("statistic") is None:
        dec.append(("DROP_BLIND_SPOT", "NOT_COMPUTABLE", "no copy16 twin gap"))
    elif t1["decision"] == "NOT_CONFIRMATORY":
        dec.append(("DROP_BLIND_SPOT", "NOT_CONFIRMATORY", "g=%s" % fmt(t1["statistic"])))
    else:
        dec.append(("DROP_BLIND_SPOT", "FIRES" if t1["statistic"] < 0.10 else "NOT", "copy16 g=%s vs 0.10" % fmt(t1["statistic"])))
    cub = [cl for cl, cc in sorted(cellcond.items()) if cc["mode"] == "sampler" and CUBLAS_BE.match(cc["be"])
           and cc["duty_pct"] == "100" and cc["split_a"] == "40"]
    if not cub:
        dec.append(("CAPACITY_FAILS_REAL", "NOT_COMPUTABLE", "no cuBLAS sampler cells"))
    else:
        # our rule (not the card's): per cell FAILS if CI upper < 0.05; INCONCLUSIVE if CI covers 0 with upper >= 0.05;
        # else OK. Overall FIRES iff every cell FAILS, INCONCLUSIVE if any cell is, else OK.
        cls, small = [], []
        for cl in cub:
            pt_, lo, hi, _ = diag.boot_ci(vals(cl, "dN"), boot=B, seed=seed)
            if hi is None:
                cls.append("NA")
            elif hi < 0.05:
                cls.append("FAILS")
            elif lo <= 0.0:
                cls.append("INCONCLUSIVE")
            else:
                cls.append("OK")
            if n(cl) < MIN_N:
                small.append(cl)
        res = ("NOT_CONFIRMATORY" if small else "NOT_COMPUTABLE" if "NA" in cls else "FIRES" if all(x == "FAILS" for x in cls)
               else "INCONCLUSIVE" if "INCONCLUSIVE" in cls else "OK")
        dec.append(("CAPACITY_FAILS_REAL", res, "rule (ours): dN CI upper < 0.05; cells " +
                    " ".join("%s:%s" % (c_, x) for c_, x in zip(cub, cls))))

    # ---- per cell
    per_cell = []
    for cell in sorted(cells):
        cc, ps = cellcond[cell], cells[cell]
        row = dict(cc, cell=cell, n=len(ps))
        pset = [p["e"]["P_set_MiB"] for p in ps if p["e"].get("P_set_MiB") is not None]
        row["P_set_MiB"] = mean(pset) if pset else None
        for key, pre in (("slowdown", "raw"), ("slowdown_clockcorr", "cc"), ("dN", "dN"), ("miss_co", "miss_co"), ("dQ", "dQ")):
            v = vals(cell, key)
            if not v:
                continue
            pt_, lo, hi, nn = diag.boot_ci(v, boot=B, seed=seed)
            row.update({pre + "_n": nn, pre + "_mean": pt_, pre + "_median": sorted(v)[len(v) // 2] if len(v) % 2 else
                        (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2, pre + "_lo": lo, pre + "_hi": hi})
        ca = vals(cell, "clock_ratio_A")
        row["clock_ratio_A_mean"] = mean(ca) if ca else None
        on = vals(cell, "duty_on_frac")
        row["duty_on_frac_mean"] = mean(on) if on else None
        bb = vals(cell, "be_busy_frac")
        row["be_busy_frac_mean"] = mean(bb) if bb else None
        row["starved_flag"] = int(bool(on) and CUBLAS_BE.match(cc["be"]) is not None and cc["duty_pct"] == "100" and mean(on) < 0.9)
        per_cell.append(row)

    # ---- controls (descriptive)
    controls = []
    def ctl(name, cell, key, expect, src, flag=""):
        v = vals(cell, key) if cell else []
        if not v:
            controls.append({"control": name, "cell": cell or "", "column": key, "expectation": expect, "source": src,
                             "flag": "MISSING"}); return
        pt_, lo, hi, nn = diag.boot_ci(v, boot=B, seed=seed)
        controls.append({"control": name, "cell": cell, "column": key, "n": nn, "mean": pt_, "ci_lo": lo, "ci_hi": hi,
                         "expectation": expect, "source": src, "flag": flag})
    fc = lambda **kw: find(**kw)[0]
    for hp in ("copy8", "copy12", "copy16", "gemm512"):
        ctl("%s none" % hp, fc(mode="sens", hp=hp, be="none"), "slowdown", "~0", "prompt; card states none")
        ctl("%s occupy" % hp, fc(mode="sens", hp=hp, be="occupy"), "slowdown", "small", "prompt; card states none")
    for be in ("small", "large"):
        ctl("copy16 placebo %s" % be, fc(mode="matched", hp="copy16", be=be, persist="placebo"), "slowdown",
            "~ off", "prompt; card states none")
        ctl("copy16 off %s" % be, fc(mode="matched", hp="copy16", be=be, persist="off"), "slowdown", "(reference)", "")
    ctl("sampler vs chase100 dN", fc(mode="sampler", be="chase100"), "dN", "heavy", "prompt")
    ctl("sampler solo reps (vs none)", fc(mode="sampler", be="chase100"), "miss_solo", "~0 (no sampler_none cell)", "prompt")
    rb = [abs(p["e"]["P_readback_A_MiB"] - p["e"]["P_set_MiB"]) for p in data
          if p["c"].get("persist") in ("real", "placebo") and p["e"].get("P_readback_A_MiB") is not None
          and p["e"].get("P_set_MiB") is not None]
    controls.append({"control": "persist readback max |A - set| MiB", "cell": "(persist on)", "column": "P_readback_A_MiB",
                     "n": len(rb), "mean": max(rb) if rb else None, "expectation": "~0", "source": "prompt; card states none",
                     "flag": "" if rb else "MISSING"})
    nstar = sum(r["starved_flag"] for r in per_cell)
    controls.append({"control": "duty-100 cuBLAS cells on_frac < 0.9", "cell": "(cells)", "column": "duty_on_frac", "n": nstar,
                     "expectation": "flag (17e)", "source": "card l.129", "flag": "FLAGGED" if nstar else "ok"})
    for x in tests:
        if x["test"].startswith("CLK_"):
            controls.append({"control": "twin clock " + x["test"][4:], "cell": x.get("cells", ""), "column": "clock_ratio_A",
                             "mean": x.get("statistic"), "expectation": "|B/A - 1| <= 1%", "source": "card l.119",
                             "flag": {"PASS": "ok", "FAIL": "OUTSIDE -> clock-corrected"}.get(x["decision"], "MISSING")})

    # ---- expectations (card section 7, l.48-61): descriptive, not a test
    exp = []
    def ex(item, cell, key, expect, lo=None, hi=None, x=False):
        v = vals(cell, key) if cell else []
        if not v:
            exp.append({"item": item, "cell": cell or "", "expected": expect, "status": "MISSING"}); return
        pt_, l_, h_, nn = diag.boot_ci(v, boot=B, seed=seed)
        f = (lambda y: None if y is None else 1 + y) if x else (lambda y: y)
        o = f(pt_)
        stt = "approx" if lo is None and hi is None else ("inside" if (lo is None or o >= lo) and (hi is None or o <= hi) else "outside")
        exp.append({"item": item, "cell": cell, "n": nn, "observed": o, "ci_lo": f(l_), "ci_hi": f(h_), "expected": expect,
                    "status": stt})
    g2 = [g for g in gate_rows if g["gate"] == "G2a" and g["counted"]]
    exp.append({"item": "G2 ratio B/ALL", "cell": "gate_cublas", "n": len(g2), "observed": g2[-1]["meta_value"] if g2 else None,
                "expected": "~1.43 confined, ~1.0 leaks (l.52)", "status": "approx" if g2 else "MISSING"})
    for P, e_, lo, hi in (("0", "~0.98", None, None), ("10", "~0.5", None, None), ("24", "<=0.1", None, 0.1)):
        cl = [c for c, cc in sorted(cellcond.items()) if cc["mode"] == "persist" and cells[c][0]["meta"]
              and parse_args_line(cells[c][0]["meta"].get("args", "")).get("P") == P]
        ex("reporter eviction vs chase100 P=%s" % P, cl[0] if len(cl) == 1 else None, "miss_co", e_ + " (l.53)", lo, hi)
    exp.append({"item": "W50 40/92", "cell": "", "expected": "17-19.5 MiB (l.54)",
                "status": "NOT_COMPUTED (no W50 estimator in this card)"})
    ex("reporter eviction vs GEMV M=1", fc(mode="sampler", be="gateup1"), "miss_co", ">=0.9 (l.55)", 0.9, None)
    ex("reporter eviction vs GEMM 4096", fc(mode="sampler", be="gemm4096"), "miss_co", "0.8-0.95 (l.56)", 0.8, 0.95)
    ex("copy16 vs chase100", fc(mode="sens", hp="copy16", be="chase100"), "slowdown", "1.00-1.10x (l.57)", 1.0, 1.10, True)
    ex("copy16 vs twin B", fc(mode="matched", hp="copy16", be="large", persist="off"), "slowdown", "1.3-2.0x (l.58)", 1.3, 2.0, True)
    ex("copy16 vs twin A", fc(mode="matched", hp="copy16", be="small", persist="off"), "slowdown", "<=1.05x (l.58)", None, 1.05, True)
    ex("copy16 vs GEMV M=1", fc(mode="real", hp="copy16", be="gateup1", persist="off"), "slowdown", "1.2-1.8x (l.59)", 1.2, 1.8, True)
    g512 = sorted(cl for cl, cc in cellcond.items() if cc["hp"] == "gemm512" and cc["be"] not in ("none", "occupy"))
    worst = max(g512, key=lambda cl: (mean(vals(cl, "slowdown")) or -9, cl)) if g512 else None
    ex("GEMM 512 vs any (max cell)", worst, "slowdown", "<1.08x (l.60)", None, 1.08, True)
    exp.append({"item": "P(primary passes)", "cell": "T1", "observed": t1["decision"], "expected": "~0.6 (l.61)", "status": "approx"})

    nflag = Counter(fl for p in data for fl in ("G2_FAIL", "G11_FAIL") if fl in p["flags"])
    if out_dir is None:
        return {"tests": T, "dec": {a: b for a, b, _ in dec}, "cells": {c: len(v) for c, v in cells.items()}}
    sens = score(batch, None, seed, B, excl_flagged=True) if nflag else None
    if sens:
        for nm in ("T1_primary_gap_copy16", "S1_gap_copy8", "S2_gap_copy12", "S3_mechanism_dN", "S4_cause_copy16",
                   "S5_C1_share_copy16", "L1_bewin_alone_copy16", "L2_bewin_plus_persist_real_copy16"):
            x = dict(sens["tests"][nm], test="SENS_noflag_" + nm, family="sensitivity: G2_FAIL/G11_FAIL excluded")
            tests.append(x)
            T[x["test"]] = x

    # ---- outputs
    os.makedirs(out_dir, exist_ok=True)
    rc = Counter(x["reason"] for x in excl)
    metas = [p["meta"] for p in procs if p["meta"] is not None]
    bh = Counter(m.get("binhash", "") for m in metas)
    pb = Counter((m.get("prereg") or {}).get("binding", "") for m in metas)
    hosts = Counter(str(m.get("host", "")) for m in metas)
    prov = ["score.py sha256 %s; diagnostics.py sha256 %s" % (file_sha256(os.path.abspath(__file__)),
                                                             file_sha256(os.path.join(HERE, "diagnostics.py"))),
            "batch %s" % os.path.abspath(batch),
            "binhash " + " ".join("%s:%d" % kv for kv in sorted(bh.items())) + " (required %s)" % BINHASH,
            "prereg binding " + " ".join("%s:%d" % kv for kv in sorted(pb.items())) + " (required %s)" % BINDING,
            "index rows %d (gate %d, data %d): included %d, excluded %d" % (len(procs), len(gates), len(procs) - len(gates),
                                                                          len(data), len(excl)),
            "seed %d B %d python %s; hosts %s" % (seed, B, sys.version.split()[0],
                                                  " ".join("%s:%d" % kv for kv in sorted(hosts.items())))]
    for h, k in sorted(hosts.items()):
        if h.split(".")[0] not in PLANNED_HOSTS:
            prov.append("DEVIATION host %s (%d processes) is not a card-named node %s (l.65); not an exclusion"
                        % (h or "(none)", k, "/".join(sorted(PLANNED_HOSTS))))
    with open(os.path.join(out_dir, "provenance.txt"), "w", newline="\n") as f:
        f.write("\n".join(prov) + "\n")
    write_csv(os.path.join(out_dir, "gates.csv"), ["gate", "cycle", "subdir", "verdict", "counted", "meta_pass", "meta_value",
                                                   "consequence", "note"], gate_rows)
    arows = []
    nonsmoke = [p for p in procs if "gate" not in p["flags"] and "smoke" not in p["flags"] and p["cycle"] != "0"
                and p["asserts"] is not None]
    for name, cons in ASSERT_GATES:
        nf = sum(1 for p in nonsmoke if name in assert_fails(p))
        np_ = sum(1 for p in nonsmoke if name not in assert_fails(p) and
                  any(ln == "PASS " + name or ln.startswith("PASS " + name + " ") for ln in p["asserts"]))
        arows.append({"assert": name, "n_pass": np_, "n_fail": nf, "consequence": cons})
    agg_b = sum(1 for p in nonsmoke if any(ln.startswith("INFO GEMM_LIVENESS_AGGREGATE_BELOW") for ln in p["asserts"]))
    arows.append({"assert": "GEMM_LIVENESS_AGGREGATE_BELOW", "n_pass": "", "n_fail": agg_b, "consequence": "INFO only (l.130)"})
    write_csv(os.path.join(out_dir, "asserts.csv"), ["assert", "n_pass", "n_fail", "consequence"], arows)
    write_csv(os.path.join(out_dir, "controls.csv"),
              ["control", "cell", "column", "n", "mean", "ci_lo", "ci_hi", "expectation", "source", "flag"], controls)
    write_csv(os.path.join(out_dir, "expectations.csv"),
              ["item", "cell", "n", "observed", "ci_lo", "ci_hi", "expected", "status"], exp)
    pc_cols = ["cell", "mode", "hp", "be", "persist", "P_set_MiB", "duty_pct", "split_a", "be_window", "n"]
    for pre in ("raw", "cc", "dN", "miss_co", "dQ"):
        pc_cols += [pre + s for s in ("_n", "_mean", "_median", "_lo", "_hi")]
    pc_cols += ["clock_ratio_A_mean", "duty_on_frac_mean", "be_busy_frac_mean", "starved_flag"]
    write_csv(os.path.join(out_dir, "per_cell.csv"), pc_cols, per_cell)
    write_csv(os.path.join(out_dir, "tests.csv"),
              ["test", "family", "cells", "column", "statistic", "ci_lo", "ci_hi", "threshold", "p", "p_holm", "decision", "note"],
              tests)
    write_csv(os.path.join(out_dir, "decisions.csv"), ["rule", "outcome", "basis"],
              [{"rule": a, "outcome": b, "basis": c} for a, b, c in dec])
    exrows = sorted(excl, key=lambda x: (x["reason"], x["cell"], x["subdir"]))
    exrows += [{"subdir": "COUNT", "cell": str(v), "reason": k} for k, v in sorted(rc.items())]
    write_csv(os.path.join(out_dir, "exclusions.csv"), ["subdir", "cell", "reason"], exrows)
    write_csv(os.path.join(out_dir, "mismatches.csv"), ["subdir", "cell", "field", "column", "args"],
              sorted(mism, key=lambda x: (x["cell"], x["subdir"], x["field"])))

    S = ["flagged processes included (card l.34): G2_FAIL %d, G11_FAIL %d" % (nflag["G2_FAIL"], nflag["G11_FAIL"])]
    S += ["== provenance"] + prov
    S.append("status " + " ".join("%s %d" % kv for kv in sorted(status_counts.items())))
    S.append("excluded " + (" ".join("%s %d" % kv for kv in sorted(rc.items())) or "none") + "; args mismatches %d" % len(mism))
    S.append("== gates (verdict per cycle; counted = clean label, no structural FAIL)")
    for gcell, gname, _, _, cons in GATES:
        e = geff[gname]
        S.append("%-4s %-11s %s | %s" % (gname, e["verdict"], " ".join("c%s:%s" % kv for kv in sorted(e["per_cycle"].items()))
                                          or "-", cons))
    S.append("asserts fail/pass " + " ".join("%s %s/%s" % (a["assert"], a["n_fail"], a["n_pass"]) for a in arows
                                             if a["n_fail"] or a["n_pass"]))
    S.append("== controls (descriptive; controls.csv)")
    fl = [c for c in controls if c["flag"] not in ("", "ok")]
    S.append("flagged: " + ("; ".join("%s %s" % (c["control"], c["flag"]) for c in fl) or "none") +
             " (%d controls)" % len(controls))
    S.append("== tests (Holm over S1-S5: one-sided bootstrap p vs threshold; n<8 -> NOT_CONFIRMATORY)")
    for x in tests:
        if x["test"].startswith(("CLK_", "C2_bound_copy8", "C2_bound_copy12", "SENS_")):
            continue
        S.append("%-30s %-16s %s [%s, %s] p %s holm %s %s" % (
            x["test"], x["decision"], fmt(x.get("statistic")), fmt(x.get("ci_lo")), fmt(x.get("ci_hi")), fmt(x.get("p")),
            "not Holm-corrected (card)" if x["test"].startswith(("L1_", "L2_")) else fmt(x.get("p_holm")),
            "(%s)" % x["column"] if x.get("column", "").startswith("slowdown") else ""))
    S.append("sensitivity, flagged excluded: " + (" ".join("%s %s" % (x["test"][12:].split("_")[0], x["decision"])
                                                           for x in tests if x["test"].startswith("SENS_"))
                                                  if sens else "no flagged processes"))
    S.append("== decisions")
    for a, b, c in dec:
        S.append("%-24s %-16s %s" % (a, b, c))
    S.append("== expectations (descriptive, not a test; expectations.csv)")
    S.append("; ".join("%s %s %s" % (e["item"], fmt(e.get("observed")), e["status"]) for e in exp
                       if e["status"] in ("outside", "MISSING")) or "no observed value outside a card bound")
    if len(S) > 40:
        S = S[:39] + ["(truncated; see csv files)"]
    with open(os.path.join(out_dir, "summary.txt"), "w", newline="\n") as f:
        f.write("\n".join(S) + "\n")
    return {"tests": T, "excl": {x["subdir"]: x["reason"] for x in excl}, "mism": mism, "geff": geff,
            "cells": {c: len(v) for c, v in cells.items()}, "summary": "\n".join(S), "dec": {a: b for a, b, _ in dec},
            "twins": twins, "data": data, "prov": prov}


# ---------------------------------------------------------------------------------------------- selftest
KCOLS = [  # pairs.cu:217-224
    "cell", "mode", "block", "phase", "hp", "be", "duty_pct", "split_a", "n_launch",
    "hp_ms_median", "hp_ms_min", "hp_ms_max", "slowdown", "be_gbps", "be_count", "overlap",
    "miss_frac", "hit_med_cyc", "hit_p90_cyc", "inwin_miss_share", "n_inwin", "n_hops", "walk_ns", "smid",
    "persist", "P_set_MiB", "P_readback_A_MiB", "P_readback_B_MiB", "hit_ratio", "throttle_cyc", "S_MiB",
    "t_be_start_ns", "t_be_stop_ns", "t_hp_start_ns", "t_hp_stop_ns", "sm_cyc_per_ns", "be_window", "be_after_walk",
    "gemms_overlapping_span", "be_busy_frac", "be_valid", "be_gemms_per_s",
    "duty_on_frac", "duty_period_us", "stamps", "page_tail_frac", "page_lat_med_cyc", "sm_cyc_per_ns_B", "hp_ms_clockcorr",
    "slowdown_clockcorr", "clock_ratio_A", "clock_ratio_B", "probeB_t0_ns", "probeB_t1_ns", "probeB_cover", "note"]
INDEX_COLS = ["cell", "cycle", "subdir", "exit_code", "label", "duration_s", "gpu_uuid", "status", "attempt", "flags",
              "pid", "proc_starttime", "gpu_index"]   # run_pairs.sh:726


def make_fake_batch(root, variant):
    """variant 'main': T1 PASS, cause PASS (MITIGATION fires); 'neg': g < 0.10, no lever, cuBLAS dN = 0."""
    rng = random.Random(11)
    b = os.path.join(root, variant)
    os.makedirs(b)
    idx, k, plants = [], [0], {}

    def proc(cell, args, rows, asserts, status="OK", label="CLEAN", flags="", binhash=BINHASH, gate=None, cycle=1,
             pair=None, host="gpu01.cluster", extra_meta=None):
        k[0] += 1
        sub = "c%d_%s_a1_%03d" % (cycle, cell, k[0])
        d = os.path.join(b, sub)
        os.makedirs(d)
        a = parse_args_line(args)
        meta = {"binhash": binhash, "prereg": {"binding": BINDING}, "args": args + " --out X --binhash " + binhash,
                "partitions": {"A": {"smids": list(range(40))}}, "blas": {"path": "cublasGemmEx"}, "cell": cell,
                "mode": a.get("mode", ""), "host": host}
        meta.update(extra_meta or {})
        with open(os.path.join(d, "meta.json"), "w", newline="\n") as f:
            json.dump(meta, f, indent=1)
        base = {"cell": cell, "mode": a.get("mode", ""), "hp": a.get("hp", ""), "be": a.get("be", "none"),
                "duty_pct": a.get("duty", "100"), "split_a": a.get("split-a", "40"), "persist": a.get("persist", "off")}
        if base["mode"] in AB_MODES:
            base["be_window"] = a.get("be-window", "off")
        if base["mode"] in SAMPLER_MODES:
            base["hp"] = "sampler"
        if base["mode"] == "persist":
            base["be"], base["persist"] = "chase100", "real"
        base["P_set_MiB"] = 0 if base["persist"] == "off" else float(a.get("P", "24"))
        base["P_readback_A_MiB"], base["P_readback_B_MiB"] = base["P_set_MiB"], 0
        with open(os.path.join(d, "results.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(KCOLS)
            for r in rows:
                m = dict(base); m.update(r)
                w.writerow([str(m.get(c, "")).replace(",", ";") for c in KCOLS])
        with open(os.path.join(d, "asserts.txt"), "w", newline="\n") as f:
            f.write("\n".join(asserts) + "\n")
        if gate:
            with open(os.path.join(d, "gate.txt"), "w", newline="\n") as f:
                f.write(gate + "\n")
        if pair is not None:
            with open(os.path.join(d, "pair.json"), "w", newline="\n") as f:
                json.dump(pair, f, indent=1)
        idx.append({"cell": cell, "cycle": cycle, "subdir": sub, "exit_code": 0 if status == "OK" else 3, "label": label,
                    "duration_s": 30, "gpu_uuid": "GPU-fake", "status": status, "attempt": 1, "flags": flags,
                    "pid": 1000 + k[0], "proc_starttime": 5000 + k[0], "gpu_index": 0})
        return sub

    ok_asserts = ["PASS G4_OVERLAP block=1 overlap=1.0", "PASS SMIDS_DISJOINT", "PASS SPLIT_A",
                  "INFO CLOCK_DRIFT drift=0.04", "PASS G7_CLOCK_DRIFT drift=0.04 (exclusion only above 10%)"]

    def ab(cell, args, d, clk=1.0, cublas=False, be_valid="1", asserts=None, **kw):
        sd = d + rng.gauss(0, 0.003)
        rows = [{"block": blk, "phase": "co" if blk % 2 else "solo", "n_launch": 20, "hp_ms_median": 0.02} for blk in range(6)]
        s = {"phase": "summary", "slowdown": "%.6f" % sd, "slowdown_clockcorr": "%.6f" % ((1 + sd) * clk - 1),
             "clock_ratio_A": clk, "clock_ratio_B": 1.0, "note": "hp_ms_median=median(co block medians); solo_ms=0.02"}
        if cublas:
            s.update(be_valid=be_valid, duty_on_frac=0.97)
        rows.append(s)
        a = list(asserts if asserts is not None else ok_asserts)
        if cublas and asserts is None:
            a += ["PASS CANARY_SMIDS", "PASS GEMM_LIVENESS block=1"]
        return proc(cell, args, rows, a, **kw)

    def sampler(cell, args, dn, solo=0.01, late=False, noise=None, **kw):
        rows = []
        for rep in range(4):
            sm = max(0.0, solo + rng.gauss(0, 0.002)) if (dn or noise) else solo
            co = min(1.0, max(0.0, sm + dn + rng.gauss(0, noise or 0.01))) if (dn or noise) else sm
            rows.append({"block": rep, "phase": "solo", "miss_frac": "%.6f" % sm, "hit_med_cyc": 300})
            rows.append({"block": rep, "phase": "co", "miss_frac": "%.6f" % co,
                         "hit_med_cyc": 320, "be_after_walk": 0, "be_busy_frac": 0.5, "note": "x, y"})
        if late:   # B1: a rep with be_after_walk = 1 must be dropped
            rows.append({"block": 9, "phase": "co", "miss_frac": "0.0", "be_after_walk": 1})
        return proc(cell, args, rows, ok_asserts, **kw)

    pair_ok = {"valid": True, "rate_within_1pct": True, "residency_99pct_both": True, "rate_ratio": 1.004,
               "ks_distance": 0.02, "ks_flag": False, "small_MiB": 2, "large_MiB": 24}
    pair_bad = dict(pair_ok, valid=False, rate_within_1pct=False, rate_ratio=1.05, ks_distance=0.09, ks_flag=True)
    # gates, cycle 1: the first gate_isolation attempt has a structural FAIL -> not counted (14k)
    proc("gate_cublas", "--mode gate_cublas", [{"phase": "B"}, {"phase": "ALL"}, {"phase": "summary", "note": "G2 PASS ratio=1.43"}],
         ["PASS SPLIT_A"], flags="gate", gate="G2 PASS G2a_confine=PASS ratio=1.43",
         extra_meta={"gate_G2": {"pass": True, "rule": "G2a", "ratio": 1.43}})
    proc("gate_isolation", "--mode gate_isolation --hp copy16 --be occupy", [{"phase": "summary"}],
         ["FAIL G4_OVERLAP block=1 overlap=0.5"], status="ASSERT_FAIL", flags="gate", gate="G11 FAIL slowdown=0.2")
    proc("gate_isolation", "--mode gate_isolation --hp copy16 --be occupy", [{"phase": "summary"}], ["PASS G4_OVERLAP"],
         flags="gate", gate="G11 PASS slowdown=0.01 limit=0.05", extra_meta={"gate_G11": {"pass": True, "slowdown": 0.01}})
    proc("gate_primary", "--mode gate_primary", [{"phase": "gate_primary"}], ["INFO G2b_PRIMARY x"], flags="gate",
         gate="G2b DESCRIPTIVE primary_blocks=0")
    proc("footprint_sweep", "--mode footprint_sweep", [{"phase": "sweep"}], ["INFO PAIR valid"], flags="gate",
         gate="PAIR VALID large_MiB=24", pair=pair_ok)

    N = 8
    mp = "--mode matched --hp %s --be %s --pair P --persist %s --P 24"
    if variant == "main":
        plan = {("copy16", "off", "off"): (0.02, 0.17), ("copy16", "real", "off"): (0.02, 0.065),
                ("copy16", "placebo", "off"): (0.02, 0.155), ("copy16", "off", "streaming"): (0.02, 0.05),
                ("copy16", "real", "streaming"): (0.02, 0.03), ("copy8", "off", "off"): (0.01, 0.03),
                ("copy12", "off", "off"): (0.015, 0.135)}
        cub_dn = 0.9
    else:
        plan = {("copy16", "off", "off"): (0.02, 0.10), ("copy16", "real", "off"): (0.02, 0.10),
                ("copy16", "placebo", "off"): (0.02, 0.10), ("copy16", "off", "streaming"): (0.02, 0.10)}
        cub_dn = 0.0
    cub_noise, cub_solo = (0.3, 0.5) if variant == "inc" else (None, 0.01)   # inc: dN CI covers 0, upper >= 0.05
    msub = None
    for (hp, pers, bew), (dA, dB) in sorted(plan.items()):
        for be, dd in (("small", dA), ("large", dB)):
            clk = 1.0 if be == "small" else (0.985 if hp == "copy8" else 0.996)   # copy8: twin clocks 1.5% apart (B6)
            cell = "matched_%s_%s_%s%s" % (hp, be, pers, "_bewin" if bew != "off" else "")
            args = mp % (hp, be, pers) + (" --be-window streaming" if bew != "off" else "")
            nn = 7 if (hp, be, pers) == ("copy12", "large", "off") else N   # B9: n = 7
            for i in range(nn):
                sub = ab(cell, args, dd, clk=clk)
                if variant == "main" and cell == "matched_copy16_large_off" and i == 0:
                    msub = sub
                    pth = os.path.join(b, sub, "meta.json")
                    m = read_json(pth)
                    m["args"] = m["args"].replace("--hp copy16", "--hp copy12")
                    with open(pth, "w", newline="\n") as f:
                        json.dump(m, f, indent=1)
    for i in range(N):
        sampler("sampler_small", "--mode sampler --be small --pair P", 0.05, late=(i == 0))
        sampler("sampler_large", "--mode sampler --be large --pair P", 0.40)
        sampler("sampler_gateup1", "--mode sampler --be gateup1", cub_dn, solo=cub_solo, noise=cub_noise)
        sampler("sampler_gemm4096", "--mode sampler --be gemm4096", cub_dn * 0.95, solo=cub_solo, noise=cub_noise)
        sampler("sampler_chase100", "--mode sampler --be chase100", 0.97)
        sampler("persist_P24", "--mode persist --P 24", 0.04)
        ab("sens_copy16_none", "--mode sens --hp copy16 --be none", 0.0, host="gpu07" if i == 0 else "gpu01.cluster")
        ab("sens_copy16_chase100", "--mode sens --hp copy16 --be chase100", 0.05)
        ab("real_copy16_gateup1_off", "--mode real --hp copy16 --be gateup1 --persist off --P 24", 0.4, cublas=True)
    if variant == "main":
        c16, a16 = "matched_copy16_small_off", mp % ("copy16", "small", "off")
        rg = "--mode real --hp copy16 --be gateup1 --persist off --P 24"
        plants[ab(c16, a16, 0.9, status="ASSERT_FAIL", asserts=ok_asserts + ["FAIL G4_OVERLAP block=3 overlap=0.4"])] = \
            "status_ASSERT_FAIL:G4_OVERLAP"
        plants[ab("real_copy16_gateup1_off", rg, 0.9, cublas=True, be_valid="0")] = "be_valid"
        plants[ab(c16, a16, 0.9, label="CONTAMINATED")] = "label_CONTAMINATED"
        plants[ab(c16, a16, 0.9, binhash="0000000000000000")] = "binhash"
        plants[ab("real_copy16_gateup1_off", rg, 0.9, cublas=True, status="ASSERT_FAIL",
                  asserts=ok_asserts + ["FAIL CANARY_SMIDS canary blocks outside A"])] = "status_ASSERT_FAIL:CANARY_SMIDS"
        flagged = ab(c16, a16, 0.02, flags="G11_FAIL")   # included (card l.34); excluded only in the sensitivity rows
        msub = (msub, flagged)
        plants[ab(c16, a16, 0.9, flags="smoke", cycle=0)] = "smoke_run"
        # cycle 2: re-pick, the sweep is INVALID; the twin processes governed by it are excluded (B5)
        proc("footprint_sweep", "--mode footprint_sweep", [{"phase": "sweep"}], ["INFO PAIR invalid"], flags="gate",
             gate="PAIR INVALID large_MiB=24", pair=pair_bad, cycle=2)
        plants[ab(c16, a16, 0.9, cycle=2)] = "pair_invalid"
        plants[ab("matched_copy16_large_off", mp % ("copy16", "large", "off"), 0.9, cycle=2, clk=0.996)] = "pair_invalid"
        idx.append({"cell": c16, "cycle": 2, "subdir": "-", "exit_code": "-", "label": "-", "duration_s": 0,
                    "gpu_uuid": "GPU-fake", "status": "SKIPPED", "attempt": 1, "flags": "PAIR_INVALID",
                    "pid": "", "proc_starttime": "", "gpu_index": ""})
        plants["-"] = "status_SKIPPED"
    with open(os.path.join(b, "pair.json"), "w", newline="\n") as f:
        json.dump(pair_ok, f)
    with open(os.path.join(b, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(idx)
    return b, plants, msub


def selftest():
    tmp = tempfile.mkdtemp(prefix="pairs1_score_")
    fails = []
    B = 2000
    try:
        b, plants, (msub, flagged) = make_fake_batch(tmp, "main")
        o1, o2 = os.path.join(tmp, "out1"), os.path.join(tmp, "out2")
        r = score(b, o1, 1, B)
        score(b, o2, 1, B)
        T = r["tests"]
        def want(name, dec, col=None):
            x = T.get(name, {})
            if x.get("decision") != dec:
                fails.append("%s: want %s got %s (%s)" % (name, dec, x.get("decision"), x.get("note", "")))
            if col and x.get("column") != col:
                fails.append("%s: want column %s got %s" % (name, col, x.get("column")))
        want("T1_primary_gap_copy16", "PASS", "slowdown")
        st = T.get("T1_primary_gap_copy16", {}).get("statistic")
        if st is None or abs(st - 0.15) > 0.01:
            fails.append("T1 statistic %s not ~0.15" % st)
        want("S1_gap_copy8", "FAIL", "slowdown_clockcorr")          # B6: clocks 1.5% apart -> clock-corrected
        want("CLK_copy8_off_off", "FAIL")
        want("CLK_copy16_off_off", "PASS")
        want("S2_gap_copy12", "NOT_CONFIRMATORY")                  # B9: n = 7
        want("S3_mechanism_dN", "PASS")
        want("S4_cause_copy16", "PASS")
        want("S5_C1_share_copy16", "PASS")
        want("L1_bewin_alone_copy16", "PASS")
        want("TWIN_ID", "PASS")
        want("MDE", "NOT_IMPLEMENTED")
        c2 = T.get("C2_bound_copy16", {}).get("statistic")
        if c2 is None or abs(c2 - 0.075) > 0.006:
            fails.append("C2 bound %s not ~0.075" % c2)
        if "valid sweeps 1 of 2" not in T.get("TWIN_ID", {}).get("note", ""):
            fails.append("TWIN_ID cycles not reported: " + T.get("TWIN_ID", {}).get("note", ""))
        for sub, reason in plants.items():
            if r["excl"].get(sub) != reason:
                fails.append("exclusion %s: want %s got %s" % (sub, reason, r["excl"].get(sub)))
        if not any(m["subdir"] == msub and m["field"] == "hp" for m in r["mism"]) or len(r["mism"]) != 1:
            fails.append("mismatch report wrong: %s" % r["mism"][:3])
        if flagged in r["excl"] or r["cells"].get("matched_copy16_small_off") != 9:
            fails.append("flagged G11_FAIL process not included in the primary analysis")
        if T.get("SENS_noflag_T1_primary_gap_copy16", {}).get("decision") != "PASS":
            fails.append("sensitivity row (flagged excluded) missing or not PASS")
        if not r["summary"].startswith("flagged processes included (card l.34): G2_FAIL 0, G11_FAIL 1"):
            fails.append("flagged count not printed first")
        if "not Holm-corrected (card)" not in [ln for ln in r["summary"].splitlines() if ln.startswith("L1_")][0]:
            fails.append("L1 line lacks 'not Holm-corrected (card)'")
        if r["cells"].get("sampler_small") != 8 or r["cells"].get("matched_copy12_large_off") != 7:
            fails.append("cell n wrong: %s" % {c: r["cells"].get(c) for c in ("sampler_small", "matched_copy12_large_off")})
        ps = [p for p in r["data"] if p["cell"] == "sampler_small"]
        if any(p["e"].get("dN") is None for p in ps) or any(p["e"]["dN"] < 0.0 for p in ps[:1]):
            fails.append("B1: sampler dN missing or late rep not dropped")
        if r["geff"]["G11"]["verdict"] != "PASS" or r["geff"]["PAIR"]["per_cycle"] != {"1": "VALID", "2": "INVALID"}:
            fails.append("gates: %s %s" % (r["geff"]["G11"], r["geff"]["PAIR"]["per_cycle"]))
        if not any(x.startswith("DEVIATION host gpu07 (1 processes)") for x in r["prov"]):
            fails.append("B11: host deviation not reported")
        if "sens_copy16_none" not in r["cells"] or r["cells"]["sens_copy16_none"] != 8:
            fails.append("B11: host deviation excluded a process")
        # agreement with diagnostics.d_twin_clock on the same included processes
        dp = [{"cell": p["cell"], "mode": p["c"]["mode"], "hp": p["c"]["hp"], "be": p["c"]["be"], "persist": p["c"]["persist"],
               "be_window": p["c"]["be_window"], "results": p["results"]} for p in r["data"]]
        for drow in diag.d_twin_clock(dp, B, 1):
            t = r["twins"].get((drow["hp"], drow["persist"], drow["be_window"]))
            if not t or (t["slowdown"]["g"], t["slowdown"]["lo"], t["slowdown"]["hi"]) != (drow["gap"], drow["gap_lo"], drow["gap_hi"]) \
                    or (t["agree"] is True) != (drow["report"] == "raw"):
                fails.append("disagrees with diagnostics.d_twin_clock for %s" % ((drow["hp"], drow["persist"], drow["be_window"]),))
        D = r["dec"]
        if D != {"MITIGATION_HEADLINE": "FIRES", "NEGATIVE_ACROSS_CONTEXTS": "NOT", "DROP_BLIND_SPOT": "NOT",
                 "CAPACITY_FAILS_REAL": "OK"}:
            fails.append("main decisions %s" % D)
        if len(r["summary"].splitlines()) > 40:
            fails.append("summary.txt > 40 lines (%d)" % len(r["summary"].splitlines()))
        if sorted(os.listdir(o1)) != sorted(os.listdir(o2)):
            fails.append("output file sets differ")
        for fn in sorted(os.listdir(o1)):
            with open(os.path.join(o1, fn), "rb") as f1, open(os.path.join(o2, fn), "rb") as f2:
                x1 = f1.read()
                if x1 != f2.read():
                    fails.append("non-deterministic output: " + fn)
                if b"\r" in x1:
                    fails.append("CR in " + fn)
        bn, _, _ = make_fake_batch(tmp, "neg")
        rn = score(bn, os.path.join(tmp, "outn"), 1, B)
        if rn["dec"] != {"MITIGATION_HEADLINE": "NOT", "NEGATIVE_ACROSS_CONTEXTS": "FIRES", "DROP_BLIND_SPOT": "FIRES",
                         "CAPACITY_FAILS_REAL": "FIRES"}:
            fails.append("neg decisions %s" % rn["dec"])
        bi, _, _ = make_fake_batch(tmp, "inc")
        ri = score(bi, os.path.join(tmp, "outi"), 1, B)
        if ri["dec"]["CAPACITY_FAILS_REAL"] != "INCONCLUSIVE":
            fails.append("inc: CAPACITY_FAILS_REAL %s, want INCONCLUSIVE" % ri["dec"]["CAPACITY_FAILS_REAL"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if fails:
        print("SELFTEST FAIL")
        for x in fails:
            print("  " + x)
        return 1
    print("SELFTEST PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(description="PAIRS1 confirmatory scoring")
    ap.add_argument("batch", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=1)   # diagnostics.py default (B6)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.batch or not a.out:
        ap.error("BATCH_DIR and --out are required")
    ob, oo = os.path.realpath(a.batch), os.path.realpath(a.out)
    if oo == ob or oo.startswith(ob + os.sep):
        ap.error("--out must not be inside BATCH_DIR (read-only)")
    r = score(a.batch, a.out, a.seed, a.boot)
    sys.stdout.write(r["summary"] + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
