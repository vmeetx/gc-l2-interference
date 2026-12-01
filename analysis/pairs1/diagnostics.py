#!/usr/bin/env python3
"""PAIRS1 section-15 diagnostics (amendment 4; descriptive, not scored).

Written, committed and hashed (SHA256SUMS) before any PAIRS1 data is read. Standard library only.

    python3 diagnostics.py BATCH_DIR [BATCH_DIR ...] --out OUT_DIR [--boot 10000] [--seed 1]
    python3 diagnostics.py --selftest

Unit of replication: one process (prereg section 3). A process enters only if its index.csv status is OK and
its label is CLEAN or TENANT_IDLE (CONTAMINATED / UNWATCHED / any FAIL, incl. 14j liveness, are excluded).
Every interval is a percentile bootstrap over processes (default 10,000 resamples). Outputs: one CSV per
diagnostic in OUT_DIR, and a short summary on stdout (no raw rows are printed).

Diagnostics (section 15):
  launches     per-launch hp time / block median by launch index (first-launch excess, slope per launch)
  page_tail    page_tail_frac after solo and co blocks (translation check), co - solo
  cta0_smid    share of launches whose CTA-0 SM id is outside partition A; distinct SM ids per process
  canary       cuBLAS confinement canary: share of processes whose canary SM ids == A's; co/solo span ratio
  be_rate      be co rate (GEMM-equivalents/s during hp spans) / be solo rate (during the canary)
  roofline     hp bytes, solo launch time = reuse interval, achieved GB/s and FLOP/s, arithmetic intensity
  sensitivity  isotonic fit of slowdown vs stream footprint S (sens cells; none = S 0) and its derivatives
  s_eq         S_eq(workload, co-runner): the footprint whose fitted slowdown equals the co-runner's slowdown
  clock        (4b 16c) slowdown raw and clock-corrected; per-block clock ratio co/solo, partitions A and B
  twin_clock   (4b 16d) matched pairs: twin B vs twin A clock ratio within 1%; twin gap raw and clock-corrected
  duty_on      (4c 17e) duty-100 cuBLAS cells: realised co-runner on_frac; cells below 0.9 flagged (starved)
  dose         (4c note) duty < 100 cells: dose = mean measured be_busy_frac per process, not the nominal duty
(4c 17b: the canary's span ratio is clock change and descriptive; only its SM-id check excludes a process.)
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import statistics
import sys
import tempfile

OK_LABELS = {"CLEAN", "TENANT_IDLE"}


# ---------------------------------------------------------------------------------------------- loading
def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load(batches):
    """One dict per included process: cell, mode, hp, be, results rows, launches rows, meta."""
    procs, excluded = [], 0
    for b in batches:
        for row in read_csv(os.path.join(b, "index.csv")):
            if row.get("status") != "OK" or row.get("label") not in OK_LABELS:
                excluded += 1
                continue
            d = os.path.join(b, row["subdir"])
            try:
                with open(os.path.join(d, "meta.json")) as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                excluded += 1
                continue
            res = read_csv(os.path.join(d, "results.csv"))
            procs.append({
                "cell": row["cell"], "mode": meta.get("mode", ""), "meta": meta, "results": res,
                "launches": read_csv(os.path.join(d, "launches.csv")),
                "hp": next((r.get("hp", "") for r in res if r.get("hp")), ""),
                "be": next((r.get("be", "") for r in res if r.get("be")), ""),
                "persist": next((r.get("persist", "") for r in res if r.get("persist")), ""),
                "be_window": next((r.get("be_window", "") for r in res if r.get("be_window")), ""),
                "duty": next((r.get("duty_pct", "") for r in res if r.get("duty_pct")), "100"),
            })
    return procs, excluded


def slowdown(p):
    for r in p["results"]:
        if r.get("phase") == "summary":
            return fnum(r.get("slowdown"))
    return None


# ---------------------------------------------------------------------------------------------- statistics
def mean(xs):
    return sum(xs) / len(xs) if xs else None


def boot_ci(values, stat=mean, boot=10000, seed=1, alpha=0.05):
    """Percentile bootstrap over processes: (point, lo, hi, n)."""
    v = [x for x in values if x is not None]
    if not v:
        return (None, None, None, 0)
    pt = stat(v)
    if len(v) == 1:
        return (pt, None, None, 1)
    rng = random.Random(seed)
    bs = sorted(stat([v[rng.randrange(len(v))] for _ in v]) for _ in range(boot))
    lo, hi = bs[int(alpha / 2 * boot)], bs[min(boot - 1, int((1 - alpha / 2) * boot))]
    return (pt, lo, hi, len(v))


def pava(xs, ys, ws):
    """Isotonic (non-decreasing) least-squares fit, pool-adjacent-violators. xs sorted."""
    blocks = [[y, w, [x]] for x, y, w in zip(xs, ys, ws)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            y0, w0, x0 = blocks[i]
            y1, w1, x1 = blocks[i + 1]
            blocks[i] = [(y0 * w0 + y1 * w1) / (w0 + w1), w0 + w1, x0 + x1]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    fit = {}
    for y, _, xb in blocks:
        for x in xb:
            fit[x] = y
    return [fit[x] for x in xs]


def interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


def invert(xs, ys, d):
    """Smallest S with fitted slowdown d on the isotonic curve (linear between knots); None if out of range."""
    if d < ys[0] or d > ys[-1]:
        return None
    for i in range(1, len(xs)):
        if ys[i] >= d:
            if ys[i] == ys[i - 1]:
                return xs[i - 1]
            return xs[i - 1] + (d - ys[i - 1]) / (ys[i] - ys[i - 1]) * (xs[i] - xs[i - 1])
    return xs[-1]


def footprint(be):
    """streamS -> S MiB; none -> 0; anything else -> None."""
    if be == "none":
        return 0.0
    if be.startswith("stream") and be[6:].replace(".", "", 1).isdigit():
        return float(be[6:])
    return None


# ---------------------------------------------------------------------------------------------- diagnostics
def d_launches(procs, boot, seed):
    out = []
    by = {}
    for p in procs:
        rel = {}
        blocks = {}
        for r in p["launches"]:
            t = fnum(r.get("hp_ms"))
            if t is not None:
                blocks.setdefault((r["block"], r["phase"]), []).append((int(r["launch"]), t))
        for (_, ph), ls in blocks.items():
            med = statistics.median(t for _, t in ls)
            for i, t in ls:
                rel.setdefault((ph, i), []).append(t / med if med > 0 else None)
        for (ph, i), v in rel.items():
            v = [x for x in v if x is not None]
            if v:
                by.setdefault((p["cell"], ph, i), []).append(mean(v))
    for (cell, ph, i), v in sorted(by.items()):
        pt, lo, hi, n = boot_ci(v, boot=boot, seed=seed)
        out.append({"cell": cell, "phase": ph, "launch": i, "time_over_block_median": pt, "lo": lo, "hi": hi, "n_proc": n})
    return out


def d_page_tail(procs, boot, seed):
    out = []
    cells = sorted({p["cell"] for p in procs})
    for cell in cells:
        diffs, ph_v = [], {"solo": [], "co": []}
        for p in procs:
            if p["cell"] != cell:
                continue
            v = {"solo": [], "co": []}
            for r in p["results"]:
                x = fnum(r.get("page_tail_frac"))
                if x is not None and r.get("phase") in v:
                    v[r["phase"]].append(x)
            for ph in v:
                if v[ph]:
                    ph_v[ph].append(mean(v[ph]))
            if v["solo"] and v["co"]:
                diffs.append(mean(v["co"]) - mean(v["solo"]))
        if not (ph_v["solo"] or ph_v["co"]):
            continue
        s, c, d = (boot_ci(ph_v["solo"], boot=boot, seed=seed), boot_ci(ph_v["co"], boot=boot, seed=seed),
                   boot_ci(diffs, boot=boot, seed=seed))
        out.append({"cell": cell, "solo": s[0], "co": c[0], "co_minus_solo": d[0], "lo": d[1], "hi": d[2], "n_proc": d[3]})
    return out


def d_cta0(procs, boot, seed):
    out = []
    for cell in sorted({p["cell"] for p in procs}):
        outside, distinct = [], []
        for p in procs:
            if p["cell"] != cell:
                continue
            a = set(p["meta"].get("partitions", {}).get("A", {}).get("smids", []))
            sm = [int(r["cta0_smid"]) for r in p["launches"] if r.get("cta0_smid", "") not in ("", None)]
            if not sm or not a:
                continue
            outside.append(sum(s not in a for s in sm) / len(sm))
            distinct.append(len(set(sm)))
        if outside:
            o = boot_ci(outside, boot=boot, seed=seed)
            out.append({"cell": cell, "share_outside_A": o[0], "lo": o[1], "hi": o[2],
                        "distinct_smids_median": statistics.median(distinct), "n_proc": o[3]})
    return out


def d_canary(procs, boot, seed):
    out = []
    for cell in sorted({p["cell"] for p in procs}):
        match, ratio = [], []
        for p in procs:
            c = p["meta"].get("canary") if p["cell"] == cell else None
            if isinstance(c, dict):
                match.append(1.0 if c.get("smids_match_A") else 0.0)
                ratio.append(fnum(c.get("ratio")))
        if match:
            m, r = boot_ci(match, boot=boot, seed=seed), boot_ci(ratio, boot=boot, seed=seed)
            out.append({"cell": cell, "share_smids_match_A": m[0], "span_ratio": r[0], "lo": r[1], "hi": r[2], "n_proc": m[3]})
    return out


def d_be_rate(procs, boot, seed):
    out = []
    for cell in sorted({p["cell"] for p in procs}):
        ratios = []
        for p in procs:
            if p["cell"] != cell:
                continue
            solo = fnum((p["meta"].get("canary") or {}).get("be_solo_gemms_per_s")) if isinstance(p["meta"].get("canary"), dict) else None
            co = [fnum(r.get("be_gemms_per_s")) for r in p["results"] if r.get("phase") == "co"]
            co = [x for x in co if x is not None]
            if solo and co:
                ratios.append(statistics.median(co) / solo)
        if ratios:
            r = boot_ci(ratios, boot=boot, seed=seed)
            out.append({"cell": cell, "co_over_solo_rate": r[0], "lo": r[1], "hi": r[2], "n_proc": r[3]})
    return out


def hp_work(meta):
    hp = meta.get("hp") or {}
    if hp.get("kind") == "copy":
        b = 2 * hp.get("bytes_per_array", 0)
        return b, 0.0                       # read X + write Y, no FLOPs
    if hp.get("kind") == "gemm":
        m, n, k = hp.get("M", 0), hp.get("N", 0), hp.get("K", 0)
        return 2 * (m * k + k * n + m * n), 2.0 * m * n * k   # bf16 operands once, 2MNK FLOPs
    return None, None


def d_roofline(procs, boot, seed):
    out = []
    for hp in sorted({p["hp"] for p in procs if p["hp"]}):
        bw, fl, t_ms, ai = [], [], [], None
        for p in procs:
            if p["hp"] != hp:
                continue
            b, f = hp_work(p["meta"])
            solo = [fnum(r.get("hp_ms_median")) for r in p["results"] if r.get("phase") == "solo"]
            solo = [x for x in solo if x]
            if not b or not solo:
                continue
            t = statistics.median(solo)
            t_ms.append(t)
            bw.append(b / (t * 1e-3) / 1e9)
            fl.append(f / (t * 1e-3) / 1e12 if f else 0.0)
            ai = f / b if f else 0.0
        if t_ms:
            r, g, q = boot_ci(t_ms, boot=boot, seed=seed), boot_ci(bw, boot=boot, seed=seed), boot_ci(fl, boot=boot, seed=seed)
            out.append({"hp": hp, "reuse_interval_ms": r[0], "reuse_lo": r[1], "reuse_hi": r[2], "achieved_GBps": g[0],
                        "GBps_lo": g[1], "GBps_hi": g[2], "achieved_TFLOPs": q[0], "flops_per_byte": ai, "n_proc": r[3]})
    return out


def sens_points(procs, hp):
    pts = {}
    for p in procs:
        if p["mode"] == "sens" and p["hp"] == hp and p["duty"] in ("", "100"):
            s, d = footprint(p["be"]), slowdown(p)
            if s is not None and d is not None:
                pts.setdefault(s, []).append(d)
    return pts


def fit_curve(pts):
    xs = sorted(pts)
    ys = [mean(pts[x]) for x in xs]
    return xs, pava(xs, ys, [len(pts[x]) for x in xs])


def resample(pts, rng):
    return {x: [v[rng.randrange(len(v))] for _ in v] for x, v in pts.items()}


def d_sensitivity(procs, boot, seed):
    out = []
    for hp in sorted({p["hp"] for p in procs if p["mode"] == "sens"}):
        pts = sens_points(procs, hp)
        if len(pts) < 2:
            continue
        xs, fit = fit_curve(pts)
        rng = random.Random(seed)
        bfit = [fit_curve(resample(pts, rng))[1] for _ in range(boot)]
        for i, x in enumerate(xs):
            col = sorted(b[i] for b in bfit)
            deriv = (fit[i + 1] - fit[i]) / (xs[i + 1] - xs[i]) if i + 1 < len(xs) else None
            dcol = sorted((b[i + 1] - b[i]) / (xs[i + 1] - xs[i]) for b in bfit) if i + 1 < len(xs) else None
            out.append({"hp": hp, "S_MiB": x, "fit_slowdown": fit[i], "lo": col[int(0.025 * boot)],
                        "hi": col[min(boot - 1, int(0.975 * boot))], "deriv_per_MiB_to_next": deriv,
                        "deriv_lo": dcol[int(0.025 * boot)] if dcol else None,
                        "deriv_hi": dcol[min(boot - 1, int(0.975 * boot))] if dcol else None, "n_proc": len(pts[x])})
    return out


def d_seq(procs, boot, seed):
    """S_eq per (hp, co-runner) for non-stream co-runners at persistence off, duty 100, no be-window."""
    out = []
    for hp in sorted({p["hp"] for p in procs if p["hp"]}):
        pts = sens_points(procs, hp)
        if len(pts) < 2:
            continue
        xs, fit = fit_curve(pts)
        pairs = {}
        for p in procs:
            if p["hp"] != hp or p["mode"] not in ("sens", "real") or footprint(p["be"]) is not None:
                continue
            if p["persist"] not in ("", "off") or p["be_window"] not in ("", "off") or p["duty"] not in ("", "100"):
                continue
            d = slowdown(p)
            if d is not None:
                pairs.setdefault(p["be"], []).append(d)
        for be, ds in sorted(pairs.items()):
            pt = invert(xs, fit, mean(ds))
            rng = random.Random(seed)
            bs = []
            for _ in range(boot):
                bx, bf = fit_curve(resample(pts, rng))
                bd = mean([ds[rng.randrange(len(ds))] for _ in ds])
                bs.append(invert(bx, bf, bd))
            got = sorted(v for v in bs if v is not None)
            out.append({"hp": hp, "co_runner": be, "slowdown": mean(ds), "S_eq_MiB": pt,
                        "lo": got[int(0.025 * len(got))] if got else None,
                        "hi": got[min(len(got) - 1, int(0.975 * len(got)))] if got else None,
                        "share_resamples_in_range": len(got) / boot, "n_proc": len(ds)})
    return out


def summary_row(p):
    for r in p["results"]:
        if r.get("phase") == "summary":
            return r
    return {}


def d_clock(procs, boot, seed):
    """4b 16c: slowdown raw and clock-corrected; per-block clock ratio co/solo in both partitions."""
    out = []
    for cell in sorted({p["cell"] for p in procs if p["mode"] in ("sens", "matched", "real", "gate_isolation")}):
        raw, cc, ra, rb = [], [], [], []
        for p in procs:
            if p["cell"] != cell:
                continue
            s = summary_row(p)
            raw.append(fnum(s.get("slowdown"))); cc.append(fnum(s.get("slowdown_clockcorr")))
            ra.append(fnum(s.get("clock_ratio_A"))); rb.append(fnum(s.get("clock_ratio_B")))
        a, c, x, y = (boot_ci(raw, boot=boot, seed=seed), boot_ci(cc, boot=boot, seed=seed),
                      boot_ci(ra, boot=boot, seed=seed), boot_ci(rb, boot=boot, seed=seed))
        out.append({"cell": cell, "slowdown": a[0], "lo": a[1], "hi": a[2], "slowdown_clockcorr": c[0], "cc_lo": c[1],
                    "cc_hi": c[2], "clock_ratio_A": x[0], "clock_ratio_B": y[0], "n_proc": a[3]})
    return out


def d_twin_clock(procs, boot, seed):
    """4b 16d: per matched group (hp, persist, be-window), twin B (large) vs twin A (small): the per-block clock
    ratio (co vs solo, partition A = hp side) must agree within 1% on average across processes; the twin gap
    dB - dA is reported raw and clock-corrected beside it."""
    out = []
    groups = {}
    for p in procs:
        if p["mode"] == "matched" and p["be"] in ("small", "large"):
            groups.setdefault((p["hp"], p["persist"] or "off", p["be_window"] or "off"), {}).setdefault(p["be"], []).append(p)
    for (hp, pers, bew), g in sorted(groups.items()):
        if "small" not in g or "large" not in g:
            continue
        def col(ps, k):
            return [fnum(summary_row(p).get(k)) for p in ps]
        ca, cb = [x for x in col(g["small"], "clock_ratio_A") if x], [x for x in col(g["large"], "clock_ratio_A") if x]
        agree = (abs(mean(cb) / mean(ca) - 1.0) <= 0.01) if ca and cb else None
        da, db = [x for x in col(g["small"], "slowdown") if x is not None], [x for x in col(g["large"], "slowdown") if x is not None]
        ea = [x for x in col(g["small"], "slowdown_clockcorr") if x is not None]
        eb = [x for x in col(g["large"], "slowdown_clockcorr") if x is not None]
        rng = random.Random(seed)
        def gap_ci(xa, xb):
            if not xa or not xb:
                return (None, None, None)
            bs = sorted(mean([xb[rng.randrange(len(xb))] for _ in xb]) - mean([xa[rng.randrange(len(xa))] for _ in xa]) for _ in range(boot))
            return (mean(xb) - mean(xa), bs[int(0.025 * boot)], bs[min(boot - 1, int(0.975 * boot))])
        g_raw, g_cc = gap_ci(da, db), gap_ci(ea, eb)
        out.append({"hp": hp, "persist": pers, "be_window": bew, "clock_ratio_twinA": mean(ca) if ca else None,
                    "clock_ratio_twinB": mean(cb) if cb else None, "clock_agree_1pct": agree,
                    "gap": g_raw[0], "gap_lo": g_raw[1], "gap_hi": g_raw[2],
                    "gap_clockcorr": g_cc[0], "gap_cc_lo": g_cc[1], "gap_cc_hi": g_cc[2],
                    "report": "raw" if agree else "clock-corrected", "n_A": len(da), "n_B": len(db)})
    return out


def d_duty_on(procs, boot, seed):
    """4c 17e: duty-100 cuBLAS cells report the realised on_frac of the co-runner (GEMM time / its GEMM run span over
    the co blocks, meta duty_realised.on_frac); a cell whose mean on_frac is < 0.9 is flagged (starved co-runner)."""
    out = []
    for cell in sorted({p["cell"] for p in procs}):
        vals = []
        for p in procs:
            if p["cell"] != cell or p["duty"] not in ("", "100"):
                continue
            dr = p["meta"].get("duty_realised")
            v = fnum(dr.get("on_frac")) if isinstance(dr, dict) else None
            if v is None:
                v = fnum(summary_row(p).get("duty_on_frac"))
            if v is not None:
                vals.append(v)
        if vals:
            r = boot_ci(vals, boot=boot, seed=seed)
            out.append({"cell": cell, "on_frac": r[0], "lo": r[1], "hi": r[2], "n_proc": r[3],
                        "share_proc_below_0.9": sum(v < 0.9 for v in vals) / len(vals), "flag_starved": r[0] < 0.9})
    return out


def d_dose(procs, boot, seed):
    """4c note: for duty < 100 the dose is the measured be_busy_frac (mean over a process's co blocks), not the
    nominal duty (blocks can phase-lock with the duty cycle). Per cell: dose and slowdown with bootstrap CIs."""
    out = []
    for cell in sorted({p["cell"] for p in procs if p["duty"] not in ("", "100")}):
        dose, sd = [], []
        for p in procs:
            if p["cell"] != cell:
                continue
            b = [fnum(r.get("be_busy_frac")) for r in p["results"] if r.get("phase") == "co"]
            b = [x for x in b if x is not None]
            if b:
                dose.append(mean(b)); sd.append(slowdown(p))
        if dose:
            d = boot_ci(dose, boot=boot, seed=seed)
            s2 = [x for x in sd if x is not None]
            c = boot_ci(s2, boot=boot, seed=seed) if s2 else (None, None, None, 0)
            out.append({"cell": cell, "dose_busy_frac": d[0], "dose_lo": d[1], "dose_hi": d[2], "slowdown": c[0],
                        "lo": c[1], "hi": c[2], "n_proc": d[3]})
    return out


DIAGS = [("launches", d_launches), ("page_tail", d_page_tail), ("cta0_smid", d_cta0), ("canary", d_canary),
         ("be_rate", d_be_rate), ("roofline", d_roofline), ("sensitivity", d_sensitivity), ("s_eq", d_seq),
         ("clock", d_clock), ("twin_clock", d_twin_clock), ("duty_on", d_duty_on), ("dose", d_dose)]


def write(out_dir, name, rows):
    path = os.path.join(out_dir, name + ".csv")
    with open(path, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return path


def run(batches, out_dir, boot, seed, quiet=False):
    procs, excluded = load(batches)
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for name, fn in DIAGS:
        res[name] = fn(procs, boot, seed)
        write(out_dir, name, res[name])
    if not quiet:
        print(f"diagnostics: {len(procs)} processes included, {excluded} excluded (status/label), boot={boot}")
        for name, _ in DIAGS:
            print(f"  {name:12s} {len(res[name]):5d} rows -> {os.path.join(out_dir, name + '.csv')}")
    return res


# ---------------------------------------------------------------------------------------------- self-test
def make_fake_batch(root, seed=7, nproc=8):
    """Synthetic batch: copy16 sens curve d(S) = 0.5 * S/48 capped at 0.5, a real co-runner with true S_eq 24."""
    rng = random.Random(seed)
    b = os.path.join(root, "fake_batch")
    os.makedirs(b)
    rows = []
    true_curve = lambda s: 0.5 * min(s, 48.0) / 48.0
    cells = [("sens", "copy16", f"stream{s}", s) for s in (2, 16, 32, 48, 96)] + [("sens", "copy16", "none", 0)]
    cells += [("real", "copy16", "gateup1", 24)]
    cells += [("matched", "copy16", "small", 2), ("matched", "copy16", "large", 40)]   # twins: dA ~0.02, dB ~0.42
    k = 0
    a_smids = list(range(8))
    for mode, hp, be, s in cells:
        for i in range(nproc):
            k += 1
            sub = f"{k:04d}_{mode}_{hp}_{be}"
            d = os.path.join(b, sub)
            os.makedirs(d)
            sd = true_curve(s) + rng.gauss(0, 0.01)
            solo = 0.025
            meta = {"mode": mode, "hp": {"name": hp, "kind": "copy", "bytes_per_array": 16000000},
                    "partitions": {"A": {"smids": a_smids}}}
            if be == "gateup1":
                meta["canary"] = {"smids_match_A": True, "ratio": 1.0 + rng.gauss(0, 0.005), "be_solo_gemms_per_s": 10000.0}
                meta["duty_realised"] = {"target_pct": 100, "on_frac": 0.97 + rng.gauss(0, 0.005)}
            with open(os.path.join(d, "meta.json"), "w") as f:
                json.dump(meta, f)
            res = []
            for blk in range(6):
                ph = "co" if blk % 2 else "solo"
                r = {"cell": sub, "mode": mode, "block": blk, "phase": ph, "hp": hp, "be": be, "duty_pct": "100",
                     "persist": "off", "be_window": "off", "hp_ms_median": solo * (1 + sd) if ph == "co" else solo,
                     "page_tail_frac": 0.05 if ph == "co" else 0.0, "slowdown": ""}
                if be == "gateup1" and ph == "co":
                    r["be_gemms_per_s"] = 8000.0
                res.append(r)
            clk = 0.995 if be == "large" else 1.0   # twin B 0.5% lower clock: within the 1% rule
            res.append({"cell": sub, "mode": mode, "phase": "summary", "hp": hp, "be": be, "duty_pct": "100",
                        "persist": "off", "be_window": "off", "slowdown": sd, "slowdown_clockcorr": (1 + sd) * clk - 1,
                        "clock_ratio_A": clk, "clock_ratio_B": 1.0})
            keys = sorted({x for r in res for x in r})
            with open(os.path.join(d, "results.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(res)
            with open(os.path.join(d, "launches.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["block", "phase", "launch", "hp_ms", "cta0_smid"])
                for blk in range(6):
                    for li in range(20):
                        w.writerow([blk, "co" if blk % 2 else "solo", li, solo * (1.3 if li == 0 else 1.0), li % 8])
            rows.append({"cell": f"{mode}_{hp}_{be}", "cycle": 1, "subdir": sub, "exit_code": 0, "label": "CLEAN",
                         "duration_s": 1, "gpu_uuid": "GPU-fake", "status": "OK", "attempt": 1, "flags": ""})
    # one excluded process (contaminated) that must not enter
    rows.append({"cell": "sens_copy16_stream48", "cycle": 1, "subdir": "missing", "exit_code": 0, "label": "CONTAMINATED",
                 "duration_s": 1, "gpu_uuid": "GPU-fake", "status": "OK", "attempt": 1, "flags": ""})
    with open(os.path.join(b, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return b


def selftest():
    root = tempfile.mkdtemp(prefix="pairs1_diag_")
    fails = []
    try:
        b = make_fake_batch(root)
        res = run([b], os.path.join(root, "out"), boot=400, seed=3, quiet=True)
        seq = [r for r in res["s_eq"] if r["co_runner"] == "gateup1"]
        if not seq or seq[0]["S_eq_MiB"] is None or abs(seq[0]["S_eq_MiB"] - 24) > 3:
            fails.append(f"s_eq: expected ~24 MiB, got {seq[0]['S_eq_MiB'] if seq else None}")
        elif not (seq[0]["lo"] <= 24 <= seq[0]["hi"]):
            fails.append(f"s_eq: CI [{seq[0]['lo']}, {seq[0]['hi']}] misses 24")
        sens = {r["S_MiB"]: r for r in res["sensitivity"] if r["hp"] == "copy16"}
        if abs(sens.get(48.0, {}).get("fit_slowdown", -1) - 0.5) > 0.02:
            fails.append("sensitivity: fit at 48 MiB not ~0.5")
        if any(r["fit_slowdown"] > sens[96.0]["fit_slowdown"] + 1e-12 for r in sens.values()):
            fails.append("sensitivity: fit not monotone")
        d0 = sens.get(16.0, {}).get("deriv_per_MiB_to_next")
        if d0 is None or abs(d0 - 0.5 / 48) > 0.002:
            fails.append(f"sensitivity: derivative 16->32 expected ~{0.5 / 48:.4f}, got {d0}")
        l0 = [r for r in res["launches"] if r["launch"] == 0 and r["phase"] == "solo"]
        if not l0 or abs(l0[0]["time_over_block_median"] - 1.3) > 0.01:
            fails.append("launches: first-launch excess 1.3 not recovered")
        pt = [r for r in res["page_tail"] if r["cell"] == "sens_copy16_stream48"]
        if not pt or abs(pt[0]["co_minus_solo"] - 0.05) > 1e-9:
            fails.append("page_tail: co - solo 0.05 not recovered")
        ct = [r for r in res["cta0_smid"]]
        if not ct or any(r["share_outside_A"] != 0 for r in ct):
            fails.append("cta0_smid: launches wrongly outside A")
        cn = [r for r in res["canary"] if r["share_smids_match_A"] is not None]
        if not cn or cn[0]["share_smids_match_A"] != 1.0:
            fails.append("canary: share_smids_match_A != 1")
        br = res["be_rate"]
        if not br or abs(br[0]["co_over_solo_rate"] - 0.8) > 1e-9:
            fails.append("be_rate: co/solo 0.8 not recovered")
        rf = [r for r in res["roofline"] if r["hp"] == "copy16"]
        if not rf or abs(rf[0]["achieved_GBps"] - 32e6 / 0.025e-3 / 1e9) > 1e-6:
            fails.append("roofline: achieved GB/s wrong")
        procs, excl = load([b])
        if excl != 1 or len(procs) != 9 * 8:
            fails.append(f"load: expected 72 included / 1 excluded, got {len(procs)} / {excl}")
        tc = res["twin_clock"]
        if not tc or tc[0]["clock_agree_1pct"] is not True or abs(tc[0]["gap"] - (true_gap := 0.5 * 40 / 48 - 0.5 * 2 / 48)) > 0.01:
            fails.append(f"twin_clock: expected agree=True and gap ~{0.5 * 40 / 48 - 0.5 * 2 / 48:.3f}, got {tc[0] if tc else None}")
        elif not (tc[0]["gap_lo"] <= true_gap <= tc[0]["gap_hi"]):
            fails.append("twin_clock: gap CI misses the true gap")
        ck = {r["cell"]: r for r in res["clock"]}
        if not ck or abs(ck.get("matched_copy16_large", {}).get("clock_ratio_A", 0) - 0.995) > 1e-9:
            fails.append("clock: clock_ratio_A of twin B not 0.995")
        du = {r["cell"]: r for r in res["duty_on"]}
        g1 = du.get("real_copy16_gateup1")
        if not g1 or abs(g1["on_frac"] - 0.97) > 0.01 or g1["flag_starved"] or len(du) != 1:
            fails.append(f"duty_on: expected one cuBLAS cell, on_frac ~0.97, not flagged; got {du}")
        starved = [{"cell": "real_x_starved", "duty": "100", "meta": {"duty_realised": {"on_frac": 0.6 + 0.01 * i}}, "results": []}
                   for i in range(4)]
        st = d_duty_on(starved, 400, 3)
        if not st or not st[0]["flag_starved"] or st[0]["share_proc_below_0.9"] != 1.0:
            fails.append(f"duty_on: starved co-runner (on_frac ~0.6) not flagged: {st}")
        dz = d_dose([{"cell": "real_x_d25", "duty": "25", "meta": {}, "results":
                      [{"phase": "co", "be_busy_frac": "0.1"}, {"phase": "co", "be_busy_frac": "0.3"},
                       {"phase": "summary", "slowdown": "0.2"}]} for _ in range(4)], 400, 3)
        if not dz or abs(dz[0]["dose_busy_frac"] - 0.2) > 1e-9 or abs(dz[0]["slowdown"] - 0.2) > 1e-9:
            fails.append(f"dose: expected dose 0.2 (mean busy, not nominal 0.25) and slowdown 0.2, got {dz}")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    for f in fails:
        print("FAIL", f)
    print("DIAG_SELFTEST", "FAIL" if fails else "PASS", f"({len(fails)} failures)")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batches", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.batches or not a.out:
        ap.error("BATCH_DIR ... and --out are required")
    run(a.batches, a.out, a.boot, a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
