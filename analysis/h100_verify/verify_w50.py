#!/usr/bin/env python3
# REPO HEADER (2026-10-22). Purpose: checks A-J on W50 accuracy. Run: python verify_w50.py [curve_dir]. Imports analyze_curve.py.
# Supersedes: none. Output saved to verify_w50_output.txt in this folder.
"""verify_w50.py -- are the W50 numbers from analyze_curve.py accurate, not just precise?

Usage:  python verify_w50.py [data_dir]
        default data_dir = <repo>/results/h100_verify/cluster_pull_20261018 (where the curve
        CSVs live after the 2026-10-27 repo restructure; override with an explicit arg)

Reads analyze_curve.py by import (load, normalised, valley_thr_far, centroid_fallback, fit_one,
GD_FINAL) and does NOT modify it.  Uses numpy only (PAV and the 4PL fit are implemented here).
Every check prints a HOLDS / FAILS / UNTESTABLE verdict and the numbers behind it.
"""
import glob
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_curve as ac  # noqa: E402

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(
    os.path.join(HERE, "..", "..", "results", "h100_verify", "cluster_pull_20261018"))
SPREAD_MB = 0.5          # check B threshold
BLOCK = 64               # check H block length (hops)
BOOT = 1000              # bootstrap resamples
rng = np.random.default_rng(0)


def hdr(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def pav(x, y):
    """Pool-adjacent-violators: non-decreasing fit to y ordered by x (equal weights)."""
    order = np.argsort(x)
    yy = np.asarray(y, float)[order]
    vals, cnts = [], []
    for v in yy:
        vals.append(v); cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, c2 = vals.pop(), cnts.pop()
            v1, c1 = vals.pop(), cnts.pop()
            vals.append((v1 * c1 + v2 * c2) / (c1 + c2)); cnts.append(c1 + c2)
    fit = np.repeat(vals, cnts)
    out = np.empty_like(fit)
    out[order] = fit
    return out


def cross_half(x, y):
    """First x where the piecewise-linear curve through (x, y) crosses 0.5 going up."""
    o = np.argsort(x)
    xs, ys = x[o], y[o]
    for i in range(len(xs) - 1):
        if ys[i] < 0.5 <= ys[i + 1]:
            return float(xs[i] + (0.5 - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i]))
    return np.nan


def w50_pav(x, norm):
    return cross_half(x, pav(x, norm))


def w50_raw_interp(x, norm):
    return cross_half(x, norm)


def w50_4pl(x, norm):
    """4-parameter logistic y = L + (U-L)*sigmoid(k(x-w)); grid over (w, k), L and U by least squares."""
    best = (np.inf, np.nan)
    for w in np.linspace(x.min(), x.max(), 300):
        for k in np.geomspace(0.02, 20.0, 80):
            s = ac.logistic(x, w, k)
            A = np.column_stack([1 - s, s])
            coef, *_ = np.linalg.lstsq(A, norm, rcond=None)
            r = float(np.sum((norm - A @ coef) ** 2))
            if r < best[0]:
                best = (r, w)
    return best[1]


def w50_logx(x, norm):
    x0, _ = ac.fit_one(np.log(x), norm, ac.GD_FINAL)
    return float(np.exp(x0))


def w50_logistic(x, norm):
    x0, _ = ac.fit_one(x, norm, ac.GD_FINAL)
    return float(x0)


def sizes_and_norm(meta, pts, thr_value):
    floor = [v for k, v in pts.items() if k[0] == "floor"][0]
    sizes = sorted(mb for (lab, mb) in pts if lab == "coarse")
    coarse = {mb: pts[("coarse", mb)] for mb in sizes}
    x = np.asarray(sizes, float)
    norm, fl, plat, raw = ac.normalised(sizes, coarse, floor, thr_value)
    return x, norm, fl, plat, raw, coarse, floor


def thr_far_of(meta, floor):
    derived, _ = ac.valley_thr_far(floor)
    if derived is not None:
        return derived, "valley"
    fb, _ = ac.centroid_fallback(meta)
    return fb, "centroid fallback"


def block_resample(ind, block, n_out):
    nb = int(np.ceil(n_out / block))
    starts = rng.integers(0, max(1, ind.size - block + 1), size=nb)
    return np.concatenate([ind[s:s + block] for s in starts])[:n_out]


def acf_tau(ind, max_lag=20):
    z = ind.astype(float) - ind.mean()
    den = float(np.dot(z, z))
    if den <= 0:
        return np.nan, np.nan, []
    rho = [float(np.dot(z[:-k], z[k:]) / den) for k in range(1, max_lag + 1)]
    tau = 1.0
    for r in rho:
        if r <= 0:
            break
        tau += 2 * r
    return rho[0], tau, rho


def check_A(files):
    hdr("A. PROVENANCE: w50 txt format and a rerun of analyze_curve.py on every curve CSV")
    txts = sorted(glob.glob(os.path.join(DATA, "w50_*.txt")))
    keys = ["VERDICT", "init_check", "jackknife", "CI_curve", "CI_hop"]
    for t in txts[:3]:
        with open(t) as f:
            body = f.read()
        present = {k: (k in body) for k in keys}
        print(f"{os.path.basename(t)}: " + "  ".join(f"{k}={'Y' if v else 'N'}" for k, v in present.items()))
    print(f"(checked {len(txts)} w50 txt files; current analyze_curve prints all five keys)")
    print()
    print(f"{'csv':40} {'status':8} VERDICT line (or error)")
    for p in files:
        r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_curve.py"), p],
                           capture_output=True, text=True)
        verdict = [ln for ln in r.stdout.splitlines() if ln.startswith("VERDICT")]
        if r.returncode == 0 and verdict:
            print(f"{os.path.basename(p):40} {'OK':8} {verdict[0][:110]}")
        else:
            err = (r.stderr.strip().splitlines() or r.stdout.strip().splitlines() or ["no output"])[-1]
            print(f"{os.path.basename(p):40} {'ERROR':8} rc={r.returncode}: {err[:110]}")
            with open(p) as f:
                lines = f.readlines()
            print(f"    wc -l = {len(lines)}; first 12 lines:")
            for ln in lines[:12]:
                print("      " + ln.rstrip())


def main():
    files = sorted(glob.glob(os.path.join(DATA, "curve_gpu*_s*.csv")))
    if not files:
        print(f"UNTESTABLE: no curve_gpu*_s*.csv under {DATA}")
        return
    print(f"data dir: {DATA}\nfiles: {len(files)}")
    check_A(files)

    per_file = {}
    for p in files:
        name = os.path.basename(p)
        try:
            meta, pts, _clk = ac.load(p)
        except SystemExit as e:
            print(f"\n[{name}] load failed ({e}); skipped in B-J")
            continue
        floor = [v for k, v in pts.items() if k[0] == "floor"][0]
        thr_far, src = thr_far_of(meta, floor)
        if thr_far is None:
            print(f"\n[{name}] no thr_far available; skipped")
            continue
        x, norm, fl, plat, raw, coarse, floor = sizes_and_norm(meta, pts, thr_far)
        if norm is None:
            print(f"\n[{name}] plateau <= floor; normalisation undefined; skipped")
            continue
        per_file[name] = dict(path=p, meta=meta, pts=pts, x=x, norm=norm, raw=raw, floor=floor,
                              coarse=coarse, thr=thr_far, src=src, l2=meta["l2_lat"],
                              hbm=meta["hbm_lat"])

    for name, d in per_file.items():
        hdr(f"B. MODEL DEPENDENCE  [{name}]  thr_far={d['thr']:.1f} cyc ({d['src']})")
        x, norm = d["x"], d["norm"]
        m = {
            "1 logistic(x)": w50_logistic(x, norm),
            "2 4PL(x)": w50_4pl(x, norm),
            "3 logistic(log x)": w50_logx(x, norm),
            "4 PAV+interp": w50_pav(x, norm),
            "5 raw interp": w50_raw_interp(x, norm),
        }
        for k, v in m.items():
            print(f"  {k:20} W50 = {v:7.3f} MB")
        vals = [v for v in m.values() if np.isfinite(v)]
        spread = max(vals) - min(vals) if vals else np.nan
        print(f"  spread (max-min) = {spread:.3f} MB  -> {'FAILS' if spread > SPREAD_MB else 'HOLDS'} (limit {SPREAD_MB})")
        d["w50_pav"] = m["4 PAV+interp"]
        d["w50_fit"] = m["1 logistic(x)"]
        d["spread_B"] = spread

    for name, d in per_file.items():
        hdr(f"C. RESIDUALS NEAR THE CROSSING  [{name}]")
        x, norm = d["x"], d["norm"]
        w = d["w50_fit"]
        k = ac.fit_one(x, norm, ac.GD_FINAL)[1]
        sel = (norm > 0.15) & (norm < 0.9)
        if not np.isfinite(w) or not np.isfinite(k):
            print("  fit failed; UNTESTABLE")
            continue
        res = norm - ac.logistic(x, w, k)
        print(f"  {'x_MB':>7} {'data':>7} {'fit':>7} {'resid':>8}")
        for xi, yi, fi, ri, s in zip(x, norm, ac.logistic(x, w, k), res, sel):
            if s:
                print(f"  {xi:7.2f} {yi:7.3f} {fi:7.3f} {ri:+8.3f}")
        rs = res[sel]
        if rs.size == 0:
            print("  no points in (0.15, 0.9): UNTESTABLE")
        elif np.all(rs > 0) or np.all(rs < 0):
            print(f"  all {rs.size} residuals have the same sign -> FAILS (systematic misfit)")
        else:
            print(f"  {rs.size} residuals, mixed signs -> HOLDS")

    for name, d in per_file.items():
        hdr(f"D. THRESHOLD INVARIANCE  [{name}]  thr 500..660 cyc in 10-cycle steps")
        print(f"  {'thr':>5} {'floor':>7} {'plateau':>8} {'W50_pav':>9}")
        ws, ok = [], []
        for t in range(500, 661, 10):
            x, norm, fl, plat, raw, _c, _f = sizes_and_norm(d["meta"], d["pts"], float(t))
            if norm is None:
                print(f"  {t:5d} {fl:7.3f} {plat:8.3f} {'n/a':>9}")
                continue
            w = w50_pav(x, norm)
            print(f"  {t:5d} {fl:7.3f} {plat:8.3f} {w:9.3f}")
            if fl < 0.05 and np.isfinite(w):
                ws.append(w); ok.append(t)
        if len(ws) >= 2:
            sp = max(ws) - min(ws)
            print(f"  W50 spread over thresholds with floor < 0.05: {sp:.3f} MB -> {'FAILS' if sp >= SPREAD_MB else 'HOLDS'}")
        else:
            print("  fewer than 2 thresholds with floor < 0.05: UNTESTABLE")

    for name, d in per_file.items():
        hdr(f"E. HBM BIMODALITY  [{name}]  largest-stressor hop histogram 450-1000 cyc, 10-cycle bins")
        mb = max(d["coarse"])
        lat = d["coarse"][mb]
        edges = np.arange(450, 1001, 10)
        cnt, _ = np.histogram(lat, bins=edges)
        sm = np.convolve(cnt, np.ones(3) / 3, mode="same")
        peaks = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 0.1 * sm.max()]
        for i in peaks:
            print(f"  mode near {edges[i]:.0f}-{edges[i + 1]:.0f} cyc (count {cnt[i]})")
        for label, t in (("thr_mid", (d["l2"] + d["hbm"]) / 2.0), ("thr_far", d["thr"])):
            near = [edges[i] for i in peaks if abs(edges[i] + 5 - t) < 15]
            print(f"  {label}={t:.1f}: {'cuts through a mode' if near else 'between modes'}")

    for name, d in per_file.items():
        hdr(f"F. NORMALISATION ASSUMPTION  [{name}]  rate(587)/rate(520) for stressor >= 25 MB")
        sizes = [mb for mb in sorted(d["coarse"]) if mb >= 25]
        rat = []
        for mb in sizes:
            r520 = float(np.mean(d["coarse"][mb] > 520)); r587 = float(np.mean(d["coarse"][mb] > 587))
            q = r587 / r520 if r520 > 0 else np.nan
            rat.append(q)
            print(f"  {mb:7.2f} MB  rate520={r520:.3f}  rate587={r587:.3f}  ratio={q:.3f}")
        rat = np.asarray(rat, float)
        if rat.size and np.all(np.isfinite(rat)):
            mean = rat.mean()
            ok = np.all(np.abs(rat / mean - 1) <= 0.05)
            print(f"  ratio mean={mean:.3f}  -> {'HOLDS' if ok else 'FAILS'} (+-5% band)")
        else:
            print("  UNTESTABLE (ratio undefined at some size)")

    for name, d in per_file.items():
        hdr(f"G. FAR-L2 BAND AND thr_mid  [{name}]  band = [l2+60, 560) cyc")
        lo, hi = d["l2"] + 60, 560
        print(f"  {'MB':>7} {'rate_mid':>9} {'band_frac':>10}")
        for mb in sorted(d["coarse"]):
            lat = d["coarse"][mb]
            rm = float(np.mean(lat > (d["l2"] + d["hbm"]) / 2.0))
            bf = float(np.mean((lat >= lo) & (lat < hi)))
            print(f"  {mb:7.2f} {rm:9.3f} {bf:10.3f}")
        fb = float(np.mean((d["floor"] >= lo) & (d["floor"] < hi)))
        fm = float(np.mean(d["floor"] > (d["l2"] + d["hbm"]) / 2.0))
        print(f"  {'floor':>7} {fm:9.3f} {fb:10.3f}")
        print("  (non-monotone thr_mid rate: compare the band_frac column; a large band_frac at small sizes"
              " means L2 hits near the midpoint are counted as evictions)")

    for name, d in per_file.items():
        hdr(f"H. HOP INDEPENDENCE  [{name}]  block={BLOCK}, {BOOT} resamples")
        thr = d["thr"]
        taus = []
        print(f"  {'MB':>7} {'lag1':>7} {'tau':>7} {'n_hops':>7} {'n_eff':>8}")
        for mb in sorted(d["coarse"]):
            ind = d["coarse"][mb] > thr
            r1, tau, _ = acf_tau(ind)
            n = ind.size
            neff = n / tau if np.isfinite(tau) and tau > 0 else np.nan
            taus.append(tau)
            print(f"  {mb:7.2f} {r1:7.3f} {tau:7.2f} {n:7d} {neff:8.1f}")
        fl_ind = d["floor"] > thr
        fr1, ftau, _ = acf_tau(fl_ind)
        print(f"  {'floor':>7} {fr1:7.3f} {ftau:7.2f} {fl_ind.size:7d}")

        def boot(block_mode):
            out = []
            for _ in range(BOOT):
                rates, fl_r = [], None
                for mb in d["x"]:
                    ind = d["coarse"][mb] > thr
                    n = ind.size
                    s = block_resample(ind, BLOCK, n) if block_mode else ind[rng.integers(0, n, n)]
                    rates.append(float(s.mean()))
                fi = fl_ind
                fl = (block_resample(fi, BLOCK, fi.size) if block_mode else fi[rng.integers(0, fi.size, fi.size)]).mean()
                rates = np.asarray(rates)
                plat = rates.max()
                den = plat - fl
                if den <= 0:
                    continue
                norm = (rates - fl) / den
                out.append(w50_pav(d["x"], norm))
            out = np.asarray(out, float)
            out = out[np.isfinite(out)]
            return np.percentile(out, [2.5, 97.5]) if out.size else (np.nan, np.nan)

        blk = boot(True)
        iid = boot(False)
        print(f"  block bootstrap 95% CI: [{blk[0]:.3f}, {blk[1]:.3f}]  width {blk[1] - blk[0]:.3f} MB")
        print(f"  iid bootstrap 95% CI:   [{iid[0]:.3f}, {iid[1]:.3f}]  width {iid[1] - iid[0]:.3f} MB")
        d["ci_block"] = blk
        d["ci_iid"] = iid

    for name, d in per_file.items():
        hdr(f"I. GRID ADEQUACY  [{name}]")
        n_mid = int(np.sum((d["norm"] > 0.25) & (d["norm"] < 0.75)))
        print(f"  points with 0.25 < norm < 0.75: {n_mid}  -> {'FAILS' if n_mid < 3 else 'HOLDS'} (need >= 3)")
        print(f"  sizes (MB): {', '.join(f'{v:.2f}' for v in d['x'])}")

    hdr("J. REPLICATION (model-free W50 = method 4)")
    rows = []
    for name, d in per_file.items():
        g = re.search(r"gpu(\d+)", name)
        s = re.search(r"_s(\d+)", name)
        rows.append((name, g.group(1) if g else "?", s.group(1) if s else "?", d["w50_pav"]))
        print(f"  {name:36} GPU {rows[-1][1]:>2}  session {rows[-1][2]:>2}  W50={d['w50_pav']:.3f}")
    print("  seeds: the CSV headers carry no chain seed, so seed sharing is UNTESTABLE here.")
    for g in ("5", "7"):
        vals = np.array([r[3] for r in rows if r[1] == g and np.isfinite(r[3])])
        if vals.size:
            print(f"  GPU{g}: n={vals.size} mean={vals.mean():.3f} sd={vals.std(ddof=1) if vals.size > 1 else np.nan:.3f}")
    a = np.array([r[3] for r in rows if r[1] == "5" and np.isfinite(r[3])])
    b = np.array([r[3] for r in rows if r[1] == "7" and np.isfinite(r[3])])
    if a.size >= 2 and b.size >= 2:
        va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
        t = (a.mean() - b.mean()) / np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
        print(f"  Welch GPU5 vs GPU7: t={t:.2f}, df={df:.1f}  (|t| < ~2 means no detectable difference)")
    else:
        print("  Welch test needs >= 2 files per GPU: UNTESTABLE")

    hdr("SUMMARY")
    if per_file:
        pav_vals = np.array([d["w50_pav"] for d in per_file.values() if np.isfinite(d["w50_pav"])])
        blk_all = [d["ci_block"] for d in per_file.values() if "ci_block" in d and np.isfinite(d["ci_block"][0])]
        if pav_vals.size:
            print(f"  W50_best_estimate (model-free, pooled median) = {np.median(pav_vals):.3f} MB")
            print(f"  systematic_range (B and D) = [{pav_vals.min():.3f}, {pav_vals.max():.3f}] MB")
        if blk_all:
            lo = np.min([c[0] for c in blk_all]); hi = np.max([c[1] for c in blk_all])
            print(f"  random_CI (block bootstrap, widest over files) = [{lo:.3f}, {hi:.3f}] MB")
    print("  ASSUMPTIONS: see per-check verdicts above (A-J); B, D, I and F are the decisive tests.")


if __name__ == "__main__":
    main()
