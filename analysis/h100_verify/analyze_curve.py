#!/usr/bin/env python3
# REPO HEADER (2026-10-22). Purpose: per-file W50 analyzer for rev17 curve CSVs. Run: python3 analyze_curve.py <curve.csv> [--thr-far C].
# Supersedes: none. Imported by verify_w50.py and make_warm_delta_tsv.py. Logic unchanged by this header.
"""analyze_curve.py — eviction-curve analysis of evict_curve.csv (h100_verify Rev17, S11.4b).

Usage:  python3 analyze_curve.py [evict_curve.csv] [--thr-far <cyc>]

Input (written by h100_verify_rev17):
  header comments:  # cal_sm_clock=<Hz>  # l2_lat=<cyc>  # hbm_lat=<cyc>  # thr_adj_at_floor=<cyc>
                    # partition_c<k>=<cyc>            (one per adaptive-k centroid)
  row header:       label,stressor_mb,hop,lat_cyc_raw,clock_raw,lat_cyc_adj
  rows:             label is 'floor' or 'coarse_<MiB>'; lat_cyc_adj = raw * (cal/clock_raw)

All analysis uses lat_cyc_adj, i.e. latencies expressed in calibration-clock cycles, so the
thresholds (which are calibration-clock values) are compared like with like.

Thresholds:
  thr_mid = (l2_lat + hbm_lat) / 2                       (the harness nominal threshold)
  thr_far = valley between the L2 and HBM modes of the floor-probe hop histogram (20-cycle
            bins, 200-900 cyc).  If no clear valley, (highest partition centroid below
            hbm-100 + hbm) / 2.  --thr-far overrides both.

For each threshold t and stressor size s:
  rate(t)    = fraction of hops with lat_adj > t
  norm(t)    = (rate(t) - floor(t)) / (plateau(t) - floor(t))
  floor(t)   = rate at the floor probe
  plateau(t) = max of rate over the coarse sizes

Logistic fit norm = 1/(1+exp(-k (x - W50))), x = stressor size in MiB, by Newton-Raphson on
MSE.  The final fit allows up to 10000 iterations at step tolerance 0.001; a 2000-iteration fit
at tolerance 0.01 is run as a convergence check.  An init-invariance check refits from four
starting points and flags the fit if the W50 spread exceeds 0.1 MB.  Uncertainty on W50 (thr_far):
  CI_curve: 1000 resamples of the stressor points (with replacement); floor and plateau are
            fixed from the full data, so only the curve shape is resampled.
  CI_hop:   1000 resamples of hops within each point; floor and plateau recomputed each time.
Also reported: R^2 of the fit, monotonicity of the normalised curve, and a leave-one-point-out
jackknife.

Limits: a W50 outside the swept range is an extrapolation and is flagged.  Failed fits are
counted and excluded from the CIs.  Neither CI covers session-to-session variation.
"""
import argparse
import hashlib
import sys

import numpy as np

N_BOOT = 1000
SEED = 12345
PLATEAU_POINTS = 3          # mean-of-last-N; used only for the plateau sensitivity comparison
PLATEAU_SENS = 0.05         # relative max-vs-mean3 difference that triggers a WARN
GD_CHECK = (2000, 0.01)     # convergence-check fit: (max Newton iterations, step tolerance)
GD_FINAL = (10000, 0.001)   # final fit: (max Newton iterations, step tolerance); W50 comes from this
CONV_TOL_MB = 0.5           # 2k vs 10k W50 disagreement that triggers a WARN
EXPECTED_HEADER = ["label", "stressor_mb", "hop", "lat_cyc_raw", "clock_raw", "lat_cyc_adj"]
CLOCK_DRIFT_WARN = 0.02     # flag when the sweep-clock spread exceeds 2 %
FLOOR_WARN = 0.10           # floor eviction rate above this means the threshold is inside the noise
HIST_LO, HIST_HI, HIST_BIN = 200.0, 900.0, 20.0   # floor histogram, cycles
VALLEY_LO, VALLEY_HI = 450.0, 650.0               # search window for the valley bin
VALLEY_MAX_FRAC = 0.20      # valley bin count above this fraction of peak bin count = no valley
R2_WARN, R2_FAIL = 0.95, 0.80
MONO_TOL = 0.05             # allowed downward step between adjacent points
MONO_WARN_N = 2             # more violations than this -> WARN
JACK_WARN_MB = 2.0          # jackknife range above this -> WARN


def load(path):
    meta = {}
    header = None
    adj = {}        # (label, stressor_mb) -> list of lat_cyc_adj
    clocks = []     # clock_raw per row, for the drift summary
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                key, _, val = line[1:].partition("=")
                meta[key.strip()] = float(val)
                continue
            if header is None:
                header = line.split(",")
                if header != EXPECTED_HEADER:
                    sys.exit(f"ERROR: unexpected header {header}, expected {EXPECTED_HEADER}")
                continue
            lab, mb, _hop, _raw, clk, lat_adj = line.split(",")
            key_lab = "floor" if lab == "floor" else "coarse"
            adj.setdefault((key_lab, float(mb)), []).append(float(lat_adj))
            clocks.append(float(clk))
    if header is None:
        sys.exit(f"ERROR: no data header found in {path}")
    return meta, {k: np.asarray(v, dtype=float) for k, v in adj.items()}, np.asarray(clocks)


def required(meta, key, path):
    if key not in meta:
        sys.exit(f"ERROR: header comment '# {key}=' missing from {path}")
    return meta[key]


def valley_thr_far(floor_lat):
    """Valley between the L2 and HBM modes of the floor hop histogram.

    Returns (thr_far_derived or None, description).  None means no clear valley: the minimum
    bin count in the search window exceeds VALLEY_MAX_FRAC of the peak bin count.
    """
    edges = np.arange(HIST_LO, HIST_HI + HIST_BIN, HIST_BIN)
    counts, _ = np.histogram(floor_lat, bins=edges)
    peak = int(counts.max())
    win = np.nonzero((edges[:-1] >= VALLEY_LO) & (edges[1:] <= VALLEY_HI))[0]
    v = win[np.argmin(counts[win])]
    vmin = int(counts[v])
    desc = (f"valley bin [{edges[v]:.0f},{edges[v + 1]:.0f}) count={vmin}, "
            f"peak bin count={peak}")
    if vmin > VALLEY_MAX_FRAC * peak:
        return None, desc
    return float((edges[v] + edges[v + 1]) / 2.0), desc


def centroid_fallback(meta):
    """(highest partition centroid below hbm-100 + hbm) / 2, or None; also all centroids."""
    hbm = meta["hbm_lat"]
    cents = sorted(v for k, v in meta.items() if k.startswith("partition_c"))
    below = [c for c in cents if c < hbm - 100.0]
    fb = (max(below) + hbm) / 2.0 if below else None
    return fb, cents


def resolve_thresholds(meta, floor_lat, thr_far_override):
    thr_mid = (meta["l2_lat"] + meta["hbm_lat"]) / 2.0
    fb, cents = centroid_fallback(meta)
    derived, desc = valley_thr_far(floor_lat)
    if derived is not None:
        print(f"thr_far_derived = {derived:.1f} cyc ({desc})")
    else:
        print(f"thr_far_derived: no valley ({desc})")
    if fb is not None:
        print(f"thr_far_fallback = {fb:.1f} cyc (centroid formula)")
    else:
        print("thr_far_fallback: n/a (no partition centroid below hbm-100)")

    if thr_far_override is not None:
        thr_far, src = thr_far_override, "--thr-far override"
    elif derived is not None:
        thr_far, src = derived, "floor-histogram valley"
    else:
        print("thr_far: no valley found, using centroid fallback")
        if fb is None:
            sys.exit("ERROR: no valley and no centroid below hbm-100; pass --thr-far to set thr_far")
        thr_far, src = fb, "centroid fallback"
    return {"thr_mid": thr_mid, "thr_far": thr_far}, cents, src


def normalised(coarse_sizes, coarse, floor, thr):
    """Return (norm array or None, floor rate, plateau rate, raw rate array)."""
    raw = np.array([np.mean(coarse[mb] > thr) for mb in coarse_sizes])
    fl = float(np.mean(floor > thr))
    plat = float(raw.max())
    den = plat - fl
    if den <= 0:
        return None, fl, plat, raw
    return (raw - fl) / den, fl, plat, raw


def plateau_check(name, raw):
    mx = float(raw.max())
    m3 = float(raw[-PLATEAU_POINTS:].mean())
    if m3 > 0 and abs(mx - m3) / m3 > PLATEAU_SENS:
        print(f"WARN: plateau estimate sensitive to method (max={mx:.3f} mean3={m3:.3f}) [{name}]")


def logistic(x, w50, k):
    return 1.0 / (1.0 + np.exp(-k * (x - w50)))


def _newton_logistic(x, y, x0, k, max_iters, tol):
    """Newton-Raphson on (x0, k) minimising MSE = mean((logistic(x; k, x0) - y)^2).

    Hessian is the Gauss-Newton approximation 2 J^T J / n, inverted in closed form (2x2).  Each
    step is damped by backtracking (halve up to 30 times until MSE does not increase).  Converged
    when the undamped Newton step has |dx0| + |dk| < tol.  Returns (x0, k), or (nan, nan) if the
    iteration cap is hit or no improving step exists.
    """
    n = x.size
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):

        def mse(a, b):
            return float(np.mean((logistic(x, a, b) - y) ** 2))

        cur = mse(x0, k)
        for _ in range(max_iters):
            f = logistic(x, x0, k)
            s = f * (1.0 - f)
            J = np.stack([-k * s, (x - x0) * s], axis=1)     # columns: df/dx0, df/dk
            g = 2.0 * (J.T @ (f - y)) / n
            H = 2.0 * (J.T @ J) / n
            det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
            if np.isfinite(det) and abs(det) > 1e-12:
                Hinv = np.array([[H[1, 1], -H[0, 1]], [-H[1, 0], H[0, 0]]]) / det
                step = -(Hinv @ g)
            else:
                step = -0.01 * g                              # singular Hessian: gradient step
            if not np.all(np.isfinite(step)):
                return np.nan, np.nan
            if np.abs(step).sum() < tol:
                return float(x0), float(k)
            damp = 1.0
            accepted = False
            for _ in range(30):
                nx0 = x0 + damp * step[0]
                nk = k + damp * step[1]
                new = mse(nx0, nk)
                if np.isfinite(new) and new <= cur:
                    accepted = True
                    break
                damp *= 0.5
            if not accepted:
                return np.nan, np.nan
            x0, k, cur = nx0, nk, new
    return np.nan, np.nan


def fit_logistic(X, Y, iters, lr):
    """Batched logistic fit by Newton-Raphson on MSE (see _newton_logistic), one curve per row.

    X, Y: (B, n).  Start per row: x0 = first x with y >= 0.5 (mean of x if none), k = 1.
    iters is the maximum Newton iteration count per row; lr is the convergence tolerance on the
    undamped step, in MiB units.  Returns (x0, k), each shape (B,); NaN where a row did not
    converge.
    """
    B = X.shape[0]
    x0s = np.full(B, np.nan)
    ks = np.full(B, np.nan)
    for b in range(B):
        xb, yb = X[b], Y[b]
        above = np.nonzero(yb >= 0.5)[0]
        init = float(xb[above[0]]) if above.size else float(xb.mean())
        x0s[b], ks[b] = _newton_logistic(xb, yb, init, 1.0, iters, lr)
    return x0s, ks


def fit_one(x, y, cfg):
    """Single-curve fit with cfg = (iters, lr); returns (x0, k), NaN on failure."""
    if y is None or not np.all(np.isfinite(y)):
        return np.nan, np.nan
    x0, k = fit_logistic(x[None, :], y[None, :], *cfg)
    return float(x0[0]), float(k[0])


def r_squared(x, y, x0, k):
    if not (np.isfinite(x0) and np.isfinite(k)):
        return np.nan
    pred = logistic(x, x0, k)
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot <= 0:
        return np.nan
    return float(1.0 - ss_res / ss_tot)


def monotone_violations(x, norm):
    return [(float(x[i]), float(norm[i - 1]), float(norm[i]))
            for i in range(1, norm.size) if norm[i] < norm[i - 1] - MONO_TOL]


def jackknife(x, norm):
    """Leave one stressor point out at a time (plateau stays as computed on the full set)."""
    w = []
    for i in range(x.size):
        keep = np.arange(x.size) != i
        w.append(fit_one(x[keep], norm[keep], GD_FINAL)[0])
    w = np.asarray(w)
    w = w[np.isfinite(w)]
    if w.size == 0:
        return np.nan, np.nan
    return float(w.min()), float(w.max())


def pct(a):
    if a.size == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(a, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="evict_curve.csv")
    ap.add_argument("--thr-far", type=float, default=None,
                    help="override thr_far (cycles); default is the floor-histogram valley")
    args = ap.parse_args()
    path = args.path
    nan = float("nan")

    with open(__file__, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:12]
    print(f"analyze_curve.py sha256:{sha}")

    meta, pts, clocks = load(path)
    l2 = required(meta, "l2_lat", path)
    hbm = required(meta, "hbm_lat", path)
    cal_hz = required(meta, "cal_sm_clock", path)

    floor_arrs = [v for k, v in pts.items() if k[0] == "floor"]
    if len(floor_arrs) != 1:
        sys.exit(f"ERROR: expected exactly one floor probe, found {len(floor_arrs)}")
    floor_lat = floor_arrs[0]
    coarse_sizes = sorted(mb for (lab, mb) in pts if lab == "coarse")
    if len(coarse_sizes) < PLATEAU_POINTS + 2:
        sys.exit(f"ERROR: need at least {PLATEAU_POINTS + 2} coarse sizes, found {len(coarse_sizes)}")
    coarse = {mb: pts[("coarse", mb)] for mb in coarse_sizes}
    x = np.asarray(coarse_sizes, dtype=float)

    thr, cents, thr_src = resolve_thresholds(meta, floor_lat, args.thr_far)

    # Clock stability: cal/clock_raw per row.  Drift above 2 % means raw comparisons across
    # sweep points were not in the same clock state.
    ratio = cal_hz / clocks
    drift = (ratio.max() - ratio.min()) / ratio.min()

    print(f"file: {path}")
    print(f"cal_sm_clock={cal_hz / 1e6:.1f} MHz  l2_lat={l2:.1f}  hbm_lat={hbm:.1f}  "
          f"thr_mid={thr['thr_mid']:.1f}  thr_far={thr['thr_far']:.1f} cyc  (thr_far: {thr_src})")
    print(f"coarse sizes (MiB): {', '.join(f'{v:.2f}' for v in coarse_sizes)}")
    print()

    results = {}
    for name in ("thr_mid", "thr_far"):
        norm, fl, plat, raw = normalised(coarse_sizes, coarse, floor_lat, thr[name])
        if norm is None:
            print(f"{name}: plateau ({plat:.3f}) <= floor ({fl:.3f}); normalisation undefined")
            results[name] = None
            continue
        plateau_check(name, raw)
        results[name] = {"floor": fl, "plateau": plat, "raw": raw, "norm": norm}

    # Table of point estimates at both thresholds
    print(f"{'stressor_MB':>12}  {'rate_mid':>9} {'norm_mid':>9}  {'rate_far':>9} {'norm_far':>9}  {'n_hops':>7}")
    for i, mb in enumerate(coarse_sizes):
        cols = []
        for name in ("thr_mid", "thr_far"):
            r = results[name]
            cols += [nan, nan] if r is None else [r["raw"][i], r["norm"][i]]
        print(f"{mb:12.2f}  {cols[0]:9.3f} {cols[1]:9.3f}  {cols[2]:9.3f} {cols[3]:9.3f}  {coarse[mb].size:7d}")
    print(f"{'floor':>12}  {float(np.mean(floor_lat > thr['thr_mid'])):9.3f} {'':9}  "
          f"{float(np.mean(floor_lat > thr['thr_far'])):9.3f} {'':9}  {floor_lat.size:7d}")
    for name in ("thr_mid", "thr_far"):
        r = results[name]
        if r is not None:
            print(f"{name}: floor={r['floor']:.3f}  plateau={r['plateau']:.3f}")
    print()

    # Point fits: convergence check, then the final fit (10k at 0.001) for W50.
    fit = {name: {"w50": nan, "k": nan, "r2": nan} for name in thr}
    for name in ("thr_mid", "thr_far"):
        r = results[name]
        if r is None:
            continue
        x0_chk, _ = fit_one(x, r["norm"], GD_CHECK)
        x0_fin, k_fin = fit_one(x, r["norm"], GD_FINAL)
        fit[name] = {"w50": x0_fin, "k": k_fin, "r2": r_squared(x, r["norm"], x0_fin, k_fin)}
        if not (np.isfinite(x0_chk) and np.isfinite(x0_fin)):
            print(f"WARN: GD diverged (2k={x0_chk:.3f} 10k={x0_fin:.3f}) [{name}]")
        elif abs(x0_chk - x0_fin) > CONV_TOL_MB:
            print(f"WARN: GD not converged (2k={x0_chk:.2f} 10k={x0_fin:.2f}), use 10k result [{name}]")
        else:
            print(f"GD check [{name}]: 2k={x0_chk:.2f} 10k={x0_fin:.2f} (agree within {CONV_TOL_MB} MB)")
        if name == "thr_far":
            norm_f = r["norm"]
            above = np.nonzero(norm_f >= 0.5)[0]
            i = int(above[0]) if above.size else x.size // 2
            starts = [x[max(i - 1, 0)], x[i], x[min(i + 1, x.size - 1)], float(x.mean())]
            x0_starts = [_newton_logistic(x, norm_f, s, 1.0, *GD_FINAL)[0] for s in starts]
            fin = [v for v in x0_starts if np.isfinite(v)]
            spread_i = (max(fin) - min(fin)) if len(fin) >= 2 else nan
            txt = ", ".join(f"{v:.2f}" for v in x0_starts)
            print(f"init_check: x0 from {len(starts)} starts = [{txt}] spread={spread_i:.2f} MB")
            if not (spread_i <= 0.1):   # also fires when the spread is NaN
                print("WARN: fit is initialization-sensitive, do not trust W50 [thr_far]")
        r2 = fit[name]["r2"]
        print(f"R² [{name}] = {r2:.3f}")
        if not np.isfinite(r2):
            print(f"FAIL: logistic fit failed (R² undefined) [{name}]")
        else:
            if r2 < R2_WARN:
                print(f"WARN: poor logistic fit (R²={r2:.3f}), W50 unreliable [{name}]")
            if r2 < R2_FAIL:
                print(f"FAIL: logistic fit failed [{name}]")
    print()

    # Monotonicity and jackknife on the thr_far curve
    mono_ok = None
    jack = (nan, nan)
    far = results["thr_far"]
    if far is not None:
        viol = monotone_violations(x, far["norm"])
        mono_ok = len(viol) == 0
        print(f"monotone check (thr_far): {len(viol)} violation(s) of step > {MONO_TOL}")
        for xi, prev, cur in viol:
            print(f"  at {xi:.2f} MB: {prev:.3f} -> {cur:.3f}")
        if len(viol) > MONO_WARN_N:
            print(f"WARN: non-monotone curve at thr_far ({len(viol)} violations), W50 suspect")
        jack = jackknife(x, far["norm"])
        jr = jack[1] - jack[0]
        print(f"jackknife range (thr_far): [{jack[0]:.2f}, {jack[1]:.2f}] MB  (width {jr:.2f})")
        if np.isfinite(jr) and jr > JACK_WARN_MB:
            print(f"WARN: W50 sensitive to individual points (jackknife width {jr:.2f} MB > {JACK_WARN_MB})")
        print()

    # Bootstrap.  Hop resampling (CI_hop) for both thresholds, sharing each resample.
    rng = np.random.default_rng(SEED)
    hop_norms = {name: [] for name in thr}
    hop_bad = {name: 0 for name in thr}
    for _ in range(N_BOOT):
        c_b = {mb: arr[rng.integers(0, arr.size, arr.size)] for mb, arr in coarse.items()}
        f_b = floor_lat[rng.integers(0, floor_lat.size, floor_lat.size)]
        for name in thr:
            nb, _, _, _ = normalised(coarse_sizes, c_b, f_b, thr[name])
            if nb is None or not np.all(np.isfinite(nb)):
                hop_bad[name] += 1
            else:
                hop_norms[name].append(nb)

    hop_x0 = {name: np.empty(0) for name in thr}
    hop_fail = {name: N_BOOT for name in thr}
    for name in thr:
        if not hop_norms[name]:
            continue
        Y = np.vstack(hop_norms[name])
        X = np.broadcast_to(x, Y.shape)
        x0s, _ = fit_logistic(X, Y, *GD_FINAL)
        ok = np.isfinite(x0s)
        hop_x0[name] = x0s[ok]
        hop_fail[name] = hop_bad[name] + int((~ok).sum())

    # Curve resampling (CI_curve) for thr_far: resample stressor points, keep each point's
    # normalised value (floor and plateau fixed from the full data).
    curve_x0 = np.empty(0)
    curve_fail = N_BOOT
    if far is not None:
        idx = rng.integers(0, x.size, size=(N_BOOT, x.size))
        valid = np.array([np.unique(row).size >= 3 for row in idx])
        if valid.any():
            X = x[idx[valid]]
            Y = far["norm"][idx[valid]]
            x0s, _ = fit_logistic(X, Y, *GD_FINAL)
            ok = np.isfinite(x0s)
            curve_x0 = x0s[ok]
            curve_fail = N_BOOT - int(ok.sum())

    print(f"=== W50 (MiB stressor), logistic fit, {N_BOOT} bootstrap resamples ===")
    print(f"{'':10} {'thr (cyc)':>10} {'W50':>9}  {'CI_curve (thr_far)':>22}  {'CI_hop':>22}  "
          f"{'n_fail_curve':>12} {'n_fail_hop':>10}")
    w50_out = {}
    for name in ("thr_mid", "thr_far"):
        w50 = fit[name]["w50"]
        if results[name] is None or not np.isfinite(w50):
            print(f"{name:10} {thr[name]:10.1f}  fit failed on the point estimate")
            w50_out[name] = None
            continue
        ci_hop = pct(hop_x0[name])
        if name == "thr_far":
            ci_curve = pct(curve_x0)
            cc_txt = f"[{ci_curve[0]:8.2f}, {ci_curve[1]:8.2f}]"
            nf_curve = str(curve_fail)
        else:
            ci_curve = (nan, nan)
            cc_txt = "n/a"
            nf_curve = "n/a"
        flag = "" if (x[0] <= w50 <= x[-1]) else "  (outside swept range: extrapolated)"
        print(f"{name:10} {thr[name]:10.1f} {w50:9.2f}  {cc_txt:>22}  "
              f"[{ci_hop[0]:8.2f}, {ci_hop[1]:8.2f}]  {nf_curve:>12} {hop_fail[name]:10d}{flag}")
        w50_out[name] = {"w50": w50, "curve": ci_curve, "hop": ci_hop}
    print()

    # Diagnosis summary
    far_centroid = max(cents) if cents else nan
    fl_mid = float(np.mean(floor_lat > thr["thr_mid"]))
    fl_far = float(np.mean(floor_lat > thr["thr_far"]))

    def fmt_w(name):
        v = w50_out.get(name)
        if v is None:
            return "fit failed"
        return (f"{v['w50']:.2f} MiB  CI_curve [{v['curve'][0]:.2f}, {v['curve'][1]:.2f}]  "
                f"CI_hop [{v['hop'][0]:.2f}, {v['hop'][1]:.2f}]")

    print("=== THRESHOLD DIAGNOSIS ===")
    print(f"floor eviction rate at thr_mid: {fl_mid:.3f}" + ("  WARN (> 0.10: threshold inside noise)"
                                                             if fl_mid > FLOOR_WARN else ""))
    print(f"floor eviction rate at thr_far: {fl_far:.3f}" + ("  WARN (> 0.10: threshold inside noise)"
                                                             if fl_far > FLOOR_WARN else ""))
    if cents:
        side = "ABOVE" if far_centroid > thr["thr_mid"] else "BELOW"
        print(f"far_centroid {far_centroid:.1f} vs thr_mid {thr['thr_mid']:.1f}: {side}"
              "  <- primary question (ABOVE means far-hits are counted as evictions)")
    print(f"W50 at thr_mid: {fmt_w('thr_mid')}")
    print(f"W50 at thr_far: {fmt_w('thr_far')}")
    flag = "  WARN: > 2% drift, raw comparisons across points are suspect" if drift > CLOCK_DRIFT_WARN else ""
    print(f"Clock ratio drift range: min={ratio.min():.4f} max={ratio.max():.4f} "
          f"(spread {100 * drift:.2f} %){flag}")
    print()

    # Verdict (thr_far)
    w_far = fit["thr_far"]["w50"]
    ci_c = w50_out["thr_far"]["curve"] if w50_out.get("thr_far") else (nan, nan)
    ci_h = w50_out["thr_far"]["hop"] if w50_out.get("thr_far") else (nan, nan)
    mono_txt = "n/a" if mono_ok is None else ("yes" if mono_ok else "no")
    print(f"VERDICT: W50={w_far:.2f} MB  CI_curve=[{ci_c[0]:.2f}, {ci_c[1]:.2f}]  "
          f"CI_hop=[{ci_h[0]:.2f}, {ci_h[1]:.2f}]  R²={fit['thr_far']['r2']:.3f}  "
          f"jackknife=[{jack[0]:.2f},{jack[1]:.2f}]  floor_thr_far={fl_far:.3f}  "
          f"monotone={mono_txt}  sha256:{sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
