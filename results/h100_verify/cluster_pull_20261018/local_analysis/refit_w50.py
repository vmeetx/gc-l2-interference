#!/usr/bin/env python3
"""refit_w50.py -- corrected W50 re-analysis of evict_curve CSVs.

Why this exists: analyze_curve.py's fit_logistic() starts x0 at the first grid point with
norm >= 0.5 and runs gradient descent with lr = 0.001 on an unscaled MB axis.  The step is
too small to move x0 more than ~0.2 MB, so its W50 is the grid point minus a constant
(19.86 = 20.0 - 0.14, 49.86 = 50.0 - 0.14, 17.27 = 17.5 - 0.23).  Its bootstrap CIs inherit
the same pinning, so they are not uncertainties of the cliff location.

This script reuses analyze_curve.py's load(), resolve_thresholds() and normalised() unchanged,
so the data, thresholds and normalisation are identical.  Only the estimator changes:
  xc     model-free linear-interpolation 0.5 crossing (primary)
  lsq    logistic least-squares, fitted from 3 starting points; init_spread must be ~0.
         Fit is Newton-Raphson on (x0, k) against MSE, with a damped/clamped step and an
         explicit convergence check (|step| < 1e-6 or 500 iterations) -- not scipy, not the
         fixed-small-lr gradient descent that caused the original bug.
  loglog logistic in log(stressor MB), same Newton-Raphson solver
  CI     1000 hop-bootstrap resamples (floor + every point resampled), percentile 95 % on xc
  flag   RESOLVED if the bracketing grid points are <= 5 MB apart, else GRID-LIMITED
No scipy dependency: numpy only.  Place next to analyze_curve.py.
Usage: python3 refit_w50.py curve_*.csv
"""
import io
import sys
import contextlib
import numpy as np

import analyze_curve as ac

N_BOOT = 1000
BRACKET_RESOLVED_MB = 5.0
rng = np.random.default_rng(0)


def crossing(x, y, level=0.5):
    """Linear-interp crossing of `level` on the first upward pass; (xc, x_lo, x_hi) or NaNs."""
    above = np.nonzero(y >= level)[0]
    if len(above) == 0 or above[0] == 0:
        return np.nan, np.nan, np.nan
    i = above[0]
    xc = x[i - 1] + (level - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
    return float(xc), float(x[i - 1]), float(x[i])


def logi(x, x0, k):
    return 1.0 / (1.0 + np.exp(-k * (x - x0)))


def _newton_logistic_fit(x, y, x0_init, k_init, iters=500, tol=1e-6):
    """Newton-Raphson on (x0, k) minimising MSE = mean((logi(x,x0,k) - y)^2).

    Unlike analyze_curve.py's fixed-small-step GD, this uses the actual Hessian (2x2,
    inverted in closed form) with a damped step and a backtracking halving on divergence,
    and runs to an explicit convergence tolerance rather than a fixed iteration count.
    Returns (x0, k, converged: bool, n_iters: int).
    """
    x0, k = float(x0_init), float(k_init)
    n = x.size
    if not (np.isfinite(x0) and np.isfinite(k)) or k == 0:
        return np.nan, np.nan, False, 0

    def grad_hess(x0, k):
        d = x - x0
        f = 1.0 / (1.0 + np.exp(-np.clip(k * d, -60, 60)))
        r = f - y                      # residual
        s = f * (1.0 - f)              # logistic derivative factor
        dx0 = -k * s                   # d f / d x0
        dk = d * s                     # d f / d k
        g0 = 2.0 * np.mean(r * dx0)
        gk = 2.0 * np.mean(r * dk)
        # Gauss-Newton Hessian approx (ignores second derivative of f, standard for this curve)
        h00 = 2.0 * np.mean(dx0 * dx0)
        h11 = 2.0 * np.mean(dk * dk)
        h01 = 2.0 * np.mean(dx0 * dk)
        return np.array([g0, gk]), np.array([[h00, h01], [h01, h11]])

    def mse(x0, k):
        f = 1.0 / (1.0 + np.exp(-np.clip(k * (x - x0), -60, 60)))
        return float(np.mean((f - y) ** 2))

    cur_mse = mse(x0, k)
    for it in range(iters):
        g, H = grad_hess(x0, k)
        det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
        if not np.isfinite(det) or abs(det) < 1e-12:
            step = -0.01 * g  # fall back to a small gradient step if Hessian is singular
        else:
            Hinv = np.array([[H[1, 1], -H[0, 1]], [-H[1, 0], H[0, 0]]]) / det
            step = -(Hinv @ g)
        # backtracking line search: halve the step until MSE improves (or give up)
        damp = 1.0
        for _ in range(30):
            nx0, nk = x0 + damp * step[0], k + damp * step[1]
            if not (np.isfinite(nx0) and np.isfinite(nk)):
                damp *= 0.5
                continue
            new_mse = mse(nx0, nk)
            if np.isfinite(new_mse) and new_mse <= cur_mse + 1e-12:
                break
            damp *= 0.5
        else:
            return x0, k, False, it  # no improving step found -> diverged
        step_norm = abs(damp * step[0]) + abs(damp * step[1])
        x0, k, cur_mse = nx0, nk, new_mse
        if step_norm < tol:
            return x0, k, True, it + 1
    return x0, k, False, iters  # hit iteration cap without converging


def lsq(x, y, starts):
    out = []
    for s in starts:
        k0 = 4.0 / max(np.ptp(x) / 10, 1e-3)
        x0, k, conv, _ = _newton_logistic_fit(x, y, s, k0)
        out.append([x0 if conv else np.nan, k if conv else np.nan])
    out = np.array(out)
    return out[:, 0], out[:, 1]


def loglogistic(x, y, start):
    lx = np.log(x)
    m0 = np.log(max(start, 1e-6))
    # fit in (m, 1/s) space reusing the same solver: logi(lx, m, 1/s) == target form
    m, invs, conv, _ = _newton_logistic_fit(lx, y, m0, 1.0 / 0.2)
    return float(np.exp(m)) if conv else np.nan


def analyse(path):
    with contextlib.redirect_stdout(io.StringIO()):
        meta, pts, clocks = ac.load(path)
        floor = [v for k, v in pts.items() if k[0] == "floor"][0]
        sizes = sorted(mb for (lab, mb) in pts if lab == "coarse")
        coarse = {mb: pts[("coarse", mb)] for mb in sizes}
        thr, _, _ = ac.resolve_thresholds(meta, floor, None)
    x = np.asarray(sizes, dtype=float)
    t = thr["thr_far"]
    norm, fl, plat, raw = ac.normalised(sizes, coarse, floor, t)
    if norm is None:
        return f"{path}  ERROR normalisation undefined"

    xc, xlo, xhi = crossing(x, norm)
    starts = [xlo, xc, xhi] if np.isfinite(xc) else [x.mean()] * 3
    x0s, ks = lsq(x, norm, starts)
    x0 = float(np.nanmedian(x0s))
    spread = float(np.nanmax(x0s) - np.nanmin(x0s))
    k = float(np.nanmedian(ks))
    pred = logi(x, x0, k)
    r2 = 1 - np.sum((norm - pred) ** 2) / np.sum((norm - norm.mean()) ** 2)
    ll = loglogistic(x, norm, xc if np.isfinite(xc) else x.mean())

    # hop bootstrap on the model-free crossing
    boots = []
    for _ in range(N_BOOT):
        fb = rng.choice(floor, floor.size)
        r = np.array([np.mean(rng.choice(coarse[mb], coarse[mb].size) > t) for mb in sizes])
        f_ = float(np.mean(fb > t))
        den = r.max() - f_
        if den <= 0:
            continue
        boots.append(crossing(x, (r - f_) / den)[0])
    boots = np.array(boots)
    boots = boots[np.isfinite(boots)]
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots.size else (np.nan, np.nan))
    flag = "RESOLVED" if (xhi - xlo) <= BRACKET_RESOLVED_MB else "GRID-LIMITED"
    # how far analyze_curve's W50 would sit from the grid point it started at
    w10 = crossing(x, norm, 0.10)[0]
    w90 = crossing(x, norm, 0.90)[0]
    return (f"RESULT {path}  bracket=[{xlo:.1f},{xhi:.1f}]  xc={xc:.2f}  CI95=[{lo:.2f},{hi:.2f}]"
            f"  W10={w10:.2f}  W90={w90:.2f}"
            f"  lsq={x0:.2f}  init_spread={spread:.3f}  R2={r2:.3f}  loglog={ll:.2f}"
            f"  floor={fl:.3f}  plateau={plat:.3f}  thr_far={t:.1f}  {flag}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            print(analyse(p), flush=True)
        except SystemExit as e:
            print(f"RESULT {p}  ERROR {e}", flush=True)