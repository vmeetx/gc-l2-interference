#!/usr/bin/env python3
# REPO HEADER (2026-10-22). Purpose: clean-burst analysis of two_chase TSVs (KDE modes, bootstrap, heatmaps). Run: python3 burst_analyze.py [burst_runs_dir].
# Supersedes: none.
"""burst_analyze.py — clean-burst analysis of persistent two_chase runs.

Usage: python3 burst_analyze.py [burst_runs_dir]
Each run needs <run>.tsv (with BURST_START marks) and <run>.flags (from run_burst.sh).
A window is dropped if pmon-dirty, or FLAT_SENTINEL (median SENT_COEX - SENT_SOLO < 5 cycles).
Writes next to this script: burst_heatmaps.png, burst_by_gpu.png, burst_sentinel.png, burst_summary.csv
"""
import csv
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

trapz = getattr(np, "trapezoid", None) or np.trapz
HERE = os.path.dirname(os.path.abspath(__file__))
RUNDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "burst_runs")
TARGET, SLOW, BOOT, FLAT_CYC = 39.35, 1.5, 1000, 5.0
rng = np.random.default_rng(0)


def load_run(path):
    """Returns (meta, windows); each window is {'start': ns, 'units': [...]} in mark order."""
    meta, windows, cols = {}, [], None
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if not ln.strip():
                continue
            if ln.startswith("# BURST_START"):
                windows.append({"start": float(re.search(r"t=(\d+)", ln).group(1)), "units": []})
            elif ln.startswith("#"):
                meta.update(re.findall(r"(\w+)=(\S+)", ln))
            elif cols is None:
                cols = ln.split("\t")
            elif windows and len(ln.split("\t")) == len(cols):
                v = ln.split("\t")
                windows[-1]["units"].append({k: (x if k in ("type", "warm_order") else float(x))
                                             for k, x in zip(cols, v)})
    return meta, windows


def load_flags(path):
    fp = path[:-4] + ".flags"
    if not os.path.exists(fp):
        return None
    with open(fp) as f:
        return {int(p[0]): int(p[3]) for p in (ln.split() for ln in f if ln.strip())}


def sentinel_delta(units):
    d = [u["p50_B"] for u in units if u["type"] == "SENT_COEX" and np.isfinite(u["p50_B"])]
    return float(np.median(d)) if d else np.nan


def clean_window(units):
    """Clock filter, sentinel MAD filter on SENT_SOLO latency.  Returns clean SOLO/COEX units."""
    ok = [u for u in units if u["gt_delta"] > 0]
    if not ok:
        return []
    ratio = np.array([u["clk_delta"] / u["gt_delta"] for u in ok])
    med = np.median(ratio)
    ok = [u for u, r in zip(ok, ratio) if abs(r - med) / med <= 0.02]
    sent = [u for u in units if u["type"] == "SENT_SOLO" and np.isfinite(u["p50_A"])]
    if sent:
        pa = np.array([u["p50_A"] for u in sent])
        ref = np.median(pa)
        mad = np.median(np.abs(pa - ref))
        hot = [u["t_start_ns"] for u in sent if u["p50_A"] > ref + 5 * mad]
        dur = np.median([u["t_end_ns"] - u["t_start_ns"] for u in units])
        ok = [u for u in ok if not any(abs(u["t_start_ns"] - t) <= 2 * dur for t in hot)]
    return [u for u in ok if u["type"] in ("SOLO_A", "SOLO_B", "COEX")]


def mode_info(vals):
    """Lowest major KDE mode, and whether a non-lowest peak holds more than 10% of the mass."""
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if v.size == 0:
        return np.nan, False
    if v.size < 3 or np.ptp(v) == 0:
        return float(np.median(v)), False
    try:
        d_fn = gaussian_kde(v)
    except np.linalg.LinAlgError:
        return float(np.median(v)), False
    xs = np.linspace(v.min(), v.max(), 512)
    d = d_fn(xs)
    pk, _ = find_peaks(d)
    if pk.size == 0:
        return float(xs[np.argmax(d)]), False
    major = [i for i, p in enumerate(pk) if d[p] >= 0.1 * d.max()]
    first = major[0] if major else 0
    edges = [0] + [pk[i] + int(np.argmin(d[pk[i]:pk[i + 1] + 1])) for i in range(len(pk) - 1)] + [len(xs) - 1]
    total = trapz(d, xs)
    masses = [trapz(d[edges[i]:edges[i + 1] + 1], xs[edges[i]:edges[i + 1] + 1]) / total for i in range(len(pk))]
    multi = any(masses[i] > 0.10 for i in range(len(pk)) if i != first)
    return float(xs[pk[first]]), multi


def values(recs, which):
    return [(pa if which == "A" else pb) for _, pa, pb in recs]


def boot_ci(recs, which):
    """Burst-level bootstrap of the lowest major mode.  Returns (2.5%, 97.5%) or (nan, nan)."""
    by_burst = {}
    for bid, pa, pb in recs:
        by_burst.setdefault(bid, []).append(pa if which == "A" else pb)
    ids = list(by_burst)
    if len(ids) < 2:
        return np.nan, np.nan
    modes = []
    for _ in range(BOOT):
        pick = rng.choice(ids, size=len(ids), replace=True)
        m, _ = mode_info([x for b in pick for x in by_burst[b]])
        if np.isfinite(m):
            modes.append(m)
    if not modes:
        return np.nan, np.nan
    lo, hi = np.percentile(modes, [2.5, 97.5])
    return float(lo), float(hi)


def grids(rec, sizes):
    """Per-cell modes and multimodal flags for the INTERLEAVED COEX units."""
    n = len(sizes)
    pos = {s: i for i, s in enumerate(sizes)}
    mA, mB = np.full((n, n), np.nan), np.full((n, n), np.nan)
    multi = np.zeros((n, n), bool)
    for (sa, sb, t, o), recs in rec.items():
        if t == "COEX" and o == "INTERLEAVED":
            i, j = pos[sa], pos[sb]
            mA[i, j], fa = mode_info(values(recs, "A"))
            mB[i, j], fb = mode_info(values(recs, "B"))
            multi[i, j] = fa or fb
    return mA, mB, multi


def solo_refs(rec, sizes):
    refA, refB = {}, {}
    for (sa, sb, t, o), recs in rec.items():
        if t == "SOLO_A":
            refA.setdefault(sa, []).extend(values(recs, "A"))
        elif t == "SOLO_B":
            refB.setdefault(sb, []).extend(values(recs, "B"))
    refA = {s: mode_info(v)[0] for s, v in refA.items()}
    refB = {s: mode_info(v)[0] for s, v in refB.items()}
    return np.array([refA.get(s, np.nan) for s in sizes]), np.array([refB.get(s, np.nan) for s in sizes])


def green_grid(mA, mB, refA, refB):
    """1 = both modes below SLOW x solo reference, 0 = at least one slowed, NaN = no data."""
    n = mA.shape[0]
    g = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if np.isfinite(mA[i, j]) and np.isfinite(mB[i, j]) and np.isfinite(refA[i]) and np.isfinite(refB[j]):
                g[i, j] = float(mA[i, j] < SLOW * refA[i] and mB[i, j] < SLOW * refB[j])
    return g


def draw(ax, grid, multi, sizes, title, cmap):
    n = len(sizes)
    cm = plt.get_cmap(cmap).copy() if isinstance(cmap, str) else cmap
    cm.set_bad("0.75")
    data = np.ma.masked_where(multi | ~np.isfinite(grid), grid)
    im = ax.imshow(data, origin="lower", cmap=cm, aspect="auto")
    ax.set_xticks(range(n)); ax.set_xticklabels(sizes, rotation=90)
    ax.set_yticks(range(n)); ax.set_yticklabels(sizes)
    ax.set_xlabel("S_B (MB)"); ax.set_ylabel("S_A (MB)"); ax.set_title(title)
    return im


def main():
    paths = sorted(p for p in glob.glob(os.path.join(RUNDIR, "*.tsv")) if "_DIRTY" not in os.path.basename(p))
    rec, gpu_of, ts_rows = {}, {}, []
    counts = {"ok": 0, "DIRTY": 0, "FLAT_SENTINEL": 0}
    bid = 0
    for path in paths:
        meta, windows = load_run(path)
        flags = load_flags(path)
        if flags is None:
            print("skip (no .flags file):", path)
            continue
        gpu = meta.get("gpu_uuid", "unknown")
        t0 = windows[0]["start"] if windows else 0.0
        for k, w in enumerate(windows):
            delta = sentinel_delta(w["units"])
            if flags.get(k, 1) == 1:
                status = "DIRTY"
            elif np.isfinite(delta) and delta < FLAT_CYC:
                status = "FLAT_SENTINEL"
            else:
                status = "ok"
            counts[status] += 1
            ts_rows.append(((w["start"] - t0) / 1e9, delta, status))
            if status != "ok":
                continue
            for u in clean_window(w["units"]):
                key = (int(u["S_A_mb"]), int(u["S_B_mb"]), u["type"], u["warm_order"])
                rec.setdefault(key, []).append((bid, u["p50_A"], u["p50_B"]))
            gpu_of[bid] = gpu
            bid += 1
    if not bid:
        sys.exit("no clean windows in " + RUNDIR)
    print(f"windows: {counts['ok']} clean, {counts['DIRTY']} pmon-dirty, "
          f"{counts['FLAT_SENTINEL']} FLAT_SENTINEL (excluded)")

    sizes = sorted({k[0] for k in rec} | {k[1] for k in rec})
    mA, mB, multi = grids(rec, sizes)
    max_m = np.maximum(mA, mB)
    refA, refB = solo_refs(rec, sizes)
    green = green_grid(mA, mB, refA, refB)

    # Order artifact: INTERLEAVED vs ABwarmA COEX p50_A bootstrap intervals must overlap.
    for (sa, sb, t, o), recs in rec.items():
        if t == "COEX" and o == "INTERLEAVED":
            ab = rec.get((sa, sb, "COEX", "ABwarmA"))
            if ab:
                lo1, hi1 = boot_ci(recs, "A")
                lo2, hi2 = boot_ci(ab, "A")
                if np.isfinite(lo1) and np.isfinite(lo2) and (hi1 < lo2 or lo1 > hi2):
                    print(f"ORDER ARTIFACT at ({sa}, {sb})")

    csv_path = os.path.join(HERE, "burst_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["S_A_mb", "S_B_mb", "type", "warm_order", "n_clean",
                    "lowest_mode_A", "MULTIMODAL_A", "lowest_mode_B", "MULTIMODAL_B"])
        for (sa, sb, t, o), recs in sorted(rec.items()):
            ma, fa = mode_info(values(recs, "A"))
            mb, fb = mode_info(values(recs, "B"))
            w.writerow([sa, sb, t, o, len(recs), round(ma, 2), fa, round(mb, 2), fb])
    print(f"wrote {csv_path}  ({len(rec)} keys, {bid} clean windows)")

    # Figure 1: four panels, INTERLEAVED COEX units; multimodal cells greyed out.
    fig, axes = plt.subplots(2, 2, figsize=(13, 12))
    for ax, grid, title in [(axes[0, 0], mA, "p50_A mode (cycles per hop)"),
                            (axes[0, 1], mB, "p50_B mode (cycles per hop)"),
                            (axes[1, 0], max_m, "max(p50_A, p50_B) mode")]:
        fig.colorbar(draw(ax, grid, multi, sizes, title, "viridis"), ax=ax)
    ax = axes[1, 1]
    draw(ax, green, multi, sizes, "green = both < 1.5x solo; red = slowed", ListedColormap(["red", "green"]))
    sz = np.array(sizes, float)
    yj = np.interp(TARGET - sz, sz, np.arange(len(sizes)), left=np.nan, right=np.nan)
    ax.plot(np.arange(len(sizes)), yj, "k--", lw=1.5, label=f"S_A + S_B = {TARGET} MB")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "burst_heatmaps.png"), dpi=130)
    plt.close(fig)

    # Figure 2: max-mode heatmap per GPU.
    uuids = sorted(set(gpu_of.values()))
    fig, axes = plt.subplots(1, len(uuids), figsize=(6 * len(uuids), 6), squeeze=False)
    for ax, uid in zip(axes[0], uuids):
        sub = {k: [r for r in v if gpu_of[r[0]] == uid] for k, v in rec.items()}
        sub = {k: v for k, v in sub.items() if v}
        gA, gB, gm = grids(sub, sizes)
        fig.colorbar(draw(ax, np.maximum(gA, gB), gm, sizes, f"max mode\n{uid}", "viridis"), ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "burst_by_gpu.png"), dpi=130)
    plt.close(fig)

    # Figure 3: sentinel delta time series (hardware health).
    color = {"ok": "tab:blue", "FLAT_SENTINEL": "tab:red", "DIRTY": "0.6"}
    fig, ax = plt.subplots(figsize=(10, 4))
    for st in color:
        pts = [(t, d) for t, d, s in ts_rows if s == st and np.isfinite(d)]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=12, c=color[st], label=st)
    ax.axhline(FLAT_CYC, color="k", ls="--", lw=1, label=f"FLAT threshold {FLAT_CYC:g} cyc")
    ax.set_xlabel("time into run (s)"); ax.set_ylabel("median SENT_COEX - SENT_SOLO (cycles)")
    ax.set_title("sentinel delta per burst window"); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "burst_sentinel.png"), dpi=130)
    plt.close(fig)

    best, pairs = None, []
    for i, sa in enumerate(sizes):
        for j, sb in enumerate(sizes):
            if green[i, j] == 1.0:
                s = sa + sb
                if best is None or s > best:
                    best, pairs = s, [(sa, sb)]
                elif s == best:
                    pairs.append((sa, sb))
    if best is None:
        print("No (S_A, S_B) cell is green.")
    else:
        for sa, sb in pairs:
            print(f"Largest S_A+S_B with both green: S_A_mb={sa} S_B_mb={sb} sum={best}")


if __name__ == "__main__":
    main()
